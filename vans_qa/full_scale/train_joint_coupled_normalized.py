"""Joint/multi-task training (see train_joint_coupled.py), with one change:
adaptive EMA-based loss normalization before summing fwd_loss + rev_loss +
cycle_loss_weight * cycle_loss, to test whether job-22's forward-accuracy
regression (best_fwd_val_acc=0.72 on a 100-item snapshot, and confirmed
0.6811 on the FULL 2854-item test split -- clearly below job-13's
independent-training 0.7477) is caused by a raw loss-magnitude imbalance
rather than (or in addition to) the shared-bottleneck architecture itself.

Motivation (from this session's diagnosis): rev_loss (a JEPA future-latent
MSE) sits chronically around 7-9 across every reverse-direction run this
project has ever logged (job-15/16/22/28/30's own train_log.jsonl all show
this), while fwd_loss (a 2-way cross-entropy) is usually well under 1 once
training progresses, dropping toward 0 for confident-correct predictions.
Summed 1:1 (train_joint_coupled.py's own total_loss = fwd_loss + rev_loss +
cycle_loss_weight * cyc_loss), rev_loss's gradient into the SHARED bridge
parameters numerically dominates fwd_loss's, especially as forward improves
and its own loss shrinks while reverse's stays chronically high -- a
plausible mechanism for the shared bridge being pulled toward what serves
reverse, at forward's expense. cyc_loss's own raw magnitude is also
observed to be spiky (0.15-25+ in job-30's own step logs), an second,
independent source of imbalance.

Normalization: each loss is divided by an exponential moving average of its
own recent magnitude (decay=0.98 default) BEFORE being combined -- a
simple, common multi-task-learning trick (loss-magnitude/uncertainty
weighting; see e.g. Kendall et al. 2018 for the more principled version).
The EMA is computed from detached .item() values (no gradient flows through
the normalizer itself), so this only rescales each task's contribution to
the shared parameters' gradient at each step, not the underlying loss
computation. --cycle_loss_weight is still applied on top of the normalized
cyc term, preserving the original design's intent that cycle-consistency
stays a secondary regularizer, not an equal-weight third task.

Everything else -- data, architecture, shared-bridge wiring, step budget
(n_steps_per_epoch = min(fwd_train, rev_train), unchanged from job-22, no
COIN data here) -- is identical to train_joint_coupled.py, so this run is
directly comparable to job-22: if forward accuracy recovers toward job-13's
independent-training level, the loss-imbalance hypothesis is the primary
driver; if it's still degraded, the shared-bottleneck architecture itself
is more likely the real constraint.

Reuses train_qa_full.py/train_latent_world_model_full.py unmodified
(imported as fwd/rev, same as train_joint_coupled.py); that script itself
also stays unmodified as the VANS-only-joint, un-normalized baseline this
run is compared against.

DDP: single-node, manual gradient all-reduce rather than
nn.parallel.DistributedDataParallel module-wrapping. Regular DDP tracks
parameter usage via hooks attached to a wrapped module's own forward()
call, but this script's forward direction calls injector.condition(...)
directly and drives the frozen VLM through DecoderLayerInjectionHook's
forward-pre-hooks (see common/jepa_injection_model.py) -- neither goes
through a single wrapped forward() the way train_latent_world_model_ddp.py's
plain predictor(...) call does, so DDP's automatic bucketing assumptions
don't cleanly apply here. Instead: each rank runs a normal local
forward+backward on its own data shard (regular autograd, no wrapper), then
every trainable parameter's .grad is manually all-reduced (averaged) across
ranks before optimizer.step() -- functionally identical to what DDP does
internally, just done explicitly so it doesn't depend on which specific
method call produced the gradient (sync_step: bucketed, and weighted by the
number of pairs that trained on each rank; the trainable weights, VLM LoRA
included, are broadcast from rank 0 first). Every rank always all-reduces the SAME
fixed, ordered parameter list (injector + predictor + bridge + VLM LoRA) each step,
substituting a zero tensor for any parameter this rank's own item(s) didn't
happen to touch (e.g. an unused film/adaln branch, or one direction's item
failing to load) -- required so the collective call sequence matches across
ranks regardless of which sub-branches fired on which rank this step.
Falls back to plain single-process behavior when WORLD_SIZE is unset/1.

Validation and the final reverse test are split over the ranks (items
[rank::world_size]) and merged, so no GPU sits idle while another one evaluates
(with rank 0 alone, job-216's other two A100s waited ~2.8 h per validation).
Only rank 0 writes logs and checkpoints; a dist.barrier() follows each one.
"""
import argparse
import collections
import datetime
import json
import math
import os
import random
import sys
import time
import traceback

# Before torch is imported: by default it starts one thread per core of the NODE. On a
# 64-core node with a 1-CPU pod the threads spend most of the time throttled (job-217:
# ~10 s of every ~30 s pair, GPU idle).
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import torch
import torch.distributed as dist
import torch.nn as nn
from transformers import AutoModelForImageTextToText, AutoProcessor

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from common.jepa_injection_model import (  # noqa: E402
    DecoderLayerInjectionHook,
    LayerWiseJEPAInjector,
    past_future_condition,
    resolve_decoder_layers,
    select_layer_indices,
)
from common.cross_modal_bridge import CrossModalBridge, ForwardingAdapter  # noqa: E402
from common.lora import (  # noqa: E402
    apply_lora_to_all_layers, freeze_all_except_lora, load_lora_state_dict, lora_trainable_param_count,
    set_lora_dropout,
    lora_state_dict,
)

import train_qa_full as fwd  # noqa: E402
import train_latent_world_model_full as rev  # noqa: E402


def is_ddp():
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def setup_ddp():
    # Above NCCL's default 10 min: ranks wait for each other after validation, whose
    # shards don't finish together. Not higher, so a dead rank can't keep the others'
    # GPUs idle for long.
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def sharded_eval(fn, world_size):
    """Runs fn() (this rank's share of an evaluation) and returns every rank's
    result, in rank order. If it raises on any rank, every rank raises, instead
    of the others waiting in the next collective until the timeout."""
    try:
        out = (None, fn())
    except Exception as e:
        traceback.print_exc()
        out = (f"{type(e).__name__}: {e}", None)
    outs = [out]
    if world_size > 1:
        outs = [None] * world_size
        dist.all_gather_object(outs, out)
    errors = [f"rank {r}: {err}" for r, (err, _) in enumerate(outs) if err]
    if errors:
        raise RuntimeError("evaluation failed on " + "; ".join(errors))
    return [res for _, res in outs]


def merge_rev_metrics(shards):
    """rev.evaluate() results of several shards -> (item-weighted means, total n)."""
    n = sum(k for _, k in shards)
    return {key: sum(m[key] * k for m, k in shards) / max(n, 1) for key in shards[0][0]}, n


def save_atomic(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


VAL_SEED_OFFSET = 7919  # validation's own option-order seed: args.seed + this
BUCKET_NUMEL = 32 * 1024 * 1024


def _buckets(tensors):
    """Consecutive same-dtype runs of at most BUCKET_NUMEL elements, in list order
    (identical on every rank because the parameter list is)."""
    out, cur, n = [], [], 0
    for t in tensors:
        if cur and (t.dtype != cur[0].dtype or n + t.numel() > BUCKET_NUMEL):
            out.append(cur)
            cur, n = [], 0
        cur.append(t)
        n += t.numel()
    if cur:
        out.append(cur)
    return out


def build_rev_distractors(pids, fwd_split, cache_dir, seed):
    """pid -> a caption that is NOT this pair's future: the forward split's hard
    distractor for the same pid (another step of the same video) when the pid is
    a forward item, else the caption of another listed pair from the same video,
    else of a random other listed pair."""
    from common.file_timeout import np_load_with_timeout

    hard = {it["pid"]: it["distractor_caption"] for part in fwd_split.values() for it in part
            if it.get("difficulty") == "hard"}
    caption = {}
    for pid in pids:
        caption[pid] = str(np_load_with_timeout(os.path.join(cache_dir, f"{pid}.npz"))["correct_caption"])
    by_video = collections.defaultdict(list)
    for pid in pids:
        by_video[pid.rsplit("__", 1)[0]].append(pid)
    rng = random.Random(seed)
    out, src = {}, collections.Counter()
    for pid in pids:
        own = caption[pid].strip()
        if pid in hard and hard[pid].strip() != own:
            out[pid] = hard[pid]
            src["forward_hard"] += 1
            continue
        same = [caption[q] for q in by_video[pid.rsplit("__", 1)[0]] if caption[q].strip() != own]
        if same:
            out[pid] = same[0]
            src["same_video"] += 1
            continue
        others = [caption[q] for q in pids if caption[q].strip() != own]
        out[pid] = rng.choice(others)
        src["other_video"] += 1
    print(f"[INFO] reverse distractor captions: {dict(src)}", flush=True)
    return out


def broadcast_params(params):
    """Every rank starts from rank 0's weights. The VLM LoRA's A matrices are
    Kaiming-initialised with no shared seed, so without this each rank would
    train a different model."""
    for bucket in _buckets([p.data for p in params]):
        flat = torch._utils._flatten_dense_tensors(bucket)
        dist.broadcast(flat, src=0)
        for t, f in zip(bucket, torch._utils._unflatten_dense_tensors(flat, bucket)):
            t.copy_(f)


def sync_step(params, n_ok_local, loss_sums, device):
    """One optimizer step's collectives, called by every rank every step.

    Each rank's .grad holds the SUM of its successful pairs' gradients. One
    small all-reduce gathers [pairs, fwd_loss sum, fwd count, rev_loss sum, rev
    count] over ranks; the bucketed grad all-reduce then divides by the global
    pair count, so the update is the mean over every pair that trained this
    step on any rank. A rank whose pairs all failed still takes part (with
    zero grads), so the collectives never fall out of step.
    Returns (global pairs, global stats dict)."""
    stats = torch.tensor([float(n_ok_local)] + [float(x) for x in loss_sums], device=device, dtype=torch.float64)
    dist.all_reduce(stats)
    total = stats[0].item()
    grads = []
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        grads.append(p.grad)
    for bucket in _buckets(grads):
        flat = torch._utils._flatten_dense_tensors(bucket)
        dist.all_reduce(flat)
        flat.div_(max(total, 1.0))
        for g, f in zip(bucket, torch._utils._unflatten_dense_tensors(flat, bucket)):
            g.copy_(f)
    s = stats.tolist()
    return total, {"fwd_loss": s[1] / s[2] if s[2] else None, "n_fwd": int(s[2]),
                   "rev_loss": s[3] / s[4] if s[4] else None, "n_rev": int(s[4])}


def params_fingerprint(params):
    """Float64 sums of the trainable weights (whole list, and a strided
    sample); identical on every rank iff the replicas are identical."""
    total = torch.zeros((), dtype=torch.float64, device=params[0].device)
    sampled = torch.zeros((), dtype=torch.float64, device=params[0].device)
    for i, p in enumerate(params):
        d = p.detach().double()
        total += d.sum()
        sampled += d.flatten()[:: 997].abs().sum() * (i + 1)
    return torch.stack([total, sampled])


class LossNormalizer:
    """Tracks an EMA of each named loss's raw magnitude and returns
    loss / (ema + eps) -- a cheap per-task loss-scale balancer. The EMA is
    seeded with the first raw value seen for that name (not 0), so the very
    first step of each loss doesn't produce a huge/undefined normalized
    spike from a near-zero denominator."""

    def __init__(self, decay=0.98, eps=1e-4, disabled=False):
        self.decay = decay
        self.eps = eps
        self.ema = {}
        # disabled=True: still tracks the EMA (for logging/comparison), but
        # returns the raw loss unchanged -- lets this same DDP-enabled
        # script reproduce job-22's exact math (raw fwd_loss + raw rev_loss
        # + cycle_loss_weight * raw cyc_loss) for a clean, single-variable
        # cycle_loss_weight ablation, without needing to separately port DDP
        # into train_joint_coupled.py.
        self.disabled = disabled

    def normalize(self, name, raw_loss_tensor):
        raw_value = float(raw_loss_tensor.item())
        if name not in self.ema:
            self.ema[name] = raw_value
        else:
            self.ema[name] = self.decay * self.ema[name] + (1 - self.decay) * raw_value
        if self.disabled:
            return raw_loss_tensor, self.ema[name]
        return raw_loss_tensor / (self.ema[name] + self.eps), self.ema[name]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--qa_split", default=os.path.join(fwd.BASE, "raw_data/qa_split_temporal.json"))
    ap.add_argument("--layer_strategy", default="middle4", choices=["middle4", "last4", "uniform4", "all"])
    ap.add_argument("--injection_mode", default="cross_attn", choices=["cross_attn", "film"],
                     help="forward injector's conditioning mechanism -- cross_attn (default, used by "
                          "every job-22 through job-79 run) or film (LayerWiseJEPAInjector's "
                          "alternative mode, never re-tested on the current winning recipe since an "
                          "early, since-superseded diagnosis that it was bandwidth-limited)")
    ap.add_argument("--cache_dir", default=os.path.join(rev.WORK_BASE, "vlm_guidance_cache_paired"))
    ap.add_argument("--rev_qa_split", default=os.path.join(rev.BASE, "raw_data/qa_split_full.json"))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=None,
                     help="stop (and run the same end-of-training test/summary block early) once "
                          "`step` reaches this value, instead of training the full --epochs budget. "
                          "For ablations that only need a specific checkpoint (e.g. job-72's own "
                          "step_4000.pt, the project's 'current best' reference point) and don't need "
                          "the rest of the run -- cheaper than training the full 2 epochs just to "
                          "discard everything past step 4000.")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_schedule", choices=["constant", "warmup_cosine", "two_stage"], default="constant",
                     help="'constant' (default, unchanged from job-22/42/60/72): --lr the whole "
                          "run. 'warmup_cosine': linear warmup over --warmup_steps then cosine "
                          "decay to 0 over the remaining steps -- tests whether job-72's step~4500 "
                          "val_acc dip (0.84/0.86 -> 0.41, 100-item snapshot) was a constant-LR "
                          "instability that a schedule avoids, and whether that then makes training "
                          "longer than 2 epochs safe to try.")
    ap.add_argument("--warmup_steps", type=int, default=200,
                     help="only used when --lr_schedule warmup_cosine")
    ap.add_argument("--stage2_start_step", type=int, default=None,
                     help="--lr_schedule two_stage: injector/predictor/bridge train at --lr until this "
                          "step, then decay to 0 by the last step (cosine); the VLM LoRA group stays at "
                          "lr 0 until this step (gradients and AdamW moments still accumulate), then "
                          "warms up to --vlm_lr. Stage 1 and 2 in one run keep the optimizer state, unlike "
                          "resuming a checkpoint. Equal to the resume step on a --resume_from run, it "
                          "decays the injector lr from the resume point with the LoRA on from the start.")
    ap.add_argument("--vlm_warmup_steps", type=int, default=0,
                     help="--lr_schedule two_stage: linear warmup of the VLM LoRA lr after "
                          "--stage2_start_step (0 = straight to --vlm_lr)")
    ap.add_argument("--ddp_check_every", type=int, default=0,
                     help="DDP: every N optimizer steps, compare a fingerprint of the trainable weights "
                          "across ranks and abort if the replicas differ (0 = off)")
    ap.add_argument("--vlm_lr_decay", choices=["constant", "cosine"], default="constant",
                     help="--lr_schedule two_stage: after its warmup the VLM LoRA lr stays at --vlm_lr "
                          "(constant) or follows a cosine to 0 at the last step (cosine)")
    ap.add_argument("--vlm_lr", type=float, default=None,
                     help="separate learning rate for the shared VLM's own LoRA params "
                          "(vlm_lora_params), as its own AdamW param group -- defaults to --lr "
                          "(the old single-group behavior) if unset. injector/predictor/bridge are "
                          "freshly-initialized modules that need a large step to learn from scratch; "
                          "the VLM's LoRA adapts an already-pretrained 2.14B model, which is far more "
                          "fragile to a large step on every one of its layers -- using the same --lr "
                          "for both groups (round1's job-155/job-160) is the likely cause of "
                          "fwd_val_acc oscillating near-chance with no convergence trend across an "
                          "entire 3000+-step run instead of climbing, e.g. job-160's own "
                          "0.51/0.39/0.31/0.46/.../0.43 at steps 250-3000, far wider than n=100's "
                          "sampling noise (+-0.05) could explain on its own. A --lr_schedule "
                          "warmup_cosine factor still multiplies both groups' base lr identically "
                          "(LambdaLR with one lr_lambda applies to every param group).")
    ap.add_argument("--grad_clip_norm", type=float, default=1.0,
                     help="torch.nn.utils.clip_grad_norm_ max_norm, applied SEPARATELY to the "
                          "injector/predictor/bridge group (logged as grad_norm) and the VLM LoRA group "
                          "(vlm_grad_norm) before opt.step(), 0 to disable. round1 (job-155/job-160) had NO grad clipping "
                          "at all -- with two very different-scale losses (fwd cross-entropy, rev "
                          "MSE-distance) landing on the same shared VLM-LoRA weights every step, an "
                          "occasional gradient spike from either side can whipsaw those weights with "
                          "nothing to bound it, compounding the oscillation --vlm_lr addresses from "
                          "the learning-rate side.")
    ap.add_argument("--grad_accum_steps", type=int, default=1,
                     help="accumulate gradients over this many (forward item, reverse item) pairs per "
                          "optimizer step. `step`, --max_steps, --val_every_steps, --save_every_steps "
                          "and --warmup_steps all count OPTIMIZER steps, so one epoch is "
                          "n_steps_per_epoch // grad_accum_steps steps. 1 = the old per-item update.")
    ap.add_argument("--symmetric_options", action="store_true",
                     help="score each caption by its letter log-prob averaged over both A/B orders "
                          "(train_qa_full.symmetric_scores), in training and validation, so a letter "
                          "preference can't lower the loss. The 2-letter LoRA runs collapsed to answering "
                          "one letter (job-172/173 matched to the last digit at step 200; easy below "
                          "chance). Two prompts per item from one decode, same forward-pass count.")
    ap.add_argument("--max_fwd_skip_frac", type=float, default=0.2,
                     help="abort if more than this fraction of the last 200 forward items were skipped "
                          "(decode/memory errors). job-182 ran 22h with every forward item failing on "
                          "host-memory errors and only the reverse direction training. 1 disables.")
    ap.add_argument("--max_rev_skip_frac", type=float, default=0.2,
                     help="the same guard for the reverse direction: abort if more than this fraction "
                          "of the last 200 reverse items were skipped (job-206/207 skipped every reverse "
                          "item for 1,500 steps). 1 disables.")
    ap.add_argument("--no_jepa_injection", action="store_true",
                     help="ablation control: unregister the decoder-layer injection hooks, so the "
                          "VLM scores the forward QA with no JEPA condition, in training AND validation. "
                          "Everything else (VLM LoRA, reverse direction, bridge + cycle loss) is "
                          "unchanged, so the only difference from a normal run is the injection itself.")
    ap.add_argument("--cycle_loss_weight", type=float, default=0.1)
    ap.add_argument("--loss_norm_decay", type=float, default=0.98,
                     help="EMA decay for the per-loss magnitude normalizer -- higher means "
                          "slower-adapting/more stable, lower reacts faster to loss-scale drift")
    ap.add_argument("--disable_norm", action="store_true",
                     help="bypass EMA normalization, summing raw losses like train_joint_coupled.py "
                          "(job-22) does -- for a clean, single-variable --cycle_loss_weight ablation "
                          "against job-22, isolated from the normalization change")
    ap.add_argument("--bridge_hidden_dim", type=int, default=None,
                     help="if set, CrossModalBridge's two heads become a 2-layer MLP "
                          "(Linear -> GELU -> Linear) with this hidden width instead of a single "
                          "Linear -- tests whether a single-linear-layer bottleneck (not gradient "
                          "coupling -- job-36's --cycle_loss_weight 0 already isolated that "
                          "variable) is what limits the bridge, independent of loss normalization")
    ap.add_argument("--log_bridge_grad_conflict", action="store_true",
                     help="log cos(fwd_loss grad, cycle_loss grad) on jepa_to_vlm params and "
                          "cos(rev_loss grad, cycle_loss grad) on vlm_to_jepa params each step "
                          "(bridge_grad_fwd_vs_cycle_cos_sim / bridge_grad_rev_vs_cycle_cos_sim in "
                          "train_log.jsonl) -- tests whether cycle_loss, the one term touching both "
                          "heads, fights each task's own gradient on the parameters that task "
                          "actually uses (a direct fwd-vs-rev comparison is tautologically 0.0: "
                          "the two losses have disjoint parameter support by construction). Two "
                          "extra torch.autograd.grad calls on bridge-only parameters per step -- "
                          "cheap relative to the full forward/backward, safe to leave on for a "
                          "full run")
    ap.add_argument("--precompute_cache_dir", default=None,
                     help="dir of build_eval_input_cache.py-built forward items (see that script's "
                          "own docstring) -- the training loop does a live video decode+processor "
                          "call for EVERY forward item on EVERY step with no caching at all (unlike "
                          "eval_forward_checkpoint.py, which has had --precompute_cache_dir since "
                          "job-54's own analysis), confirmed as the dominant per-step cost in "
                          "job-107 round4/5 (GPU sits near-idle most of each step; a single step "
                          "took 3-6 minutes despite the model itself being small). On a cache hit, "
                          "skips build_option_block/build_prompt_text/build_inputs entirely and uses "
                          "the pre-baked correct_letter -- falls back to the old live-decode path on "
                          "any miss, so a partially-built cache just degrades to the current behavior "
                          "for whichever items aren't cached yet. Tradeoff: a cached item's A/B letter "
                          "assignment is fixed at precompute time, not re-randomized per epoch like "
                          "the live path -- considered safe at this data scale (10k+ items, no "
                          "realistic risk of a position-bias shortcut), but is a real behavior change.")
    ap.add_argument("--val_every_steps", type=int, default=500)
    ap.add_argument("--save_every_steps", type=int, default=1000)
    ap.add_argument("--max_val_items", type=int, default=100)
    ap.add_argument("--max_train_items", type=int, default=None)
    ap.add_argument("--max_test_items", type=int, default=None,
                     help="cap on the FINAL rev_test eval (after the training loop ends, rank-0-only, "
                          "uncapped by default). Uncapped + a congested shared PVC is what cost job-118 "
                          "its run 2026-10-28: rank 0 took >3h reading rev_test's ~1800 cached pairs off "
                          "a busy CephFS mount, so rank 1 timed out waiting on the trailing dist.barrier() "
                          "right after training finished and saved its last checkpoint. Set this for any "
                          "DDP run so a slow storage day degrades the final test number instead of killing "
                          "the whole job after all the real training work is already done.")
    ap.add_argument("--eval_only", action="store_true",
                    help="load --resume_from, score it on the forward val and test splits and the reverse "
                         "val and test splits (capped by --max_val_items / --max_test_items), write "
                         "eval_step_<N>.json into --out_dir and exit without training")
    ap.add_argument("--rev_caption_mode", default="true", choices=["true", "distractor", "none", "generate"],
                    help="reverse direction: what the VLM is given after the past clip and the question, in "
                         "training AND in every evaluation of this run. true = the real future caption (the "
                         "original setup; not available in a real deployment); none = nothing, so only the "
                         "past clip and question guide the predictor. Evaluation only (--eval_only): "
                         "distractor = the caption of a different step of the same video (the forward "
                         "split's hard distractor); generate = the VLM's own greedy continuation "
                         "(--rev_gen_max_new_tokens tokens). Needs --live_vlm unless true.")
    ap.add_argument("--rev_gen_max_new_tokens", type=int, default=32)
    ap.add_argument("--guidance_gate_init", type=float, default=None,
                    help="set the reverse predictor's per-layer guidance gate (tanh(guidance_layer_scale), "
                         "which scales every VLM-guidance contribution) to this value after loading weights. "
                         "It starts at 0, and at --lr 1e-5 an Adam step moves it ~1e-5, so in 3000 steps it "
                         "stayed below 0.004: the predictor ignored the VLM (true caption vs none gave the "
                         "same MSE to 4 decimals).")
    ap.add_argument("--guidance_gate_lr", type=float, default=None,
                    help="own AdamW group (and lr) for that gate, so it can grow if the guidance helps; "
                         "follows the injector/predictor/bridge schedule")
    ap.add_argument("--injector_gate_init", type=float, default=None,
                    help="set every forward injection gate (the scalar multiplying each injected layer's "
                         "cross-attention update) to this value after loading weights. Zero-initialised, "
                         "they stayed at ~0.003 for 3000 steps at --lr 1e-5, so the injection was nearly off.")
    ap.add_argument("--injector_gate_lr", type=float, default=None,
                    help="own AdamW group (and lr) for the injection gates; follows the "
                         "injector/predictor/bridge schedule")
    ap.add_argument("--injector_condition", default="jepa", choices=["jepa", "random"],
                    help="random: the injector gets fixed-seed noise of the same shape instead of the "
                         "V-JEPA features (content-free control with identical architecture)")
    ap.add_argument("--inject_future", default="off", choices=["off", "detached", "grad"],
                    help="forward QA: also inject the reverse predictor's PREDICTION of the next clip "
                         "(from the past clip's V-JEPA features and the VLM's prompt hidden states, no "
                         "caption -- nothing a real deployment lacks), concatenated after the past clip's "
                         "tokens with a learned type embedding. detached: the forward loss does not train "
                         "the predictor; grad: it does (and, under --live_vlm, the VLM LoRA through the "
                         "predictor's guidance). The past clip's features come from --cache_dir's reverse "
                         "cache (rev.load_past_only reads only past arrays); under --live_vlm the VLM states "
                         "are recomputed by the current VLM from the decoded past clip, exactly as reverse "
                         "training computes them (logged per step as future_vlm_live).")
    ap.add_argument("--clip_per_module", action="store_true",
                    help="clip the injector, predictor and bridge gradients separately (each to "
                         "--grad_clip_norm) instead of as one group: with the injection on, the injector's "
                         "gradient (norm 20-50) shrank the predictor's updates to a few percent")
    ap.add_argument("--eval_skip_forward", action="store_true",
                    help="--eval_only: score only the reverse direction (e.g. for a --rev_caption_mode run)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_order_seed", type=int, default=None,
                    help="seed for the training item order and the training A/B option order only (default: "
                         "--seed). Use this for repeat runs: changing --seed would also change which reverse "
                         "val/test items are scored and the validation option order, so the numbers would "
                         "not be comparable with earlier runs")
    ap.add_argument("--out_dir", default=os.path.join(fwd.BASE, "raw_data/joint_coupled_normalized_runs"))
    ap.add_argument("--resume_from", default=None,
                     help="path to a step_*.pt checkpoint to resume weights from (injector_state/"
                          "predictor_state/bridge_state only -- this script never persists optimizer "
                          "state, so AdamW restarts fresh regardless; the step counter and "
                          "best_fwd_val_acc/best_rev_val_mse trackers also restart from the checkpoint's "
                          "step / from scratch respectively). Added 2026-11-01 after a node failure "
                          "killed round6's pod mid-run and the Job controller's automatic pod "
                          "replacement silently restarted training from step 0 with no way to recover "
                          "the lost progress -- this script had no resume path at all until now.")
    ap.add_argument("--resume_data_position", action="store_true",
                     help="with --resume_from: continue the data stream where the checkpoint's run stopped "
                          "instead of replaying epoch 0 from its first item. Needs the same --seed, "
                          "--qa_split/--rev_qa_split and --grad_accum_steps as the original run (same "
                          "shuffled order); --epochs then counts from the resumed epoch.")
    ap.add_argument("--lora_vlm", action="store_true",
                     help="FULL-STACK FINE-TUNING (2026-11-07/08/09): freeze the VLM's own pretrained "
                          "weights and LoRA-wrap every nn.Linear in it (301 on Qwen3-VL-2B-Thinking, "
                          "see common/lora.py) instead of leaving it fully frozen. Trains ONE shared "
                          "set of VLM LoRA weights, used by BOTH directions' own forward passes on the "
                          "SAME model instance (not two independently-LoRA'd copies) -- the forward "
                          "injector's QA-scoring call and (with --live_vlm) the reverse direction's own "
                          "guidance-extraction call both run through this one model, so fwd_loss and "
                          "rev_loss both reach the same VLM LoRA params, genuinely joint at the VLM "
                          "level too, not just through the shared bridge.")
    ap.add_argument("--lora_vlm_r", type=int, default=8, help="only used with --lora_vlm")
    ap.add_argument("--lora_vlm_alpha", type=float, default=16.0, help="only used with --lora_vlm")
    ap.add_argument("--lora_vlm_dropout", type=float, default=0.0, help="only used with --lora_vlm")
    ap.add_argument("--lora_predictor", action="store_true",
                     help="freeze CortexGuidedVideoPredictor's own pretrained-at-init weights and "
                          "LoRA-wrap every nn.Linear/nn.MultiheadAttention in it (62 layers, see "
                          "common/lora.py) instead of training it fully dense. Applied AFTER the "
                          "bridge/ForwardingAdapter wiring below, so guidance_old_adapter/"
                          "guidance_new_adapter (already parameter-free ForwardingAdapters at that "
                          "point) are correctly skipped, not double-wrapped.")
    ap.add_argument("--lora_predictor_r", type=int, default=8, help="only used with --lora_predictor")
    ap.add_argument("--lora_predictor_alpha", type=float, default=16.0, help="only used with --lora_predictor")
    ap.add_argument("--lora_predictor_dropout", type=float, default=0.0, help="only used with --lora_predictor")
    ap.add_argument("--live_vlm", action="store_true",
                     help="instead of reading the reverse direction's vlm_old/vlm_new from "
                          "extract_vlm_guidance_paired.py's frozen cache, recompute them live via a "
                          "gradient-carrying teacher-forced forward pass through the SAME shared "
                          "`model` the forward direction uses (see common/live_vlm_guidance.py's "
                          "register_decoder_hooks_on_model/infer_qwen_teacher_forced_live) -- requires "
                          "--lora_vlm to have any trainable effect on the VLM (otherwise this just "
                          "computes an equivalent, but live and slower, frozen feature every step).")
    ap.add_argument("--qwen_res", type=int, default=256, help="only used with --live_vlm")
    ap.add_argument("--qwen_guidance_layers", type=int, nargs="+", default=[0, 4, 8, 12, 16, 20, 24, 27],
                     help="which decoder layers to hook for live vlm_old/vlm_new -- only used with "
                          "--live_vlm; MUST match whatever extract_vlm_guidance_paired.py used to build "
                          "--cache_dir's cache (its own in_clip_relpath/question/correct_caption fields "
                          "are reused here, but the layer COUNT fixes guidance_old_adapter/"
                          "guidance_new_adapter's expected shape at predictor-construction time).")
    args = ap.parse_args()
    if args.symmetric_options and args.precompute_cache_dir:
        ap.error("--symmetric_options needs live decode (the precompute cache holds one A/B order only)")

    if is_ddp():
        rank, world_size, local_rank = setup_ddp()
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, world_size, local_rank = 0, 1, 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_main = rank == 0

    os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "decord")
    run_dir = args.out_dir
    if is_main:
        os.makedirs(run_dir, exist_ok=True)

    # ---------------- forward direction setup ----------------
    with open(args.qa_split) as f:
        fwd_split = json.load(f)
    fwd_train = [it for it in fwd_split["train"] if fwd.has_features(it)]
    fwd_val = [it for it in fwd_split["val"] if fwd.has_features(it)]
    if args.max_train_items:
        fwd_train = fwd_train[: args.max_train_items]
    fwd_val = fwd_val[: args.max_val_items]
    if is_main:
        print(f"[INFO] forward usable: train={len(fwd_train)} val={len(fwd_val)}", flush=True)

    if is_main:
        print(f"[INFO] loading {fwd.MODEL_ID} (frozen) ...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(fwd.MODEL_ID, dtype="auto").to(device)
    processor = AutoProcessor.from_pretrained(fwd.MODEL_ID)
    model.requires_grad_(False)

    vlm_lora_params = []
    if args.lora_vlm:
        # Applied AFTER .to(device) so lora_A/lora_B land on the same
        # device/dtype as the already-placed base weights.
        vlm_wrapped = apply_lora_to_all_layers(
            model, r=args.lora_vlm_r, alpha=args.lora_vlm_alpha, dropout=args.lora_vlm_dropout,
        )
        freeze_all_except_lora(model)
        vlm_lora_params = [p for p in model.parameters() if p.requires_grad]
        if is_main:
            n_total = sum(p.numel() for p in model.parameters())
            print(f"[INFO] --lora_vlm: wrapped {len(vlm_wrapped)} Linear layers in {fwd.MODEL_ID}: "
                  f"trainable={sum(p.numel() for p in vlm_lora_params):,}/{n_total:,}", flush=True)

    qwen_guidance_saved = None
    qwen_guidance_args = None
    if args.live_vlm:
        from types import SimpleNamespace
        qwen_guidance_args = SimpleNamespace(qwen_res=args.qwen_res, layers=args.qwen_guidance_layers)
        # Registers ADDITIONAL forward hooks on this SAME model (not a
        # second, separate Qwen3-VL instance) to capture the hidden states
        # the reverse direction's own guidance-extraction call needs. They
        # fire on every forward call through `model`, but record only while
        # infer_qwen_teacher_forced_live() has armed them around its own call
        # (common/live_vlm_guidance.py), so the forward direction's QA scoring
        # -- in training and in validation -- never fills these buffers.
        from common.live_vlm_guidance import register_decoder_hooks_on_model
        qwen_guidance_saved, _layers_path = register_decoder_hooks_on_model(model, args.qwen_guidance_layers)

    rev_mode = args.rev_caption_mode
    if rev_mode != "true" and not args.live_vlm:
        ap.error("--rev_caption_mode other than true needs --live_vlm")
    if rev_mode in ("distractor", "generate") and not args.eval_only:
        ap.error(f"--rev_caption_mode {rev_mode} is for --eval_only; train with true or none")
    rev_distractor_of = {}  # filled by --eval_only before a distractor-mode evaluation
    inject_future = args.inject_future != "off"
    if inject_future and args.no_jepa_injection:
        ap.error("--inject_future needs the injection on (not --no_jepa_injection)")
    if inject_future and rev_mode != "none":
        # the predictor's guidance in the forward pass never sees a caption; train it the same way
        ap.error("--inject_future: use --rev_caption_mode none")

    def prepare_rev_live(pid):
        p = rev.prepare_pair_live(args.cache_dir, pid)
        if rev_mode != "true":
            p["answer_mode"] = rev_mode
            p["gen_max_new_tokens"] = args.rev_gen_max_new_tokens
            if rev_mode == "distractor":
                p["correct_caption"] = rev_distractor_of[pid]
        return p

    def get_rev_pair(pid, prepared=None):
        # rev.evaluate (used for both periodic val and the final test
        # eval below) takes this callable instead of a bare cache_dir, so
        # it transparently reuses whichever of the two paths --live_vlm
        # selects, matching the per-step training loop's own dispatch.
        if args.live_vlm:
            # without `prepared` (a retry) rebuild it the same way, so the caption mode holds
            return rev.load_pair_live(
                args.cache_dir, pid, device, model, processor, qwen_guidance_saved, qwen_guidance_args,
                prepared=prepare_rev_live(pid) if prepared is None else prepared,
            )
        return rev.load_pair(args.cache_dir, pid, device)

    # the part of get_rev_pair that background threads can do ahead of time
    prepare_rev = prepare_rev_live if args.live_vlm else None

    def prepare_train_pair(job):
        """Disk reads and video decodes of one (forward, reverse) training pair.
        Each half is (result, None) or (None, exception), so one failing doesn't
        lose the other."""
        fwd_item, rev_pid, prompt_text = job

        def load_fwd():
            handle = fwd.start_decode(fwd_item["in_clip"], prompt_text)
            past = rev.load_past_only(args.cache_dir, fwd_item["pid"], live=args.live_vlm) if inject_future else None
            return (handle.abs_path, fwd.finish_decode(handle), fwd.load_vjepa_in_feats(fwd_item["in_clip"]),
                    past)

        halves = []
        for load in (load_fwd if prompt_text is not None else None,
                     (lambda: prepare_rev(rev_pid)) if prepare_rev else None):
            try:
                halves.append((load() if load else None, None))
            except Exception as e:
                halves.append((None, e))
        return halves

    model.eval()
    # The VLM stays in eval(); only the LoRA adapters' dropout trains (--lora_vlm_dropout).
    lora_dropout_on = bool(args.lora_vlm and args.lora_vlm_dropout > 0)
    if lora_dropout_on:
        n_do = set_lora_dropout(model, True)
        if is_main:
            print(f"[INFO] VLM LoRA dropout p={args.lora_vlm_dropout} active in training on {n_do} adapters "
                  f"(off during validation/test)", flush=True)
    hidden_size = model.config.text_config.hidden_size
    n_tokens = 64
    placeholder_id = processor.tokenizer.pad_token_id

    layer_indices = select_layer_indices(len(resolve_decoder_layers(model)), args.layer_strategy)
    injector = LayerWiseJEPAInjector(
        hidden_size=hidden_size, layer_indices=layer_indices, condition_mode=args.injector_condition,
        seed=args.seed, mode=args.injection_mode,
    ).to(device)
    if args.injector_condition != "jepa" and is_main:
        print(f"[INFO] --injector_condition {args.injector_condition}: the injector sees noise, "
              "not the V-JEPA features (control)", flush=True)
    future_type = None
    if inject_future:
        # learned type embedding for the predicted-future tokens; registered on the injector so it
        # is saved, optimised and clipped with it
        injector.register_parameter("future_type", nn.Parameter(torch.zeros(1, 1, hidden_size, device=device)))
        future_type = injector.future_type
        if is_main:
            print(f"[INFO] --inject_future {args.inject_future}: forward QA also gets the predictor's "
                  "predicted next clip (past-only inputs); its vlm_old "
                  + ("is computed live by the current VLM, as in reverse training" if args.live_vlm
                     else "is the reverse cache's frozen one"), flush=True)
    hook = DecoderLayerInjectionHook(model, injector)
    if args.no_jepa_injection:
        # hook.set() still stores a condition, but with no registered
        # pre-hooks nothing ever reads it -- the injector gets no gradient
        # from fwd_loss and evaluate_logprob scores the bare VLM.
        hook.remove()
        if is_main:
            print("[INFO] --no_jepa_injection: injection hooks removed (ablation control)", flush=True)

    # ---------------- reverse direction setup ----------------
    membership = rev.load_qa_split_membership(args.rev_qa_split)
    cached_pids = rev.list_cached_pids(args.cache_dir)
    by_split = {"train": [], "val": [], "test": []}
    for pid in cached_pids:
        part = membership.get(pid)
        if part in by_split:
            by_split[part].append(pid)
    split_rng = random.Random(args.seed)
    for part in by_split.values():
        split_rng.shuffle(part)
    rev_train, rev_val, rev_test = by_split["train"], by_split["val"], by_split["test"]
    if args.max_train_items:
        rev_train = rev_train[: args.max_train_items]
    rev_val = rev_val[: args.max_val_items]
    if is_main:
        print(f"[INFO] reverse usable: train={len(rev_train)} val={len(rev_val)} test={len(rev_test)}", flush=True)

    predictor = rev.build_predictor(device, guidance="crossattn")

    # ---------------- shared bridge, wired into both (unchanged from job-22, except
    # --bridge_hidden_dim which swaps each head from a single Linear to a 2-layer MLP) ----------------
    bridge = CrossModalBridge(jepa_dim=1024, vlm_dim=2048, hidden_dim=args.bridge_hidden_dim).to(device)
    injector.conditioner.adapter.mlp[0] = ForwardingAdapter(bridge.jepa_to_vlm)
    predictor.guidance_old_adapter = ForwardingAdapter(bridge.vlm_to_jepa, predictor.context_adapter)
    predictor.guidance_new_adapter = ForwardingAdapter(bridge.vlm_to_jepa, predictor.context_adapter)

    def predict_future_from_past(past):
        """The predicted next clip from load_past_only()'s output. Under --live_vlm its
        vlm_old comes from the current (LoRA) VLM, as in reverse training; the caller
        decides grad mode. Called before hook.set(), so no injection is active."""
        vlm_old = rev.past_vlm_old(past, device, model, processor, qwen_guidance_saved, qwen_guidance_args)
        return rev.predict_future(predictor, past["vjepa_input_feats"], vlm_old, device), "vlm_old" not in past

    def fwd_condition_fn(item, feats):
        """validation/test: past + predicted-future condition (predictor in eval mode, no grad)"""
        past = rev.load_past_only(args.cache_dir, item["pid"], live=args.live_vlm)
        was_training = predictor.training
        predictor.eval()
        try:
            with torch.no_grad():
                predicted, _ = predict_future_from_past(past)
        finally:
            predictor.train(was_training)
        return past_future_condition(injector, feats, predicted, future_type)

    fwd_cond = fwd_condition_fn if inject_future else None

    resume_step = 0
    if args.resume_from:
        ckpt = torch.load(args.resume_from, map_location=device, weights_only=False)
        missing, unexpected = injector.load_state_dict(ckpt["injector_state"], strict=False)
        if unexpected or set(missing) - {"future_type"}:
            raise RuntimeError(f"injector_state mismatch: missing={missing} unexpected={unexpected}")
        if missing and is_main:
            print("[INFO] future_type not in the checkpoint: starts at zero", flush=True)
        predictor.load_state_dict(ckpt["predictor_state"])
        bridge.load_state_dict(ckpt["bridge_state"])
        if args.lora_vlm and "vlm_lora_state" in ckpt:
            # model is already LoRA-wrapped by this point (wrapping happens
            # right after loading, before injector construction) -- its
            # state_dict keys already match this checkpoint's LoRA-only
            # format.
            unexpected = model.load_state_dict(ckpt["vlm_lora_state"], strict=False).unexpected_keys
            if unexpected:
                raise RuntimeError(f"vlm_lora_state keys not in the model: {unexpected[:3]}")
            print(f"[INFO] resumed {len(ckpt['vlm_lora_state'])} VLM LoRA tensors", flush=True)
        resume_step = ckpt["step"]
        if is_main:
            print(f"[INFO] resumed injector/predictor/bridge weights from {args.resume_from} "
                  f"(checkpoint step={resume_step}); best_*_val trackers restart fresh", flush=True)

    if args.lora_predictor:
        # Applied AFTER --resume_from's load_state_dict (if any) -- that
        # checkpoint's predictor_state is in plain, dense-trained format,
        # so it must land in the plain nn.Linear/nn.MultiheadAttention
        # structure first; wrapping first would change the state_dict's
        # key names and break loading. guidance_old_adapter/
        # guidance_new_adapter are already parameter-free ForwardingAdapters
        # by this point (wired above), so apply_lora_to_all_layers correctly
        # skips them (not nn.Linear/nn.MultiheadAttention instances).
        predictor_wrapped = apply_lora_to_all_layers(
            predictor, r=args.lora_predictor_r, alpha=args.lora_predictor_alpha, dropout=args.lora_predictor_dropout,
        )
        freeze_all_except_lora(predictor)
        if is_main:
            n_trainable = lora_trainable_param_count(predictor)
            n_total = sum(p.numel() for p in predictor.parameters())
            print(f"[INFO] --lora_predictor: wrapped {len(predictor_wrapped)} layers: "
                  f"trainable={n_trainable:,}/{n_total:,}", flush=True)

    gate = getattr(predictor, "guidance_layer_scale", None)
    if args.guidance_gate_init is not None:
        if gate is None:
            ap.error("--guidance_gate_init: this predictor has no guidance_layer_scale")
        with torch.no_grad():
            gate.fill_(math.atanh(args.guidance_gate_init))
        if is_main:
            print(f"[INFO] guidance gate set to tanh^-1({args.guidance_gate_init}) on all "
                  f"{gate.numel()} predictor layers", flush=True)
    inj_gates = list(injector.gates.values())
    if args.injector_gate_init is not None:
        if args.no_jepa_injection:
            ap.error("--injector_gate_init has no effect with --no_jepa_injection")
        with torch.no_grad():
            for g in inj_gates:
                g.fill_(args.injector_gate_init)
        if is_main:
            print(f"[INFO] injection gates set to {args.injector_gate_init} on all "
                  f"{len(inj_gates)} injected layers", flush=True)
    scratch_params = (
        [p for p in injector.parameters() if p.requires_grad]
        + [p for p in predictor.parameters() if p.requires_grad]
        + [p for p in bridge.parameters() if p.requires_grad]
    )
    # one list per module, for --clip_per_module
    module_params = {"injector": [p for p in injector.parameters() if p.requires_grad],
                     "predictor": [p for p in predictor.parameters() if p.requires_grad],
                     "bridge": [p for p in bridge.parameters() if p.requires_grad]}
    all_params = scratch_params + vlm_lora_params
    # Two AdamW param groups, not one: scratch_params (injector/predictor/
    # bridge) are freshly-initialized and need --lr's full step size to learn
    # from scratch, while vlm_lora_params adapts an already-pretrained model
    # and defaults to the SAME --lr only if --vlm_lr is left unset (preserves
    # job-155/job-160's exact old behavior when --vlm_lr isn't passed).
    vlm_lr = args.vlm_lr if args.vlm_lr is not None else args.lr
    gate_own_group = args.guidance_gate_lr is not None
    if gate_own_group and gate is None:
        ap.error("--guidance_gate_lr: this predictor has no guidance_layer_scale")
    inj_gate_own_group = args.injector_gate_lr is not None
    own_ids = ({id(gate)} if gate_own_group else set()) | ({id(g) for g in inj_gates} if inj_gate_own_group else set())
    opt_param_groups = [{"params": [p for p in scratch_params if id(p) not in own_ids],
                         "lr": args.lr}]
    if vlm_lora_params:
        # An AdamW param_group with an empty "params" list raises ValueError
        # -- only add this group when --lora_vlm actually produced params.
        opt_param_groups.append({"params": vlm_lora_params, "lr": vlm_lr})
    if gate_own_group:
        opt_param_groups.append({"params": [gate], "lr": args.guidance_gate_lr})
    if inj_gate_own_group:
        opt_param_groups.append({"params": inj_gates, "lr": args.injector_gate_lr})
    opt = torch.optim.AdamW(opt_param_groups)
    if args.resume_from:
        opt_path = os.path.join(os.path.dirname(args.resume_from), "optimizer_last.pt")
        saved = torch.load(opt_path, map_location="cpu", weights_only=False) if os.path.exists(opt_path) else {}
        # A checkpoint from before --inject_future has no future_type: its moments start at
        # zero and every other parameter keeps its own.
        saved_params = [p for p in all_params
                        if not (future_type is not None and p is future_type and len(saved.get("shapes", ())) == len(all_params) - 1)]
        state = None
        if saved.get("step") == resume_step and saved.get("shapes") == [tuple(p.shape) for p in saved_params]:
            # moments only: the learning rates come from this run's flags and schedule.
            # Files with order=all_params index the moments in all_params order. Older
            # files hold opt.state_dict()'s own indices, i.e. param-group order, which
            # differs from all_params once a gate has its own group (it goes last) --
            # read in all_params order, such a file put moments on the wrong tensors and
            # every retry of jobs 235/236 crashed at its first opt.step(). For an older
            # file take whichever order gives every moment its parameter's shape.
            new_index = {id(p): i for i, p in enumerate(p for g in opt.param_groups for p in g["params"])}
            saved_ids = {id(p) for p in saved_params}
            orders = [saved_params]
            if saved.get("order") != "all_params":
                orders.append([p for g in opt.param_groups for p in g["params"] if id(p) in saved_ids])
            for order in orders:
                if all(tuple(saved["state"][i]["exp_avg"].shape) == tuple(p.shape)
                       for i, p in enumerate(order) if i in saved["state"]):
                    state = {new_index[id(p)]: saved["state"][i] for i, p in enumerate(order) if i in saved["state"]}
                    break
        if state is not None:
            opt.load_state_dict({**opt.state_dict(), "state": state})
            if is_main:
                print(f"[INFO] resumed AdamW state from {opt_path}", flush=True)
        elif is_main:
            print(f"[INFO] no AdamW state for step {resume_step}; the moments restart from zero", flush=True)
        del saved
    if is_ddp():
        broadcast_params(all_params)
        fp = params_fingerprint(all_params)
        fps = [torch.zeros_like(fp) for _ in range(world_size)]
        dist.all_gather(fps, fp)
        if is_main:
            print(f"[DDP] world_size={world_size}: broadcast {len(all_params)} trainable tensors from rank 0; "
                  f"fingerprints {[f.tolist() for f in fps]}", flush=True)
    n_fwd_params = sum(p.numel() for p in injector.parameters() if p.requires_grad)
    n_rev_params = sum(p.numel() for p in predictor.parameters() if p.requires_grad)
    n_bridge_params = sum(p.numel() for p in bridge.parameters() if p.requires_grad)
    n_vlm_params = sum(p.numel() for p in vlm_lora_params)
    if is_main:
        print(f"[INFO] trainable params: forward_injector={n_fwd_params:,} "
              f"reverse_predictor={n_rev_params:,} shared_bridge={n_bridge_params:,} "
              f"shared_vlm_lora={n_vlm_params:,} "
              f"cycle_loss_weight={args.cycle_loss_weight} disable_norm={args.disable_norm} "
              f"loss_norm_decay={args.loss_norm_decay} "
              f"world_size={world_size}", flush=True)
        print(f"[INFO] optimizer: lr={args.lr} vlm_lr={vlm_lr} "
              f"({'own param group' if vlm_lora_params else 'no vlm_lora_params, group omitted'}) "
              f"grad_clip_norm={args.grad_clip_norm} lr_schedule={args.lr_schedule}", flush=True)

    if args.eval_only:
        if not args.resume_from:
            ap.error("--eval_only needs --resume_from")
        set_lora_dropout(model, False)
        fwd_test = [it for it in fwd_split.get("test", []) if fwd.has_features(it)]
        if args.max_test_items:
            fwd_test = fwd_test[: args.max_test_items]
        rev_test_eval = rev_test[: args.max_test_items] if args.max_test_items else rev_test
        mode = rev_mode
        if mode == "distractor":
            rev_distractor_of.update(build_rev_distractors(rev_val + rev_test_eval, fwd_split, args.cache_dir, args.seed))
        eval_prepare, eval_get_pair = prepare_rev, get_rev_pair
        results = {"checkpoint": args.resume_from, "step": resume_step, "rev_caption_mode": mode,
                   "no_jepa_injection": args.no_jepa_injection}
        for name, fwd_items, rev_items in (("val", fwd_val, rev_val), ("test", fwd_test, rev_test_eval)):
            t0 = time.time()
            tally = None
            if not args.eval_skip_forward:
                # same option-order seed as the periodic validation, so val reproduces its number
                tally = fwd.AccTally.merge(sharded_eval(lambda: fwd.evaluate_logprob(
                    model, processor, hook, injector, fwd_items, "cross_attn", n_tokens, placeholder_id, device,
                    random.Random(args.seed + VAL_SEED_OFFSET),
                    symmetric=args.symmetric_options, shard=(rank, world_size), condition_fn=fwd_cond,
                ).items, world_size))
            hook.clear()  # the reverse direction never runs with a JEPA condition set
            rev_metrics, n_rev = merge_rev_metrics(sharded_eval(
                lambda: rev.evaluate(predictor, eval_get_pair, rev_items[rank::world_size], "crossattn", device,
                                     prepare=eval_prepare),
                world_size))
            results[name] = {"n_fwd_listed": len(fwd_items),
                             "n_fwd": tally.n_total if tally else None, "fwd_acc": tally.acc if tally else None,
                             "fwd_acc_by_difficulty": tally.acc_by_difficulty if tally else None,
                             "n_rev_listed": len(rev_items),
                             "n_rev": n_rev, "rev_mse": rev_metrics["pred_loss"],
                             "rev_latent_dist": rev_metrics["pred_latent_dist"],
                             "rev_cosine_dist": rev_metrics["pred_latent_cosine_distance"],
                             "minutes": (time.time() - t0) / 60}
            if is_main:
                print(f"[EVAL] {name}: {json.dumps(results[name])}", flush=True)
        if is_main:
            if mode == "generate":
                from common.live_vlm_guidance import GENERATED_SAMPLES
                results["generated_samples"] = GENERATED_SAMPLES
                for s in GENERATED_SAMPLES:
                    print(f"[GENERATED] {s!r}", flush=True)
            suffix = "" if mode == "true" and not args.eval_skip_forward else f"_rev-{mode}"
            with open(os.path.join(run_dir, f"eval_step_{resume_step}{suffix}.json"), "w") as f:
                json.dump(results, f, indent=2)
            print(f"[EVAL_DONE] {json.dumps(results)}", flush=True)
        if is_ddp():
            dist.barrier()
            dist.destroy_process_group()
        return

    normalizer = LossNormalizer(decay=args.loss_norm_decay, disabled=args.disable_norm)

    log_f = open(os.path.join(run_dir, "train_log.jsonl"), "a" if args.resume_from else "w") if is_main else None
    # Separate generators, so one consumer can't shift another's sequence:
    # data_rng only shuffles the training lists each epoch (so --resume_data_position
    # can replay it exactly), option_rng only orders the A/B options of training items
    # (per rank), and every validation draws its option order from a fresh
    # Random(seed + VAL_SEED_OFFSET), so all validations score the same prompts.
    # Before the split one shared rng did all three: option orders and validations
    # consumed it between epoch shuffles.
    train_seed = args.seed if args.train_order_seed is None else args.train_order_seed
    data_rng = random.Random(train_seed)
    option_rng = random.Random(train_seed * 1000 + 1 + rank)
    step = resume_step
    n_fwd_skipped = 0
    n_rev_skipped = 0
    seen_exc_types = set()
    recent_fwd_ok = collections.deque(maxlen=200)
    recent_rev_ok = collections.deque(maxlen=200)
    # Consecutive failures per direction on this rank: catches a direction that never
    # trains at all well before the 200-item window fills (job-212: the forward decode
    # failed for 47 steps on all 4 ranks before the window guard could fire).
    fail_streak = {"fwd": 0, "rev": 0}
    MAX_FAIL_STREAK = 30
    best_fwd_val_acc = -1.0
    best_rev_val_mse = float("inf")

    # Same seed on every rank so the pre-shard order matches, then each rank
    # takes a disjoint [rank::world_size] slice, truncated to a common
    # length -- guarantees identical step counts across ranks (required so
    # every rank calls sync_gradients the same number of times).
    split_shuffle_rng = random.Random(train_seed)
    split_shuffle_rng.shuffle(fwd_train)
    split_shuffle_rng.shuffle(rev_train)
    my_fwd_train = fwd_train[rank::world_size]
    my_rev_train = rev_train[rank::world_size]
    n_steps_per_epoch = min(len(my_fwd_train), len(my_rev_train))
    if n_steps_per_epoch < 5:
        raise RuntimeError(
            f"too few paired train steps available per rank (forward={len(my_fwd_train)}, "
            f"reverse={len(my_rev_train)}, world_size={world_size})"
        )
    opt_steps_per_epoch = n_steps_per_epoch // args.grad_accum_steps
    if opt_steps_per_epoch < 1:
        raise RuntimeError(f"--grad_accum_steps {args.grad_accum_steps} exceeds n_steps_per_epoch={n_steps_per_epoch}")
    if is_main:
        print(f"[INFO] seed={args.seed} train_order_seed={train_seed}", flush=True)
        print(f"[INFO] n_steps_per_epoch={n_steps_per_epoch} per rank "
              f"(total forward={len(fwd_train)} reverse={len(rev_train)}); "
              f"grad_accum_steps={args.grad_accum_steps} -> {opt_steps_per_epoch} optimizer steps/epoch", flush=True)

    # `step` is absolute (a --resume_from run continues from resume_step) and so is
    # --max_steps, so the schedule ends at the absolute step where training stops.
    start_epoch, start_opt_i = 0, 0
    if args.resume_data_position and resume_step:
        start_epoch, start_opt_i = divmod(resume_step, opt_steps_per_epoch)
        if is_main:
            print(f"[INFO] --resume_data_position: continuing at epoch {start_epoch} "
                  f"optimizer step {start_opt_i}/{opt_steps_per_epoch} of the original data order", flush=True)
    total_steps = resume_step + args.epochs * opt_steps_per_epoch
    if args.resume_data_position:
        total_steps = (start_epoch + args.epochs) * opt_steps_per_epoch
    if args.max_steps:
        # The schedule ends where training actually stops, so runs capped to
        # the same --max_steps get the same lr curve whatever their split size.
        total_steps = min(total_steps, args.max_steps)
    if args.lr_schedule == "warmup_cosine":
        warmup_steps = max(1, args.warmup_steps)

        def _lr_lambda(done_steps):
            if done_steps < warmup_steps:
                return done_steps / warmup_steps
            progress = (done_steps - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
        if is_main:
            print(f"[INFO] lr_schedule=warmup_cosine warmup_steps={warmup_steps} total_steps={total_steps}", flush=True)
        for _ in range(resume_step):
            scheduler.step()
    elif args.lr_schedule == "two_stage":
        if args.stage2_start_step is None:
            ap.error("--lr_schedule two_stage needs --stage2_start_step")
        s2, vlm_warmup = args.stage2_start_step, args.vlm_warmup_steps

        def _scratch_lambda(done_steps):
            if done_steps < s2:
                return 1.0
            progress = (done_steps - s2) / max(1, total_steps - s2)
            return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

        def _vlm_lambda(done_steps):
            # lr 0 before s2: the LoRA params still get gradients, so AdamW's
            # moments are already warm when they start moving
            if done_steps < s2:
                return 0.0
            if vlm_warmup > 0 and done_steps - s2 + 1 < vlm_warmup:
                return (done_steps - s2 + 1) / vlm_warmup
            if args.vlm_lr_decay == "constant":
                return 1.0
            d0 = s2 + max(0, vlm_warmup - 1)
            progress = (done_steps - d0) / max(1, total_steps - d0)
            return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

        lambdas = ([_scratch_lambda] + ([_vlm_lambda] if vlm_lora_params else [])
                   + ([_scratch_lambda] if gate_own_group else [])
                   + ([_scratch_lambda] if inj_gate_own_group else []))
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambdas)
        if is_main:
            print(f"[INFO] lr_schedule=two_stage: injector/predictor/bridge lr constant until step {s2}, "
                  f"then cosine to 0 at step {total_steps}; VLM LoRA lr 0 until step {s2}, then "
                  f"{vlm_warmup}-step warmup to --vlm_lr, then {args.vlm_lr_decay}", flush=True)
        for _ in range(resume_step):
            scheduler.step()
    else:
        scheduler = None

    opt.zero_grad()
    for epoch in range(start_epoch + args.epochs if args.resume_data_position else args.epochs):
        data_rng.shuffle(my_fwd_train)
        data_rng.shuffle(my_rev_train)
        if epoch < start_epoch:
            continue  # already trained on by the checkpoint's run
        first_opt_i = start_opt_i if epoch == start_epoch else 0

        def train_jobs():
            # Option orders are drawn here, in item order, whatever the prefetch depth.
            for i in range(first_opt_i * args.grad_accum_steps, opt_steps_per_epoch * args.grad_accum_steps):
                fwd_item, prompt_text = my_fwd_train[i], None
                options[i] = None
                if args.precompute_cache_dir is None:
                    try:
                        options[i] = fwd.build_option_block(fwd_item, option_rng)
                        prompt_text = fwd.build_prompt_text(fwd_item["question"], options[i][0])
                    except Exception as e:
                        options[i] = e
                yield fwd_item, my_rev_train[i], prompt_text

        options = {}
        pairs = rev.prefetched(prepare_train_pair, train_jobs(), depth=3)
        for opt_i in range(first_opt_i, opt_steps_per_epoch):
            n_ok = 0
            micro_logs = []
            for micro in range(args.grad_accum_steps):
                i = opt_i * args.grad_accum_steps + micro
                (fwd_item, rev_pid, prompt_text), future = next(pairs)
                (fwd_data, fwd_err), (rev_data, rev_err) = future.result()
                drawn = options.pop(i)

                total_loss = torch.zeros((), device=device)
                log_entry = {}

                fwd_ok = False
                pooled_jepa = None
                try:
                    cached = None
                    if args.precompute_cache_dir is not None:
                        cached = fwd.load_precomputed_inputs(args.precompute_cache_dir, fwd_item.get("pid"))
                    if cached is not None:
                        inputs, correct_letter = cached
                    else:
                        if drawn is None:
                            drawn = fwd.build_option_block(fwd_item, option_rng)  # not in the precompute cache
                        if isinstance(drawn, Exception):
                            raise drawn
                        option_lines, correct_letter = drawn
                        if fwd_err is not None:
                            raise fwd_err
                        if fwd_data is None:
                            prompt_text = fwd.build_prompt_text(fwd_item["question"], option_lines)
                            (fwd_data, fwd_err), _ = prepare_train_pair((fwd_item, rev_pid, prompt_text))
                            if fwd_err is not None:
                                raise fwd_err
                        abs_path, decoded, feats_np, past = fwd_data
                        inputs = fwd.build_inputs_from_decoded(processor, abs_path, prompt_text, decoded)
                    model_inputs = fwd.prepare_model_inputs(inputs, "cross_attn", n_tokens, placeholder_id)
                    model_inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in model_inputs.items()}
                    if args.symmetric_options:
                        # same decoded frames, A/B swapped
                        swapped = fwd.build_inputs_from_decoded(
                            processor, abs_path,
                            fwd.build_prompt_text(fwd_item["question"], fwd.swap_option_lines(option_lines)),
                            decoded)
                        swapped = fwd.prepare_model_inputs(swapped, "cross_attn", n_tokens, placeholder_id)
                        swapped = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in swapped.items()}
                    if cached is not None:
                        feats_np = fwd.load_vjepa_in_feats(fwd_item["in_clip"])
                    jepa_feats = torch.from_numpy(feats_np).unsqueeze(0).to(device)
                    pooled_jepa = jepa_feats.mean(dim=(1, 2))
                    if inject_future:
                        if cached is not None:
                            past = rev.load_past_only(args.cache_dir, fwd_item["pid"], live=args.live_vlm)
                        # grad: the forward loss also trains the predictor and, through the
                        # live vlm_old, the VLM LoRA; detached: neither
                        with torch.set_grad_enabled(args.inject_future == "grad"):
                            predicted, log_entry["future_vlm_live"] = predict_future_from_past(past)
                        condition = past_future_condition(injector, jepa_feats, predicted, future_type)
                    else:
                        condition = injector.condition(jepa_feats)
                    hook.set(condition)
                    if args.symmetric_options:
                        # index 0 = correct caption, 1 = distractor
                        scores = fwd.symmetric_scores(
                            model, model_inputs, swapped, processor.tokenizer, correct_letter).unsqueeze(0)
                        target = torch.tensor([0], device=device)
                    else:
                        scores = torch.stack([
                            fwd.candidate_logprob(model, model_inputs, processor.tokenizer, "A"),
                            fwd.candidate_logprob(model, model_inputs, processor.tokenizer, "B"),
                        ]).unsqueeze(0)
                        target = torch.tensor([0 if correct_letter == "A" else 1], device=device)
                    hook.clear()
                    fwd_loss = nn.functional.cross_entropy(scores, target)
                    fwd_loss_norm, fwd_ema = normalizer.normalize("fwd", fwd_loss)
                    total_loss = total_loss + fwd_loss_norm
                    log_entry["fwd_loss"] = float(fwd_loss.item())
                    log_entry["fwd_loss_ema"] = fwd_ema
                    fwd_ok = True
                except Exception as e:
                    # else a scoring failure leaves the JEPA condition injected into
                    # this step's reverse guidance pass through the same VLM
                    hook.clear()
                    n_fwd_skipped += 1
                    exc_name = type(e).__name__
                    print(f"[WARN] fwd skip {fwd_item.get('pid')}: {exc_name}: {e}", flush=True)
                    if exc_name not in seen_exc_types:
                        seen_exc_types.add(exc_name)
                        traceback.print_exc()
                recent_fwd_ok.append(fwd_ok)
                fail_streak["fwd"] = 0 if fwd_ok else fail_streak["fwd"] + 1
                if args.max_fwd_skip_frac < 1 and fail_streak["fwd"] >= MAX_FAIL_STREAK:
                    raise RuntimeError(f"{fail_streak['fwd']} forward items in a row failed on rank {rank} -- "
                                       "the forward direction isn't training; aborting")
                if (args.max_fwd_skip_frac < 1 and len(recent_fwd_ok) == recent_fwd_ok.maxlen
                        and recent_fwd_ok.count(False) > args.max_fwd_skip_frac * recent_fwd_ok.maxlen):
                    raise RuntimeError(
                        f"{recent_fwd_ok.count(False)}/{recent_fwd_ok.maxlen} of the last forward items "
                        f"were skipped (> --max_fwd_skip_frac {args.max_fwd_skip_frac}) -- the forward "
                        "direction isn't training; aborting instead of silently burning GPU time")

                rev_ok = False
                pooled_vlm = None
                try:
                    if rev_err is not None:
                        raise rev_err
                    in_feats, out_feats, extras = get_rev_pair(rev_pid, rev_data)
                    pooled_vlm = extras["vlm_old"].mean(dim=(0, 1), keepdim=True)
                    metrics = rev.forward_step(predictor, in_feats, out_feats, extras, "crossattn", device)
                    rev_loss = metrics["pred_loss"]
                    rev_loss_norm, rev_ema = normalizer.normalize("rev", rev_loss)
                    total_loss = total_loss + rev_loss_norm
                    log_entry["rev_loss"] = float(rev_loss.item())
                    log_entry["rev_loss_ema"] = rev_ema
                    rev_ok = True
                except Exception as e:
                    n_rev_skipped += 1
                    exc_name = type(e).__name__
                    print(f"[WARN] rev skip {rev_pid}: {exc_name}: {e}", flush=True)
                    if exc_name not in seen_exc_types:
                        seen_exc_types.add(exc_name)
                        traceback.print_exc()
                # Same guard for the reverse direction: job-206/207 skipped every
                # reverse item for 1,500 steps without stopping.
                recent_rev_ok.append(rev_ok)
                fail_streak["rev"] = 0 if rev_ok else fail_streak["rev"] + 1
                if args.max_rev_skip_frac < 1 and fail_streak["rev"] >= MAX_FAIL_STREAK:
                    raise RuntimeError(f"{fail_streak['rev']} reverse items in a row failed on rank {rank} -- "
                                       "the reverse direction isn't training; aborting")
                if (args.max_rev_skip_frac < 1 and len(recent_rev_ok) == recent_rev_ok.maxlen
                        and recent_rev_ok.count(False) > args.max_rev_skip_frac * recent_rev_ok.maxlen):
                    raise RuntimeError(
                        f"{recent_rev_ok.count(False)}/{recent_rev_ok.maxlen} of the last reverse items "
                        f"were skipped (> --max_rev_skip_frac {args.max_rev_skip_frac}) -- the reverse "
                        "direction isn't training; aborting")

                if not (fwd_ok or rev_ok):
                    # Skips only this pair. The optimizer step (and its DDP
                    # collectives) is skipped only if EVERY pair in the
                    # accumulation window failed on this rank -- the known,
                    # accepted DDP call-count-mismatch edge case, now even
                    # rarer than at --grad_accum_steps 1; NCCL surfaces it as
                    # a clear timeout, so the failure mode is "resubmit".
                    continue

                cyc_loss = bridge.cycle_loss(pooled_jepa, pooled_vlm)
                cyc_loss_norm, cyc_ema = normalizer.normalize("cyc", cyc_loss)
                total_loss = total_loss + args.cycle_loss_weight * cyc_loss_norm
                log_entry["cycle_loss"] = float(cyc_loss.item())
                log_entry["cycle_loss_ema"] = cyc_ema

                if args.log_bridge_grad_conflict and fwd_ok and rev_ok:
                    # Diagnostic only, opt-in. An earlier version of this logged
                    # cos(fwd_loss grad, rev_loss grad) over ALL shared bridge
                    # params -- but fwd_loss only ever touches jepa_to_vlm (via
                    # the forward injector's ForwardingAdapter) and rev_loss only
                    # ever touches vlm_to_jepa (via the reverse predictor's), a
                    # DISJOINT split of bridge.parameters() by construction. That
                    # made the comparison tautologically 0.0 regardless of real
                    # interference -- confirmed empirically in job-60's smoke
                    # test (exactly 0.0 on 20/20 steps despite nonzero individual
                    # norms). The real question is whether cycle_loss -- the one
                    # term that touches BOTH heads -- fights each task's own
                    # gradient on the parameters that task actually uses:
                    #   cos(fwd_loss grad, cycle_loss grad) on jepa_to_vlm params
                    #   cos(rev_loss grad, cycle_loss grad) on vlm_to_jepa params
                    # retain_graph=True keeps total_loss.backward() below valid;
                    # allow_unused=True since a given step's forward pass may
                    # not touch every parameter of a head (e.g. an unused bias).
                    def _grad_cos_sim(loss_a, loss_b, params):
                        params = [p for p in params if p.requires_grad]
                        if not params:
                            return 0.0, 0.0, 0.0
                        grads_a = torch.autograd.grad(loss_a, params, retain_graph=True, allow_unused=True)
                        grads_b = torch.autograd.grad(loss_b, params, retain_graph=True, allow_unused=True)
                        flat_a = torch.cat([
                            (g if g is not None else torch.zeros_like(p)).reshape(-1)
                            for g, p in zip(grads_a, params)
                        ])
                        flat_b = torch.cat([
                            (g if g is not None else torch.zeros_like(p)).reshape(-1)
                            for g, p in zip(grads_b, params)
                        ])
                        denom = flat_a.norm() * flat_b.norm()
                        cos = float((flat_a @ flat_b / denom).item()) if denom > 0 else 0.0
                        return cos, float(flat_a.norm().item()), float(flat_b.norm().item())

                    fwd_vs_cyc_cos, fwd_norm, _ = _grad_cos_sim(
                        fwd_loss_norm, cyc_loss_norm, bridge.jepa_to_vlm.parameters())
                    rev_vs_cyc_cos, rev_norm, _ = _grad_cos_sim(
                        rev_loss_norm, cyc_loss_norm, bridge.vlm_to_jepa.parameters())
                    log_entry["bridge_grad_fwd_vs_cycle_cos_sim"] = fwd_vs_cyc_cos
                    log_entry["bridge_grad_rev_vs_cycle_cos_sim"] = rev_vs_cyc_cos
                    log_entry["bridge_grad_fwd_norm"] = fwd_norm
                    log_entry["bridge_grad_rev_norm"] = rev_norm

                total_loss.backward()
                n_ok += 1
                micro_logs.append(log_entry)

            if is_ddp():
                # Every rank joins every step's collectives, even with n_ok == 0.
                fl = [m["fwd_loss"] for m in micro_logs if "fwd_loss" in m]
                rl = [m["rev_loss"] for m in micro_logs if "rev_loss" in m]
                total_ok, gstats = sync_step(all_params, n_ok, [sum(fl), len(fl), sum(rl), len(rl)], device)
                if total_ok == 0:
                    opt.zero_grad()
                    continue
            else:
                if n_ok == 0:
                    continue
                # Mean over the pairs that actually contributed (a skipped pair
                # adds nothing), so the update scale doesn't depend on skips.
                if n_ok > 1:
                    for p in all_params:
                        if p.grad is not None:
                            p.grad.div_(n_ok)
            log_entry = {"step": step + 1, "epoch": epoch, "n_micro_ok": n_ok}
            for key in sorted({k for m in micro_logs for k in m}):
                vals = [m[key] for m in micro_logs if key in m]
                log_entry[key] = sum(vals) / len(vals)
            if is_ddp():
                # rank 0's own pairs stay under fwd_loss/rev_loss; these are over all ranks
                log_entry.update({"n_pairs_all_ranks": int(total_ok), "fwd_loss_all_ranks": gstats["fwd_loss"],
                                  "rev_loss_all_ranks": gstats["rev_loss"]})
            if args.grad_clip_norm > 0:
                # Per param group: one global norm let the VLM LoRA's large
                # gradients (pre-clip norm 10-55 vs ~1-2) shrink the injector's
                # updates to 2-10% (job-190, LoRA still at lr 0).
                if args.clip_per_module:
                    norms = {name: torch.nn.utils.clip_grad_norm_(ps, args.grad_clip_norm).item()
                             for name, ps in module_params.items() if ps}
                    log_entry["grad_norm"] = math.sqrt(sum(v * v for v in norms.values()))
                    log_entry.update({f"grad_norm_{k}": v for k, v in norms.items()})
                else:
                    log_entry["grad_norm"] = torch.nn.utils.clip_grad_norm_(scratch_params, args.grad_clip_norm).item()
                if vlm_lora_params:
                    log_entry["vlm_grad_norm"] = torch.nn.utils.clip_grad_norm_(
                        vlm_lora_params, args.grad_clip_norm).item()
            opt.step()
            opt.zero_grad()
            if scheduler is not None:
                scheduler.step()
            if gate is not None:
                log_entry["guidance_gate_absmean"] = torch.tanh(gate.detach()).abs().mean().item()
            log_entry["injector_gates"] = [round(g.item(), 5) for g in inj_gates]
            step += 1
            if is_ddp() and args.ddp_check_every and step % args.ddp_check_every == 0:
                fp = params_fingerprint(all_params)
                fps = [torch.zeros_like(fp) for _ in range(world_size)]
                dist.all_gather(fps, fp)
                diff = max(float((f - fps[0]).abs().max()) for f in fps)
                log_entry["ddp_weight_diff"] = diff
                if is_main:
                    print(f"[DDP] step {step}: weight fingerprint {fps[0].tolist()} max diff across "
                          f"{world_size} ranks = {diff:.3e}", flush=True)
                if diff != 0.0:
                    raise RuntimeError(f"DDP replicas diverged at step {step} (fingerprint diff {diff})")
            log_entry["lr"] = opt.param_groups[0]["lr"]
            if len(opt.param_groups) > 1:
                log_entry["vlm_lr"] = opt.param_groups[1]["lr"]

            if is_main:
                log_f.write(json.dumps(log_entry) + "\n")
                log_f.flush()

                if step % 50 == 0:
                    print(f"[epoch {epoch} step {step}] {log_entry}", flush=True)

            # Saved before validation, so a crash in validation doesn't lose the weights.
            if is_main and args.save_every_steps and step % args.save_every_steps == 0:
                ckpt_step = {
                    "step": step, "injection_mode": args.injection_mode, "layer_strategy": args.layer_strategy,
                    "injector_condition": args.injector_condition, "inject_future": args.inject_future, "future_vlm": "live" if args.live_vlm else "cached",
                    "no_jepa_injection": args.no_jepa_injection, "rev_caption_mode": args.rev_caption_mode,
                    "injector_state": injector.state_dict(),
                    "predictor_state": predictor.state_dict(), "bridge_state": bridge.state_dict(),
                }
                if args.lora_vlm:
                    ckpt_step["vlm_lora_state"] = lora_state_dict(model)
                save_atomic(ckpt_step, os.path.join(run_dir, f"step_{step}.pt"))
                # One file, overwritten: it makes resuming from the newest step_*.pt exact.
                # indexed in all_params order (opt.state_dict() uses param-group order)
                opt_index = {id(p): i for i, p in enumerate(p for g in opt.param_groups for p in g["params"])}
                opt_state = opt.state_dict()["state"]
                save_atomic({"step": step, "shapes": [tuple(p.shape) for p in all_params], "order": "all_params",
                             "state": {i: opt_state[opt_index[id(p)]] for i, p in enumerate(all_params)
                                       if opt_index[id(p)] in opt_state}},
                            os.path.join(run_dir, "optimizer_last.pt"))
                print(f"[epoch {epoch} step {step}] saved checkpoint -> step_{step}.pt", flush=True)

            if step % args.val_every_steps == 0:
                if lora_dropout_on:
                    set_lora_dropout(model, False)
                val_t0 = time.time()
                fwd_val_tally = fwd.AccTally.merge(sharded_eval(lambda: fwd.evaluate_logprob(
                    model, processor, hook, injector, fwd_val, "cross_attn", n_tokens, placeholder_id, device,
                    random.Random(args.seed + VAL_SEED_OFFSET),
                    symmetric=args.symmetric_options, shard=(rank, world_size), condition_fn=fwd_cond,
                ).items, world_size))
                rev_val_metrics, n_rev_val = merge_rev_metrics(sharded_eval(
                    lambda: rev.evaluate(predictor, get_rev_pair, rev_val[rank::world_size], "crossattn", device,
                                         prepare=prepare_rev),
                    world_size))
                if lora_dropout_on:
                    set_lora_dropout(model, True)

            if is_main and step % args.val_every_steps == 0:
                print(f"[epoch {epoch} step {step}] fwd_val_acc={fwd_val_tally.summary_str()}  "
                      f"rev_val_mse={rev_val_metrics['pred_loss']:.4f} (n={n_rev_val})  "
                      f"n_fwd={fwd_val_tally.n_total}  took {(time.time() - val_t0) / 60:.1f} min", flush=True)
                log_f.write(json.dumps({
                    "step": step, "n_fwd_val": fwd_val_tally.n_total, "n_rev_val": n_rev_val,
                    "fwd_val_acc": fwd_val_tally.acc, "fwd_val_acc_by_difficulty": fwd_val_tally.acc_by_difficulty,
                    "rev_val_mse": rev_val_metrics["pred_loss"],
                    "rev_val_latent_dist": rev_val_metrics["pred_latent_dist"],
                    "rev_val_cosine_dist": rev_val_metrics["pred_latent_cosine_distance"],
                }) + "\n")
                log_f.flush()

                if fwd_val_tally.acc > best_fwd_val_acc:
                    best_fwd_val_acc = fwd_val_tally.acc
                    ckpt_fwd = {"step": step, "val_acc": fwd_val_tally.acc,
                                "injection_mode": args.injection_mode, "layer_strategy": args.layer_strategy,
                                "injector_condition": args.injector_condition, "inject_future": args.inject_future, "future_vlm": "live" if args.live_vlm else "cached",
                                "no_jepa_injection": args.no_jepa_injection, "rev_caption_mode": args.rev_caption_mode,
                                "injector_state": injector.state_dict(), "bridge_state": bridge.state_dict()}
                    if inject_future:  # the forward direction needs the predictor
                        ckpt_fwd["predictor_state"] = predictor.state_dict()
                    if args.lora_vlm:
                        ckpt_fwd["vlm_lora_state"] = lora_state_dict(model)
                    save_atomic(ckpt_fwd, os.path.join(run_dir, "best_forward.pt"))
                if rev_val_metrics["pred_loss"] < best_rev_val_mse:
                    best_rev_val_mse = rev_val_metrics["pred_loss"]
                    ckpt_rev = {"step": step, "val_mse": rev_val_metrics["pred_loss"],
                                "predictor_state": predictor.state_dict(), "bridge_state": bridge.state_dict()}
                    if args.lora_vlm:
                        ckpt_rev["vlm_lora_state"] = lora_state_dict(model)
                    save_atomic(ckpt_rev, os.path.join(run_dir, "best_reverse.pt"))

            # `step` is the same on every rank, so all of them reach this barrier
            # together after rank 0's checkpoint writes.
            did_rank0_only_work = (step % args.val_every_steps == 0) or (
                args.save_every_steps and step % args.save_every_steps == 0
            )
            if is_ddp() and did_rank0_only_work:
                dist.barrier()

            if args.max_steps and step >= args.max_steps:
                # Identical on every rank (step is incremented in lockstep,
                # see the comment above), so every rank breaks here together
                # -- no DDP hang risk, same reasoning as the barrier above.
                break
        if args.max_steps and step >= args.max_steps:
            break

    set_lora_dropout(model, False)
    best_reverse_path = os.path.join(run_dir, "best_reverse.pt")
    if os.path.exists(best_reverse_path):
        # Restore everything the best checkpoint's reverse path ran with:
        # the predictor reads guidance through bridge.vlm_to_jepa (a
        # ForwardingAdapter, so the bridge is NOT in predictor_state), and
        # under --live_vlm the guidance itself comes from the VLM LoRA.
        # Loading predictor_state alone tested a mix of the best predictor
        # with the final bridge/LoRA.
        best_rev = torch.load(best_reverse_path, map_location=device, weights_only=False)
        predictor.load_state_dict(best_rev["predictor_state"])
        bridge.load_state_dict(best_rev["bridge_state"])
        if args.lora_vlm and "vlm_lora_state" in best_rev:
            load_lora_state_dict(model, best_rev["vlm_lora_state"])
        if is_main:
            print(f"[INFO] reverse test: restored predictor, bridge"
                  f"{' and VLM LoRA' if args.lora_vlm and 'vlm_lora_state' in best_rev else ''} "
                  f"from best_reverse.pt (step {best_rev.get('step')})", flush=True)
    test_pids = rev_test[:args.max_test_items] if args.max_test_items else rev_test
    rev_test_metrics, n_rev_test = merge_rev_metrics(sharded_eval(
        lambda: rev.evaluate(predictor, get_rev_pair, test_pids[rank::world_size], "crossattn", device,
                             prepare=prepare_rev), world_size))
    if is_main:
        print(f"[TEST] reverse n={n_rev_test} {rev_test_metrics}", flush=True)
        with open(os.path.join(run_dir, "rev_test_metrics.json"), "w") as f:
            json.dump({"n_test": n_rev_test, **rev_test_metrics}, f, indent=2)

        summary = {
            "done": True, "steps_completed": step,
            "fwd_items_skipped": n_fwd_skipped, "rev_items_skipped": n_rev_skipped,
            "best_fwd_val_acc": best_fwd_val_acc if step else None,
            "best_rev_val_mse": best_rev_val_mse if step else None,
        }
        print(f"[DONE] {summary}", flush=True)
        log_f.write(json.dumps(summary) + "\n")
        log_f.flush()
        log_f.close()

    if is_ddp():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
