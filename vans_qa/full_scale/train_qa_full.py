"""
Full-scale (~12K matched QA pairs, vs the demo's 499) version of
train_vans_qa_injection.py. Same task (2-choice "what happens next"),
same temporal-pooling injection architecture validated on EgoDex, same
training recipe -- only the data source changed: qa_split_full.json +
vjepa_cache_full/ + vlm_guidance_cache_full/ instead of the 500-pair demo
bundle.

Run extract_vjepa_features_full.py and extract_vlm_guidance_full.py first.
"""
import argparse
import collections
import glob
import json
import multiprocessing as mp
import os
import random
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForImageTextToText, AutoProcessor
from qwen_vl_utils import process_vision_info

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from common.jepa_injection_model import (  # noqa: E402
    DecoderLayerInjectionHook,
    JepaInjector,
    LanguageModelInjectionHook,
    LayerWiseJEPAInjector,
    prepend_placeholder_tokens,
    resolve_decoder_layers,
    select_layer_indices,
)
from common.cross_modal_bridge import CrossModalBridge, ForwardingAdapter  # noqa: E402
from common.lora import (  # noqa: E402
    apply_lora_to_all_layers, freeze_all_except_lora, lora_trainable_param_count, lora_state_dict,
)

BASE = os.environ.get("VANS_ROOT", "/projects/bhay/william/ruixin/vans_world_model")
WORK_BASE = os.environ.get("VANS_WORK_ROOT", "/work/nvme/bdqf/yli8/vans_raw_data")  # relocated off the near-full /projects/bhay allocation
MODEL_ID = "Qwen/Qwen3-VL-2B-Thinking"
VJEPA_CACHE = os.path.join(WORK_BASE, "vjepa_cache_full")
VLM_CACHE = os.path.join(WORK_BASE, "vlm_guidance_cache_full")
CLIPS_ROOT = os.path.join(WORK_BASE, "clips")


def safe_name(clip_path):
    rel = os.path.relpath(clip_path, CLIPS_ROOT)
    return rel.replace("/", "__").replace(".mp4", "")


def find_vlm_npz(clip_path):
    name = safe_name(clip_path)
    matches = glob.glob(os.path.join(VLM_CACHE, f"{name}_*.npz"))
    return matches[0] if matches else None


def load_vjepa_in_feats(clip_path):
    name = safe_name(clip_path)
    p = os.path.join(VJEPA_CACHE, f"{name}.npz")
    d = np.load(p)
    return d["feats"].astype(np.float32)


def has_features(item):
    # This script's injection direction (JepaInjector) only ever loads
    # vjepa_feats -- VLM_CACHE/find_vlm_npz above is dead code for it, kept
    # only because a sibling script (train_latent_world_model.py, the
    # opposite VLM-guides-JEPA direction) needs both caches populated for
    # the *same* item set to stay comparable. On Nautilus, vlm_guidance_cache_full
    # never got populated: extract_vlm_guidance_full.py shells out to
    # ThinkJEPA's cache_train/qwen3_cache_extractor.py, which doesn't exist
    # in the current public ThinkJEPA release (patch_thinkjepa.sh already
    # guards for this with `if [ -f "$EXTRACTOR" ]`). Gating on vlm_ok here
    # would zero out train/val entirely, so it's dropped -- restore it once
    # that extractor is available again.
    return os.path.exists(os.path.join(VJEPA_CACHE, f"{safe_name(item['in_clip'])}.npz"))


def build_option_block(item, rng):
    options = [item["correct_caption"], item["distractor_caption"]]
    order = [0, 1]
    rng.shuffle(order)
    letters = ["A", "B"]
    letter_to_is_correct = {}
    lines = []
    for i, letter in enumerate(letters):
        opt_idx = order[i]
        lines.append(f"{letter}. {options[opt_idx]}")
        letter_to_is_correct[letter] = (opt_idx == 0)
    correct_letter = "A" if letter_to_is_correct["A"] else "B"
    return lines, correct_letter


def build_prompt_text(question, option_lines):
    return (
        "You are shown footage filmed from a first-person viewpoint.\n"
        f"{question}\n\n"
        + "\n".join(option_lines)
        + "\n\nAnswer with only the option letter:"
    )


def clamp_frame_count(mp4_path, requested):
    import cv2
    cap = cv2.VideoCapture(mp4_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if total <= 0:
        return requested
    nf = min(requested, total)
    nf = max(2, nf)
    return (nf // 2) * 2


DECODE_TIMEOUT_S = 60

# By the time build_inputs() is first called, the parent process has already
# initialized a CUDA context (the frozen VLM is loaded onto `device` earlier
# in main()). fork() -- the default start method on Linux -- after CUDA init
# is documented as unsafe by NVIDIA and manifests here as a near-universal
# hang in the child: every single distinct clip timed out at exactly
# DECODE_TIMEOUT_S with 0% GPU util and near-zero CPU, which isn't what a
# slow *decode* looks like (that would vary per clip and burn CPU) -- it's
# what a child stuck at startup on inherited, fork-unsafe CUDA driver state
# looks like. spawn re-execs a fresh interpreter instead of forking, so the
# child never touches the parent's CUDA context.
_MP_CTX = mp.get_context("spawn")


def _to_ipc_safe(obj):
    # torch registers a custom multiprocessing reducer for every Tensor
    # (even over a plain mp.Pipe, not just torch.multiprocessing.Queue) that
    # ships it via a shared-memory segment plus a file-descriptor handoff
    # through a side-channel `multiprocessing.resource_sharer` Unix socket,
    # instead of just writing the bytes into the pipe. That handoff only
    # works while the sending (child) process is still alive to serve it --
    # nothing here synchronizes "parent finished unpickling" with "child may
    # now exit", so a child that tears down right after conn.send() races the
    # parent's parent_conn.recv(), which sometimes loses: confirmed in
    # practice via ConnectionResetError / FileNotFoundError inside
    # torch/multiprocessing/reductions.py's rebuild_storage_fd, accounting
    # for close to a third of all "corrupt clip" skips before this fix.
    # Converting to plain numpy sidesteps torch's reducer entirely -- numpy
    # arrays just get pickled inline into the pipe's normal byte stream.
    if isinstance(obj, torch.Tensor):
        return obj.numpy()
    if isinstance(obj, dict):
        return {k: _to_ipc_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_ipc_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_ipc_safe(v) for v in obj)
    return obj


def _from_ipc_safe(obj):
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(obj)
    if isinstance(obj, dict):
        return {k: _from_ipc_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_from_ipc_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_from_ipc_safe(v) for v in obj)
    return obj


# UPDATED 2026-10-27: raised 4GB -> 6GB -> 20GB. The first two attempts
# (job-107 round1/round2) both misdiagnosed this as a real memory shortage
# and both failed identically -- even round3 (single GPU, no DDP
# duplication at all, so no reason left to suspect contention) STILL hit
# 100% forward-item decode failure. Direct measurement settled it: a fresh
# spawn()'d worker's VmSize (virtual address space) after just
# `import torch, cv2, decord, qwen_vl_utils` -- before touching any video
# file -- is already ~8.75GB, while its VmRSS (actual resident/physical
# memory) is ~630MB. RLIMIT_AS bounds VmSize, not RSS: CUDA/PyTorch's
# shared-library mmaps and lazily-reserved-but-untouched address ranges
# count fully against it even though almost none of it is real memory
# pressure. At 4GB or 6GB, EVERY worker was hitting this ceiling from the
# import statements alone, before any actual decode attempt -- the
# "malformed clip" (job-97) and "DDP memory contention" (job-107 round1/2)
# theories were both describing a symptom (decord's native allocator
# failing with a garbled error once already at the RLIMIT_AS wall), not
# the cause. 20GB leaves >10GB of headroom above the measured ~8.75GB
# baseline for whatever a real decode actually needs, while staying far
# below the namespace's 32Gi per-pod hard cap even with several workers
# in flight (RLIMIT_AS is virtual, not real, usage -- concurrent workers
# don't each need 20GB of ACTUAL memory, their real RSS stays in the
# hundreds-of-MB range per the same measurement).
DECODE_WORKER_MEMORY_LIMIT_BYTES = 20 * 1024 ** 3  # 20GB per worker (virtual address space, not RSS)

# The ~8.75GB baseline above was measured on a small node. Thread-related
# virtual reservations scale with the node's core count -- glibc reserves a
# 64MB malloc arena per thread (up to 8x cores) and torch/OpenMP/MKL size their
# pools to the cores -- so on 64-128-core nodes (node-1-1/1-3/1-4, node-2-2,
# bak-hpc2) workers crossed the 20GB cap and failed with "Thread creation
# failed: Resource temporarily unavailable", MemoryError on 8 KiB allocations,
# std::bad_alloc and EOFError (dead worker). Spawned workers inherit this
# environment and read it at start-up, so capping it here makes their footprint
# independent of the node. Parents that imported torch before this module keep
# their own thread settings.
for _var, _val in (("MALLOC_ARENA_MAX", "2"), ("OMP_NUM_THREADS", "2"), ("MKL_NUM_THREADS", "2"),
                   ("OPENBLAS_NUM_THREADS", "2"), ("NUMEXPR_NUM_THREADS", "2")):
    os.environ.setdefault(_var, _val)


def _decode_video_worker(conn, abs_path, requested_frames, prompt_text):
    # Runs in a throwaway child process (see build_inputs) so a hung native
    # call on a badly corrupted clip can be killed from outside -- both
    # cv2.VideoCapture and decord.VideoReader are native/ffmpeg extensions,
    # and a call that never returns to Python can't be interrupted by a
    # signal or a timeout in the same process (confirmed in practice: a
    # training job sat stuck 6+ hours at 0% GPU util on one clip with the
    # per-item try/except doing nothing, since no exception was ever raised
    # to catch). clamp_frame_count used to run un-wrapped in the parent
    # before this worker was spawned -- also confirmed in practice, via a
    # separate ~15min "Stream timeout triggered" hang from OpenCV's own
    # internal ffmpeg probe on a different corrupted clip -- so it's called
    # in here now, covered by the same DECODE_TIMEOUT_S deadline.
    #
    # RLIMIT_AS caps this process's own virtual memory: DECODE_TIMEOUT_S only
    # bounds WALL-CLOCK time (finish_decode's parent_conn.poll), not what a
    # malformed clip's decode can allocate before that deadline hits -- build_
    # eval_input_cache.py's own job-97 was OOMKilled by two DIFFERENT
    # malformed clips in a row (confirmed via /proc fd + cross-pod reads: the
    # files themselves were fine, the decode of them wasn't), each one a
    # fresh instance of this same class of bug, not a one-off. A worker that
    # hits this limit raises MemoryError, caught by the except below exactly
    # like any other decode failure -- the item gets skipped, not the pod.
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (DECODE_WORKER_MEMORY_LIMIT_BYTES, DECODE_WORKER_MEMORY_LIMIT_BYTES))
    except Exception:
        pass  # platforms without RLIMIT_AS (non-Linux) -- best-effort, not load-bearing elsewhere
    try:
        nframes = clamp_frame_count(abs_path, requested_frames)
        video_content = {
            "type": "video", "video": f"file://{abs_path}",
            "resized_height": 256, "resized_width": 256, "nframes": nframes,
        }
        messages = [{"role": "user", "content": [video_content, {"type": "text", "text": prompt_text}]}]
        images, videos, video_kwargs = process_vision_info(
            messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True,
        )
        video_metadatas = None
        if videos is not None:
            videos, video_metadatas = zip(*videos)
            videos, video_metadatas = list(videos), list(video_metadatas)
        conn.send(("ok", _to_ipc_safe((nframes, images, videos, video_metadatas, video_kwargs))))
    except Exception as e:
        conn.send(("err", e))
    finally:
        conn.close()


class DecodeHandle:
    """A video decode started via start_decode() but not yet waited on --
    see start_decode()'s own docstring for why splitting build_inputs() into
    start/finish halves exists at all (prefetch pipelining)."""
    __slots__ = ("proc", "parent_conn", "abs_path", "prompt_text")

    def __init__(self, proc, parent_conn, abs_path, prompt_text):
        self.proc = proc
        self.parent_conn = parent_conn
        self.abs_path = abs_path
        self.prompt_text = prompt_text


def start_decode(in_clip_path, prompt_text, max_frames=32):
    """Spawns _decode_video_worker (see its own docstring for why it's a
    separate process) and returns immediately without waiting for it --
    call finish_decode() on the returned handle when the result is actually
    needed. Splitting the spawn from the wait lets a caller start the NEXT
    item's decode (CPU/ffmpeg-bound, and per this project's own analysis
    likely dominated by spawn's fresh-interpreter + reimport cost even more
    than the decode itself) while the GPU still has the CURRENT item's
    forward pass in flight, instead of paying for decode serially in between
    every GPU call -- confirmed via live nvidia-smi sampling on a
    TempCompass eval run that the old fully-serial build_inputs() call left
    the GPU at ~15% average utilization (sub-second bursts to 90%+, long
    idle stretches in between). evaluate_logprob() is the one caller that
    actually pipelines this way; every other build_inputs() call site in
    this codebase stays synchronous (start_decode immediately followed by
    finish_decode), unaffected.
    """
    abs_path = os.path.abspath(in_clip_path)
    parent_conn, child_conn = _MP_CTX.Pipe(duplex=False)
    proc = _MP_CTX.Process(target=_decode_video_worker, args=(child_conn, abs_path, max_frames, prompt_text))
    proc.start()
    child_conn.close()  # parent's copy of the write end; child still holds its own
    return DecodeHandle(proc, parent_conn, abs_path, prompt_text)


def finish_decode(handle):
    """Blocks until the decode started by start_decode() finishes (or times
    out), and returns the raw (nframes, images, videos, video_metadatas,
    video_kwargs) tuple -- pass this to build_inputs_from_decoded() to get
    the actual model inputs."""
    if handle.parent_conn.poll(DECODE_TIMEOUT_S):
        status, payload = handle.parent_conn.recv()
    else:
        status, payload = "timeout", None
    handle.parent_conn.close()
    handle.proc.join(5)
    if handle.proc.is_alive():
        handle.proc.terminate()
        handle.proc.join()
    if status == "timeout":
        raise TimeoutError(f"video decode exceeded {DECODE_TIMEOUT_S}s on {handle.abs_path}")
    if status == "err":
        raise payload
    return _from_ipc_safe(payload)


def build_inputs_from_decoded(processor, abs_path, prompt_text, decoded):
    nframes, images, videos, video_metadatas, video_kwargs = decoded
    # Rebuilt here (not sent back through the pipe) since it's cheap and pure
    # text -- no need to serialize it across the process boundary twice.
    video_content = {
        "type": "video", "video": f"file://{abs_path}",
        "resized_height": 256, "resized_width": 256, "nframes": nframes,
    }
    messages = [{"role": "user", "content": [video_content, {"type": "text", "text": prompt_text}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=text, images=images, videos=videos, video_metadata=video_metadatas,
        return_tensors="pt", do_resize=False, **(video_kwargs or {}),
    )
    return inputs


def precomputed_input_path(cache_dir, pid):
    return os.path.join(cache_dir, f"{pid}.pt")


def save_precomputed_inputs(cache_dir, pid, inputs, correct_letter):
    """Persists one item's already-decoded-and-processed model inputs (the
    output of build_inputs/build_inputs_from_decoded) plus its correct_letter
    -- see build_eval_input_cache.py's own docstring for why this exists
    (splitting the CPU-bound decode+processor work from the GPU-bound
    compute into separate jobs/processes). Atomic write (temp file + rename)
    so a killed prebuild pod never leaves a half-written cache entry that a
    later load would trust."""
    os.makedirs(cache_dir, exist_ok=True)
    out_path = precomputed_input_path(cache_dir, pid)
    tmp_path = out_path + f".tmp{os.getpid()}"
    torch.save({"inputs": dict(inputs), "correct_letter": correct_letter}, tmp_path)
    os.replace(tmp_path, out_path)


def load_precomputed_inputs(cache_dir, pid):
    """Returns (inputs, correct_letter) if a valid cache entry exists for
    this pid, else None -- callers fall back to live decode+build on a
    miss, so a partially-built cache (e.g. a prebuild job still running, or
    one shard that hasn't reached this item yet) degrades to the original
    behavior rather than failing."""
    path = precomputed_input_path(cache_dir, pid)
    if not os.path.exists(path):
        return None
    try:
        data = torch.load(path, map_location="cpu", weights_only=False)
        return data["inputs"], data["correct_letter"]
    except Exception:
        return None


def build_inputs(processor, in_clip_path, prompt_text, max_frames=32):
    handle = start_decode(in_clip_path, prompt_text, max_frames)
    decoded = finish_decode(handle)
    return build_inputs_from_decoded(processor, handle.abs_path, prompt_text, decoded)


def append_answer_tokens(tokenizer, input_ids, attention_mask, letter):
    """Append a candidate continuation and return its token positions.

    The leading space is intentional: Qwen's tokenizer represents answer
    letters differently at a word boundary.  Scoring the complete candidate
    sequence also remains correct if a future tokenizer splits a letter.
    """
    # .to(input_ids.device): the tokenizer always returns a fresh CPU tensor,
    # but input_ids is already on the model's device by the time this is
    # called -- without this cast, torch.cat below raises a CUDA/CPU device
    # mismatch (confirmed on a real GPU run, not just by inspection).
    suffix_ids = tokenizer(f" {letter}", add_special_tokens=False, return_tensors="pt")["input_ids"].to(input_ids.device)
    full_ids = torch.cat([input_ids, suffix_ids], dim=1)
    full_mask = torch.cat([attention_mask, torch.ones_like(suffix_ids)], dim=1)
    return full_ids, full_mask, suffix_ids


def candidate_logprob(model, model_inputs, tokenizer, letter):
    """Log P(letter | video, question, options), summed over answer tokens."""
    prefix_len = model_inputs["input_ids"].shape[1]
    input_ids, attn_mask, suffix_ids = append_answer_tokens(
        tokenizer, model_inputs["input_ids"], model_inputs["attention_mask"], letter
    )
    call_inputs = dict(model_inputs)
    call_inputs["input_ids"] = input_ids
    call_inputs["attention_mask"] = attn_mask
    # Qwen3.5 (modeling_qwen3_5.py's get_rope_index) indexes a SEPARATE
    # mm_token_type_ids tensor with this same attention_mask to build its 3D
    # RoPE position ids -- the processor only emits mm_token_type_ids sized
    # to the ORIGINAL prefix, so appending the answer letter to
    # input_ids/attention_mask without extending this tensor too left it 1
    # shorter than attention_mask, causing a deterministic
    # `input_token_type[attention_mask[batch_idx].bool()]` IndexError on
    # EVERY item (confirmed via job-96's full traceback). Qwen3-VL-2B's own
    # processor never emits this key, so this is a no-op for that model.
    # 0 == text token type (matches the appended letter, never
    # image/video), consistent with append_answer_tokens's own attention
    # mask extension (torch.ones_like) immediately above.
    if "mm_token_type_ids" in call_inputs and torch.is_tensor(call_inputs["mm_token_type_ids"]):
        tt = call_inputs["mm_token_type_ids"]
        pad = torch.zeros((tt.shape[0], suffix_ids.shape[1]), dtype=tt.dtype, device=tt.device)
        call_inputs["mm_token_type_ids"] = torch.cat([tt, pad], dim=1)
    out = model(**call_inputs)
    positions = torch.arange(prefix_len - 1, prefix_len - 1 + suffix_ids.shape[1], device=out.logits.device)
    token_logprobs = out.logits[0, positions].float().log_softmax(dim=-1)
    targets = suffix_ids[0].to(out.logits.device)
    return token_logprobs.gather(1, targets.unsqueeze(1)).sum()


def swap_option_lines(option_lines):
    """["A. x", "B. y"] -> ["A. y", "B. x"]: same two captions, letters swapped."""
    first, second = (line.split(". ", 1)[1] for line in option_lines)
    return [f"A. {second}", f"B. {first}"]


def letter_logprobs(model, model_inputs, tokenizer):
    """[log P(' A'), log P(' B')] at the answer position from ONE forward pass --
    identical to candidate_logprob for single-token letters (the logits at the
    last prompt position are the ones candidate_logprob reads after appending)."""
    ids = [tokenizer(f" {letter}", add_special_tokens=False)["input_ids"] for letter in ("A", "B")]
    if any(len(i) != 1 for i in ids):
        return torch.stack([candidate_logprob(model, model_inputs, tokenizer, letter) for letter in ("A", "B")])
    out = model(**model_inputs)
    lp = out.logits[0, -1].float().log_softmax(dim=-1)
    return lp[[ids[0][0], ids[1][0]]]


def symmetric_scores(model, inputs_orig, inputs_swapped, tokenizer, correct_letter):
    """[score(correct caption), score(distractor)], each caption's letter
    log-prob averaged over both A/B orders. A preference for one letter adds
    the same amount to both captions' scores and cancels, so always answering
    "A" (the collapse the 2-letter LoRA runs fell into) no longer lowers the loss."""
    lp1 = letter_logprobs(model, inputs_orig, tokenizer)
    lp2 = letter_logprobs(model, inputs_swapped, tokenizer)
    c = 0 if correct_letter == "A" else 1
    return torch.stack([(lp1[c] + lp2[1 - c]) / 2, (lp1[1 - c] + lp2[c]) / 2])


def prepare_model_inputs(inputs, injection_site, n_tokens, placeholder_id):
    model_inputs = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}
    input_ids, attn_mask = inputs["input_ids"], inputs["attention_mask"]
    if injection_site == "prefix":
        input_ids, attn_mask = prepend_placeholder_tokens(input_ids, attn_mask, n_tokens, placeholder_id)
    model_inputs["input_ids"] = input_ids
    model_inputs["attention_mask"] = attn_mask
    return model_inputs


class AccTally:
    """Overall + per-`difficulty` accuracy (qa_split_temporal.json tags each
    val/test row "easy" or "hard"; qa_split_full.json has no such field, so
    by_difficulty just stays empty and summary_str() degrades to a bare
    overall number -- old-split runs are unaffected).
    """

    def __init__(self):
        self.n_correct = 0
        self.n_total = 0
        self.by_difficulty = {}
        self.items = []  # (pid, difficulty, correct), for per-item analysis

    def add(self, item, is_correct):
        self.items.append((item.get("pid"), item.get("difficulty"), bool(is_correct)))
        self.n_correct += int(is_correct)
        self.n_total += 1
        diff = item.get("difficulty")
        if diff is not None:
            c = self.by_difficulty.setdefault(diff, [0, 0])
            c[0] += int(is_correct)
            c[1] += 1

    @property
    def acc(self):
        return self.n_correct / max(self.n_total, 1)

    @property
    def acc_by_difficulty(self):
        return {k: v[0] / max(v[1], 1) for k, v in self.by_difficulty.items()}

    def summary_str(self):
        s = f"{self.acc:.4f}"
        if self.by_difficulty:
            parts = " ".join(f"{k}={v:.4f}" for k, v in sorted(self.acc_by_difficulty.items()))
            s += f" ({parts})"
        return s


def _start_item_decode(item, rng, precompute_cache_dir=None):
    """Prepares one item's prompt/option text and kicks off its video decode
    without waiting -- see start_decode()'s docstring for why. Errors here
    (e.g. malformed question/caption fields) are captured rather than
    raised, so a failure preparing item i+1 (kicked off during item i's
    turn) is correctly attributed to item i+1 once its own turn comes,
    instead of surfacing under whichever item happened to be current when
    the lookahead call ran.

    If precompute_cache_dir is given and this item's pid already has a
    valid cache entry (see build_eval_input_cache.py), returns it directly
    with no decode kicked off at all -- correct_letter comes baked into the
    cache (fixed at prebuild time), so this item doesn't consume rng the
    way a live-decoded item does. That's fine: each item's correctness
    check is self-contained, and a run mixing cached/uncached items just
    means rng only advances for the uncached ones, in their own list order.
    """
    if precompute_cache_dir is not None:
        cached = load_precomputed_inputs(precompute_cache_dir, item.get("pid"))
        if cached is not None:
            inputs, correct_letter = cached
            return True, ("cached", correct_letter, inputs)
    try:
        option_lines, correct_letter = build_option_block(item, rng)
        prompt_text = build_prompt_text(item["question"], option_lines)
        handle = start_decode(item["in_clip"], prompt_text)
        return True, (option_lines, correct_letter, prompt_text, handle)
    except Exception as e:
        return False, e


def evaluate_logprob(model, processor, hook, injector, items, injection_site, n_tokens, placeholder_id, device, rng,
                      prefetch_depth=4, precompute_cache_dir=None, symmetric=False):
    if symmetric:
        precompute_cache_dir = None  # cached inputs hold one A/B order only
    was_model_training, was_injector_training = model.training, injector.training
    model.eval()
    # Without this, JepaPoolerTemporal's internal attention dropout (p=0.1)
    # stays active during periodic in-training validation, adding noise to
    # the val_acc used to pick best.pt.
    injector.eval()
    tally = AccTally()
    seen_exc_types = set()
    # Concurrent decode queue, depth `prefetch_depth`: a look-ahead-1 version
    # of this (kick off item i+1's decode during item i's GPU compute) was
    # tried first and measured no improvement -- live nvidia-smi sampling on
    # a real eval run stayed at ~15% average utilization either way, because
    # each item's GPU compute (~1s, two forward passes) is far shorter than
    # its decode (each _decode_video_worker call spawns a fresh Python
    # interpreter that reimports torch/cv2/decord/qwen_vl_utils, likely
    # 10s+ per item), so overlapping only ONE decode with ONE compute hides
    # only a small fraction of the wait. Keeping `prefetch_depth` decodes
    # in flight at once (real OS-level parallelism -- each is spawned as its
    # own process, not a thread) lets the CPU-bound decode workers run
    # concurrently, sized to the pod's own CPU request (default 4, matching
    # this project's eval job templates' `cpu: "4"`).
    next_to_start = 0
    queue = collections.deque()

    def _top_up():
        nonlocal next_to_start
        while next_to_start < len(items) and len(queue) < prefetch_depth:
            queue.append(_start_item_decode(items[next_to_start], rng, precompute_cache_dir))
            next_to_start += 1

    _top_up()
    with torch.no_grad():
        for item in items:
            cur_ok, cur_payload = queue.popleft()
            _top_up()
            try:
                if not cur_ok:
                    raise cur_payload
                feats_np = load_vjepa_in_feats(item["in_clip"])
                if cur_payload[0] == "cached":
                    _, correct_letter, inputs = cur_payload
                else:
                    option_lines, correct_letter, prompt_text, handle = cur_payload
                    decoded = finish_decode(handle)
                    inputs = build_inputs_from_decoded(processor, handle.abs_path, prompt_text, decoded)
                model_inputs = prepare_model_inputs(inputs, injection_site, n_tokens, placeholder_id)
                model_inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in model_inputs.items()}

                feats = torch.from_numpy(feats_np).unsqueeze(0).to(device)
                condition = injector(feats) if injection_site == "prefix" else injector.condition(feats)
                hook.set(condition)
                if symmetric:
                    swapped = build_inputs_from_decoded(
                        processor, handle.abs_path,
                        build_prompt_text(item["question"], swap_option_lines(option_lines)), decoded)
                    swapped = prepare_model_inputs(swapped, injection_site, n_tokens, placeholder_id)
                    swapped = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in swapped.items()}
                    s = symmetric_scores(model, model_inputs, swapped, processor.tokenizer, correct_letter)
                    is_correct = bool(s[0] > s[1])
                else:
                    scores = torch.stack([
                        candidate_logprob(model, model_inputs, processor.tokenizer, "A"),
                        candidate_logprob(model, model_inputs, processor.tokenizer, "B"),
                    ])
                    is_correct = ("A" if scores[0] > scores[1] else "B") == correct_letter
                tally.add(item, is_correct)
            except Exception as e:
                # matches the training loop's per-item try/except: a small fraction of
                # clips are corrupt/too-short (bad feature cache or torchvision frame-count
                # errors) -- skip rather than crash a multi-hour job on one item
                exc_name = type(e).__name__
                print(f"[WARN] eval: skipping item {item.get('pid')}: {exc_name}: {e}", flush=True)
                # Full traceback once per distinct exception type -- enough to
                # diagnose a systematic bug (e.g. a device mismatch) without
                # spamming the same trace for every corrupt-cache item.
                if exc_name not in seen_exc_types:
                    seen_exc_types.add(exc_name)
                    traceback.print_exc()
            finally:
                # a failed item must not leave its condition injected into later calls
                hook.clear()
    if tally.n_total == 0 and items:
        print(f"[WARN] eval: 0/{len(items)} items succeeded -- val_acc is meaningless, "
              f"not a real 0.0 score", flush=True)
    # back to the caller's modes (the joint trainer keeps the frozen VLM in eval)
    model.train(was_model_training)
    injector.train(was_injector_training)
    return tally


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=os.path.join(BASE, "raw_data/qa_split_full.json"))
    ap.add_argument("--injection", choices=["jepa", "random", "constant", "none"], required=True,
                    help="condition content; constant is a content-free learned control, "
                         "none is a frozen zero-shot baseline with no injector at all")
    ap.add_argument("--injection_site", choices=["prefix", "film", "cross_attn"], default="prefix")
    ap.add_argument("--layer_strategy", choices=["middle4", "last4", "uniform4", "all"], default="middle4",
                    help="selected decoder layers for film/cross_attn")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gate_lr_multiplier", type=float, default=1.0,
                     help="film/cross_attn only: multiply --lr for the injector's gate "
                          "parameters (LayerWiseJEPAInjector.gates), which otherwise share "
                          "the same lr as everything else. Diagnosed 2026-09-02 on a film "
                          "run: after 6000 steps the modulator's weights had moved "
                          "substantially (abs_max grew ~0.03->~0.07) but the gates stayed "
                          "within +-0.003 of their zero-init, oscillating in sign rather than "
                          "opening -- consistent with a real but weak, slow-to-accumulate "
                          "gradient signal on the gate specifically (it depends on the "
                          "modulator's own still-small output). A higher gate-specific lr "
                          "tests whether that slow opening, not modulator quality, is the "
                          "bottleneck.")
    ap.add_argument("--val_every_steps", type=int, default=500)
    ap.add_argument("--save_every_steps", type=int, default=1000,
                    help="periodic checkpoint cadence, independent of best.pt (0 disables)")
    ap.add_argument("--max_val_items", type=int, default=200, help="cap for periodic in-training eval")
    ap.add_argument("--max_train_items", type=int, default=None, help="smoke-test cap")
    ap.add_argument("--max_steps", type=int, default=None,
                     help="stop after this many successful training steps, mid-epoch if needed -- "
                          "for a step-budget-matched ablation (e.g. comparing against a specific "
                          "step_N.pt from a joint-training run) rather than a full-epoch run")
    ap.add_argument("--lora_vlm", action="store_true",
                     help="FULL-STACK FINE-TUNING (2026-11-07): instead of the VLM staying "
                          "entirely frozen (the project's default -- only injector/bridge train), "
                          "freeze the VLM's own pretrained weights and wrap every nn.Linear in it "
                          "(language model + vision tower + merger, 301 modules on Qwen3-VL-2B-"
                          "Thinking, confirmed via job-150's module dump) with a LoRA adapter "
                          "(common/lora.py), training those alongside injector/bridge. Per explicit "
                          "user request: JEPA's own V-JEPA2 encoder stays the only fully-frozen "
                          "component; everything else (VLM included) gets some trainable capacity.")
    ap.add_argument("--lora_vlm_r", type=int, default=8, help="LoRA rank for --lora_vlm.")
    ap.add_argument("--lora_vlm_alpha", type=float, default=16.0, help="LoRA alpha for --lora_vlm.")
    ap.add_argument("--lora_vlm_dropout", type=float, default=0.0, help="LoRA dropout for --lora_vlm.")
    ap.add_argument("--bridge_hidden_dim", type=int, default=None,
                     help="JOINT-TRAINING CAPACITY ABLATION (2026-11-05): train_joint_coupled_"
                          "normalized.py's --bridge_hidden_dim doesn't just 'share' a bridge "
                          "between directions -- with cycle_loss_weight=0 (job-42/72's own "
                          "recipe), fwd_loss and rev_loss touch disjoint halves of the bridge "
                          "(see common/cross_modal_bridge.py), so there is no actual cross-"
                          "direction gradient coupling. Passing --bridge_hidden_dim here replicates "
                          "ONLY the capacity side effect on the forward path in this independent, "
                          "forward-only script: it replaces injector.conditioner.adapter.mlp[0] "
                          "(normally a plain nn.Linear(1024, hidden_size)) with a CrossModalBridge's "
                          "jepa_to_vlm head of this hidden width (a 2-layer MLP when set, matching "
                          "job-42/72's bridge_hidden_dim=2048 exactly), with NO reverse direction, "
                          "no predictor, no cycle_loss, no joint anything. Isolates whether the "
                          "job-13->job-72 accuracy gain came from the extra adapter depth alone, "
                          "independent of joint training ever existing. injection_site must be "
                          "'film' or 'cross_attn' (mlp[0] lives at injector.conditioner.adapter.mlp[0] "
                          "there); unsupported for 'prefix'.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default=os.path.join(BASE, "raw_data/qa_full_runs"))
    ap.add_argument("--warmstart_alignment", default=None,
                     help="path to a fit_warmstart_alignment.py output .pt file -- if given, "
                          "initializes the JEPA->VLM soft-prompt projection "
                          "(SoftPromptAdapterTemporal.mlp[0], reached via injector.adapter for "
                          "--injection_site prefix or injector.conditioner.adapter for film/cross_attn) "
                          "from the fitted alignment instead of random init.")
    args = ap.parse_args()

    n_tokens = 64
    os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "decord")
    run_dir = os.path.join(args.out_dir, args.injection)
    os.makedirs(run_dir, exist_ok=True)

    with open(args.split) as f:
        split = json.load(f)
    train_items = [it for it in split["train"] if has_features(it)]
    val_items = [it for it in split["val"] if has_features(it)]
    print(f"[INFO] usable (features present): train={len(train_items)} val={len(val_items)}")
    if args.max_train_items:
        train_items = train_items[: args.max_train_items]
    val_items = val_items[: args.max_val_items]

    rng = random.Random(args.seed)

    if args.injection == "none":
        # Blank control: no injector, no hook, no trainable params at all --
        # measures the frozen VLM's zero-shot accuracy on this task. Deliberately
        # bypasses JepaInjector entirely (unlike "constant", which still routes
        # through it with a learned-but-content-free tensor) so this condition
        # can't inherit the injector's shape assumptions (see is_valid_npz's
        # note in extract_vjepa_features_full.py about the 32-vs-64-frame cache
        # mismatch that broke "constant"). There's nothing to train, so this
        # is a single zero-shot pass over val_items, not an epoch loop.
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype="auto").to(device)
        processor = AutoProcessor.from_pretrained(MODEL_ID)
        model.requires_grad_(False)
        model.eval()
        print("[INFO] injection=none (frozen zero-shot baseline, no trainable params)")

        tally = AccTally()
        seen_exc_types = set()
        log_f = open(os.path.join(run_dir, "train_log.jsonl"), "w")
        with torch.no_grad():
            for item in val_items:
                try:
                    option_lines, correct_letter = build_option_block(item, rng)
                    prompt_text = build_prompt_text(item["question"], option_lines)
                    inputs = build_inputs(processor, item["in_clip"], prompt_text)
                    model_inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
                    scores = torch.stack([
                        candidate_logprob(model, model_inputs, processor.tokenizer, "A"),
                        candidate_logprob(model, model_inputs, processor.tokenizer, "B"),
                    ])
                    tally.add(item, ("A" if scores[0] > scores[1] else "B") == correct_letter)
                except Exception as e:
                    exc_name = type(e).__name__
                    print(f"[WARN] skipping item {item.get('pid')}: {exc_name}: {e}")
                    if exc_name not in seen_exc_types:
                        seen_exc_types.add(exc_name)
                        traceback.print_exc()
        log_f.write(json.dumps({
            "step": 0, "val_acc": tally.acc, "val_acc_by_difficulty": tally.acc_by_difficulty,
        }) + "\n")
        log_f.close()
        print(f"[DONE] injection=none  val_acc(logprob)={tally.summary_str()}  items_scored={tally.n_total}/{len(val_items)}")
        return

    print(f"[INFO] loading {MODEL_ID} (frozen) ...")
    # device_map="auto" can silently CPU-offload a handful of decoder layers
    # when the node's free VRAM is tight. That's harmless for a plain
    # generate() call, but DecoderLayerInjectionHook hooks specific decoder
    # layers directly and combines their hidden_states with this script's own
    # (single-device) injector params -- an offloaded layer then raises a
    # CPU/CUDA device-mismatch RuntimeError on every single forward pass
    # (confirmed via kubectl logs on the film-injection smoke test: 100% of
    # items failed this way, so best_val_acc's -1.0 sentinel was never
    # overwritten). Pin everything to one device instead; a real OOM here is
    # a far more diagnosable failure than a silent partial offload.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype="auto").to(device)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model.requires_grad_(False)
    vlm_lora_wrapped = []
    if args.lora_vlm:
        # Applied AFTER from_pretrained+.to(device) so lora_A/lora_B land on
        # the same device/dtype as the (already placed) base weights -- see
        # common/lora.py's LoRALinear for why this ordering matters.
        vlm_lora_wrapped = apply_lora_to_all_layers(
            model, r=args.lora_vlm_r, alpha=args.lora_vlm_alpha, dropout=args.lora_vlm_dropout,
        )
        freeze_all_except_lora(model)
        n_trainable = lora_trainable_param_count(model)
        n_total = sum(p.numel() for p in model.parameters())
        print(f"[INFO] --lora_vlm: wrapped {len(vlm_lora_wrapped)} Linear layers in {MODEL_ID} "
              f"(r={args.lora_vlm_r} alpha={args.lora_vlm_alpha}): trainable="
              f"{n_trainable:,}/{n_total:,} ({100 * n_trainable / n_total:.2f}%)", flush=True)
    model.eval()  # LoRA's own A/B params still get gradients in eval mode; this only affects dropout/BN
    hidden_size = model.config.text_config.hidden_size

    video_token_id = model.config.video_token_id
    image_token_id = model.config.image_token_id
    placeholder_id = processor.tokenizer.pad_token_id
    assert placeholder_id not in (video_token_id, image_token_id)

    if args.injection_site == "prefix":
        injector = JepaInjector(
            jepa_dim=1024, hidden_size=hidden_size, mode=args.injection, seed=args.seed, pooling="temporal",
        ).to(device)
        hook = LanguageModelInjectionHook(model, n_tokens)
        layer_indices = []
    else:
        layer_indices = select_layer_indices(len(resolve_decoder_layers(model)), args.layer_strategy)
        injector = LayerWiseJEPAInjector(
            hidden_size=hidden_size, layer_indices=layer_indices, condition_mode=args.injection,
            seed=args.seed, mode=args.injection_site,
        ).to(device)
        hook = DecoderLayerInjectionHook(model, injector)

    bridge_jepa_to_vlm = None
    if args.bridge_hidden_dim is not None:
        if args.injection_site == "prefix":
            raise ValueError("--bridge_hidden_dim requires injection_site in {film, cross_attn}")
        # See --bridge_hidden_dim's own help text: replicates ONLY job-42/72's
        # capacity side effect on the forward adapter (mlp[0] replaced by a
        # 2-layer MLP of this width), with no reverse direction/predictor/
        # cycle_loss -- isolates adapter depth from "joint training exists".
        bridge = CrossModalBridge(jepa_dim=1024, vlm_dim=hidden_size, hidden_dim=args.bridge_hidden_dim).to(device)
        bridge_jepa_to_vlm = bridge.jepa_to_vlm
        injector.conditioner.adapter.mlp[0] = ForwardingAdapter(bridge_jepa_to_vlm)
        print(f"[INFO] --bridge_hidden_dim {args.bridge_hidden_dim}: replaced "
              f"injector.conditioner.adapter.mlp[0] with a CrossModalBridge jepa_to_vlm head "
              f"(forward-only capacity ablation, no joint training)", flush=True)

    if args.warmstart_alignment:
        # See fit_warmstart_alignment.py's module docstring for the full
        # rationale. adapter.mlp[0] lives at injector.adapter (prefix mode)
        # or injector.conditioner.adapter (film/cross_attn mode) -- same
        # SoftPromptAdapterTemporal class either way.
        conditioner = injector if args.injection_site == "prefix" else injector.conditioner
        align = torch.load(args.warmstart_alignment, map_location=device, weights_only=False)
        mlp0 = conditioner.adapter.mlp[0]
        expected_shape = tuple(mlp0.weight.shape)
        loaded_shape = tuple(align["fwd_soft_prompt_mlp0_weight"].shape)
        assert loaded_shape == expected_shape, (
            f"warmstart alignment shape {loaded_shape} != adapter.mlp[0] shape {expected_shape}"
        )
        with torch.no_grad():
            mlp0.weight.copy_(align["fwd_soft_prompt_mlp0_weight"].to(device))
            mlp0.bias.copy_(align["fwd_soft_prompt_mlp0_bias"].to(device))
        print(f"[INFO] warm-started conditioner.adapter.mlp[0] from {args.warmstart_alignment} "
              f"(fit on {align['n_pairs']} pairs)")

    # ForwardingAdapter is deliberately parameter-free (see its own class
    # docstring), so bridge_jepa_to_vlm's weights are NOT in
    # injector.parameters() even after the mlp[0] substitution above --
    # must be added to the optimizer explicitly or they'd never train.
    trainable_params = list(injector.parameters())
    if bridge_jepa_to_vlm is not None:
        trainable_params += list(bridge_jepa_to_vlm.parameters())
    if args.lora_vlm:
        trainable_params += [p for p in model.parameters() if p.requires_grad]

    if hasattr(injector, "gates") and args.gate_lr_multiplier != 1.0:
        # Separate param group so the gate can move faster than everything
        # else under AdamW's own per-parameter adaptive step size, without
        # changing the effective lr for the modulator/cross-attention/
        # conditioner params. See --gate_lr_multiplier's help text.
        gate_params = list(injector.gates.parameters())
        gate_ids = {id(p) for p in gate_params}
        other_params = [p for p in trainable_params if id(p) not in gate_ids]
        opt = torch.optim.AdamW([
            {"params": other_params, "lr": args.lr},
            {"params": gate_params, "lr": args.lr * args.gate_lr_multiplier},
        ])
    else:
        opt = torch.optim.AdamW(trainable_params, lr=args.lr)
    print(f"[INFO] injection={args.injection} site={args.injection_site} layers={layer_indices} "
          f"trainable_params={sum(p.numel() for p in trainable_params):,} "
          f"bridge_hidden_dim={args.bridge_hidden_dim} "
          f"gate_lr_multiplier={args.gate_lr_multiplier}")

    step = 0
    n_skipped = 0
    seen_exc_types = set()
    best_val_acc = -1.0
    log_f = open(os.path.join(run_dir, "train_log.jsonl"), "w")

    # Nautilus/PRP federates GPUs from dozens of campuses onto one cluster
    # backed by a single shared CephFS -- a node's path to that storage can
    # be fine or badly congested/distant depending on which campus it's on,
    # and that's invisible from the GPU spec alone. A slow path shows up here
    # as the GPU sitting mostly idle while every item's video decode /
    # feature read crawls -- confirmed in practice via a run stuck at
    # ~70s/step (vs. ~20-35s/step on a healthy node) for 13+ hours before
    # anyone noticed. Surface that within the first handful of steps instead
    # of leaving it to be discovered many hours later.
    SLOW_NODE_SAMPLE_SIZE = 20
    SLOW_NODE_THRESHOLD_S = 45.0
    step_times = []
    slow_node_checked = False

    for epoch in range(args.epochs):
        rng.shuffle(train_items)
        for item in train_items:
            item_start = time.time()
            try:
                option_lines, correct_letter = build_option_block(item, rng)
                prompt_text = build_prompt_text(item["question"], option_lines)
                inputs = build_inputs(processor, item["in_clip"], prompt_text)

                model_inputs = prepare_model_inputs(inputs, args.injection_site, n_tokens, placeholder_id)
                model_inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in model_inputs.items()}

                feats = torch.from_numpy(load_vjepa_in_feats(item["in_clip"])).unsqueeze(0).to(device)
                condition = injector(feats) if args.injection_site == "prefix" else injector.condition(feats)
                hook.set(condition)
                scores = torch.stack([
                    candidate_logprob(model, model_inputs, processor.tokenizer, "A"),
                    candidate_logprob(model, model_inputs, processor.tokenizer, "B"),
                ]).unsqueeze(0)
                hook.clear()
                target = torch.tensor([0 if correct_letter == "A" else 1], device=device)
                loss = nn.functional.cross_entropy(scores, target)
                opt.zero_grad()
                loss.backward()
                opt.step()
            except Exception as e:
                n_skipped += 1
                exc_name = type(e).__name__
                print(f"[WARN] skipping item {item.get('pid')}: {exc_name}: {e}")
                # Full traceback once per distinct exception type -- enough to
                # diagnose a systematic bug (e.g. a device mismatch) without
                # spamming the same trace for every corrupt-cache item.
                if exc_name not in seen_exc_types:
                    seen_exc_types.add(exc_name)
                    traceback.print_exc()
                continue

            step += 1
            step_times.append(time.time() - item_start)
            if not slow_node_checked and len(step_times) >= SLOW_NODE_SAMPLE_SIZE:
                slow_node_checked = True
                avg_s = sum(step_times[-SLOW_NODE_SAMPLE_SIZE:]) / SLOW_NODE_SAMPLE_SIZE
                if avg_s > SLOW_NODE_THRESHOLD_S:
                    print(f"[WARN] this node looks I/O-bound: avg {avg_s:.1f}s/step over the "
                          f"first {SLOW_NODE_SAMPLE_SIZE} successful steps (healthy nodes have "
                          f"run ~20-35s/step) -- the GPU is likely idle most of the time waiting "
                          f"on video/feature reads from network storage. Consider killing this "
                          f"job and resubmitting to get scheduled onto a different node.", flush=True)
            if step % 50 == 0:
                print(f"[epoch {epoch} step {step}] loss={loss.item():.4f}")
            log_f.write(json.dumps({"step": step, "epoch": epoch, "loss": loss.item()}) + "\n")
            log_f.flush()

            if step % args.val_every_steps == 0:
                val_tally = evaluate_logprob(model, processor, hook, injector, val_items, args.injection_site, n_tokens, placeholder_id, device, rng)
                print(f"[epoch {epoch} step {step}] val_acc(logprob)={val_tally.summary_str()}")
                log_f.write(json.dumps({
                    "step": step, "val_acc": val_tally.acc, "val_acc_by_difficulty": val_tally.acc_by_difficulty,
                }) + "\n")
                log_f.flush()
                if val_tally.acc > best_val_acc:
                    best_val_acc = val_tally.acc
                    ckpt = {"args": vars(args), "injector_state": injector.state_dict(),
                            "step": step, "val_acc": val_tally.acc,
                            "val_acc_by_difficulty": val_tally.acc_by_difficulty}
                    if bridge_jepa_to_vlm is not None:
                        # Saved under "bridge_state" with the SAME key names
                        # load_checkpoint_into_fresh_injector (eval_forward_
                        # checkpoint.py) already looks for ("jepa_to_vlm.weight"
                        # or "jepa_to_vlm.0.weight") -- a plain CrossModalBridge
                        # whose vlm_to_jepa half was simply never trained/used,
                        # not a new checkpoint format, so this ablation's
                        # checkpoints are evaluable with the existing eval
                        # script unchanged.
                        ckpt["bridge_state"] = {f"jepa_to_vlm.{k}": v for k, v in bridge_jepa_to_vlm.state_dict().items()}
                    if args.lora_vlm:
                        ckpt["vlm_lora_state"] = lora_state_dict(model)
                    torch.save(ckpt, os.path.join(run_dir, "best.pt"))

            if args.save_every_steps and step % args.save_every_steps == 0:
                # Independent of best.pt: best.pt only ever holds the single
                # snapshot that first reached the run's high-water mark, so a
                # later tie or a noisy dip-then-recover (e.g. val_acc cratering
                # at one checkpoint and climbing back by the next) leaves no
                # way to go back and compare intermediate states -- confirmed
                # in practice on the jepa x cross_attn temporal-split run,
                # where best.pt froze at step 3000 despite training continuing
                # to step 6641. These periodic snapshots keep that history.
                ckpt = {"args": vars(args), "injector_state": injector.state_dict(), "step": step}
                if bridge_jepa_to_vlm is not None:
                    ckpt["bridge_state"] = {f"jepa_to_vlm.{k}": v for k, v in bridge_jepa_to_vlm.state_dict().items()}
                if args.lora_vlm:
                    ckpt["vlm_lora_state"] = lora_state_dict(model)
                torch.save(ckpt, os.path.join(run_dir, f"step_{step}.pt"))
                print(f"[epoch {epoch} step {step}] saved checkpoint -> step_{step}.pt")

            if args.max_steps and step >= args.max_steps:
                print(f"[INFO] --max_steps {args.max_steps} reached, stopping", flush=True)
                break
        if args.max_steps and step >= args.max_steps:
            break

    # The final summary used to be stdout-only -- if the pod gets GC'd before
    # anyone reads its logs (confirmed 2026-09-09: happened to job-13, whose
    # own crash mid-validation meant this line never even printed), the run's
    # headline result was gone for good even though every per-step number
    # was already safely on disk. Persisting it as the log's last line fixes
    # that regardless of whether the run finishes cleanly or dies first --
    # written before close() so a crash after this point still keeps it.
    if step == 0:
        # best_val_acc is still its -1.0 init sentinel because validation
        # (gated on successful *training* steps hitting val_every_steps)
        # never ran once -- every train item raised an exception. Flag this
        # loudly instead of printing a bare -1.0000 that reads like a real
        # (if bad) score.
        summary = {"done": True, "injection": args.injection, "best_val_acc": None,
                   "steps_completed": 0, "items_succeeded": 0,
                   "items_total": len(train_items) * args.epochs}
        print(f"[DONE] injection={args.injection}  best_val_acc(logprob)=N/A "
              f"(0/{len(train_items) * args.epochs} items succeeded -- see [WARN] lines above)")
    else:
        summary = {"done": True, "injection": args.injection, "best_val_acc": best_val_acc,
                   "steps_completed": step, "items_skipped": n_skipped}
        print(f"[DONE] injection={args.injection}  best_val_acc(logprob)={best_val_acc:.4f}  "
              f"steps_completed={step}  items_skipped={n_skipped}")
    log_f.write(json.dumps(summary) + "\n")
    log_f.flush()
    log_f.close()


if __name__ == "__main__":
    main()
