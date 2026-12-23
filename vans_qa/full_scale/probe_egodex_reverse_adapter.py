"""Stage 2 of the EgoDex plan: does OUR reverse-direction predictor (never
trained on EgoDex -- only VANS/COIN/Ego4D self-supervised pairs) already
carry useful trajectory signal, without any EgoDex-specific training?

Freezes a given checkpoint's CortexGuidedVideoPredictor entirely. Trains
ONLY a small probe head on EgoDex's train split, then reports ADE/FDE on
the held-out test split using ThinkJEPA's own
compute_trajectory_loss_and_accuracy -- same formula, same units as job-61's
own reported numbers (ADE=0.0683, FDE=0.0733 at epoch 20, their own
officially-trained-on-EgoDex reference point), so the two are directly
comparable: "how good is our predictor's latent space as a feature
extractor for a real downstream task it never saw," vs. "how good is a
model actually trained end-to-end on that task."

The probe predicts a DISPLACEMENT from the last observed wrist position,
not an absolute xyz_world position -- an earlier version regressed
absolute position directly and lost badly to the trivial
--baseline_only static (stay-put) baseline (ADE 0.2607 vs 0.0274): since
xyz_world's origin is defined per-episode by that episode's own camera
extrinsics (an ARKit/SLAM-style session frame, not a shared global frame),
absolute coordinates carry no meaning across episodes, so a generic
frozen latent has no way to recover a per-episode origin it was never
told. Predicting displacement sidesteps that: the probe's output layer is
zero-initialized, so it starts exactly AT the static baseline and can
only improve on it by learning real motion signal.

Batch structure (verified live via --inspect_batch_only on 2026-10-05): a
13-tuple (xyz_cam, R_cam, xyz_world, R_world, tfs_in_cam, tfs, cam_ext,
cam_int, img, lang_instruct, confs, extras, paths); extras carries
vlm_old/vlm_new (+ _mask/_len), vjepa_input_feats/vjepa_target_feats
(B,16,256,1024, matching this project's own in_feats/out_feats convention
exactly), and vjepa_input/target_frame_indices (B,32) -- absolute frame numbers
from which the window-relative trajectory target positions are derived.
"""
import argparse
import json
import os
import sys

import torch
import torch.nn as nn

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

THINKJEPA_ROOT = os.environ.get("THINKJEPA_ROOT", "/home/jovyan/ThinkJEPA")
if THINKJEPA_ROOT not in sys.path:
    sys.path.insert(0, THINKJEPA_ROOT)

import train_latent_world_model_full as rev  # noqa: E402
from common.cross_modal_bridge import CrossModalBridge, ForwardingAdapter  # noqa: E402
from egodex.trajectory_dataset import build_egodex_dataloaders, WRISTS  # noqa: E402

# compute_trajectory_loss_and_accuracy's exact formula (confirmed by reading
# cache_train/thinker_train.py directly):
#   err = torch.linalg.norm(pred - target, dim=-1)       # (B,T,J)
#   avg_dist (ADE) = err.mean(dim=(1,2))
#   final_dist (FDE) = err[:, -1, :].mean(dim=1)
#   acc = (err < thr).float().mean()
# Reimplemented inline below (ade_fde()) rather than importing the function
# itself, since its exact return type/loss_fn argument wiring for the
# dict-call-site wasn't independently confirmed -- the 4-line formula is
# simple enough to not need importing, and reusing the identical formula is
# what makes these numbers comparable to job-61's, not the call signature.

# WRISTS query gets silently ignored by the NPZ-cache path (use_npz_cache=True
# always returns the fixed 52-joint NPZ_TARGET_QUERY_TFS order regardless of
# query_tfs) -- confirmed by reading NpzCacheDataset's source, which has no
# query_tfs parameter at all. NPZ_TARGET_QUERY_TFS = RIGHT_FINGERS (20) +
# ["rightHand","rightForearm"] + LEFT_FINGERS (20) + ["leftHand","leftForearm"],
# so the two wrist joints sit at fixed indices 24 (rightHand) and 50 (leftHand).
WRIST_JOINT_IDX = [24, 50]
ALL_JOINT_IDX = list(range(52))

# IMPORTANT: job-61's own reported ADE=0.0683/FDE=0.0733 is computed over ALL
# 52 joints, not just wrists -- confirmed by reading thinker_train.py's own
# two compute_trajectory_loss_and_accuracy call sites directly: both call it
# with no joint_keep_idx argument, which defaults to None (no subsetting),
# and REF_MODE="${REF_MODE:-none}" in scripts/train.sh means job-61's actual
# run also skipped the hand-reference-offset correction entirely (ref_mode
# "none" matches none of the "perhand"/"right"/"left"/"both"/"avg" branches).
# So a wrist-only probe result is NOT directly comparable to job-61's number
# -- wrists are a smaller, smoother-motion subset and easier to predict than
# fingers. --joint_subset all reproduces job-61's own evaluation scope for a
# genuine apples-to-apples comparison; --joint_subset wrists (the default)
# keeps the original, cheaper, non-comparable-to-job-61 probe.

# xyz_world's 64-entry axis is aligned to concat(vjepa_input_frame_indices,
# vjepa_target_frame_indices), per the assertion in ThinkJEPA's
# trajectory_dataset.py (expected_frame_indices). Future = positions 32:64.
# Indices may repeat (tubelet pooling), so no monotonicity is assumed.
FUTURE_FRAMES = slice(32, 64)

BASE = os.environ.get("VANS_ROOT", "/data")
EGODEX_BUNDLE = os.environ.get("EGODEX_BUNDLE", "/data/raw_data/thinkjepa_egodex_iso")

CHECKPOINTS = {
    "job15_independent": "/data/raw_data/latent_world_model_runs/crossattn/best.pt",
    "job42_bridge_mlp2048": "/data/raw_data/joint_coupled_bridge_mlp_runs/best_reverse.pt",
    "job49_coin_mix": "/data/raw_data/joint_coupled_mixed_normalized_nobridge_runs/best_reverse.pt",
    "job60_bridge4096": "/data/raw_data/joint_coupled_bridge4096_runs/best_reverse.pt",
    # job-72's step_4000 (job-42's recipe, 2 epochs instead of 1) -- the
    # current best overall checkpoint: beats job-42 on all four forward
    # benchmarks and is the first joint-trained checkpoint to beat the
    # independent baseline on MVBench/CrossTask. Same {"injector_state",
    # "predictor_state", "bridge_state"} format as the others -- the periodic
    # step_N.pt save includes all three, not just the reverse side.
    "job72_step4000": "/data/raw_data/best_overall_job72_step4000/best_forward_and_reverse.pt",
    # No-guidance ablation: same training recipe as job15_independent
    # (train_latent_world_model_full.py) but built with guidance="none" --
    # the predictor has no guidance_old_adapter/guidance_memory_readers at
    # all (confirmed: 152 vs 227 state_dict keys against job15's crossattn
    # checkpoint). This is the reverse-direction analogue of the forward
    # side's "injection=none" zero-shot control: does the predictor's own
    # latent carry EgoDex trajectory signal with NO VLM guidance input
    # whatsoever, vs. job15's real cross-attention guidance.
    "job_none_guidance": "/data/raw_data/latent_world_model_runs/none/best.pt",
}


QWEN_MODEL_ID = "Qwen/Qwen3-VL-2B-Thinking"
QWEN_GUIDANCE_LAYERS = [0, 4, 8, 12, 16, 20, 24, 27]


class LiveVLM:
    """--live_vlm: the predictor's vlm_old/vlm_new are recomputed by the
    checkpoint's OWN LoRA-adapted Qwen3-VL, exactly as in its training
    (train_joint_coupled_normalized.py --lora_vlm --live_vlm), instead of the
    bundle's cached arrays, which the frozen VLM produced.

    Inputs per sample, all from that sample's own npz: the 32 past frames
    (imgs[:32] -- layout past32_then_target32, the same past_raw_indices the
    bundle's own Qwen call saw; the source mp4s are not on this cluster, so
    these are the V-JEPA-preprocessed 256x256 crops, and Qwen resizes to
    --qwen_res=256 either way), past_frame_times_seconds, source_avg_fps and
    the bundle's own prompt (prompt_full, "Describe this video.").

    What follows the prompt matches the checkpoint's own --rev_caption_mode:
    "none" (job-229 onwards) -> no answer tokens, vlm_new=None, as in training;
    anything else -> the LoRA VLM's own greedy continuation (16 tokens, the
    bundle's own max_new_tokens), since EgoDex has no ground-truth caption."""

    def __init__(self, device, lora_r, lora_alpha, qwen_res, prompt=None):
        from types import SimpleNamespace
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from common.lora import apply_lora_to_all_layers, freeze_all_except_lora
        from common.live_vlm_guidance import register_decoder_hooks_on_model

        print(f"[INFO] --live_vlm: loading {QWEN_MODEL_ID} ...", flush=True)
        self.device = device
        self.model = AutoModelForImageTextToText.from_pretrained(QWEN_MODEL_ID, dtype="auto").to(device)
        self.processor = AutoProcessor.from_pretrained(QWEN_MODEL_ID)
        self.model.requires_grad_(False)
        wrapped = apply_lora_to_all_layers(self.model, r=lora_r, alpha=lora_alpha)
        freeze_all_except_lora(self.model)
        self.model.eval()
        print(f"[INFO] --live_vlm: wrapped {len(wrapped)} Linear layers with LoRA (r={lora_r} alpha={lora_alpha})",
              flush=True)
        self.saved, _ = register_decoder_hooks_on_model(self.model, QWEN_GUIDANCE_LAYERS)
        self.qwen_args = SimpleNamespace(qwen_res=qwen_res, layers=QWEN_GUIDANCE_LAYERS)
        self.prompt = prompt
        self.answer_mode = "none"

    def load_checkpoint(self, ckpt, path):
        from common.lora import load_lora_state_dict, reset_lora_to_noop
        if "vlm_lora_state" in ckpt:
            load_lora_state_dict(self.model, ckpt["vlm_lora_state"])
            print(f"[INFO] {path}: loaded its own vlm_lora_state into the live VLM", flush=True)
        else:
            reset_lora_to_noop(self.model)
            print(f"[INFO] {path}: no vlm_lora_state -- live VLM is the frozen base model", flush=True)
        mode = ckpt.get("rev_caption_mode", "true")
        self.answer_mode = "none" if mode == "none" else "generate"
        print(f"[INFO] {path}: rev_caption_mode={mode} -> live answer_mode={self.answer_mode}", flush=True)

    @torch.no_grad()
    def guidance(self, npz_path):
        import numpy as np
        from common.live_vlm_guidance import infer_qwen_teacher_forced_live

        with np.load(npz_path) as d:
            frames = d["imgs"][:32]
            times = d["past_frame_times_seconds"].astype(np.float64)
            fps = float(d["source_avg_fps"])
            prompt = self.prompt if self.prompt is not None else str(d["prompt_full"])
            idx = d["vlm_observation_frame_indices"]
            assert (idx == d["vjepa_input_frame_indices"]).all(), f"{npz_path}: Qwen frames != past frames"
        vlm_old, vlm_new = infer_qwen_teacher_forced_live(
            self.qwen_args, self.model, self.processor, self.saved, self.device,
            frames, times, fps, prompt, "", answer_mode=self.answer_mode, gen_max_new_tokens=16,
        )
        return {"vlm_old": vlm_old.float(),
                "vlm_new": None if self.answer_mode == "none" else vlm_new.float()}


def check_live_against_cache(live, loader, n_samples):
    """Before any checkpoint's LoRA is loaded the live VLM is the frozen base
    model -- the one the bundle's own vlm_old was cached with. Recomputing it
    live for a few samples and comparing checks that LiveVLM reproduces the
    bundle's Qwen input (frames, times, prompt): same token count, small
    relative difference (bf16/kernel noise only)."""
    import numpy as np
    mode, live.answer_mode = live.answer_mode, "none"
    done = 0
    for batch in loader:
        for path in batch[12]:
            with np.load(path) as d:
                cached = torch.from_numpy(d["vlm_old"].astype(np.float32)).to(live.device)
            got = live.guidance(path)["vlm_old"]
            if got.shape != cached.shape:
                raise RuntimeError(f"live-vs-cache check: {path}: live vlm_old {tuple(got.shape)} != "
                                   f"cached {tuple(cached.shape)} -- the Qwen input differs from the bundle's")
            rel = float((got - cached).norm() / cached.norm())
            rel_last = float((got[-1] - cached[-1]).norm() / cached[-1].norm())
            print(f"[CHECK] live (frozen) vs cached vlm_old {os.path.basename(os.path.dirname(path))}/"
                  f"{os.path.basename(path)}: shape {tuple(got.shape)} rel_diff={rel:.4f} "
                  f"(last layer {rel_last:.4f})", flush=True)
            done += 1
            if done >= n_samples:
                live.answer_mode = mode
                return


class FutureLatents:
    """The frozen predictor's forecast for each sample. With --live_vlm it is
    computed once per sample (live VLM + predictor, both frozen, so it is
    deterministic) and kept on the CPU in fp16 for the remaining probe epochs
    -- ~8 MB a sample, ~16 GB for EgoDex's 2000 -- instead of re-running the
    VLM every epoch. Without --live_vlm it is the original per-call path over
    the bundle's cached guidance."""

    def __init__(self, predictor, device, live=None):
        self.predictor = predictor
        self.device = device
        self.live = live
        self.cache = {}

    def __call__(self, s):
        if self.live is None:
            with torch.no_grad():
                return predict_future_latent(
                    self.predictor, s["in_feats"], {"vlm_old": s["vlm_old"], "vlm_new": s["vlm_new"]}, self.device)
        key = s["path"]
        if key not in self.cache:
            with torch.no_grad():
                extras = self.live.guidance(key)
                y = predict_future_latent(self.predictor, s["in_feats"], extras, self.device)
            self.cache[key] = y.to(torch.float16).cpu()
            if len(self.cache) % 100 == 0:
                print(f"[INFO] live guidance + forecast computed for {len(self.cache)} samples", flush=True)
        return self.cache[key].to(self.device).float()


def build_dataloaders(args):
    # dataset_path must be the supervision_hdf5 directory itself -- matches
    # thinker_train.py's own call (its first positional arg is args.data_dir,
    # which scripts/train.sh sets to "${BUNDLE}/supervision_hdf5"). There is
    # no separate supervision_cache_root override in the real training call;
    # build_egodex_dataloaders derives supervision_root from dataset_path
    # itself via _expand_roots_for_sidecar_lookup when use_npz_cache=True,
    # so dataset_path has to BE that root, not the bundle's own top level
    # (confirmed the hard way: passing the bundle root produced
    # "schema-v2 join requires source_video_relpath and explicit
    # supervision_root" / "cam_ext is None" on every sample).
    return build_egodex_dataloaders(
        dataset_path=os.path.join(EGODEX_BUNDLE, "supervision_hdf5"),
        query_tfs=WRISTS,
        if_return_path=True,
        train_batch=args.batch_size,
        test_batch=args.batch_size,
        train_manifest=os.path.join(EGODEX_BUNDLE, "manifests/portable_v1/train_cache.txt"),
        test_manifest=os.path.join(EGODEX_BUNDLE, "manifests/portable_v1/test_cache.txt"),
        use_npz_cache=True,
        cache_dir=os.path.join(EGODEX_BUNDLE, "cache"),
        num_workers=args.num_workers,
        pin_memory=False,
        load_cache_images=False,
        camera_mode="egodex",
    )


def load_frozen_predictor(label, device, live=None):
    path = CHECKPOINTS[label] if "=" not in label else label.split("=", 1)[1]
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if live is not None:
        live.load_checkpoint(ckpt, path)
    elif "vlm_lora_state" in ckpt:
        # FLAG (2026-11-20, not yet acted on -- user explicitly said not to
        # run a fix yet, just mark it here): this checkpoint was trained
        # with --lora_vlm --live_vlm (train_joint_coupled_normalized.py),
        # meaning the predictor learned to interpret vlm_old/vlm_new
        # produced by a LoRA-ADAPTED Qwen3-VL, not the original frozen one.
        # EGODEX_BUNDLE's own cache (and EgoExo4D's
        # egoexo4d_probe_bundle_full/cache, job-129/132) was built by
        # ThinkJEPA's cache_train/rebuild_causal_cache.py against the
        # FROZEN, un-adapted model -- every prior checkpoint probed here
        # (job15/42/49/60/72, all dense- or predictor-LoRA-only trained,
        # never --lora_vlm) was trained against that exact same frozen
        # distribution, so this mismatch never existed before now. Probing
        # a --lora_vlm checkpoint against this bundle as-is conflates two
        # different things: "is this predictor's latent space good" vs.
        # "does it tolerate a guidance distribution shift it never trained
        # on." A fair comparison needs the bundle's own vlm_old/vlm_new
        # rebuilt with THIS checkpoint's own vlm_lora_state applied first
        # -- see vans_qa/full_scale/rebuild_vlm_guidance_with_lora.py
        # (written, not yet run).
        print(f"[WARN] {path}: has vlm_lora_state (trained with --lora_vlm) -- "
              "this bundle's own vlm_old/vlm_new were cached against the FROZEN "
              "VLM, not this checkpoint's LoRA-adapted one. Results here reflect "
              "that distribution shift too, not just the predictor's own latent "
              "quality -- see rebuild_vlm_guidance_with_lora.py before trusting "
              "a regression/improvement as purely about the predictor.", flush=True)
    # Build with the SAME guidance mode the checkpoint was trained with --
    # "none"-guidance predictors (e.g. job_none_guidance) have no
    # guidance_old_adapter/guidance_memory_readers modules at all, so
    # hardcoding "crossattn" here would load_state_dict() against a
    # structurally different module and fail on missing/unexpected keys.
    guidance_mode = ckpt.get("guidance", "crossattn")
    predictor = rev.build_predictor(device, guidance_mode)
    bridge = None
    if "bridge_state" in ckpt:
        # Joint-training checkpoints (train_joint_coupled_normalized.py,
        # e.g. job-42/49/60's best_reverse.pt): {"predictor_state": ...,
        # "bridge_state": ...}. predictor.guidance_old_adapter/new_adapter
        # were replaced with a parameter-free ForwardingAdapter(bridge.
        # vlm_to_jepa, predictor.context_adapter) during training (see
        # train_joint_coupled_normalized.py's own composition), so the
        # predictor's own state_dict does NOT include the bridge's real
        # weights -- loading predictor_state alone would silently evaluate
        # with an UNTRAINED substitute there. Same bridge-rewiring trick
        # eval_forward_checkpoint.py already uses for the forward side,
        # mirrored here for the reverse side's own adapters.
        bridge_state = ckpt["bridge_state"]
        if "jepa_to_vlm.weight" in bridge_state:
            hidden_dim = None
        else:
            hidden_dim = bridge_state["jepa_to_vlm.0.weight"].shape[0]
        print(f"[INFO] {path}: has a shared CrossModalBridge (hidden_dim={hidden_dim}) -- "
              "rewiring ForwardingAdapter before loading state dicts", flush=True)
        bridge = CrossModalBridge(jepa_dim=1024, vlm_dim=2048, hidden_dim=hidden_dim).to(device)
        predictor.guidance_old_adapter = ForwardingAdapter(bridge.vlm_to_jepa, predictor.context_adapter)
        predictor.guidance_new_adapter = ForwardingAdapter(bridge.vlm_to_jepa, predictor.context_adapter)
        bridge.load_state_dict(bridge_state)
        bridge.eval()
        for p in bridge.parameters():
            p.requires_grad_(False)
    state = ckpt["predictor_state"] if "predictor_state" in ckpt else ckpt
    predictor.load_state_dict(state)
    predictor.eval()
    for p in predictor.parameters():
        p.requires_grad_(False)
    print(f"[INFO] loaded frozen predictor from {path} (step={ckpt.get('step')})", flush=True)
    return predictor


def predict_future_latent(predictor, in_feats, extras, device):
    """Re-implements forward_step()'s context-assembly + predictor call, but
    returns the raw predicted latent y_future instead of forward_step's own
    compute_predicted_latent_metrics() output -- we need the latent itself as
    the probe's input feature, not a loss against a target we don't have
    (EgoDex's "out_feats" slot is a placeholder since forward_step only
    reads it for masks_y's index range / concatenation shape, never its
    values -- x_ctxt is gathered purely from the first T_PER_CLIP positions,
    i.e. from in_feats; confirmed by reading forward_step's own source)."""
    B = in_feats.shape[0]
    dummy_out = torch.zeros_like(in_feats)
    feats_total = torch.cat([in_feats, dummy_out], dim=1)
    x_seq = rev.flatten_temporal_patch_tokens(feats_total)
    idx_ctx_1d = rev.build_temporal_patch_indices(rev.P_PATCHES, 0, rev.T_PER_CLIP)
    idx_tgt_1d = rev.build_temporal_patch_indices(rev.P_PATCHES, rev.T_PER_CLIP, 2 * rev.T_PER_CLIP)
    masks_x = rev.repeat_indices_for_batch(idx_ctx_1d.long(), B, device=x_seq.device)
    masks_y = rev.repeat_indices_for_batch(idx_tgt_1d.long(), B, device=x_seq.device)
    x_ctxt = x_seq.gather(dim=1, index=masks_x.unsqueeze(-1).expand(-1, -1, rev.D_EMBED))
    ext = rev.build_thinkjepa_guidance_inputs(extras=extras, args=rev.GUIDANCE_ARGS, device=device)
    y_future_seq = predictor(x_ctxt, masks_x, masks_y, ext=ext)
    y_future = y_future_seq.view(B, rev.T_PER_CLIP, rev.P_PATCHES, rev.D_EMBED)
    return y_future


class TokenTrajectoryProbe(nn.Module):
    """Trained head on top of the frozen predictor. Keeps the temporal axis:
    spatial patches are pooled per token with learned attention (so the probe
    can focus on hand locations rather than averaging them away), then each
    future token is decoded to the wrist xyz of its two raw frames. Only this
    head learns, so a good result means the FROZEN predictor's latent already
    carries the trajectory signal.

    Predicts a DISPLACEMENT from the last observed wrist position, not an
    absolute xyz_world position. xyz_world's origin is defined per-episode
    by that episode's own camera extrinsics (an ARKit/SLAM-style session
    frame -- confirmed by reading trajectory_dataset.py's
    _project_camera_xyz_to_world_np), so absolute coordinates carry no
    meaning across episodes; a generic frozen latent has no way to recover
    a per-episode origin it was never told. The static stay-at-last-position
    baseline beat the earlier absolute-position version of this probe
    (ADE 0.0274 vs 0.2607) precisely because it sidesteps that calibration
    problem for free. Predicting displacement does the same for the probe:
    the zero-init final layer starts the probe EXACTLY at the static
    baseline (delta=0), so it can only do better than that baseline by
    learning real motion signal, not worse by failing to learn a per-episode
    constant it was never given enough information to infer."""

    def __init__(self, dim, hidden_dim, n_tokens, n_joints, target_mode="displacement"):
        super().__init__()
        self.n_tokens = n_tokens
        self.n_joints = n_joints
        self.target_mode = target_mode
        self.attn_score = nn.Linear(dim, 1)
        self.time_embed = nn.Parameter(torch.zeros(n_tokens, dim))
        self.head = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * n_joints * 3),
        )
        if target_mode == "displacement":
            # Zero-init the output layer so the probe starts EXACTLY at the
            # static baseline (predicted displacement = 0 for every sample
            # before any training) and has to earn any improvement over it.
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
        # target_mode == "absolute": matches ThinkJEPA's own ref_mode="none"
        # (the config their own officially-reported ADE=0.0683/FDE=0.0733
        # reference number uses) -- the task head regresses raw xyz_world
        # position directly, with NO last-observed-position (or any other
        # hand-reference) offset added back. Zero-init would start this
        # variant at the origin (0,0,0), which is not a meaningful "do
        # nothing" baseline the way delta=0 is for displacement mode, so
        # it keeps the head's default (Kaiming/uniform) init instead.

    def forward(self, tokens):
        B = tokens.shape[0]
        weights = torch.softmax(self.attn_score(tokens).squeeze(-1), dim=-1)  # (B,T,P)
        pooled = (weights.unsqueeze(-1) * tokens).sum(dim=2) + self.time_embed  # (B,T,D)
        out = self.head(pooled).view(B, self.n_tokens, 2, self.n_joints, 3)
        return out.reshape(B, self.n_tokens * 2, self.n_joints, 3)  # (B,32,J,3)


def batch_to_samples(batch, device, joint_idx):
    """De-batches one EgoDex DataLoader batch into a list of per-sample dicts
    with everything this script needs, in the unbatched [L,S,D] convention
    build_thinkjepa_guidance_inputs/load_pair already use elsewhere in this
    project. Padding is stripped using the batch's own *_len fields rather
    than passing the mask through, since load_pair's own convention has no
    mask field at all -- slicing to the real length is the closer match."""
    (xyz_cam, R_cam, xyz_world, R_world, tfs_in_cam, tfs, cam_ext, cam_int,
     img, lang_instruct, confs, extras, paths) = batch
    B = xyz_world.shape[0]
    vjepa_in = extras["vjepa_input_feats"]
    vjepa_target = extras["vjepa_target_feats"]
    vlm_old = extras["vlm_old"]
    vlm_new = extras["vlm_new"]
    vlm_old_len = extras["vlm_old_len"]
    vlm_new_len = extras["vlm_new_len"]
    samples = []
    for i in range(B):
        old_len = int(vlm_old_len[i])
        new_len = int(vlm_new_len[i])
        target = xyz_world[i, FUTURE_FRAMES][:, joint_idx, :]  # (32, J, 3), absolute
        # last_pos: the last PAST frame's joint position(s) (index 31), same
        # per-episode world frame as target -- used to turn the impossible
        # cross-episode absolute-position regression into a well-posed
        # relative-displacement one (see TrajectoryProbe/run_probe).
        last_pos = xyz_world[i, 31][joint_idx, :]              # (J, 3)
        # valid_mask: FIX 2026-11-01 -- True only where BOTH the future
        # target frame and the anchor frame (31) have real (non-extrapolated)
        # EgoExo4D annotation confidence; see ade_fde's own docstring. A
        # no-op (all True) on real EgoDex data, whose confs are always ones.
        conf_future = confs[i, FUTURE_FRAMES][:, joint_idx]     # (32, J)
        conf_anchor = confs[i, 31][joint_idx]                    # (J,)
        valid_mask = (conf_future > 0) & (conf_anchor.unsqueeze(0) > 0)  # (32, J)
        samples.append({
            "in_feats": vjepa_in[i:i + 1].to(device),               # (1,16,256,1024)
            "target_latent": vjepa_target[i:i + 1].to(device),      # (1,16,256,1024)
            "vlm_old": vlm_old[i, :, :old_len, :].to(device),       # (L,S_real,2048)
            "vlm_new": vlm_new[i, :, :new_len, :].to(device),       # (L,S_real,2048)
            "target": target.to(device),                             # (32,J,3), absolute
            "last_pos": last_pos.to(device),                         # (J,3), absolute
            "valid_mask": valid_mask.to(device),                     # (32,J), bool
            "path": paths[i],                                        # this sample's npz (--live_vlm)
        })
    return samples


def ade_fde(pred, target, mask=None, thr=0.05):
    """pred/target: (B,T,J,3). Returns per-batch-mean ADE, FDE, thr-accuracy,
    using the identical formula to ThinkJEPA's own
    compute_trajectory_loss_and_accuracy (see import-site comment above).

    mask (B,T,J), optional: FIX 2026-11-01 -- excludes (b,t,j) entries whose
    target is extrapolated past EgoExo4D's real annotation coverage (see
    build_egoexo4d_supervision_hdf5.py's confs fix) rather than genuinely
    observed, so the metric isn't dominated by comparing against a frozen,
    fabricated "the hand never moved" target. A no-op for real EgoDex data,
    whose confs are always all-ones (see load_supervision_from_hdf5's
    fallback), so this is backward compatible with every existing
    camera_mode="egodex" result."""
    err = torch.linalg.norm(pred - target, dim=-1)       # (B,T,J)
    if mask is not None:
        mask = mask.bool()
        bt_denom = mask.sum(dim=(1, 2)).clamp(min=1)
        avg_dist = (err * mask).sum(dim=(1, 2)) / bt_denom              # (B,)
        last_mask = mask[:, -1, :]
        b_denom = last_mask.sum(dim=1).clamp(min=1)
        final_dist = (err[:, -1, :] * last_mask).sum(dim=1) / b_denom   # (B,)
        thr_denom = mask.float().sum().clamp(min=1)
        acc = ((err < thr) & mask).float().sum() / thr_denom
    else:
        avg_dist = err.mean(dim=(1, 2))                       # (B,)
        final_dist = err[:, -1, :].mean(dim=1)                # (B,)
        acc = (err < thr).float().mean()
    return float(avg_dist.mean().item()), float(final_dist.mean().item()), float(acc.item())


def latent_metrics(pred_latent, target_latent):
    """FD/SL1/CD -- ThinkJEPA's own compute_predicted_latent_metrics formula
    (confirmed by reading cache_train/thinker_train.py directly), computed
    on the predicted VJEPA latent (y_future) vs. the ground-truth future
    latent (vjepa_target_feats) -- BEFORE the probe head decodes either one
    to xyz. Decode-independent: measures how good the frozen predictor's
    own latent forecast is, which ADE/FDE/acc@0.05 can't isolate on their
    own since those also depend on how well the small probe head learned
    to read that latent.
    FD  (pred_latent_dist): mean L2 norm of pred-target, in latent space.
    SL1 (pred_latent_smooth_l1): F.smooth_l1_loss(pred_latent, target_latent).
    CD  (pred_latent_cosine_distance): 1 - mean cosine similarity."""
    pred_latent = pred_latent.float()
    target_latent = target_latent.float()
    cosine_sim = torch.nn.functional.cosine_similarity(
        pred_latent, target_latent, dim=-1, eps=1e-8
    ).mean()
    fd = torch.linalg.norm(pred_latent - target_latent, dim=-1).mean()
    sl1 = torch.nn.functional.smooth_l1_loss(pred_latent, target_latent)
    cd = 1.0 - cosine_sim
    return float(fd.item()), float(sl1.item()), float(cd.item())


def static_baseline_ade_fde(loader, joint_idx, max_batches=None, thr=0.05):
    """Trivial baseline, no model: predicts the joint(s) stay at their last
    observed (past-window) position for the whole future window. If a
    trained probe can't beat this, it hasn't learned any real motion
    signal -- just necessary context for judging the probe's ADE/FDE."""
    all_pred, all_target, all_mask = [], [], []
    for bi, batch in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        (xyz_cam, R_cam, xyz_world, R_world, tfs_in_cam, tfs, cam_ext, cam_int,
         img, lang_instruct, confs, extras, paths) = batch
        last_pos = xyz_world[:, 31][:, joint_idx, :]          # (B,J,3) last past frame
        pred = last_pos.unsqueeze(1).expand(-1, 32, -1, -1)         # (B,32,J,3)
        target = xyz_world[:, FUTURE_FRAMES][:, :, joint_idx, :]  # (B,32,J,3)
        conf_future = confs[:, FUTURE_FRAMES][:, :, joint_idx]        # (B,32,J)
        conf_anchor = confs[:, 31][:, joint_idx]                        # (B,J)
        mask = (conf_future > 0) & (conf_anchor.unsqueeze(1) > 0)       # (B,32,J)
        all_pred.append(pred)
        all_target.append(target)
        all_mask.append(mask)
    pred_stack = torch.cat(all_pred, dim=0)
    target_stack = torch.cat(all_target, dim=0)
    mask_stack = torch.cat(all_mask, dim=0)
    ade, fde, acc = ade_fde(pred_stack, target_stack, mask=mask_stack, thr=thr)
    return ade, fde, acc, pred_stack.shape[0]


def constant_velocity_baseline_ade_fde(loader, joint_idx, max_batches=None, thr=0.05):
    """Standard trajectory-forecasting baseline (used e.g. in Social-GAN,
    Trajectron++): estimate per-frame velocity from the last two OBSERVED
    frames (indices 30, 31) and linearly extrapolate it across the 32
    future steps. Stronger than the stay-put static baseline whenever the
    joint is actually moving at a roughly constant velocity at the moment
    the window ends -- a probe that can't beat THIS has learned nothing
    beyond "keep going the way you were already going"."""
    all_pred, all_target, all_mask = [], [], []
    for bi, batch in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        (xyz_cam, R_cam, xyz_world, R_world, tfs_in_cam, tfs, cam_ext, cam_int,
         img, lang_instruct, confs, extras, paths) = batch
        pos_30 = xyz_world[:, 30][:, joint_idx, :]            # (B,J,3)
        pos_31 = xyz_world[:, 31][:, joint_idx, :]            # (B,J,3)
        velocity = pos_31 - pos_30                            # (B,J,3), per-frame-step
        steps = torch.arange(1, 33, dtype=velocity.dtype, device=velocity.device)  # (32,)
        pred = pos_31.unsqueeze(1) + steps.view(1, 32, 1, 1) * velocity.unsqueeze(1)  # (B,32,J,3)
        target = xyz_world[:, FUTURE_FRAMES][:, :, joint_idx, :]  # (B,32,J,3)
        conf_future = confs[:, FUTURE_FRAMES][:, :, joint_idx]        # (B,32,J)
        conf_30 = confs[:, 30][:, joint_idx]                             # (B,J), velocity anchor
        conf_31 = confs[:, 31][:, joint_idx]                             # (B,J), velocity anchor
        valid_anchor = (conf_30 > 0) & (conf_31 > 0)                     # (B,J)
        mask = (conf_future > 0) & valid_anchor.unsqueeze(1)             # (B,32,J)
        all_pred.append(pred)
        all_target.append(target)
        all_mask.append(mask)
    pred_stack = torch.cat(all_pred, dim=0)
    target_stack = torch.cat(all_target, dim=0)
    mask_stack = torch.cat(all_mask, dim=0)
    ade, fde, acc = ade_fde(pred_stack, target_stack, mask=mask_stack, thr=thr)
    return ade, fde, acc, pred_stack.shape[0]


def describe(obj, name, depth=0):
    pad = "  " * depth
    if torch.is_tensor(obj):
        print(f"{pad}{name}: Tensor shape={tuple(obj.shape)} dtype={obj.dtype}", flush=True)
    elif isinstance(obj, dict):
        print(f"{pad}{name}: dict keys={list(obj.keys())}", flush=True)
        for k, v in obj.items():
            describe(v, f"[{k!r}]", depth + 1)
    elif isinstance(obj, (list, tuple)):
        print(f"{pad}{name}: {type(obj).__name__} len={len(obj)}", flush=True)
        for i, v in enumerate(obj):
            describe(v, f"[{i}]", depth + 1)
    else:
        print(f"{pad}{name}: {type(obj).__name__} = {str(obj)[:120]}", flush=True)


def run_probe(label, future, train_loader, test_loader, device, args, joint_idx):
    probe = TokenTrajectoryProbe(
        dim=rev.D_EMBED, hidden_dim=args.probe_hidden_dim,
        n_tokens=rev.T_PER_CLIP, n_joints=len(joint_idx),
        target_mode=args.target_mode,
    ).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=args.probe_lr)

    def run_epoch(loader, train, max_batches=None):
        probe.train(train)
        total_loss, n_samples = 0.0, 0
        for bi, batch in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
            samples = batch_to_samples(batch, device, joint_idx)
            pred_list, target_list, mask_list = [], [], []
            for s in samples:
                y_future = future(s)  # (1,16,256,1024), frozen -- no grad needed through the predictor itself
                pred = probe(y_future)[0]  # (32,2,3)
                if args.target_mode == "displacement":
                    target = s["target"] - s["last_pos"].unsqueeze(0)  # (32,2,3)
                else:
                    target = s["target"]  # (32,2,3), absolute xyz_world, no reference offset
                pred_list.append(pred)
                target_list.append(target)
                mask_list.append(s["valid_mask"])
            pred_stack = torch.stack(pred_list)    # (B,32,2,3)
            target_stack = torch.stack(target_list)
            mask_stack = torch.stack(mask_list)    # (B,32,2)
            # FIX 2026-11-01: masked MSE -- excludes EgoExo4D frames whose
            # target is extrapolated past real annotation coverage (see
            # ade_fde's docstring), so the probe isn't trained to chase a
            # fabricated "stayed still forever" target for a large share of
            # every window. No-op on real EgoDex data (mask always True).
            sq_err = ((pred_stack - target_stack) ** 2).sum(dim=-1)  # (B,32,2)
            denom = mask_stack.float().sum().clamp(min=1)
            loss = (sq_err * mask_stack.float()).sum() / denom
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total_loss += float(loss.item()) * len(samples)
            n_samples += len(samples)
        return total_loss / max(n_samples, 1)

    for epoch in range(args.probe_epochs):
        train_loss = run_epoch(train_loader, train=True, max_batches=args.max_train_batches)
        print(f"[{label}] epoch {epoch+1}/{args.probe_epochs} probe_train_mse={train_loss:.6f}", flush=True)

    probe.eval()
    all_pred, all_target, all_mask = [], [], []
    with torch.no_grad():
        for bi, batch in enumerate(test_loader):
            if args.max_test_batches and bi >= args.max_test_batches:
                break
            samples = batch_to_samples(batch, device, joint_idx)
            for s in samples:
                y_future = future(s)
                pred = probe(y_future)[0]
                if args.target_mode == "displacement":
                    pred_abs = s["last_pos"].unsqueeze(0) + pred  # reconstruct absolute position
                else:
                    pred_abs = pred  # already absolute, no reference offset to add back
                all_pred.append(pred_abs)
                all_target.append(s["target"])  # already absolute
                all_mask.append(s["valid_mask"])
    pred_stack = torch.stack(all_pred)
    target_stack = torch.stack(all_target)
    mask_stack = torch.stack(all_mask)
    ade, fde, acc = ade_fde(pred_stack.unsqueeze(0), target_stack.unsqueeze(0), mask=mask_stack.unsqueeze(0))
    # NOTE: ade_fde expects (B,T,J,3); stacking all test samples into one
    # pseudo-batch (unsqueeze(0)) and averaging over all of them at once
    # matches "mean over the whole test set" exactly as job-61's own
    # per-epoch test-set mean does (its batch-mean IS the test-set mean
    # whenever it evaluates in one pass), so these numbers are directly
    # comparable to job-61's ADE=0.0683/FDE=0.0733.
    print(f"[{label}] TEST n={len(all_pred)} ADE={ade:.6f} FDE={fde:.6f} acc@0.05={acc:.4f}", flush=True)
    result = {"label": label, "n_test": len(all_pred), "ADE": ade, "FDE": fde, "acc_at_0.05": acc}
    if args.horizons:
        # Horizon-specific breakdown (paper's "Effect of Rollout Horizon"
        # table): the probe already predicts the FULL 32-frame future
        # trajectory in one forward pass (n_tokens=T_PER_CLIP=16, each
        # decoded to 2 raw frames -- see TokenTrajectoryProbe.forward()), so
        # ADE@H/FDE@H for H<32 is just this same single-shot prediction
        # truncated to its first H frames, re-scored with the SAME ade_fde()
        # used for the full H=32 number above -- not a recursive rollout
        # (this architecture has no autoregressive feedback loop to roll
        # out; see README's C3 planning note for why a true short-window
        # recursive rollout would need brand-new checkpoints instead).
        horizon_results = {}
        for H in args.horizons:
            h_ade, h_fde, h_acc = ade_fde(
                pred_stack[:, :H].unsqueeze(0), target_stack[:, :H].unsqueeze(0),
                mask=mask_stack[:, :H].unsqueeze(0),
            )
            horizon_results[H] = {"ADE": h_ade, "FDE": h_fde, "acc_at_0.05": h_acc}
            print(f"[{label}] HORIZON H={H} ADE@{H}={h_ade:.6f} FDE@{H}={h_fde:.6f} acc@0.05={h_acc:.4f}", flush=True)
        result["horizons"] = horizon_results
    return result


def compute_predictor_latent_metrics(label, future, loader, device, max_batches=None):
    """FD/SL1/CD on the FROZEN predictor's raw latent forecast, with NO probe
    head involved at all -- unlike ADE/FDE/acc, which need a trained probe to
    decode the latent into xyz, these compare predict_future_latent()'s
    output directly against vjepa_target_feats, so they cost one no-grad
    forward pass per sample and require zero probe training epochs."""
    all_pred_latent, all_target_latent = [], []
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
            samples = batch_to_samples(batch, device, ALL_JOINT_IDX)  # joint subset is irrelevant: latents don't depend on it
            for s in samples:
                y_future = future(s)
                all_pred_latent.append(y_future)
                all_target_latent.append(s["target_latent"])
    fd, sl1, cd = latent_metrics(torch.cat(all_pred_latent, dim=0), torch.cat(all_target_latent, dim=0))
    print(f"[{label}] LATENT n={len(all_pred_latent)} FD={fd:.6f} SL1={sl1:.6f} CD={cd:.6f}", flush=True)
    return {"FD": fd, "SL1": sl1, "CD": cd}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inspect_batch_only", action="store_true")
    ap.add_argument("--baseline_only", action="store_true",
                     help="compute the static (stay-at-last-observed-position) baseline on the "
                          "test split and exit -- no checkpoint, no probe training, no GPU needed")
    ap.add_argument("--checkpoints", nargs="+", default=["job15_independent"],
                     help="one or more labels from CHECKPOINTS (or label=path)")
    ap.add_argument("--joint_subset", choices=["wrists", "all"], default="wrists",
                     help="'wrists' (default): the original 2-joint probe, cheaper but NOT "
                          "comparable to job-61's own reported ADE/FDE (computed over all 52 "
                          "joints, confirmed by reading thinker_train.py's call sites directly). "
                          "'all': reproduces job-61's evaluation scope for a genuine "
                          "apples-to-apples comparison.")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=4,
                     help="DataLoader worker count -- matches job-61's own NUM_WORKERS=4 for the "
                          "real EgoDex training recipe; only affects per-batch iteration speed, "
                          "not the one-time dataset/manifest construction inside "
                          "build_egodex_dataloaders() itself")
    ap.add_argument("--target_mode", choices=["displacement", "absolute"], default="displacement",
                     help="'displacement' (default): probe predicts displacement from the last "
                          "observed joint position -- the original, well-posed formulation (see "
                          "TokenTrajectoryProbe's docstring). 'absolute': probe regresses raw "
                          "xyz_world directly with NO reference-point offset, matching ThinkJEPA's "
                          "own ref_mode=\"none\" (the config their officially-reported "
                          "ADE=0.0683/FDE=0.0733 reference uses) exactly -- for a genuinely "
                          "apples-to-apples comparison against that number, since 'displacement' "
                          "mode is functionally closer to ThinkJEPA's own ref_mode=\"perhand\"/"
                          "\"avg\" (NOT what their reported reference number used).")
    ap.add_argument("--probe_epochs", type=int, default=10)
    ap.add_argument("--probe_lr", type=float, default=1e-3)
    ap.add_argument("--probe_hidden_dim", type=int, default=512)
    ap.add_argument("--max_train_batches", type=int, default=None, help="smoke-test cap")
    ap.add_argument("--max_test_batches", type=int, default=None, help="smoke-test cap")
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--horizons", type=int, nargs="+", default=None,
                     help="report ADE@H/FDE@H/acc@0.05@H for each H in this list, alongside the "
                          "usual full-H=32 numbers -- paper's 'Effect of Rollout Horizon' table. "
                          "Each H truncates the SAME single-shot 32-frame prediction/target to its "
                          "first H frames and re-scores with ade_fde(); no retraining, no "
                          "autoregressive rollout (see run_probe's own comment for why).")
    ap.add_argument("--latent_metrics_only", action="store_true",
                     help="compute FD/SL1/CD for --checkpoints and exit -- no probe training, no "
                          "ADE/FDE/acc@0.05. Cheap (one no-grad pass per checkpoint over the test "
                          "set): use this to get FD/SL1/CD for checkpoints whose ADE/FDE/acc probe "
                          "was already trained/reported separately, without re-paying for "
                          "--probe_epochs of training (see compute_predictor_latent_metrics's own "
                          "docstring for why these don't depend on the probe head at all).")
    ap.add_argument("--live_vlm", action="store_true",
                     help="recompute vlm_old/vlm_new per sample with the checkpoint's own LoRA-adapted "
                          "Qwen3-VL (as in its --lora_vlm --live_vlm training) instead of the bundle's "
                          "cached frozen-VLM arrays -- required for --lora_vlm checkpoints; see LiveVLM")
    ap.add_argument("--lora_vlm_r", type=int, default=32, help="--live_vlm: the checkpoint's LoRA rank")
    ap.add_argument("--lora_vlm_alpha", type=int, default=64, help="--live_vlm: the checkpoint's LoRA alpha")
    ap.add_argument("--qwen_res", type=int, default=256, help="--live_vlm: as in training")
    ap.add_argument("--check_live_vs_cache", type=int, default=4,
                     help="--live_vlm: first compare the frozen VLM's live vlm_old with the bundle's "
                          "cached one on this many test samples (0 to skip)")
    ap.add_argument("--live_prompt", default=None,
                     help="--live_vlm: prompt override; default each npz's own prompt_full")
    args = ap.parse_args()
    joint_idx = ALL_JOINT_IDX if args.joint_subset == "all" else WRIST_JOINT_IDX
    print(f"[INFO] joint_subset={args.joint_subset} ({len(joint_idx)} joints)", flush=True)

    train_loader, test_loader = build_dataloaders(args)
    print(f"[INFO] train_loader batches~{len(train_loader)} test_loader batches~{len(test_loader)}", flush=True)

    if args.baseline_only:
        ade, fde, acc, n = static_baseline_ade_fde(test_loader, joint_idx, max_batches=args.max_test_batches)
        print(f"[STATIC_BASELINE] n={n} ADE={ade:.6f} FDE={fde:.6f} acc@0.05={acc:.4f}", flush=True)
        cv_ade, cv_fde, cv_acc, cv_n = constant_velocity_baseline_ade_fde(test_loader, joint_idx, max_batches=args.max_test_batches)
        print(f"[CONSTANT_VELOCITY_BASELINE] n={cv_n} ADE={cv_ade:.6f} FDE={cv_fde:.6f} acc@0.05={cv_acc:.4f}", flush=True)
        print("[DONE] baseline_only -- stopping here", flush=True)
        return

    ds = train_loader.dataset
    for attr in ("query_tfs", "joint_names", "tfs_names", "query_joint_names", "camera_mode"):
        if hasattr(ds, attr):
            print(f"[INFO] dataset.{attr} = {getattr(ds, attr)}", flush=True)
    print(f"[INFO] WRISTS constant = {WRISTS}", flush=True)

    batch = next(iter(train_loader))
    print("[INFO] first train batch structure:", flush=True)
    describe(batch, "batch")

    if args.inspect_batch_only:
        print("[DONE] inspect_batch_only -- stopping here", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    live = None
    if args.live_vlm:
        live = LiveVLM(device, args.lora_vlm_r, args.lora_vlm_alpha, args.qwen_res, args.live_prompt)
        if args.check_live_vs_cache:
            check_live_against_cache(live, test_loader, args.check_live_vs_cache)

    if args.latent_metrics_only:
        results = []
        for label in args.checkpoints:
            predictor = load_frozen_predictor(label, device, live)
            future = FutureLatents(predictor, device, live)
            latent_result = compute_predictor_latent_metrics(label, future, test_loader, device,
                                                               max_batches=args.max_test_batches)
            del future
            results.append({"label": label, **latent_result})
            del predictor
            if device.type == "cuda":
                torch.cuda.empty_cache()
        print("[SUMMARY]", flush=True)
        for r in results:
            print(f"  {r['label']}: FD={r['FD']:.6f} SL1={r['SL1']:.6f} CD={r['CD']:.6f}", flush=True)
        if args.out_json:
            with open(args.out_json, "w") as f:
                json.dump(results, f, indent=2)
        print("[DONE] latent_metrics_only -- stopping here", flush=True)
        return

    results = []
    for label in args.checkpoints:
        predictor = load_frozen_predictor(label, device, live)
        future = FutureLatents(predictor, device, live)
        # FD/SL1/CD first -- no probe training needed, just a no-grad pass of
        # the frozen predictor over the test set (see the function's own
        # docstring). Computed before run_probe so a result is available even
        # if probe training is later skipped/fails for this checkpoint.
        latent_result = compute_predictor_latent_metrics(label, future, test_loader, device,
                                                           max_batches=args.max_test_batches)
        probe_result = run_probe(label, future, train_loader, test_loader, device, args, joint_idx)
        if live is not None:
            probe_result["guidance"] = f"live LoRA VLM, answer_mode={live.answer_mode}"
        del future
        results.append({**probe_result, **latent_result})
        del predictor
        if device.type == "cuda":
            torch.cuda.empty_cache()

    base_ade, base_fde, base_acc, base_n = static_baseline_ade_fde(test_loader, joint_idx, max_batches=args.max_test_batches)
    cv_ade, cv_fde, cv_acc, cv_n = constant_velocity_baseline_ade_fde(test_loader, joint_idx, max_batches=args.max_test_batches)

    print("[SUMMARY]", flush=True)
    for r in results:
        print(f"  {r['label']}: ADE={r['ADE']:.6f} FDE={r['FDE']:.6f} acc@0.05={r['acc_at_0.05']:.4f} "
              f"FD={r['FD']:.6f} SL1={r['SL1']:.6f} CD={r['CD']:.6f} n={r['n_test']}", flush=True)
    print(f"  static_baseline (stay-put, must-beat bar): ADE={base_ade:.6f} FDE={base_fde:.6f} "
          f"acc@0.05={base_acc:.4f} n={base_n}", flush=True)
    print(f"  constant_velocity_baseline (linear extrapolation, must-beat bar): ADE={cv_ade:.6f} FDE={cv_fde:.6f} "
          f"acc@0.05={cv_acc:.4f} n={cv_n}", flush=True)
    print("  job61_thinkjepa_official_recipe (reference): ADE=0.068294 FDE=0.073280", flush=True)
    # FD/SL1/CD are not in job61's own reference line above -- those are latent-space
    # metrics (compute_predicted_latent_metrics in thinker_train.py) that ThinkJEPA
    # reports for the FORWARD prediction task (predicted vs. target VJEPA latent) at
    # training time, not alongside their own EgoDex ADE/FDE reference number, so there
    # is no equivalent reference value to print here -- only our own checkpoints' rows.

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
    print("[DONE]", flush=True)


if __name__ == "__main__":
    main()
