"""Full-scale VLM-guides-JEPA training: does conditioning on real VLM
guidance (vlm_old/vlm_new from extract_vlm_guidance_paired.py) actually
improve V-JEPA2's own self-supervised future-latent prediction, compared to
a no-guidance control with the identical predictor otherwise?

This experiment has never been run before at scale. The only prior script,
vans_qa/demo/train_latent_world_model.py, is demo-scoped in three ways that
block reuse as-is (hence a new file, not an edit -- this project's
established convention when the data/design changes underneath a script):

1. Wrong cache schema/shapes. The demo reads TWO separate cache dirs
   (vjepa_cache/{pid}.npz with in_feats/out_feats, vlm_guidance_cache/
   {pid}_*.npz with vlm_old/vlm_new) with hardcoded T_PER_CLIP=64,
   P_PATCHES=128. extract_vlm_guidance_paired.py's real output is ONE merged
   npz per pid (vlm_guidance_cache_paired/{pid}.npz) and the real encoded
   shape is (16, 256, 1024), not (64, 128, 1024) -- confirmed 2026-09-06 by
   inspecting an actual extracted file on the cluster.
2. No no-guidance control. The demo always sets use_vlm_merge=True, so it
   can only report "loss with guidance" -- never "loss without", which is
   the actual comparison this question needs.
3. film mode. The demo hardcodes vlm_cond_mode="film". The sibling forward-
   direction experiment (vans_qa/full_scale/train_qa_full.py's
   LayerWiseJEPAInjector) diagnosed FiLM as architecturally bandwidth-
   limited there (gate_lr_multiplier=10 only moved gates to ~0.01 magnitude,
   val_acc gain within noise -- see job-11/README). CortexGuidedVideoPredictor
   is a separate, unmodified ThinkJEPA implementation -- its own film/adaln
   path does NOT share that specific double-zero-init bug (only
   guidance_layer_scale is zero-init; guidance_fusion_mlps keeps its default
   init, confirmed by reading cache_train/thinker_predictor.py directly) --
   but the same architectural argument (a single global scale/shift per
   layer vs. per-token cross-attention) still favors crossattn as the
   stronger prior, and this run should stay consistent with the other
   direction's now-established preference. So --guidance defaults the
   "with guidance" condition to crossattn, not film.

Reuses, via import, the exact tested building blocks from
cache_train.thinker_train / cache_train.thinker_predictor (unmodified):
  - CortexGuidedVideoPredictor
  - compute_predicted_latent_metrics
  - flatten_temporal_patch_tokens / build_temporal_patch_indices /
    repeat_indices_for_batch
  - build_thinkjepa_guidance_inputs

Train/val/test membership is inherited from --qa_split (qa_split_full.json)
by pid, rather than a fresh random split of whatever cache files happen to
exist -- so results are reported on the same held-out pids the forward
(JEPA->VLM QA) direction's eval already uses, keeping the two directions'
"test set" comparable for the eventual warm-start-coupling ablation.

Data: extract_vlm_guidance_paired.py -> vlm_guidance_cache_paired/{pid}.npz
      (vjepa_input_feats, vjepa_target_feats, vlm_old, vlm_new, pid, ...)
"""
import argparse
import collections
import glob
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

# Needed for --live_vlm's `from common.live_vlm_guidance import ...` /
# `from common.lora import ...` (deferred imports inside main()) -- this
# script never previously imported anything from the project's own common/
# package, only from cache_train.*, so repo root was never added to
# sys.path (confirmed by a real run: "ModuleNotFoundError: No module named
# 'common'" the first time --live_vlm hit that import). Script's own
# directory is vans_qa/full_scale/, so repo root is 2 levels up.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

BASE = os.environ.get("VANS_ROOT", "/data")
WORK_BASE = os.environ.get("VANS_WORK_ROOT", "/data/vans_work")
THINKJEPA_ROOT = os.environ.get("THINKJEPA_ROOT", "/home/jovyan/ThinkJEPA")
for _p in (THINKJEPA_ROOT, os.path.join(THINKJEPA_ROOT, "cache_train"), os.path.join(THINKJEPA_ROOT, "vjepa2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cache_train.thinker_train import (  # noqa: E402
    compute_predicted_latent_metrics,
    flatten_temporal_patch_tokens,
    build_temporal_patch_indices,
    repeat_indices_for_batch,
    build_thinkjepa_guidance_inputs,
)
from cache_train.thinker_predictor import CortexGuidedVideoPredictor  # noqa: E402

# Real shapes of extract_vlm_guidance_paired.py's output, confirmed against
# an actual extracted file on 2026-09-06 -- NOT the demo script's (64, 128)
# guess, which was carried over from a different/older extraction path.
T_PER_CLIP = 16       # vjepa_input_feats/vjepa_target_feats temporal tokens per clip
P_PATCHES = 256       # spatial patch tokens per temporal position
D_EMBED = 1024        # vjepa embed dim
VLM_OLD_DIM = 2048    # Qwen3-VL-2B-Thinking hidden size
VLM_NEW_DIM = 2048

GUIDANCE_ARGS = SimpleNamespace(
    thinkjepa_use_vlm_merge=True,
    thinkjepa_use_cache_ext=True,
    thinkjepa_vlm_source="both",
    thinkjepa_vlm_layer_selector="last",
)


def load_qa_split_membership(qa_split_path):
    """pid -> 'train'/'val'/'test', inherited from the forward direction's split."""
    split = json.load(open(qa_split_path))
    membership = {}
    for part_name, items in split.items():
        for item in items:
            membership[item["pid"]] = part_name
    return membership


def list_cached_pids(cache_dir):
    return sorted(
        os.path.splitext(os.path.basename(p))[0]
        for p in glob.glob(os.path.join(cache_dir, "*.npz"))
        if not os.path.basename(p).startswith(".")
    )


def load_pair(cache_dir, pid, device):
    from common.file_timeout import np_load_with_timeout

    d = np_load_with_timeout(os.path.join(cache_dir, f"{pid}.npz"))
    in_feats = torch.from_numpy(d["vjepa_input_feats"].astype(np.float32)).unsqueeze(0).to(device)   # (1,16,256,1024)
    out_feats = torch.from_numpy(d["vjepa_target_feats"].astype(np.float32)).unsqueeze(0).to(device)  # (1,16,256,1024)
    extras = {
        # [L,S,D], single-sample (no batch axis) -- CortexGuidedVideoPredictor's
        # _normalize_guidance_stream unsqueezes this to [1,L,S,D] itself and
        # maps its own depth onto our L=8 cached layers internally
        # (_project_guidance_layer / _mapped_level_index), so no manual layer
        # selection is needed here despite GUIDANCE_ARGS.thinkjepa_vlm_layer_selector
        # (that flag affects reasoning-token filtering, not layer choice --
        # confirmed by reading apply_guidance_policy/build_thinkjepa_guidance_inputs).
        "vlm_old": torch.from_numpy(d["vlm_old"].astype(np.float32)).to(device),
        "vlm_new": torch.from_numpy(d["vlm_new"].astype(np.float32)).to(device),
    }
    return in_feats, out_feats, extras


EGO4D_REVERSE_GUIDED_ROOT = os.environ.get("EGO4D_REVERSE_GUIDED_ROOT", "/data/vans_work_ego4d_reverse_guided")


def load_pair_live(cache_dir, pid, device, qwen_model, qwen_processor, qwen_saved, qwen_args, prepared=None):
    """--live_vlm variant of load_pair: vjepa_input_feats/vjepa_target_feats
    still come from the cache (V-JEPA2's encoder is frozen and deterministic
    given the input frames, so caching it is still exactly correct -- the
    user's own "only JEPA's encoder stays frozen" scope does not touch this
    side). vlm_old/vlm_new, instead of being read from the cache's own frozen
    arrays, are recomputed LIVE by re-running Qwen3-VL's teacher-forced
    inference on this pid's actual (in_clip, question, correct_caption).
    Returns the same (in_feats, out_feats, extras) shape as load_pair, so
    forward_step needs no changes -- only vlm_old/vlm_new now carry gradients
    back into qwen_model's LoRA parameters.

    Two source schemas share this cache_dir (qa_split_full_merged_ego4d.json
    merges both in) and need different decode paths:
      - EgoDex (extract_vlm_guidance_paired.py's own npz): has in_clip_relpath,
        a pre-cut small clip (always kept on disk) -- decode_clip_with_timeout
        uniformly resamples NUM_PAST_FRAMES frames across the whole file.
      - Ego4D narration/goalstep (extract_ego4d_reverse_guided.py's npz, pid
        prefix "ego4d_shortaxis_"): no in_clip_relpath at all -- it references
        a FULL-LENGTH raw egocentric video by video_uid, with the exact
        frame timestamps it used (past_frame_times_seconds) stored instead
        (confirmed by reading the npz's own keys: schema_name
        'ego4d_reverse_guided_v1', fields video_uid/annotation_source/
        past_frame_times_seconds, no in_clip_relpath) -- a straight
        d['in_clip_relpath'] lookup KeyErrors on every one of these (first
        caught in job-165's own run: 3411 reverse items silently skipped).

    For the Ego4D branch, the raw video is checked on disk before decoding
    live: extract_ego4d_reverse_guided.py downloads each raw video only
    long enough to extract its frozen vlm_old/vlm_new once, then the
    multi-GB file is not kept around -- confirmed directly: raw_videos_
    goalstep/v2/full_scale has ZERO .mp4 files, raw_videos_narration has
    only 126 (vs. several hundred-plus unique video_uids actually needed),
    so a bare "assume it's there" re-decode would just trade one silent-skip
    bug for another. When present, decode_frames_at_timestamps re-decodes
    the SAME frames (re-deriving seconds->index the same way extract_ego4d_
    longaxis.py's own _extract_window_worker did) and the item still gets a
    live, gradient-carrying vlm_old/vlm_new like every EgoDex item. When
    absent, this falls back to the npz's own frozen vlm_old/vlm_new (no
    re-download attempted -- that's a separate, costly follow-up, not a
    per-item fallback's job) -- the item still trains the predictor/bridge
    normally on real data instead of being skipped outright; it just
    contributes no VLM-LoRA gradient via the reverse path for that pid,
    same as this project's pre---live_vlm behavior.

    prepared: prepare_pair_live(cache_dir, pid)'s result, if it was already
    computed ahead of time."""
    from common.live_vlm_guidance import infer_qwen_teacher_forced_live

    p = prepare_pair_live(cache_dir, pid) if prepared is None else prepared
    # p["answer_mode"] (set by the caller from --rev_caption_mode): see infer_qwen_teacher_forced_live
    answer_mode = p.get("answer_mode", "text")
    in_feats = torch.from_numpy(p["in_feats"]).unsqueeze(0).to(device)
    out_feats = torch.from_numpy(p["out_feats"]).unsqueeze(0).to(device)
    if "vlm_old" in p:
        # frozen fallback: its vlm_new was computed from the TRUE caption
        if answer_mode in ("distractor", "generate"):
            raise RuntimeError(f"answer_mode={answer_mode} needs the past clip, which is not on disk")
        extras = {"vlm_old": torch.from_numpy(p["vlm_old"]).to(device),
                  "vlm_new": None if answer_mode == "none" else torch.from_numpy(p["vlm_new"]).to(device)}
        return in_feats, out_feats, extras
    vlm_old, vlm_new = infer_qwen_teacher_forced_live(
        qwen_args, qwen_model, qwen_processor, qwen_saved, device,
        p["past_frames"], p["past_times"], p["in_fps"], p["question"], p["correct_caption"],
        answer_mode="text" if answer_mode == "distractor" else answer_mode,
        gen_max_new_tokens=p.get("gen_max_new_tokens", 32),
    )
    return in_feats, out_feats, {"vlm_old": vlm_old.float(),
                                 "vlm_new": None if answer_mode == "none" else vlm_new.float()}


def prepare_pair_live(cache_dir, pid):
    """The disk and video-decode half of load_pair_live (see there): no GPU and
    no VLM, so it can run in a background thread ahead of time."""
    from cache_train.rebuild_causal_cache import NUM_PAST_FRAMES
    from common.live_vlm_guidance import decode_clip_with_timeout, decode_frames_at_timestamps

    from common.file_timeout import LazyNpz

    # Only the arrays used below; vlm_old/vlm_new (~40 MB of a ~54 MB file) are read
    # only in the frozen fallback, and past_imgs/target_imgs never.
    d = LazyNpz(os.path.join(cache_dir, f"{pid}.npz"), prefetch=LIVE_PAIR_KEYS)
    feats = {"in_feats": d["vjepa_input_feats"].astype(np.float32),
             "out_feats": d["vjepa_target_feats"].astype(np.float32)}

    question = str(d["question"])
    correct_caption = str(d["correct_caption"])
    video_path = None
    clip_meta = None
    if "in_clip_relpath" in d:
        in_clip_relpath = str(d["in_clip_relpath"])
        video_path = in_clip_relpath if os.path.exists(in_clip_relpath) else None
    elif "past_clip_path" in d:
        # Ego4D expansion (extract_ego4d_expansion_feats.py): its own past clip,
        # no frozen vlm_old/vlm_new to fall back on
        clip_mp4 = str(d["past_clip_path"])
        with open(clip_mp4[:-len(".mp4")] + ".json") as f:
            clip_meta = json.load(f)
        video_path = clip_mp4
    else:
        video_uid = str(d["video_uid"])
        annotation_source = str(d["annotation_source"])
        # Past-window clip cut by fetch_ego4d_past_clips.py (its .json is
        # written last, so it marks a complete clip); full video as fallback.
        clip_base = os.path.join(EGO4D_REVERSE_GUIDED_ROOT, "past_clips", annotation_source, pid)
        candidate = os.path.join(EGO4D_REVERSE_GUIDED_ROOT, f"raw_videos_{annotation_source}",
                                  "v2", "full_scale", f"{video_uid}.mp4")
        if os.path.exists(clip_base + ".json"):
            with open(clip_base + ".json") as f:
                clip_meta = json.load(f)
            video_path = clip_base + ".mp4"
        elif os.path.exists(candidate):
            video_path = candidate

    if video_path is None:
        # Raw source video not on disk (expected for most Ego4D items, see
        # docstring) -- fall back to this pid's own frozen vlm_old/vlm_new,
        # same arrays load_pair (the non-live path) returns.
        return {**feats, "vlm_old": d["vlm_old"].astype(np.float32), "vlm_new": d["vlm_new"].astype(np.float32)}

    if "in_clip_relpath" in d:
        past_frames, past_times, in_fps = decode_clip_with_timeout(video_path, NUM_PAST_FRAMES)
    else:
        past_times_target = d["past_frame_times_seconds"].astype(np.float64)
        if clip_meta is None:
            past_frames, past_times, source_fps = decode_frames_at_timestamps(video_path, past_times_target)
        else:
            # Same source frame the full video would give (round(t * fps)),
            # re-expressed as an exact clip frame index: the cached times sit
            # on half-frame boundaries, so shifting the float times instead
            # can flip the rounding to a neighbouring frame.
            fps_src = float(clip_meta["source_fps"])
            clip_idx = np.round(past_times_target * fps_src) - clip_meta["start_idx"]
            past_frames, _, source_fps = decode_frames_at_timestamps(video_path, clip_idx / fps_src)
            # The clip's own timestamps start half a frame in (it is cut from
            # half a frame before start_idx), so hand Qwen the cached source
            # times -- the exact times the original extraction used.
            past_times = past_times_target
        span = max(1e-6, float(past_times[-1] - past_times[0]))
        in_fps = max(1.0, (len(past_times) - 1) / span)  # same fallback extract_ego4d_reverse_guided.py itself uses
    return {**feats, "past_frames": past_frames, "past_times": past_times, "in_fps": in_fps,
            "question": question, "correct_caption": correct_caption}


def build_predictor(device, guidance):
    total_frames = 2 * T_PER_CLIP
    use_guidance = guidance != "none"
    predictor = CortexGuidedVideoPredictor(
        img_size=(P_PATCHES, 1),
        patch_size=1,
        num_frames=total_frames,
        tubelet_size=1,
        embed_dim=D_EMBED,
        predictor_embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        drop_rate=0.1,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        init_std=0.02,
        uniform_power=False,
        use_mask_tokens=True,
        num_mask_tokens=2,
        zero_init_mask_tokens=True,
        use_silu=False,
        wide_silu=True,
        use_activation_checkpointing=False,
        return_all_tokens=False,
        chop_last_n_tokens=0,
        use_rope=True,
        use_vlm_merge=use_guidance,
        vlm_cond_mode=guidance if use_guidance else "film",
        vlm_old_dim=VLM_OLD_DIM,
        vlm_new_dim=VLM_NEW_DIM,
    ).to(device)
    return predictor


def forward_step(predictor, in_feats, out_feats, extras, guidance, device):
    B = in_feats.shape[0]
    feats_total = torch.cat([in_feats, out_feats], dim=1)  # (B, 32, P, D)
    x_seq = flatten_temporal_patch_tokens(feats_total)      # (B, 32*P, D)

    idx_ctx_1d = build_temporal_patch_indices(P_PATCHES, 0, T_PER_CLIP)
    idx_tgt_1d = build_temporal_patch_indices(P_PATCHES, T_PER_CLIP, 2 * T_PER_CLIP)
    masks_x = repeat_indices_for_batch(idx_ctx_1d.long(), B, device=x_seq.device)
    masks_y = repeat_indices_for_batch(idx_tgt_1d.long(), B, device=x_seq.device)

    x_ctxt = x_seq.gather(dim=1, index=masks_x.unsqueeze(-1).expand(-1, -1, D_EMBED))
    ext = build_thinkjepa_guidance_inputs(extras=extras, args=GUIDANCE_ARGS, device=device) if guidance != "none" else None

    y_future_seq = predictor(x_ctxt, masks_x, masks_y, ext=ext)  # (B, T_tgt*P, D)
    y_future = y_future_seq.view(B, T_PER_CLIP, P_PATCHES, D_EMBED)

    metrics = compute_predicted_latent_metrics(y_future, out_feats)
    return metrics


# prepare_pair_live's arrays, read in one open (not every pid has every key)
LIVE_PAIR_KEYS = ("vjepa_input_feats", "vjepa_target_feats", "question", "correct_caption", "in_clip_relpath",
                  "past_clip_path", "video_uid", "annotation_source", "past_frame_times_seconds")
# The only arrays of a reverse-cache file load_past_only may read: the past clip's
# features, the question, the past clip's path and (frozen fallback only) vlm_old, the
# frozen VLM's states for past frames + question. Never the target clip or the caption.
PAST_ONLY_KEYS = ("vjepa_input_feats", "question", "in_clip_relpath", "vlm_old")


def load_past_only(cache_dir, pid, live=False):
    """The predictor's inputs for pid, from the reverse cache, using ONLY the past.
    Returns numpy arrays/strings (no device work), so it can run in a background thread.

    live=False: {vjepa_input_feats, vlm_old} -- vlm_old as cached, from the frozen VLM.
    live=True (--live_vlm runs): {vjepa_input_feats, past_frames, past_times, in_fps,
      question} -- the past clip decoded exactly as prepare_pair_live does, for
      past_vlm_old() to run through the current (LoRA) VLM: the same guidance the
      predictor gets in reverse training under --rev_caption_mode none. Falls back to the
      cached vlm_old when the clip is not on disk (then "vlm_old" is in the result)."""
    from cache_train.rebuild_causal_cache import NUM_PAST_FRAMES
    from common.file_timeout import LazyNpz
    from common.live_vlm_guidance import decode_clip_with_timeout

    d = LazyNpz(os.path.join(cache_dir, f"{pid}.npz"), prefetch=PAST_ONLY_KEYS[:3])
    out = {"vjepa_input_feats": d["vjepa_input_feats"].astype(np.float32)}
    clip = str(d["in_clip_relpath"]) if "in_clip_relpath" in d else None
    if live and clip is not None and os.path.exists(clip):
        past_frames, past_times, in_fps = decode_clip_with_timeout(clip, NUM_PAST_FRAMES)
        out.update(past_frames=past_frames, past_times=past_times, in_fps=in_fps, question=str(d["question"]))
    else:
        out["vlm_old"] = d["vlm_old"].astype(np.float32)
    return out


def past_vlm_old(past, device, qwen_model=None, qwen_processor=None, qwen_saved=None, qwen_args=None):
    """vlm_old for load_past_only()'s output: the cached array, or computed live through
    qwen_model with no caption (answer_mode none). Carries gradients into the LoRA unless
    the caller runs it under torch.no_grad(). The injection hooks must not be set."""
    if "vlm_old" in past:
        return torch.from_numpy(past["vlm_old"]).to(device)
    from common.live_vlm_guidance import infer_qwen_teacher_forced_live

    vlm_old, _ = infer_qwen_teacher_forced_live(
        qwen_args, qwen_model, qwen_processor, qwen_saved, device,
        past["past_frames"], past["past_times"], past["in_fps"], past["question"], "", answer_mode="none")
    return vlm_old.float()


def predict_future(predictor, in_feats_np, vlm_old, device):
    """Predict the next clip's V-JEPA features from the past clip's features
    (load_past_only()["vjepa_input_feats"]) and past_vlm_old()'s output:
    (1, T_PER_CLIP, P_PATCHES, D_EMBED). The guidance gets vlm_new=None, as in
    --rev_caption_mode none. The target half of the token sequence is zeros: only the
    context indices (the past clip) are gathered, exactly as forward_step does."""
    in_feats = torch.from_numpy(in_feats_np).unsqueeze(0).to(device)
    B = in_feats.shape[0]
    x_seq = flatten_temporal_patch_tokens(torch.cat([in_feats, torch.zeros_like(in_feats)], dim=1))
    idx_ctx_1d = build_temporal_patch_indices(P_PATCHES, 0, T_PER_CLIP)
    idx_tgt_1d = build_temporal_patch_indices(P_PATCHES, T_PER_CLIP, 2 * T_PER_CLIP)
    masks_x = repeat_indices_for_batch(idx_ctx_1d.long(), B, device=x_seq.device)
    masks_y = repeat_indices_for_batch(idx_tgt_1d.long(), B, device=x_seq.device)
    x_ctxt = x_seq.gather(dim=1, index=masks_x.unsqueeze(-1).expand(-1, -1, D_EMBED))
    extras = {"vlm_old": vlm_old, "vlm_new": None}
    ext = build_thinkjepa_guidance_inputs(extras=extras, args=GUIDANCE_ARGS, device=device)
    return predictor(x_ctxt, masks_x, masks_y, ext=ext).view(B, T_PER_CLIP, P_PATCHES, D_EMBED)


def prefetched(fn, items, depth=2):
    """Yields (item, future of fn(item)) in order, keeping `depth` items ahead
    running in background threads."""
    with ThreadPoolExecutor(depth) as ex:
        ahead = collections.deque()
        for item in items:
            ahead.append((item, ex.submit(fn, item)))
            if len(ahead) > depth:
                yield ahead.popleft()
        while ahead:
            yield ahead.popleft()


def evaluate(predictor, get_pair, pids, guidance, device, max_items=None, prepare=None):
    # prepare (optional): pid -> data that can be loaded ahead in a background
    # thread; get_pair is then called as get_pair(pid, prepared).
    # get_pair is normally a pid -> (in_feats, out_feats, extras) callable
    # (this script's own main() passes one, dispatching to load_pair or
    # load_pair_live depending on --live_vlm). A bare cache_dir string is
    # also accepted and wrapped into the plain load_pair closure --
    # train_joint_coupled.py (the unmodified, un-normalized baseline
    # train_joint_coupled_normalized.py is compared against) still calls
    # this with a cache_dir directly and is deliberately never touched.
    if isinstance(get_pair, str):
        cache_dir = get_pair
        get_pair = lambda pid: load_pair(cache_dir, pid, device)  # noqa: E731
    predictor.eval()
    totals = {"pred_loss": 0.0, "pred_latent_dist": 0.0, "pred_latent_cosine_distance": 0.0}
    n = 0
    use_pids = pids[:max_items] if max_items else pids
    with torch.no_grad():
        ahead = prefetched(prepare, use_pids) if prepare else ((pid, None) for pid in use_pids)
        for pid, future in ahead:
            # Skip an item that fails, as training does: a slow decode times out
            # (killed job-195's step-2000 val) and is retried once; any other error
            # (job-206: Qwen's rope index hit a mask/token length mismatch) is not.
            m = None
            for attempt in range(2):
                try:
                    if future is not None and attempt == 0:
                        in_feats, out_feats, extras = get_pair(pid, future.result())
                    else:
                        in_feats, out_feats, extras = get_pair(pid)
                    m = forward_step(predictor, in_feats, out_feats, extras, guidance, device)
                    break
                except TimeoutError as e:
                    print(f"[WARN] rev eval {'retry' if attempt == 0 else 'skip'} {pid}: {e}", flush=True)
                except Exception as e:
                    print(f"[WARN] rev eval skip {pid}: {type(e).__name__}: {e}", flush=True)
                    break
            if m is None:
                continue
            for k in totals:
                totals[k] += float(m[k].item())
            n += 1
    predictor.train()
    if use_pids and n < 0.8 * len(use_pids):
        raise RuntimeError(f"reverse eval decoded only {n}/{len(use_pids)} items")
    return {k: v / max(n, 1) for k, v in totals.items()}, n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache_dir", default=os.path.join(WORK_BASE, "vlm_guidance_cache_paired"))
    ap.add_argument("--qa_split", default=os.path.join(BASE, "raw_data/qa_split_full.json"),
                     help="only used to inherit train/val/test membership by pid")
    ap.add_argument("--guidance", choices=["crossattn", "film", "adaln", "none"], required=True,
                     help="'none' is the no-guidance control -- identical predictor, use_vlm_merge=False")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val_every_steps", type=int, default=500)
    ap.add_argument("--save_every_steps", type=int, default=1000)
    ap.add_argument("--max_val_items", type=int, default=200, help="cap for periodic in-training eval")
    ap.add_argument("--max_train_items", type=int, default=None, help="smoke-test cap on the train split")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default=os.path.join(BASE, "raw_data/latent_world_model_runs"))
    ap.add_argument("--warmstart_alignment", default=None,
                     help="path to a fit_warmstart_alignment.py output .pt file -- if given (and "
                          "--guidance != none), initializes guidance_old_adapter/guidance_new_adapter "
                          "from the fitted VLM->JEPA alignment (composed through CortexGuidedVideoPredictor's "
                          "own context_adapter) instead of random init.")
    ap.add_argument("--live_vlm", action="store_true",
                     help="FULL-STACK FINE-TUNING (2026-11-07/08): instead of reading this pid's "
                          "vlm_old/vlm_new from the (frozen, pre-extracted) cache, load Qwen3-VL live, "
                          "LoRA-wrap it (common/lora.py), and recompute vlm_old/vlm_new via a "
                          "gradient-carrying teacher-forced forward pass on this pid's actual "
                          "(in_clip, question, correct_caption) every time -- so the predictor's "
                          "pred_loss gradient reaches the VLM's own LoRA params too, not just the "
                          "predictor. V-JEPA2's encoder output (in_feats/out_feats) still comes from "
                          "the cache unchanged -- that encoder stays frozen regardless (see "
                          "load_pair_live's docstring).")
    ap.add_argument("--pretrained", default="Qwen/Qwen3-VL-2B-Thinking", help="only used with --live_vlm")
    ap.add_argument("--qwen_revision", default="main", help="only used with --live_vlm")
    ap.add_argument("--qwen_checkpoint_sha", default="", help="only used with --live_vlm")
    ap.add_argument("--qwen_res", type=int, default=256, help="only used with --live_vlm")
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 4, 8, 12, 16, 20, 24, 27],
                     help="which Qwen3-VL decoder layers to hook for vlm_old/vlm_new -- only used with "
                          "--live_vlm; MUST match whatever extract_vlm_guidance_paired.py used to build "
                          "the cache this run inherits its train/val/test pid split from, since "
                          "guidance_old_adapter/guidance_new_adapter's expected layer count (L) is fixed "
                          "at predictor-construction time by the cache's OWN L (see load_pair's comment).")
    ap.add_argument("--lora_vlm_r", type=int, default=8, help="only used with --live_vlm")
    ap.add_argument("--lora_vlm_alpha", type=float, default=16.0, help="only used with --live_vlm")
    ap.add_argument("--lora_vlm_dropout", type=float, default=0.0, help="only used with --live_vlm")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = os.path.join(args.out_dir, args.guidance)
    os.makedirs(run_dir, exist_ok=True)

    membership = load_qa_split_membership(args.qa_split)
    cached_pids = list_cached_pids(args.cache_dir)
    print(f"[INFO] {len(cached_pids)} cached pairs in {args.cache_dir}", flush=True)

    by_split = {"train": [], "val": [], "test": []}
    n_unmatched = 0
    for pid in cached_pids:
        part = membership.get(pid)
        if part in by_split:
            by_split[part].append(pid)
        else:
            n_unmatched += 1
    if n_unmatched:
        print(f"[WARN] {n_unmatched} cached pids not found in {args.qa_split}, skipped", flush=True)

    rng = random.Random(args.seed)
    for part in by_split.values():
        rng.shuffle(part)
    train_ids, val_ids, test_ids = by_split["train"], by_split["val"], by_split["test"]
    if args.max_train_items:
        train_ids = train_ids[: args.max_train_items]
    print(f"[INFO] split: train={len(train_ids)} val={len(val_ids)} test={len(test_ids)}", flush=True)
    if len(train_ids) < 5:
        raise RuntimeError("too few cached train pairs -- run extract_vlm_guidance_paired.py first")

    predictor = build_predictor(device, args.guidance)
    n_params = sum(p.numel() for p in predictor.parameters())
    print(f"[INFO] guidance={args.guidance} predictor params: {n_params:,}", flush=True)

    vlm_lora_params = []
    if args.live_vlm:
        from common.live_vlm_guidance import load_qwen_with_lora
        qwen_model, qwen_processor, qwen_saved, _qwen_sha, _wrapped = load_qwen_with_lora(
            args, device, lora_r=args.lora_vlm_r, lora_alpha=args.lora_vlm_alpha, lora_dropout=args.lora_vlm_dropout,
        )
        vlm_lora_params = [p for p in qwen_model.parameters() if p.requires_grad]

        def get_pair(pid):
            return load_pair_live(args.cache_dir, pid, device, qwen_model, qwen_processor, qwen_saved, args)
    else:
        def get_pair(pid):
            return load_pair(args.cache_dir, pid, device)

    if args.warmstart_alignment and args.guidance != "none":
        # See fit_warmstart_alignment.py's module docstring for the full
        # rationale -- guidance_old_adapter/guidance_new_adapter only exist
        # when use_vlm_merge=True, i.e. args.guidance != "none".
        align = torch.load(args.warmstart_alignment, map_location=device, weights_only=False)
        for attr, key in [
            ("guidance_old_adapter", "rev_guidance_old_adapter_weight"),
            ("guidance_new_adapter", "rev_guidance_new_adapter_weight"),
        ]:
            layer = getattr(predictor, attr)
            expected_shape = tuple(layer.weight.shape)
            loaded_shape = tuple(align[key].shape)
            assert loaded_shape == expected_shape, (
                f"warmstart alignment shape {loaded_shape} != {attr}.weight shape {expected_shape}"
            )
            with torch.no_grad():
                layer.weight.copy_(align[key].to(device))
        print(f"[INFO] warm-started guidance_old_adapter/guidance_new_adapter from "
              f"{args.warmstart_alignment} (fit on {align['n_pairs']} pairs)", flush=True)
    opt = torch.optim.AdamW(list(predictor.parameters()) + vlm_lora_params, lr=args.lr)

    log_path = os.path.join(run_dir, "train_log.jsonl")
    log_f = open(log_path, "a")
    best_val = float("inf")
    step = 0

    for epoch in range(args.epochs):
        rng.shuffle(train_ids)
        for pid in train_ids:
            step += 1
            in_feats, out_feats, extras = get_pair(pid)
            metrics = forward_step(predictor, in_feats, out_feats, extras, args.guidance, device)
            loss = metrics["pred_loss"]

            opt.zero_grad()
            loss.backward()
            if args.live_vlm and step <= 5:
                # Diagnostic over the first few steps: confirm the reverse
                # direction's loss actually reaches the VLM's own LoRA
                # params, not just the predictor's -- the earlier version
                # of this path silently didn't (register_thinker_decoder_
                # hooks detaches+CPUs the captured hidden state, severing
                # autograd right there; see common/live_vlm_guidance.py's
                # register_decoder_hooks_live docstring).
                #
                # step==1 is EXPECTED to show exactly zero here when the
                # predictor was built from scratch (no --warmstart_alignment/
                # pretrained checkpoint): CortexGuidedVideoPredictor's
                # guidance gate (residual_gate = tanh(guidance_layer_scale),
                # see _inject_guidance) is zero-initialized by this
                # project's own "no-op at init" convention, so at step 1 the
                # attended-guidance term's contribution to the output -- and
                # therefore the gradient path back into vlm_old/vlm_new/the
                # VLM's LoRA -- is multiplied by tanh(0)=0. That's the gate
                # behaving correctly, not a broken graph. The gate's OWN
                # gradient is unaffected by this zero multiplication (it's
                # downstream of a different term), so it starts moving away
                # from zero after step 1's optimizer.step() -- confirmed via
                # a real GPU run (job-152) that grad was exactly 0 at step 1
                # with 600/602 LoRA params structurally reached (non-None
                # .grad), consistent with a gate multiplying the whole path
                # by zero rather than a severed graph (which would show 0/602
                # instead). A WARN (not a hard failure) if it's STILL exactly
                # zero by step 5 -- several gate updates should have nudged
                # it open by then if the path is genuinely connected.
                vlm_grad_norm = sum(
                    p.grad.norm().item() for p in vlm_lora_params if p.grad is not None
                )
                n_with_grad = sum(1 for p in vlm_lora_params if p.grad is not None)
                print(f"[DIAG --live_vlm step {step}] VLM LoRA params with grad: "
                      f"{n_with_grad}/{len(vlm_lora_params)}  total_grad_norm={vlm_grad_norm:.6f}", flush=True)
                if step == 5 and (n_with_grad == 0 or vlm_grad_norm == 0.0):
                    print("[WARN] --live_vlm: still exactly zero gradient into the VLM's LoRA "
                          "params after 5 steps -- expected to be nonzero by now if the guidance "
                          "gate is opening; investigate if this persists on a real run.", flush=True)
            opt.step()

            log_f.write(json.dumps({"step": step, "epoch": epoch, "train_loss": float(loss.item())}) + "\n")

            if step % args.val_every_steps == 0:
                val_metrics, n_val = evaluate(predictor, get_pair, val_ids, args.guidance, device, args.max_val_items)
                print(
                    f"[step {step}] train_loss={loss.item():.4f}  "
                    f"val_mse={val_metrics['pred_loss']:.4f}  "
                    f"val_latent_dist={val_metrics['pred_latent_dist']:.4f}  "
                    f"val_cosine_dist={val_metrics['pred_latent_cosine_distance']:.4f}  (n={n_val})",
                    flush=True,
                )
                log_f.write(json.dumps({"step": step, "epoch": epoch, **{f"val_{k}": v for k, v in val_metrics.items()}}) + "\n")
                if val_metrics["pred_loss"] < best_val:
                    best_val = val_metrics["pred_loss"]
                    ckpt = {"step": step, "guidance": args.guidance, "best_val_mse": best_val,
                            "predictor_state": predictor.state_dict()}
                    if args.live_vlm:
                        from common.lora import lora_state_dict
                        ckpt["vlm_lora_state"] = lora_state_dict(qwen_model)
                    torch.save(ckpt, os.path.join(run_dir, "best.pt"))
            if step % args.save_every_steps == 0:
                ckpt = {"step": step, "guidance": args.guidance, "predictor_state": predictor.state_dict()}
                if args.live_vlm:
                    from common.lora import lora_state_dict
                    ckpt["vlm_lora_state"] = lora_state_dict(qwen_model)
                torch.save(ckpt, os.path.join(run_dir, f"step_{step}.pt"))
            log_f.flush()

    log_f.close()

    best_path = os.path.join(run_dir, "best.pt")
    if os.path.exists(best_path):
        # NOTE: with --live_vlm, this restores the predictor's own best
        # snapshot but NOT qwen_model's VLM LoRA weights back to that same
        # step (they're left at whatever they were at the end of training) --
        # best.pt's "vlm_lora_state" is saved for inspection/reuse elsewhere,
        # not auto-reloaded here. Fine for a smoke test; a real run wanting a
        # true best-checkpoint test score would need to also reload it here.
        predictor.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["predictor_state"])
    test_metrics, n_test = evaluate(predictor, get_pair, test_ids, args.guidance, device)
    print(f"[TEST] guidance={args.guidance} n={n_test} {test_metrics}", flush=True)
    with open(os.path.join(run_dir, "test_metrics.json"), "w") as f:
        json.dump({"n_test": n_test, **test_metrics}, f, indent=2)


if __name__ == "__main__":
    main()
