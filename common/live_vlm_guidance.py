"""Live (gradient-carrying) VLM guidance extraction, for training scripts
that want to fine-tune the VLM itself (via LoRA) instead of reading
pre-cached, frozen vlm_old/vlm_new features from vlm_guidance_cache_paired/
{pid}.npz (as extract_vlm_guidance_paired.py produces and
train_latent_world_model_full.py/train_joint_coupled_normalized.py/
finetune_egodex_predictor.py currently consume).

This is the SAME decode + teacher-forced-inference logic as
extract_vlm_guidance_paired.py's decode_clip_with_timeout/
infer_qwen_teacher_forced, duplicated here (not imported) because that
script hardcodes torch.inference_mode() around its one forward call --
correct for a one-shot, frozen-VLM extraction pass, but inference_mode
tensors can NEVER be used in autograd afterwards (not even by a later,
separate backward() call outside that context), so a live/trainable VLM
needs the forward call made WITHOUT that wrapper. Keeping
extract_vlm_guidance_paired.py itself untouched avoids any risk to the
already-validated cache-generation pipeline.

Per explicit user request (2026-11-07/08): "fine-tune all modules, only
JEPA's own encoder stays frozen" -- V-JEPA2's encoder output
(vjepa_input_feats/vjepa_target_feats) stays read from the existing cache
unchanged (the encoder is frozen and deterministic given the input frames,
so caching it is still exactly correct, not a shortcut); only the VLM side
of the cache (vlm_old/vlm_new) is replaced by a live, gradient-carrying
forward pass here.
"""
import os
import sys

import numpy as np
import torch

THINKJEPA_ROOT = os.environ.get("THINKJEPA_ROOT", "/home/jovyan/ThinkJEPA")
if THINKJEPA_ROOT not in sys.path:
    sys.path.insert(0, THINKJEPA_ROOT)

import multiprocessing as mp  # noqa: E402
_MP_CTX = mp.get_context("spawn")

DECODE_TIMEOUT_S = 60  # matches extract_vlm_guidance_paired.py's own constant


def _decode_clip_worker(conn, video_path_str, num_frames):
    try:
        from decord import VideoReader, cpu
        from cache_train.rebuild_causal_cache import uniform_indices

        reader = VideoReader(video_path_str, ctx=cpu(0), num_threads=1)
        total = int(len(reader))
        if total < 1:
            raise ValueError(f"no frames in {video_path_str}")
        fps = float(reader.get_avg_fps())
        indices = uniform_indices(0, total, num_frames)
        frames = np.asarray(reader.get_batch(indices).asnumpy())
        frames = np.ascontiguousarray(frames[..., :3].astype(np.uint8, copy=False))
        try:
            timestamps = np.asarray(reader.get_frame_timestamp(indices), dtype=np.float64)
            centers = (timestamps[:, 0] + timestamps[:, 1]) * 0.5
        except Exception:
            fps_safe = fps if fps > 0 else 30.0
            centers = indices.astype(np.float64) / fps_safe
        conn.send(("ok", (frames, centers, fps)))
    except Exception as e:
        conn.send(("err", e))
    finally:
        conn.close()


def decode_clip_with_timeout(video_path, num_frames):
    """Returns (frames uint8 [num_frames,H,W,3], frame_center_times, source_fps).
    Identical to extract_vlm_guidance_paired.py's own function -- see that
    module's docstring for why this runs in a spawned subprocess (CUDA
    context already initialized in the parent by the time any clip is
    decoded; forking after CUDA init hangs at child startup)."""
    parent_conn, child_conn = _MP_CTX.Pipe(duplex=False)
    proc = _MP_CTX.Process(target=_decode_clip_worker, args=(child_conn, str(video_path), num_frames))
    proc.start()
    child_conn.close()
    if parent_conn.poll(DECODE_TIMEOUT_S):
        status, payload = parent_conn.recv()
    else:
        status, payload = "timeout", None
    parent_conn.close()
    proc.join(5)
    if proc.is_alive():
        proc.terminate()
        proc.join()
    if status == "timeout":
        raise TimeoutError(f"video decode exceeded {DECODE_TIMEOUT_S}s on {video_path}")
    if status == "err":
        raise payload
    return payload


def _decode_timestamps_worker(conn, video_path_str, target_times_seconds):
    try:
        from decord import VideoReader, cpu

        reader = VideoReader(video_path_str, ctx=cpu(0), num_threads=1)
        total = int(len(reader))
        if total < 1:
            raise ValueError(f"no frames in {video_path_str}")
        fps = float(reader.get_avg_fps())
        fps_safe = fps if fps > 0 else 30.0
        # Same seconds->index convention extract_ego4d_longaxis.py's own
        # _extract_window_worker uses (int(t * fps)) -- these timestamps
        # are the ACTUAL achieved frame centers from that original
        # extraction (not the naively-requested window bounds), so
        # re-deriving indices this way lands on the same frames (or the
        # nearest decord has, if the source file changed) rather than
        # resampling a fresh window and silently drifting from what the
        # cached vlm_old/vlm_new were originally computed from.
        indices = np.clip(
            np.round(np.asarray(target_times_seconds, dtype=np.float64) * fps_safe).astype(np.int64),
            0, total - 1,
        )
        frames = np.asarray(reader.get_batch(indices).asnumpy())
        frames = np.ascontiguousarray(frames[..., :3].astype(np.uint8, copy=False))
        try:
            timestamps = np.asarray(reader.get_frame_timestamp(indices), dtype=np.float64)
            centers = (timestamps[:, 0] + timestamps[:, 1]) * 0.5
        except Exception:
            centers = indices.astype(np.float64) / fps_safe
        conn.send(("ok", (frames, centers, fps)))
    except Exception as e:
        conn.send(("err", e))
    finally:
        conn.close()


def decode_frames_at_timestamps(video_path, target_times_seconds):
    """Like decode_clip_with_timeout, but for a long, FULL-LENGTH source
    video (Ego4D's raw egocentric recordings, not a pre-cut small clip):
    decodes the frame nearest each of target_times_seconds instead of
    uniformly resampling num_frames across the whole file -- the whole
    video is often many minutes long, so uniform resampling across all of
    it would land nowhere near the actual segment a reverse-guided pair's
    past_frame_times_seconds/target_frame_times_seconds refers to. Returns
    the same (frames, frame_center_times, source_fps) shape as
    decode_clip_with_timeout, so load_pair_live's two branches can share
    the rest of the pipeline unchanged. Same spawned-subprocess rationale
    as decode_clip_with_timeout (CUDA already initialized in the parent)."""
    parent_conn, child_conn = _MP_CTX.Pipe(duplex=False)
    proc = _MP_CTX.Process(
        target=_decode_timestamps_worker,
        args=(child_conn, str(video_path), list(target_times_seconds)),
    )
    proc.start()
    child_conn.close()
    if parent_conn.poll(DECODE_TIMEOUT_S):
        status, payload = parent_conn.recv()
    else:
        status, payload = "timeout", None
    parent_conn.close()
    proc.join(5)
    if proc.is_alive():
        proc.terminate()
        proc.join()
    if status == "timeout":
        raise TimeoutError(f"video decode exceeded {DECODE_TIMEOUT_S}s on {video_path}")
    if status == "err":
        raise payload
    return payload


def infer_qwen_teacher_forced_live(args, model, processor, saved, device, past_frames, past_times, in_fps,
                                    question, correct_caption):
    """Same as extract_vlm_guidance_paired.py's infer_qwen_teacher_forced,
    EXCEPT the forward call is NOT wrapped in torch.inference_mode() -- the
    whole point here is a gradient-carrying pass through model's own (LoRA-
    wrapped) trainable parameters. Caller must NOT wrap this in torch.no_grad()
    either when training (do that only for a true eval pass)."""
    from PIL import Image
    from qwen_vl_utils import process_vision_info
    from cache_train.rebuild_causal_cache import _effective_sample_fps

    for values in saved.values():
        values.clear()

    effective_fps = _effective_sample_fps(past_times, in_fps)
    exact_past_pil = [Image.fromarray(frame) for frame in past_frames]
    video_content = {
        "type": "video",
        "video": exact_past_pil,
        "resized_height": int(args.qwen_res),
        "resized_width": int(args.qwen_res),
        "sample_fps": effective_fps,
        "raw_fps": effective_fps,
    }
    messages = [{"role": "user", "content": [video_content, {"type": "text", "text": str(question)}]}]
    images, videos, video_kwargs = process_vision_info(
        messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True,
    )
    if not videos or len(videos) != 1:
        raise RuntimeError("Qwen vision processing did not return exactly one video")
    video_tensors, video_metadata = [], []
    for value in videos:
        if isinstance(value, tuple):
            video_tensors.append(value[0])
            video_metadata.append(value[1])
        else:
            video_tensors.append(value)
    if int(video_tensors[0].shape[0]) != past_frames.shape[0]:
        raise AssertionError(
            f"Qwen vision processing changed the exact past-frame count: {tuple(video_tensors[0].shape)}"
        )

    rendered_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    processor_kwargs = {
        "text": [rendered_text], "videos": video_tensors, "return_tensors": "pt",
        "padding": True, "do_resize": False,
    }
    if images:
        processor_kwargs["images"] = images
    if video_metadata:
        processor_kwargs["video_metadata"] = video_metadata
    processor_kwargs.update(video_kwargs or {})
    prompt_inputs = processor(**processor_kwargs)
    prefix_len = prompt_inputs["input_ids"].shape[1]

    answer_ids = processor.tokenizer(
        f" {correct_caption}", add_special_tokens=False, return_tensors="pt",
    )["input_ids"]
    full_ids = torch.cat([prompt_inputs["input_ids"], answer_ids], dim=1)
    full_mask = torch.cat([prompt_inputs["attention_mask"], torch.ones_like(answer_ids)], dim=1)

    call_inputs = {k: v for k, v in prompt_inputs.items() if k not in ("input_ids", "attention_mask")}
    # Any other per-token tensor (e.g. mm_token_type_ids, which some transformers
    # versions return) must cover the answer tokens too, as text (0): left at the
    # prompt length it broke Qwen's rope index for every item in job-206/207.
    for k, v in list(call_inputs.items()):
        if torch.is_tensor(v) and v.dim() == 2 and v.shape == prompt_inputs["input_ids"].shape:
            call_inputs[k] = torch.cat([v, torch.zeros_like(answer_ids, dtype=v.dtype)], dim=1)
    call_inputs["input_ids"] = full_ids
    call_inputs["attention_mask"] = full_mask
    call_inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in call_inputs.items()}

    for values in saved.values():
        values.clear()
    saved.armed = True
    try:
        model(**call_inputs)  # NOT wrapped in no_grad/inference_mode -- see docstring
    finally:
        saved.armed = False

    layer_states = []
    for layer_idx in args.layers:
        calls = saved[f"dec_{layer_idx}"]
        if len(calls) != 1:
            raise RuntimeError(f"expected exactly one forward call per item, got {len(calls)} for layer {layer_idx}")
        layer_states.append(calls[0][0])  # [1, full_len, D]
    all_states = torch.stack(layer_states, dim=0)  # [L, full_len, D]
    vlm_old = all_states[:, :prefix_len, :]
    vlm_new = all_states[:, prefix_len:, :]
    return vlm_old, vlm_new


class _CaptureBuffers(dict):
    """layer name -> captured hidden states. The hooks record only while
    `armed` is set (by infer_qwen_teacher_forced_live around its own model
    call): the joint trainer runs every forward-QA pass through the same
    hooked model, and periodic forward validation (2 calls x 500 items x 8
    layers of [1, seq, 2048]) otherwise piled up on the GPU until the next
    guidance call cleared it."""
    armed = False


def register_decoder_hooks_live(decoder_layers, layers):
    """Same capture structure as cache_train.qwen3_feature_hooks.
    register_thinker_decoder_hooks (confirmed via job-153's source dump),
    MINUS its `.detach().cpu()` on the captured hidden state. That detach+
    cpu is correct for the frozen, no_grad extraction pipeline it was
    written for (avoids holding every call's autograd graph/GPU memory
    during a large-scale cache build) -- but it silently severs the
    autograd graph, which is fatal here: the whole point of --live_vlm is a
    gradient-carrying forward pass that trains Qwen3-VL's own LoRA
    parameters. An earlier version of this file called load_qwen (which
    uses the detaching hook) directly -- job-152's first "successful" run
    completed without crashing, but its vlm_old/vlm_new were already
    detached by the time the predictor used them, so no gradient ever
    reached the VLM's LoRA weights from the reverse direction at all (only
    the predictor's own LoRA/context_adapter trained) -- a real, previously
    unnoticed correctness bug, not just a missed optimization."""
    saved = _CaptureBuffers({f"dec_{i}": [] for i in layers})

    def make_hook(name):
        def hook(_module, _inp, out):
            if not saved.armed:
                return
            hidden = out
            if isinstance(hidden, (tuple, list)):
                hidden = hidden[0]
                if isinstance(hidden, (tuple, list)):
                    hidden = hidden[0]
            if torch.is_tensor(hidden):
                saved[name].append(hidden)  # NOT .detach().cpu()
        return hook

    for layer_idx in layers:
        decoder_layers[layer_idx].register_forward_hook(make_hook(f"dec_{layer_idx}"))
    return saved


def load_qwen_live(args, device):
    """Like cache_train.rebuild_causal_cache.load_qwen, but registers
    gradient-carrying hooks (register_decoder_hooks_live) instead of its
    own detaching ones. Returns (model, processor, saved, layers_path)."""
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from cache_train.qwen3_feature_hooks import locate_thinker_decoder_layers

    kwargs = {"revision": args.qwen_revision, "device_map": None}
    try:
        model = AutoModelForImageTextToText.from_pretrained(args.pretrained, torch_dtype="auto", **kwargs)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(args.pretrained, dtype="auto", **kwargs)
    processor = AutoProcessor.from_pretrained(args.pretrained, revision=args.qwen_revision)
    if getattr(processor, "tokenizer", None) is not None:
        processor.tokenizer.padding_side = "left"
    model.eval().requires_grad_(False).to(device)

    saved, layers_path = register_decoder_hooks_on_model(model, args.layers)
    return model, processor, saved, layers_path


def register_decoder_hooks_on_model(model, layers):
    """Just the hook-registration half of load_qwen_live, for reuse on a
    model that's ALREADY loaded (e.g. a joint-training script's own
    `model`, shared with the forward direction) instead of loading a
    second, separate Qwen3-VL instance. Returns (saved, layers_path)."""
    from cache_train.qwen3_feature_hooks import locate_thinker_decoder_layers

    decoder_layers, layers_path = locate_thinker_decoder_layers(model)
    saved = register_decoder_hooks_live(decoder_layers, list(layers))
    print(f"[INFO] registered gradient-carrying decoder hooks: {layers_path} layers={list(layers)}", flush=True)
    return saved, layers_path


def load_qwen_with_lora(args, device, lora_r=8, lora_alpha=16, lora_dropout=0.0):
    """Loads Qwen3-VL with gradient-carrying hooks (load_qwen_live), then
    LoRA-wraps every nn.Linear in it (301 on Qwen3-VL-2B-Thinking, confirmed
    via job-150's module dump -- no nn.MultiheadAttention anywhere) and
    freezes everything else. Returns (model, processor, saved, layers_path,
    wrapped_names)."""
    from common.lora import apply_lora_to_all_layers, freeze_all_except_lora, lora_trainable_param_count

    model, processor, saved, layers_path = load_qwen_live(args, device)
    wrapped = apply_lora_to_all_layers(model, r=lora_r, alpha=lora_alpha, dropout=lora_dropout)
    freeze_all_except_lora(model)
    n_trainable = lora_trainable_param_count(model)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[INFO] load_qwen_with_lora: wrapped {len(wrapped)} Linear layers "
          f"(r={lora_r} alpha={lora_alpha}): trainable={n_trainable:,}/{n_total:,} "
          f"({100 * n_trainable / n_total:.2f}%)", flush=True)
    return model, processor, saved, layers_path, wrapped
