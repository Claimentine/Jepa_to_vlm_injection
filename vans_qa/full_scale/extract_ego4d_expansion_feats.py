"""Frozen V-JEPA2 features for the Ego4D expansion pairs (expansion 1 and 2),
from the clips fetch_ego4d_past_clips.py cut (<pid>__past.mp4 / <pid>__future.mp4).

Frames are the ones extract_ego4d_reverse_guided.py would take from the full
video: uniform_indices(int(start*fps), int(end*fps), N) over each window, here
read from the clip at index - start_idx. No Qwen pass: training runs with
--live_vlm, which recomputes the guidance from the past clip, so the npz holds
no vlm_old/vlm_new; it records past_clip_path for load_pair_live instead.
The stored frame times are index / fps, so round(t * fps) gives the index back.

One npz per pid in --out_dir (fp16 features, (16, 256, 1024) each), skipped
when already valid; at the end --out_split lists the pids with a valid npz
per part. --shard i/n splits the pairs across jobs.
"""
import argparse
import collections
import json
import os
import sys
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

THINKJEPA_ROOT = os.environ.get("THINKJEPA_ROOT", "/home/jovyan/ThinkJEPA")
if THINKJEPA_ROOT not in sys.path:
    sys.path.insert(0, THINKJEPA_ROOT)

REQUIRED = {"pid", "vjepa_input_feats", "vjepa_target_feats", "past_clip_path"}


def question(goal):
    # same wording as extract_ego4d_reverse_guided.build_question
    return (f"This is first-person video of someone doing {(goal or 'an everyday activity').lower()}. "
            f"Based on the video I just sent, what should I do next?")


def is_valid(path):
    if not path.exists():
        return False
    try:
        with np.load(path) as d:
            return REQUIRED.issubset(d.files)
    except Exception:
        return False


def atomic_write_npz(path, payload):
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}.npz"
    try:
        with tmp.open("wb") as f:
            np.savez(f, **payload)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def window_frames(clip_base, seg, n_frames, uniform_indices):
    """(frames uint8 [N,H,W,3], source times [N]) for one window of one clip."""
    from decord import VideoReader, cpu

    with open(clip_base + ".json") as f:
        meta = json.load(f)
    fps = float(meta["source_fps"])
    start = int(seg[0] * fps)
    end = int(seg[1] * fps)
    if end <= start:
        end = start + n_frames
    idx = np.asarray(uniform_indices(start, max(end, start + 1), n_frames), dtype=np.int64)
    reader = VideoReader(clip_base + ".mp4", ctx=cpu(0), num_threads=2)
    clip_idx = idx - int(meta["start_idx"])
    if clip_idx.min() < 0 or clip_idx.max() >= len(reader):
        raise ValueError(f"window frames {clip_idx.min()}..{clip_idx.max()} outside clip of {len(reader)} frames")
    frames = np.ascontiguousarray(reader.get_batch(list(clip_idx)).asnumpy()[..., :3])
    return frames, idx.astype(np.float64) / fps


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs_json", nargs="+", default=["/data/raw_data/ego4d_expansion_pairs.json",
                                                        "/data/raw_data/ego4d_expansion2_pairs.json"])
    ap.add_argument("--clips_root", default="/data/vans_work_ego4d_expansion/clips")
    ap.add_argument("--out_dir", default="/data/vans_work_ego4d_expansion/cache")
    ap.add_argument("--out_split", default="/data/raw_data/qa_split_ego4d_expansion_reverse.json")
    ap.add_argument("--parts", nargs="+", default=["test", "val", "train"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--workers", type=int, default=8, help="decode threads")
    ap.add_argument("--vjepa_checkpoint", default=os.environ.get("VJEPA2_CKPT", "/data/checkpoints/vjepa2/vitl.pt"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--write_split_only", action="store_true",
                    help="extract nothing, just write --out_split from the npz on disk")
    ap.add_argument("--gpu_preprocess", type=int, default=1,
                    help="1: resize/normalize on the GPU; 0: ThinkJEPA's CPU preprocess_vjepa_frames")
    ap.add_argument("--check_preprocess", type=int, default=0,
                    help="compare GPU vs CPU features on this many pairs, print the gap, exit")
    args = ap.parse_args()

    from cache_train.rebuild_causal_cache import (
        NUM_PAST_FRAMES, NUM_TARGET_FRAMES, encode_vjepa_clip, load_vjepa_encoder,
        preprocess_vjepa_frames, sha256_file, uniform_indices,
    )
    import torch

    # "i/n" or "i,j,k/n": this job takes pairs whose position mod n is in the list
    s_idx, s_n = args.shard.split("/")
    sn = int(s_n)
    si = {int(x) for x in s_idx.split(",")}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = [p for f in args.pairs_json if os.path.exists(f) for p in json.load(open(f))]
    order = {part: i for i, part in enumerate(args.parts)}
    pairs = sorted((p for p in pairs if p["part"] in order), key=lambda p: (order[p["part"]], p["pid"]))
    mine = [p for i, p in enumerate(pairs) if i % sn in si]
    if args.write_split_only:
        mine = []
    if args.limit:
        mine = mine[: args.limit]

    def clip_base(p, kind):
        return os.path.join(args.clips_root, p["source"], f"{p['pid']}__{kind}")

    have_clips = [p for p in mine if os.path.exists(clip_base(p, "past") + ".json")
                  and os.path.exists(clip_base(p, "future") + ".json")]
    todo = [p for p in have_clips if not is_valid(out_dir / f"{p['pid']}.npz")]
    print(f"[INFO] shard {sorted(si)}/{sn}: {len(mine)} pairs, clips ready {len(have_clips)}, "
          f"to extract {len(todo)}", flush=True)

    def write_split():
        split = {part: [] for part in ("train", "val", "test")}
        for p in pairs:
            if is_valid(out_dir / f"{p['pid']}.npz"):
                split[p["part"]].append({"pid": p["pid"]})
        tmp = args.out_split + ".tmp"
        with open(tmp, "w") as f:
            json.dump(split, f)
        os.replace(tmp, args.out_split)
        print(f"[OK] wrote {args.out_split}: {({k: len(v) for k, v in split.items()})}", flush=True)

    if args.write_split_only:
        write_split()
        return

    device = torch.device("cuda")
    model = load_vjepa_encoder(Path(args.vjepa_checkpoint), device)
    sha = sha256_file(Path(args.vjepa_checkpoint))
    from cache_train.rebuild_causal_cache import VJEPA_IMAGE_SIZE
    from cache_train.video_observation_adapter import resize_short_side_center_crop
    mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)

    def preprocess_gpu(frames):
        """preprocess_vjepa_frames' geometry and normalization, run on the GPU:
        the CPU antialiased resize of full-resolution frames was the bottleneck."""
        if not args.gpu_preprocess:
            return preprocess_vjepa_frames(frames)[0]
        x = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        x = resize_short_side_center_crop(x, short_side=int(256.0 / 224.0 * VJEPA_IMAGE_SIZE),
                                          crop_height=VJEPA_IMAGE_SIZE, crop_width=VJEPA_IMAGE_SIZE,
                                          antialias=True)
        return x.sub_(mean).div_(std).permute(1, 0, 2, 3).unsqueeze(0).contiguous()

    def load(p):
        try:
            past = window_frames(clip_base(p, "past"), p["past_segment"], NUM_PAST_FRAMES, uniform_indices)
            fut = window_frames(clip_base(p, "future"), p["future_segment"], NUM_TARGET_FRAMES, uniform_indices)
            return p, past, fut, None
        except Exception as e:
            return p, None, None, e

    if args.check_preprocess:
        with torch.no_grad():
            for p in have_clips[: args.check_preprocess]:
                t = time.time()
                p, past, fut, err = load(p)
                if err is not None:
                    raise err
                t_dec = time.time() - t
                t = time.time()
                cpu = encode_vjepa_clip(model, preprocess_vjepa_frames(past[0])[0], device)
                torch.cuda.synchronize()
                t_cpu = time.time() - t
                t = time.time()
                gpu = encode_vjepa_clip(model, preprocess_gpu(past[0]), device)
                torch.cuda.synchronize()
                t_gpu = time.time() - t
                cos = float((cpu * gpu).sum() / np.sqrt((cpu ** 2).sum() * (gpu ** 2).sum()))
                print(f"[CHECK] {p['pid']} frames={past[0].shape} decode2={t_dec:.2f}s cpu_prep+enc={t_cpu:.2f}s "
                      f"gpu_prep+enc={t_gpu:.2f}s max|diff|={np.abs(cpu - gpu).max():.4f} "
                      f"mse={((cpu - gpu) ** 2).mean():.2e} feat_var={cpu.var():.3f} cos={cos:.6f}", flush=True)
        return

    n_ok = n_fail = 0
    t0 = time.time()
    def prefetch(pool, items, depth):
        """In-order results with at most `depth` decoded pairs in flight
        (pool.map submits everything up front; decoded frames piled up -> OOM)."""
        pending = collections.deque()
        it = iter(items)
        for p in it:
            pending.append(pool.submit(load, p))
            if len(pending) >= depth:
                break
        while pending:
            yield pending.popleft().result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append(pool.submit(load, nxt))

    with ThreadPoolExecutor(args.workers) as pool, torch.no_grad():
        for i, (p, past, fut, err) in enumerate(prefetch(pool, todo, 2 * args.workers), start=1):
            try:
                if err is not None:
                    raise err
                feats = [encode_vjepa_clip(model, preprocess_gpu(fr), device) for fr, _ in (past, fut)]
                feats = [np.asarray(f.float().cpu() if torch.is_tensor(f) else f).astype(np.float16) for f in feats]
                atomic_write_npz(out_dir / f"{p['pid']}.npz", {
                    "schema_name": np.asarray("ego4d_expansion_v1"),
                    "pid": np.asarray(p["pid"]),
                    "annotation_source": np.asarray(p["source"]),
                    "video_uid": np.asarray(p["video_uid"]),
                    "goal_category": np.asarray(p.get("goal_category") or ""),
                    "question": np.asarray(question(p.get("goal_category"))),
                    "correct_caption": np.asarray(p["correct_caption"] or "the next step of this activity"),
                    "past_frame_times_seconds": past[1],
                    "target_frame_times_seconds": fut[1],
                    "past_clip_path": np.asarray(clip_base(p, "past") + ".mp4"),
                    "vjepa_input_feats": feats[0],
                    "vjepa_target_feats": feats[1],
                    "vjepa_model": np.asarray("vjepa2_vit_large_rope"),
                    "vjepa_checkpoint_sha256": np.asarray(sha),
                })
                n_ok += 1
                if n_ok == 1:
                    print(f"[INFO] feature shape {feats[0].shape} {feats[0].dtype}", flush=True)
            except Exception as e:
                n_fail += 1
                print(f"[FAIL] {p['pid']}: {type(e).__name__}: {e}", flush=True)
                if n_fail <= 3:
                    traceback.print_exception(e)
                if n_ok == 0 and n_fail >= 50:
                    # e.g. "no kernel image is available" on a GPU this torch build doesn't
                    # support: job-209c/d "completed" with 0 of 20k pairs extracted
                    raise RuntimeError(f"the first {n_fail} pairs all failed; aborting") from e
            if i % 200 == 0 or i == len(todo):
                rate = i / max(1e-9, time.time() - t0) * 3600
                print(f"[{i}/{len(todo)}] ok={n_ok} fail={n_fail} ({rate:.0f} pairs/h)", flush=True)

    if sn == 1:
        write_split()
    print(f"[DONE] ok={n_ok} fail={n_fail}", flush=True)


if __name__ == "__main__":
    main()
