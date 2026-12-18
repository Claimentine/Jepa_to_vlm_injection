"""Reverse-direction training set with the Ego4D data added, for one --cache_dir.

The joint trainer reads reverse pairs from a single cache dir and takes their
train/val/test part from --rev_qa_split. This writes
  --out_split   the base split unchanged (its val/test stay what job-200/201
                were scored on) + every usable Ego4D TRAIN pair added to
                "train"; Ego4D val/test pids go to "val_ego4d"/"test_ego4d",
                which the trainer ignores
  --out_cache   a directory of symlinks to every listed pid's npz
Ego4D sources: the step-0 cache (qa_split_ego4d_reverse_videosplit.json over
cache_narration/ + cache_goalstep/) and the expansion features
(extract_ego4d_expansion_feats.py; part from the expansion pairs files).
Only npz that exist are listed, so rerun it after more features land.

--forward_split (e.g. qa_split_temporal_v4.json): re-assign the base pairs by
VIDEO to the forward split's parts instead of keeping the base split's own
parts. The joint trainer's two directions share the VLM LoRA and the reverse
pass feeds each clip plus its correct caption through the VLM, so a reverse
TRAIN clip from a forward val/test video leaks that video (and answer) into
forward evaluation, and vice versa. With this flag a base pair whose video is
in the forward split's val/test lands in reverse val/test, and every other
base pair (forward-train videos, or videos the forward split never uses)
lands in train. The video id is the pid before the last "__" (VANS/COIN clip pids).
"""
import argparse
import collections
import json
import os


def main():
    R = "/data/raw_data"
    E4 = "/data/vans_work_ego4d_reverse_guided"
    EX = "/data/vans_work_ego4d_expansion"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base_split", default=f"{R}/qa_split_full.json")
    ap.add_argument("--base_cache", default="/data/vans_work/vlm_guidance_cache_paired")
    ap.add_argument("--ego4d_split", default=f"{R}/qa_split_ego4d_reverse_videosplit.json")
    ap.add_argument("--ego4d_caches", nargs="+", default=[f"{E4}/cache_narration", f"{E4}/cache_goalstep"])
    ap.add_argument("--exp_pairs", nargs="+", default=[f"{R}/ego4d_expansion_pairs.json",
                                                       f"{R}/ego4d_expansion2_pairs.json"])
    ap.add_argument("--exp_cache", default=f"{EX}/cache")
    ap.add_argument("--out_split", default=f"{R}/qa_split_reverse_merged_v1.json")
    ap.add_argument("--out_cache", default="/data/vans_work/rev_cache_merged_v1")
    ap.add_argument("--forward_split", default=None,
                    help="re-assign the base pairs by video to this forward split's parts (see docstring)")
    args = ap.parse_args()

    base = json.load(open(args.base_split))
    out = {k: [] for k in ("train", "val", "test", "val_ego4d", "test_ego4d")}
    src = {}  # pid -> npz path
    stats = collections.Counter()

    # the clip index follows the LAST "__": some YouTube ids contain "__" themselves (in__Tn1ufR8__432)
    video_of = lambda pid: pid.rsplit("__", 1)[0]  # noqa: E731
    fwd_part = {}
    if args.forward_split:
        for part, rows in json.load(open(args.forward_split)).items():
            for r in rows:
                v = video_of(r["pid"])
                if fwd_part.setdefault(v, part) != part:
                    raise RuntimeError(f"forward split has video {v} in both {fwd_part[v]} and {part}")

    base_files = set(os.listdir(args.base_cache))
    for old_part in ("train", "val", "test"):
        for r in base.get(old_part, []):
            if f"{r['pid']}.npz" not in base_files:
                stats["base_missing_npz"] += 1
                continue
            part = old_part
            if args.forward_split:
                part = fwd_part.get(video_of(r["pid"]), "train")
                if part not in ("train", "val", "test"):
                    part = "train"
                stats[f"base_{old_part}->{part}"] += 1
            else:
                stats[f"base_{part}"] += 1
            out[part].append({"pid": r["pid"]})
            src[r["pid"]] = os.path.join(args.base_cache, f"{r['pid']}.npz")
    if args.forward_split:
        # the check this flag exists for
        for part in ("train", "val", "test"):
            rv = {video_of(r["pid"]) for r in out[part]}
            for fp in ("train", "val", "test"):
                if fp != part:
                    n = sum(1 for v in rv if fwd_part.get(v) == fp)
                    if n:
                        raise RuntimeError(f"reverse {part} still has {n} videos of forward {fp}")
        print("[merged] base pairs re-assigned by forward video: no video crosses parts", flush=True)

    def add(pid, part, path):
        if pid in src:
            stats["dup_skipped"] += 1
            return
        key = "train" if part == "train" else f"{part}_ego4d"
        out[key].append({"pid": pid})
        src[pid] = path
        stats[f"{tag}_{part}"] += 1

    tag = "ego4d_step0"
    e4 = json.load(open(args.ego4d_split))
    have = {}
    for d in args.ego4d_caches:
        for f in os.listdir(d):
            if f.endswith(".npz") and not f.startswith("."):
                have[f[:-4]] = os.path.join(d, f)
    for part, rows in e4.items():
        for r in rows:
            if r["pid"] in have:
                add(r["pid"], part, have[r["pid"]])
            else:
                stats[f"{tag}_missing_npz"] += 1

    tag = "expansion"
    ex_files = {f[:-4] for f in os.listdir(args.exp_cache) if f.endswith(".npz") and not f.startswith(".")}
    for pf in args.exp_pairs:
        for p in json.load(open(pf)):
            if p["pid"] in ex_files:
                add(p["pid"], p["part"], os.path.join(args.exp_cache, f"{p['pid']}.npz"))
            else:
                stats[f"{tag}_not_extracted_yet"] += 1

    os.makedirs(args.out_cache, exist_ok=True)
    existing = set(os.listdir(args.out_cache))
    made = 0
    for pid, path in src.items():
        name = f"{pid}.npz"
        if name not in existing:
            os.symlink(path, os.path.join(args.out_cache, name))
            made += 1
    tmp = args.out_split + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f)
    os.replace(tmp, args.out_split)
    print(f"[merged] {({k: len(v) for k, v in out.items()})}")
    print(f"[merged] sources {dict(sorted(stats.items()))}")
    print(f"[merged] {made} new symlinks in {args.out_cache} ({len(src)} pids)")


if __name__ == "__main__":
    main()
