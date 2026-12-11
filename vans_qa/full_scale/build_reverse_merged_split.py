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
    args = ap.parse_args()

    base = json.load(open(args.base_split))
    out = {k: [] for k in ("train", "val", "test", "val_ego4d", "test_ego4d")}
    src = {}  # pid -> npz path
    stats = collections.Counter()

    base_files = set(os.listdir(args.base_cache))
    for part in ("train", "val", "test"):
        for r in base.get(part, []):
            if f"{r['pid']}.npz" in base_files:
                out[part].append({"pid": r["pid"]})
                src[r["pid"]] = os.path.join(args.base_cache, f"{r['pid']}.npz")
                stats[f"base_{part}"] += 1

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
