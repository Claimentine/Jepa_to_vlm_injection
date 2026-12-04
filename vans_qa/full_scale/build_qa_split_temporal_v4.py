"""Rebuilds qa_split_temporal_v3.json so that no video is in more than one part.

v3 kept the original row-level train/val/test assignment, so a video's clips are
spread over parts: 334 of the first 500 val rows come from videos that also have
train rows. This pools every v3 anchor, assigns whole videos to train/val/test
(same row shares as v3 by default), and rebuilds the rows:

- hard rows keep v3's hard distractor (another clip of the same video, never the
  on-screen caption), which stays in the anchor's part with its video;
- easy distractors are redrawn from the correct captions of OTHER videos in the
  SAME part, so no caption text crosses parts;
- train has hard rows only (as v3); val/test have one easy and one hard row per
  anchor, interleaved easy, hard, easy, hard (as v3, so --max_val_items N keeps
  the halves balanced).

Also writes <out>_mixed.json, whose train has an easy row next to each hard one.
"""
import argparse
import collections
import json
import os
import random


def video_of(item):
    return item["in_clip"].rstrip("/").split("/")[-2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in_split", default="/data/raw_data/qa_split_temporal_v3.json")
    ap.add_argument("--out", default="/data/raw_data/qa_split_temporal_v4.json")
    ap.add_argument("--val_frac", type=float, default=None, help="default: v3's share of anchors")
    ap.add_argument("--test_frac", type=float, default=None, help="default: v3's share of anchors")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    v3 = json.load(open(args.in_split))
    anchors = {}
    for part in ("train", "val", "test"):
        for it in v3[part]:
            if it.get("difficulty", "hard") == "hard":
                anchors[it["pid"]] = {k: v for k, v in it.items() if k != "difficulty"}
    n_old = {p: len({it["pid"] for it in v3[p]}) for p in ("train", "val", "test")}
    total = sum(n_old.values())
    val_frac = args.val_frac if args.val_frac is not None else n_old["val"] / total
    test_frac = args.test_frac if args.test_frac is not None else n_old["test"] / total

    by_video = collections.defaultdict(list)
    for a in anchors.values():
        by_video[video_of(a)].append(a)
    videos = sorted(by_video)
    rng = random.Random(args.seed)
    rng.shuffle(videos)
    part_of, filled = {}, collections.Counter()
    goal = {"val": val_frac * len(anchors), "test": test_frac * len(anchors)}
    for v in videos:
        # fill val, then test, by anchor count; the rest is train
        p = next((q for q in ("val", "test") if filled[q] < goal[q]), "train")
        part_of[v] = p
        filled[p] += len(by_video[v])

    captions = {p: [(video_of(a), a["correct_caption"]) for a in anchors.values() if part_of[video_of(a)] == p]
                for p in ("train", "val", "test")}

    def easy_row(a, p):
        v = video_of(a)
        while True:
            ov, cap = rng.choice(captions[p])
            if ov != v and cap != a["correct_caption"]:
                return {**a, "distractor_caption": cap, "difficulty": "easy"}

    out = {k: v for k, v in v3.items() if k not in ("train", "val", "test")}
    mixed = dict(out)
    for p in ("train", "val", "test"):
        rows, rows_mixed = [], []
        for a in sorted((a for a in anchors.values() if part_of[video_of(a)] == p), key=lambda a: a["pid"]):
            hard = {**a, "difficulty": "hard"}
            if p == "train":
                rows.append(hard)
                rows_mixed += [easy_row(a, p), hard]
            else:
                pair = [easy_row(a, p), hard]
                rows += pair
                rows_mixed += pair
        if p == "train":
            rng.shuffle(rows)
        # val/test: shuffle anchors but keep each easy/hard pair together
        else:
            pairs = [rows[i:i + 2] for i in range(0, len(rows), 2)]
            rng.shuffle(pairs)
            rows = rows_mixed = [r for pr in pairs for r in pr]
        out[p], mixed[p] = rows, rows_mixed

    vids = {p: {video_of(r) for r in out[p]} for p in ("train", "val", "test")}
    assert not (vids["train"] & vids["val"] or vids["train"] & vids["test"] or vids["val"] & vids["test"])
    caps = {p: {r["correct_caption"] for r in out[p]} for p in ("train", "val", "test")}
    for p in ("train", "val", "test"):
        print(f"[{p}] anchors={len({r['pid'] for r in out[p]})} rows={len(out[p])} videos={len(vids[p])} "
              f"{dict(collections.Counter(r['difficulty'] for r in out[p]))} (v3: anchors={n_old[p]})")
    print(f"[check] videos shared between parts: 0; val answers that are also train answers: "
          f"{len(caps['val'] & caps['train'])}, test: {len(caps['test'] & caps['train'])}")
    for path, obj in ((args.out, out), (args.out.replace(".json", "_mixed.json"), mixed)):
        with open(path + ".tmp", "w") as f:
            json.dump(obj, f)
        os.replace(path + ".tmp", path)
        print(f"[OK] wrote {path}")


if __name__ == "__main__":
    main()
