"""Plans the second Ego4D expansion (toward ~50k pairs in total). CPU only,
downloads nothing.

More narration pairs from hands-on Ego4D videos (same filter as
build_ego4d_expansion.py), including videos that already have pairs:
  * a candidate is a consecutive pair of usable narrations 10-60 s apart,
    windows of +-min(4 s, gap/2) around each (same as select_shortaxis_pairs_narration);
  * its span (past start .. future end) must not overlap any existing pair of
    that video (cached step-0 pairs, expansion 1) or another new pair;
  * a video keeps the part (train/val) its group already has; new groups go to
    val with --val_frac, the rest to train; test groups are skipped, so every
    test set stays as it is;
  * up to K pairs per video, spread evenly; K is the smallest value that
    reaches --target_new_pairs.

Writes --out_index (fetch_ego4d_past_clips.py's by-video format, pids end in
__past / __future) and --out_pairs (labels, part, distractor), like expansion 1.
"""
import argparse
import collections
import json
import os
import random
import re
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_ego4d_expansion import HANDS_ON, clean_caption, pick_distractor, write  # noqa: E402
from extract_ego4d_longaxis import (  # noqa: E402
    load_goalstep_annotations, select_shortaxis_pairs_goalstep, select_shortaxis_pairs_narration,
)

PID_RE = re.compile(r"(?:goalstep|narration)_(.+)_\d+$")


def main():
    R = "/data/raw_data"
    ann = f"{R}/ego4d_annotations"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reverse_split", default=f"{R}/qa_split_ego4d_reverse_videosplit.json")
    ap.add_argument("--exp1_pairs", default=f"{R}/ego4d_expansion_pairs.json")
    ap.add_argument("--out_index", default=f"{R}/ego4d_expansion2_index.json")
    ap.add_argument("--out_pairs", default=f"{R}/ego4d_expansion2_pairs.json")
    ap.add_argument("--target_new_pairs", type=int, default=26000)
    ap.add_argument("--min_narrations", type=int, default=20)
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--dry_run", action="store_true", help="print counts, write nothing")
    args = ap.parse_args()
    if not args.dry_run and os.path.exists(args.out_index):
        ap.error(f"{args.out_index} exists (clips may have been cut from it); pass new --out_* paths")
    rng = random.Random(args.seed)

    meta = {v["video_uid"]: v for v in json.load(open(f"{ann}/ego4d.json"))["videos"]}
    narr = json.load(open(f"{ann}/v2/annotations/narration.json"))
    narr = narr.get("videos", narr)
    gs_train = load_goalstep_annotations(f"{ann}/v2/annotations/goalstep_train.json")
    gs_val = load_goalstep_annotations(f"{ann}/v2/annotations/goalstep_val.json")
    goal = {v["video_uid"]: v.get("goal_category") for v in gs_train + gs_val}

    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for uid, v in meta.items():
        related = list(v.get("group_video_uids") or [])
        for comp in v.get("concurrent_sets") or []:
            if isinstance(comp, dict):
                related += list(comp.get("video_uids") or [])
        for r in related:
            parent[find(r)] = find(uid)

    def narr_list(uid):
        x = narr.get(uid) or {}
        return ((x.get("narration_pass_1") or {}).get("narrations")
                or (x.get("narration_pass_2") or {}).get("narrations") or [])

    # ---- existing parts and spans -------------------------------------------
    group_part, spans = {}, collections.defaultdict(list)

    def claim(uid, part):
        g = find(uid)
        old = group_part.setdefault(g, part)
        if old != part:
            raise RuntimeError(f"group {g} is in both {old} and {part}")

    rev = json.load(open(args.reverse_split))
    old_pids = {}
    for part, rows in rev.items():
        for r in rows:
            uid = PID_RE.search(r["pid"]).group(1)
            claim(uid, part)
            old_pids[r["pid"]] = uid
    for p in ("qa_split_ego4d.json", "qa_split_ego4d_narration.json"):
        for x in json.load(open(f"{R}/{p}"))["test"]:
            claim(PID_RE.search(x["pid"]).group(1), "test")
    # step-0 windows: re-run the selection that made them (as build_ego4d_expansion.py does)
    sel = [("goalstep", p) for p in select_shortaxis_pairs_goalstep(gs_train, 0, 60, 3)] + \
          [("narration", p) for p in select_shortaxis_pairs_narration(narr, 10, 60, 3, 8.0, 2)]
    n_old_span = 0
    for source, p in sel:
        if f"ego4d_shortaxis_{source}_{p['video_uid']}_{p['pair_idx']}" in old_pids:
            spans[p["video_uid"]].append((p["past_segment"][0], p["future_segment"][1]))
            n_old_span += 1
    exp1 = json.load(open(args.exp1_pairs))
    for p in exp1:
        claim(p["video_uid"], p["part"])
        spans[p["video_uid"]].append((p["past_segment"][0], p["future_segment"][1]))
    print(f"[existing] step0 pids={len(old_pids)} (windows recovered {n_old_span}), exp1 pairs={len(exp1)}, "
          f"groups={len(group_part)} {collections.Counter(group_part.values())}", flush=True)

    # ---- candidates ----------------------------------------------------------
    def part_of_new(g):
        # deterministic per group, independent of iteration order
        return "val" if (zlib.crc32(g.encode()) % 10000) < args.val_frac * 10000 else "train"

    cands, stats = {}, collections.Counter()
    for uid in sorted(narr):
        if not HANDS_ON.search(" ".join(meta.get(uid, {}).get("scenarios") or [])):
            continue
        ns = sorted([n for n in narr_list(uid) if clean_caption(n.get("narration_text"))],
                    key=lambda n: n["timestamp_sec"])
        if len(ns) < args.min_narrations:
            continue
        g = find(uid)
        part = group_part.get(g) or part_of_new(g)
        if part == "test":
            stats["skip_test_video"] += 1
            continue
        dur = float(meta.get(uid, {}).get("duration_sec") or 1e9)
        taken = sorted(spans.get(uid, []))
        chosen = []
        for i in range(len(ns) - 1):
            a, b = ns[i], ns[i + 1]
            gap = b["timestamp_sec"] - a["timestamp_sec"]
            if not 10 <= gap <= 60:
                continue
            hw = min(4.0, gap / 2.0)
            s, e = max(0.0, a["timestamp_sec"] - hw), min(b["timestamp_sec"] + hw, dur - 0.1)
            if e - b["timestamp_sec"] + hw < 1:
                continue
            if any(s <= te and e >= ts for ts, te in taken) or (chosen and s <= chosen[-1][3]):
                stats["overlap"] += 1
                continue
            chosen.append((i, a, b, e, hw))
        if chosen:
            cands[uid] = (part, chosen)
            stats[f"videos_{part}"] += 1
            stats[f"videos_{part}_{'old' if group_part.get(g) else 'new'}"] += 1
    pool = sum(len(c) for _, c in cands.values())
    print(f"[candidates] {dict(stats)} pool={pool}", flush=True)

    k = 1
    while sum(min(len(c), k) for _, c in cands.values()) < args.target_new_pairs:
        if k > 10000:
            raise SystemExit(f"pool {pool} < --target_new_pairs {args.target_new_pairs}")
        k += 1
    print(f"[select] K={k} pairs/video -> {sum(min(len(c), k) for _, c in cands.values())}", flush=True)

    index, pairs = collections.defaultdict(list), []
    for uid in sorted(cands):
        part, chosen = cands[uid]
        if len(chosen) > k:
            step = len(chosen) / k
            chosen = [chosen[int(j * step)] for j in range(k)]
        events = [(n["timestamp_sec"], n["timestamp_sec"], clean_caption(n["narration_text"])) for n in narr_list(uid)]
        events = [e for e in events if e[2]]
        for i, a, b, e, hw in chosen:
            past = [max(0.0, a["timestamp_sec"] - hw), a["timestamp_sec"] + hw]
            fut = [b["timestamp_sec"] - hw, e]
            pid = f"ego4d_exp2_narration_{uid}_{i}"
            ans = clean_caption(b["narration_text"])
            d, why = pick_distractor(ans, past, fut, events, rng)
            index[uid] += [{"pid": pid + "__past", "source": "narration", "past_times": past},
                           {"pid": pid + "__future", "source": "narration", "past_times": fut}]
            pairs.append({"pid": pid, "video_uid": uid, "part": part, "source": "narration",
                          "goal_category": goal.get(uid), "past_segment": past, "future_segment": fut,
                          "past_label": a["narration_text"], "future_label": b["narration_text"],
                          "correct_caption": ans, "distractor_caption": d, "distractor_kind": why})
    for part in ("train", "val"):
        sub = [p for p in pairs if p["part"] == part]
        u = {p["video_uid"] for p in sub}
        print(f"[new] {part}: videos={len(u)} pairs={len(sub)} "
              f"with_distractor={sum(p['distractor_caption'] is not None for p in sub)} "
              f"clip_hours={sum(p['past_segment'][1]-p['past_segment'][0]+p['future_segment'][1]-p['future_segment'][0] for p in sub)/3600:.1f}")
    print(f"[new] videos to download: {len(index)}", flush=True)
    for r in rng.sample(pairs, 8):
        print(f"[sample] past={clean_caption(r['past_label'])} | answer={r['correct_caption']} | wrong={r['distractor_caption']}")
    if not args.dry_run:
        write(args.out_index, index)
        write(args.out_pairs, pairs)


if __name__ == "__main__":
    main()
