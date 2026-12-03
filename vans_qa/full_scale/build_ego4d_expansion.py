"""Plans the Ego4D expansion. CPU only, downloads nothing. Two outputs:

1. From the 8,412 cached pairs (step 0):
   --out_reverse  video-disjoint reverse split {train,val,test} of pids
   --out_forward  forward 2-way QA rows {train,val,test}
   Videos of the old Ego4D forward tests are held out as test; a group of
   related uids (multi-camera / grp-* videos) always stays in one part.
2. --out_index: clips to download for NEW videos, in
   fetch_ego4d_past_clips.py's by-video index format (pids end in __past or
   __future), plus --out_pairs with each pair's labels and part
   (goalstep_val -> test, unused narrated hands-on videos -> train/val).

Forward distractors follow the v3 rule: another caption of the same video,
never one shown on screen in the past window or equal to the answer, a later
one preferred. Rows without one are dropped. Nearly equal captions (token
Jaccard > 0.6) count as equal.
"""
import argparse
import collections
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_ego4d_longaxis import (  # noqa: E402
    load_goalstep_annotations, select_shortaxis_pairs_goalstep, select_shortaxis_pairs_narration,
)

HANDS_ON = re.compile(r"cook|bak|clean|craft|carpent|mechanic|garden|sew|knit|repair|assembl|construct", re.I)


def clean_caption(text):
    """Returns a usable caption or None (other people's actions, unsure, too short)."""
    t = (text or "").strip()
    if t.startswith("#"):
        if not re.match(r"#\s*C\b", t, re.I) or "#unsure" in t.lower():
            return None
        t = re.sub(r"^#\s*C\s+(C\s+)?", "", t, flags=re.I)
    if re.search(r"#", t):
        return None
    t = re.sub(r"\s+", " ", t).strip(" .")
    if len(t.split()) < 2:
        return None
    return t[0].upper() + t[1:]


def similar(a, b):
    x, y = (set(re.findall(r"[a-z]+", s.lower())) for s in (a, b))
    return len(x & y) > 0.6 * max(1, len(x | y))


def pick_distractor(answer, past, future, events, rng):
    """events: [(start, end, caption)]; past/future: (start, end) seconds."""
    def overlaps(s, e, w):
        return s <= w[1] and e >= w[0]
    on_screen = [c for s, e, c in events if overlaps(s, e, past)]
    ok = [(s, e, c) for s, e, c in events
          if not overlaps(s, e, past) and not overlaps(s, e, future)
          and not similar(c, answer) and not any(similar(c, o) for o in on_screen)]
    later = [c for s, e, c in ok if s > future[1]]
    earlier = [c for s, e, c in ok if e < past[0]]
    # on-screen match: the answer itself must not describe the past window either
    if any(similar(answer, o) for o in on_screen):
        return None, "answer_on_screen"
    if later:
        return rng.choice(later), "later"
    if earlier:
        return rng.choice(earlier), "earlier"
    return None, "no_candidate"


def question(goal):
    return (f"This is first-person video of someone doing {(goal or 'an everyday activity').lower()}. "
            f"Based on the video I just sent, what should I do next?")


def write(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(path + ".tmp", path)
    print(f"[OK] wrote {path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    R = "/data/raw_data"
    root = "/data/vans_work_ego4d_reverse_guided"
    ann = f"{R}/ego4d_annotations"
    ap.add_argument("--past_index", default=f"{root}/past_clips/index_by_video.json")
    ap.add_argument("--clips_root", default=f"{root}/past_clips")
    ap.add_argument("--out_reverse", default=f"{R}/qa_split_ego4d_reverse_videosplit.json")
    ap.add_argument("--out_forward", default=f"{R}/qa_split_ego4d_forward_existing.json")
    ap.add_argument("--out_index", default=f"{R}/ego4d_expansion_index.json")
    ap.add_argument("--out_pairs", default=f"{R}/ego4d_expansion_pairs.json")
    ap.add_argument("--max_window_seconds", type=float, default=60.0)
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if os.path.exists(args.out_index):
        # clips on disk are named by pid only: a rebuilt index could give a pid a different window
        ap.error(f"{args.out_index} exists and clips were cut from it; pass new --out_* paths")
    rng = random.Random(args.seed)

    meta = {v["video_uid"]: v for v in json.load(open(f"{ann}/ego4d.json"))["videos"]}
    narr = json.load(open(f"{ann}/v2/annotations/narration.json"))
    narr = narr.get("videos", narr)
    gs_train = load_goalstep_annotations(f"{ann}/v2/annotations/goalstep_train.json")
    gs_val = load_goalstep_annotations(f"{ann}/v2/annotations/goalstep_val.json")

    # uids sharing footage or a recording session -> one group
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

    gs_events = {}
    for v in gs_train + gs_val:
        ev = [(s["start_time"], s["end_time"], clean_caption(s.get("step_description") or s.get("step_category")))
              for s in v.get("segments") or []]
        gs_events[v["video_uid"]] = [e for e in ev if e[2]]
    goal = {v["video_uid"]: v.get("goal_category") for v in gs_train + gs_val}

    def narr_list(uid):
        x = narr.get(uid) or {}
        return ((x.get("narration_pass_1") or {}).get("narrations")
                or (x.get("narration_pass_2") or {}).get("narrations") or [])

    def events_for(source, uid):
        if source == "goalstep":
            return gs_events.get(uid, [])
        out = [(n["timestamp_sec"], n["timestamp_sec"], clean_caption(n["narration_text"])) for n in narr_list(uid)]
        return [e for e in out if e[2]]

    # ---- step 0: existing pairs -------------------------------------------
    cached = json.load(open(args.past_index))
    used = {find(u) for u in cached}
    old_test = set()
    for p in ("qa_split_ego4d.json", "qa_split_ego4d_narration.json"):
        for x in json.load(open(f"{R}/{p}"))["test"]:
            old_test.add(find(re.search(r"(?:goalstep|narration)_(.+)_\d+$", x["pid"]).group(1)))
    groups = sorted(used - old_test)
    rng.shuffle(groups)
    val_groups = set(groups[: int(round(0.1 * len(groups)))])

    def part_of(uid):
        g = find(uid)
        return "test" if g in old_test else ("val" if g in val_groups else "train")

    # re-run the original selection to recover labels and windows by pid
    labels = {}
    sel = [("goalstep", p) for p in select_shortaxis_pairs_goalstep(gs_train, 0, 60, 3)] + \
          [("narration", p) for p in select_shortaxis_pairs_narration(narr, 10, 60, 3, 8.0, 2)]
    for source, p in sel:
        labels[f"ego4d_shortaxis_{source}_{p['video_uid']}_{p['pair_idx']}"] = (source, p)

    rev = {"train": [], "val": [], "test": []}
    fwd = {"train": [], "val": [], "test": []}
    stats = collections.Counter()
    for uid in sorted(cached):
        for it in cached[uid]:
            part = part_of(uid)
            rev[part].append({"pid": it["pid"]})
            got = labels.get(it["pid"])
            if got is None:
                stats["no_label"] += 1
                continue
            source, p = got
            # the re-selected pair must be the very one that was cached
            if abs(p["past_segment"][0] - it["past_times"][0]) > 1.5:
                stats["window_mismatch"] += 1
                continue
            ans = clean_caption(p["future_label"])
            if ans is None:
                stats[f"{source}:bad_caption"] += 1
                continue
            d, why = pick_distractor(ans, p["past_segment"], p["future_segment"], events_for(source, uid), rng)
            stats[f"{source}:{why}"] += 1
            if d is None:
                continue
            fwd[part].append({
                "pid": it["pid"], "video_uid": uid,
                "in_clip": os.path.join(args.clips_root, source, it["pid"] + ".mp4"), "out_clip": None,
                "question": question(goal.get(uid)), "correct_caption": ans, "distractor_caption": d,
                "past_caption": clean_caption(p["past_label"]), "difficulty": "hard",
                "source": source, "distractor_kind": why})
    print("[step0] reverse", {k: len(v) for k, v in rev.items()}, "forward", {k: len(v) for k, v in fwd.items()})
    print("[step0] forward by source", collections.Counter((k, r["source"]) for k, v in fwd.items() for r in v))
    print("[step0]", dict(stats), flush=True)
    vids = {k: {find(re.search(r"(?:goalstep|narration)_(.+)_\d+$", r["pid"]).group(1)) for r in v} for k, v in rev.items()}
    assert not (vids["train"] & vids["val"] or vids["train"] & vids["test"] or vids["val"] & vids["test"])
    write(args.out_reverse, rev)
    write(args.out_forward, fwd)

    # ---- new videos --------------------------------------------------------
    blocked = used | old_test
    test_vids = [v for v in gs_val if find(v["video_uid"]) not in blocked]
    test_groups = {find(v["video_uid"]) for v in test_vids}
    blocked |= test_groups
    train_uids = [u for u, v in meta.items() if find(u) not in blocked and len(narr_list(u)) >= 20
                  and HANDS_ON.search(" ".join(v.get("scenarios") or []))]
    tg = sorted({find(u) for u in train_uids})
    rng.shuffle(tg)
    new_val = set(tg[: int(round(args.val_frac * len(tg)))])
    # Keep only caption-usable narrations, so pairs aren't picked on lines that get dropped later.
    filt = {u: {"narration_pass_1": {"narrations": [n for n in narr_list(u) if clean_caption(n["narration_text"])]}}
            for u in train_uids}
    new = [("goalstep", p, "test") for p in select_shortaxis_pairs_goalstep(test_vids, 0, 60, 3)] + \
          [("narration", p, "val" if find(p["video_uid"]) in new_val else "train")
           for p in select_shortaxis_pairs_narration(filt, 10, 60, 3, 8.0, 20)]
    index, pairs = collections.defaultdict(list), []
    for source, p, part in new:
        uid, dur = p["video_uid"], float(meta.get(p["video_uid"], {}).get("duration_sec") or 1e9)
        ps, pe = p["past_segment"]
        fs, fe = p["future_segment"]
        ps, fe = max(ps, pe - args.max_window_seconds), min(fe, fs + args.max_window_seconds, dur - 0.1)
        if pe - ps < 1 or fe - fs < 1:
            stats["new:too_short"] += 1
            continue
        pid = f"ego4d_exp_{source}_{uid}_{p['pair_idx']}"
        ans = clean_caption(p["future_label"])
        d, why = (None, "bad_caption") if ans is None else \
            pick_distractor(ans, p["past_segment"], p["future_segment"], events_for(source, uid), rng)
        index[uid] += [{"pid": pid + "__past", "source": source, "past_times": [ps, pe]},
                       {"pid": pid + "__future", "source": source, "past_times": [fs, fe]}]
        pairs.append({"pid": pid, "video_uid": uid, "part": part, "source": source, "goal_category": goal.get(uid),
                      "past_segment": [ps, pe], "future_segment": [fs, fe], "past_label": p["past_label"],
                      "future_label": p["future_label"], "correct_caption": ans, "distractor_caption": d,
                      "distractor_kind": why})
    for part in ("test", "val", "train"):
        sub = [p for p in pairs if p["part"] == part]
        u = {p["video_uid"] for p in sub}
        print(f"[new] {part}: videos={len(u)} pairs={len(sub)} with_distractor={sum(p['distractor_caption'] is not None for p in sub)} "
              f"video_hours={sum(meta[x]['duration_sec'] for x in u if x in meta)/3600:.0f} "
              f"clip_hours={sum(p['past_segment'][1]-p['past_segment'][0]+p['future_segment'][1]-p['future_segment'][0] for p in sub)/3600:.1f}")
    seen = {meta[u].get("fb_participant_id") for u in cached if u in meta} - {None}
    tv = {p["video_uid"] for p in pairs if p["part"] == "test"}
    print(f"[new] test videos whose camera wearer also appears in cached videos: "
          f"{sum(meta.get(u, {}).get('fb_participant_id') in seen for u in tv)}/{len(tv)}")
    write(args.out_index, index)
    write(args.out_pairs, pairs)
    for s in ("goalstep", "narration"):
        for r in rng.sample([r for r in fwd["train"] if r["source"] == s], 6):
            print(f"[sample {s}] past={r['past_caption']} | answer={r['correct_caption']} | wrong={r['distractor_caption']} ({r['distractor_kind']})")


if __name__ == "__main__":
    main()
