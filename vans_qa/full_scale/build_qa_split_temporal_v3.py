"""Rebuilds qa_split_temporal.json's HARD distractors without the on-screen caption.

build_qa_pairs_temporal.py draws each hard distractor uniformly from the other
anchors of the same video. Most videos have only a few anchors, so the anchor
just before this one -- whose answer is the caption of THIS row's input clip --
is picked very often: 2,527 of the 4,053 train rows whose input-clip caption
is known (62%) have the on-screen caption as the distractor. A model can then
lower the loss by "avoid the caption that matches what is shown", which never
needs temporal reasoning and inverts on easy rows (where the correct caption is
the one that matches the video): easy val fell below chance in job-72 (0.16 at
step 4500) and job-186 (0.25).

This keeps every row's anchor, question, correct caption, easy distractor and
train/val/test assignment, and only replaces hard distractors. Candidates are
the captions of the same video's other clips, excluding the input clip's own
caption and any caption equal to the correct one; a LATER clip (after the
answer clip) is preferred, otherwise an earlier one (before the input clip).
Rows with no candidate are dropped from every split (an anchor's easy/hard
val/test pair is dropped together) and counted.
"""
import argparse
import collections
import json
import os
import random


def clip_key(path):
    """'/.../clips/<video>/<k>.mp4' -> ('<video>', k)"""
    parts = path.rstrip("/").split("/")
    return parts[-2], int(os.path.splitext(parts[-1])[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in_split", default="/data/raw_data/qa_split_temporal.json")
    ap.add_argument("--out", default="/data/raw_data/qa_split_temporal_v3.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(args.in_split) as f:
        split = json.load(f)

    # caption of every clip that is some row's answer clip, grouped by video
    clips_by_video = collections.defaultdict(dict)
    for part in ("train", "val", "test"):
        for it in split[part]:
            v, k = clip_key(it["out_clip"])
            clips_by_video[v][k] = it["correct_caption"]

    rng = random.Random(args.seed)
    new_hard = {}  # pid -> distractor, one draw per anchor (val/test pairs share it)
    stats = collections.Counter()

    def pick(it):
        if it["pid"] in new_hard:
            return new_hard[it["pid"]]
        v, k_in = clip_key(it["in_clip"])
        _, k_out = clip_key(it["out_clip"])
        caps = clips_by_video[v]
        on_screen = caps.get(k_in)
        ok = {k: c for k, c in caps.items()
              if k not in (k_in, k_out) and c != it["correct_caption"] and c != on_screen}
        later = [c for k, c in sorted(ok.items()) if k > k_out]
        earlier = [c for k, c in sorted(ok.items()) if k < k_in]
        if later:
            choice, kind = rng.choice(later), "later"
        elif earlier:
            choice, kind = rng.choice(earlier), "earlier"
        else:
            choice, kind = None, "none"
        stats[kind] += 1
        new_hard[it["pid"]] = choice
        return choice

    out = {k: v for k, v in split.items() if k not in ("train", "val", "test")}
    for part in ("train", "val", "test"):
        rows = []
        dropped_pids = set()
        for it in split[part]:
            if it.get("difficulty") == "hard":
                d = pick(it)
                if d is None:
                    dropped_pids.add(it["pid"])
                    continue
                rows.append({**it, "distractor_caption": d})
            else:
                rows.append(it)
        rows = [r for r in rows if r["pid"] not in dropped_pids]
        out[part] = rows
        diff = collections.Counter(r.get("difficulty") for r in rows)
        print(f"[{part}] {len(split[part])} -> {len(rows)} rows {dict(diff)} "
              f"(dropped {len(dropped_pids)} anchors with no valid hard distractor)", flush=True)

    on_screen_left = 0
    for part in ("train", "val", "test"):
        for it in out[part]:
            if it.get("difficulty") == "hard":
                v, k_in = clip_key(it["in_clip"])
                if clips_by_video[v].get(k_in) == it["distractor_caption"]:
                    on_screen_left += 1
    print(f"[INFO] hard distractor source: {dict(stats)}; on-screen captions left: {on_screen_left}", flush=True)

    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f)
    os.replace(tmp, args.out)
    print(f"[OK] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
