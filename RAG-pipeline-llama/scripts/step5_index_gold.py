#!/usr/bin/env python3
"""
Step 5 (gold): the passage index the app reads, with the EXPERT GOLD labels (evalkit.load_gold: first pass,
with the adjudicated passages replaced) for all 59 lectures. Same columns as step5_index_cascade.py, so
gitaground.py needs no change; the app loads it with GitaGround("gold").

Writes results/step5_index_gold.csv and results/step5_segments_gold.csv. Does not touch step5_index_all.csv
(the GitaGround-3L + Sol index evaluated in the paper's E7).

Primary verse of a passage with several gold verses: the one with the most faithful mention type
(T1 before T2 ... T5), ties by verse number; the others are secondary verses, together with the string
anchors (as in the other indexes). Gold labels carry no probability: p_primary = 1, p_off empty.

Usage
    python scripts/step5_index_gold.py
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))

from evalkit import LECTURES_NEW, UNITS, UNITS_HELDOUT, load_csv, load_gold  # noqa: E402
from catalogue import THEMES  # noqa: E402

ORIGINAL_SPEAKER = {"kn": "original Kannada speaker", "en": "original English speaker"}
RES = os.path.join(HERE, "results")
TIER_ORDER = {"T1": 1, "T2": 2, "T3": 3, "T4": 4, "T5": 5}


def vnum(ref):
    return int(ref.split(".")[1])


def main():
    grid = {u["unit_id"]: u for u in load_csv(UNITS) + load_csv(UNITS_HELDOUT)}
    speaker = {r["video_file"]: r["speaker"] for r in load_csv(LECTURES_NEW)}
    theme = {r["verse_id"]: (r["theme_id"], r["theme_name"]) for r in load_csv(THEMES)}
    _, gold, _ = load_gold()
    missing = [u for u in grid if u not in gold]
    assert not missing, f"{len(missing)} passages have no gold label, e.g. {missing[:3]}"

    by_video = {}
    for u in grid.values():
        by_video.setdefault(u["video_file"], []).append(u)
    lectures = {v: [u["unit_id"] for u in sorted(us, key=lambda u: int(u["unit_index"]))]
                for v, us in sorted(by_video.items())}

    z = np.load(os.path.join(RES, "step2_features.npz"))
    refs_all = list(z["refs"])
    frow = {u: i for i, u in enumerate(z["unit_ids"])}

    passages, segments = [], []
    for v, us in lectures.items():
        lang = grid[us[0]]["language"]
        words = np.cumsum([0] + [int(grid[u]["n_words"]) for u in us])
        total = int(words[-1])
        seg = None
        for k, u in enumerate(us):
            g = {r: t for r, t in gold[u].items() if r.startswith("BG 2.")}
            labels = sorted(g, key=lambda r: (TIER_ORDER.get(g[r], 9), vnum(r)))
            primary = labels[0] if labels else "OFF"
            tid, tname = theme.get(primary.replace("BG ", ""), ("", ""))
            anchors = [refs_all[j] for j in np.flatnonzero(z["anchor"][frow[u]])] if u in frow else []
            secondary = sorted({r for r in anchors + labels[1:] if r != primary}, key=vnum)
            if seg is None or seg["primary_verse"] != primary:
                seg = dict(segment_id=f"{v}_s{len(segments):03d}", video_file=v, primary_verse=primary,
                           theme_id=tid, first_unit=u, last_unit=u, dwell=0, effective_dwell=0.0,
                           pos_start=round(words[k] / total, 4))
                segments.append(seg)
            seg["last_unit"], seg["dwell"] = u, seg["dwell"] + 1
            seg["effective_dwell"] = round(seg["effective_dwell"] + 1.0, 3)
            seg["pos_end"] = round(words[k + 1] / total, 4)
            passages.append(dict(
                unit_id=u, video_file=v, language=lang,
                speaker=speaker.get(v, ORIGINAL_SPEAKER[lang]),
                tradition=grid[u]["tradition"], unit_index=grid[u]["unit_index"],
                primary_verse=primary, p_primary=1.0, p_off="",
                theme_id=tid, theme_name=tname, secondary_verses=";".join(secondary),
                segment_id=seg["segment_id"], word_start=int(words[k]), word_end=int(words[k + 1]),
                lecture_words=total, pos_start=round(words[k] / total, 4),
                pos_end=round(words[k + 1] / total, 4)))

    for name, rows_ in (("index", passages), ("segments", segments)):
        out = os.path.join(RES, f"step5_{name}_gold.csv")
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_[0]))
            w.writeheader()
            w.writerows(rows_)
        print(f"  wrote -> {os.path.relpath(out, HERE)}  ({len(rows_)} rows)")
    vs = [s for s in segments if s["primary_verse"] != "OFF"]
    print(f"  {len(lectures)} lectures, {len(passages)} passages, "
          f"{sum(p['primary_verse'] == 'OFF' for p in passages)} digressions, {len(segments)} segments, "
          f"{len({s['primary_verse'] for s in vs})} distinct verses")


if __name__ == "__main__":
    main()
