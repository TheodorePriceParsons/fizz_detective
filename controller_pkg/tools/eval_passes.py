#!/usr/bin/env python3
"""Replay the tagged real passes through CNN -> BoardTrack and compare with the truth.
 
This is the node's decision logic without ROS: it tells you how much multi-frame voting helps
over a single frame, and which min_conf to choose (accuracy vs coverage).
 
  python3 tools/eval_passes.py --model models/clue_cnn.onnx [--root ~/clue_data/real]
"""
import argparse
import csv
import glob
import os
import re
import sys
 
import cv2
import numpy as np
 
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from controller_pkg.clue import reader as r  # noqa: E402
from controller_pkg.clue.tracker import BoardTrack  # noqa: E402
 
 
def load_passes(root):
    """[(launch, pass, sign, truth_value, [(png, width)])] for every tagged pass."""
    out = []
    for ldir in sorted(d for d in glob.glob(os.path.join(os.path.expanduser(root), "*")) if os.path.isdir(d)):
        csv_path = os.path.join(ldir, "clues.csv")
        if not os.path.exists(csv_path):
            continue
        with open(csv_path) as f:
            rows = [row for row in csv.reader(f) if len(row) >= 2][:8]
        for pdir in sorted(glob.glob(os.path.join(ldir, "pass_*_sign[1-8]"))):
            sign = int(re.search(r"_sign(\d)$", pdir).group(1))
            truth = "".join(c for c in rows[sign - 1][1].upper()[:12] if c.isalnum())
            files = [(fn, int(re.search(r"_w(\d+)", fn).group(1)) if re.search(r"_w(\d+)", fn) else 150)
                     for fn in sorted(glob.glob(os.path.join(pdir, "*.png")))]
            out.append((os.path.basename(ldir), os.path.basename(pdir), sign, truth, files))
    return out
 
 
def evaluate(passes, predict):
    rows, single_ok, single_n = [], 0, 0
    for launch, name, sign, truth, files in passes:
        tr = BoardTrack(0.0)
        for k, (fn, w) in enumerate(files):
            probs = predict(cv2.imread(fn))
            tr.add(probs, w, float(k))
            one = BoardTrack(0.0)
            one.add(probs, w, 0.0)
            single_ok += one.result().value == truth
            single_n += 1
        res = tr.result()
        rows.append((launch, name, sign, truth, res))
        print(f"{launch[-15:]} {name:18s} truth={truth:12s} read={res.value:12s} conf={res.value_conf:.2f} "
              f"type_id={res.type_id} (want {sign}) frames={res.n} {'OK' if res.value == truth else 'WRONG'}")
    n = len(rows)
    if not n:
        print("no tagged passes found")
        return
    ok = np.array([res.value == truth for _, _, _, truth, res in rows])
    conf = np.array([res.value_conf for *_, res in rows])
    print(f"\npasses: {n}   value exact (voted): {ok.mean():.3f}   "
          f"single frames exact: {single_ok / max(single_n, 1):.3f}   "
          f"type id right: {np.mean([res.type_id == s for _, _, s, _, res in rows]):.3f}")
    for t in (0.3, 0.5, 0.7, 0.9):
        m = conf >= t
        print(f"  min_conf {t}: submits {m.mean():.2f} of passes, {ok[m].mean() if m.any() else float('nan'):.3f} of those correct")
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", default="~/clue_data/real")
    a = ap.parse_args()
    net = r.CellNet(os.path.expanduser(a.model))
    evaluate(load_passes(a.root), net.predict_face)
 
 
if __name__ == "__main__":
    main()
 