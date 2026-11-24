#!/usr/bin/env python3
"""First thing to run with a new clue_cnn.onnx: does it load in the ROS Python, how fast is it, how accurate?
 
  python3 tools/check_model.py --model models/clue_cnn.onnx --npz ~/clue_data/real_test.npz
"""
import argparse
import importlib
import os
import sys
import time
 
import numpy as np
 
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from controller_pkg.clue import reader as r  # noqa: E402
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--npz")
    a = ap.parse_args()
 
    for mod in ("numpy", "cv2", "onnxruntime", "cv_bridge", "rclpy"):
        try:
            m = importlib.import_module(mod)
            print(f"import {mod:12s} ok  {getattr(m, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            print(f"import {mod:12s} FAILED: {e}")
 
    net = r.CellNet(os.path.expanduser(a.model))
    x = np.random.default_rng(0).integers(0, 255, (r.N_CELLS, r.OUT_H, r.OUT_W), dtype=np.uint8)
    net.predict_arrays(x)                                       # warm-up
    t0 = time.perf_counter()
    for _ in range(100):
        out = net.predict_arrays(x)
    print(f"output shape {out.shape}, rows sum to 1: {np.allclose(out.sum(1), 1, atol=1e-3)}, "
          f"{(time.perf_counter() - t0) * 10:.2f} ms per face (18 cells)")
 
    if a.npz:
        d = np.load(os.path.expanduser(a.npz))
        xs, ys = d["x"], d["y"]
        pred = np.concatenate([net.predict_arrays(xs[i:i + 900]).argmax(1) for i in range(0, len(xs), 900)])
        ok = pred == ys
        nb = ys != r.BLANK
        print(f"cells: {len(ys)}  accuracy {ok.mean():.4f}  non-blank {ok[nb].mean():.4f}")
        face_ok = ok.reshape(-1, r.N_CELLS)
        print(f"faces: {len(face_ok)}  all 18 cells right {face_ok.all(1).mean():.3f}  "
              f"all 12 value cells right {face_ok[:, 6:].all(1).mean():.3f}")
        wrong = {}
        for t, q in zip(ys[~ok], pred[~ok]):
            wrong[(r.LABELS[t], r.LABELS[q])] = wrong.get((r.LABELS[t], r.LABELS[q]), 0) + 1
        print("most common mistakes:", sorted(wrong.items(), key=lambda kv: -kv[1])[:8])
 
 
if __name__ == "__main__":
    main()
 