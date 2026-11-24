"""Per-board evidence accumulation, decoding and the submit/don't-submit policy.
 
Pure numpy: no ROS, no model, so it can be tested offline (tools/eval_passes.py).
 
  BoardTrack  collects the network output of every frame in which one board was seen
              (cell i is the same character in every frame, because every frame is warped
              into the same texture frame), then decodes: type word + value string + confidence.
  ClueBook    remembers what was already submitted and decides whether a new reading is worth sending.
"""
from dataclasses import dataclass
 
import numpy as np
 
from . import reader as r
 
TYPE_MARGIN = 3.0                  # min log-prob gap (summed over 6 cells) between best and 2nd type word
_TYPE_IDS = [[r.LABELS.index(c) for c in w] + [r.BLANK] * (6 - len(w)) for w in r.TYPES]
 
 
@dataclass
class Result:
    type_id: int            # 1-8, or 0 if the type word is not clearly one of the 8
    type_margin: float
    value: str              # decoded value, spaces removed
    value_conf: float       # weakest value cell, geometric-mean posterior (0-1)
    n: int                  # frames used
    best_width: float       # widest face seen, px
 
 
class BoardTrack:
    def __init__(self, t):
        self.t0 = self.last_t = t
        self.logp = np.zeros((r.N_CELLS, r.N_CLASSES))
        self.wsum, self.n, self.best_width = 0.0, 0, 0.0
 
    def add(self, probs, width, t):
        """probs: (18, 37) network output for one frame. Wider face = sharper = more weight."""
        w = min((width / 200.0) ** 2, 4.0)
        self.logp += w * np.log(np.clip(probs, 1e-6, 1.0))
        self.wsum += w
        self.n += 1
        self.last_t = t
        self.best_width = max(self.best_width, width)
 
    def result(self, type_margin=TYPE_MARGIN):
        avg = self.logp / max(self.wsum, 1e-9)                      # average log-prob per cell and class
        post = np.exp(avg - avg.max(axis=1, keepdims=True))
        post /= post.sum(axis=1, keepdims=True)                     # normalised geometric mean
        scores = np.array([sum(avg[i, c] for i, c in enumerate(ids[:6])) for ids in _TYPE_IDS])
        order = np.argsort(scores)[::-1]
        margin = float(scores[order[0]] - scores[order[1]])
        type_id = int(order[0]) + 1 if margin >= type_margin else 0
        val = post[6:]
        text = "".join(r.LABELS[i] for i in val.argmax(axis=1) if i != r.BLANK)
        return Result(type_id, margin, text, float(val.max(axis=1).min()), self.n, self.best_width)
 
 
class ClueBook:
    def __init__(self, min_conf=0.5, min_frames=3):
        self.min_conf, self.min_frames = min_conf, min_frames
        self.best = {}                 # location -> confidence of the reading already submitted
        self.count = 0                 # boards finished so far (fallback id)
 
    def decide(self, res):
        """Return (dict(loc, text, how) or None, reason string for the log)."""
        if res.n < self.min_frames:
            return None, f"only {res.n} frame(s)"
        self.count += 1
        if res.type_id:
            loc = res.type_id
            how = "type" if loc == self.count else f"type (board count says {self.count})"
        else:
            loc, how = self.count, "board count (type word unclear)"
        if not 1 <= loc <= 8:
            return None, f"location {loc} out of range"
        if not res.value:
            return None, "empty value"
        if res.value_conf < self.min_conf:
            return None, f"confidence {res.value_conf:.2f} < {self.min_conf}"
        if res.value_conf <= self.best.get(loc, -1.0):
            return None, f"not better than the earlier reading ({self.best[loc]:.2f})"
        self.best[loc] = res.value_conf
        return {"loc": loc, "text": res.value, "how": how}, "ok"
 