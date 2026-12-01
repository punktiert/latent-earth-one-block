"""A second count of the blind reading by separate code (no function shared with ablate_read28.py or marks28.py):
the readers' rectangles painted on 48 x 48 arrays, the chimneys of 24 November as connected groups (scipy.ndimage, touching at a
side or corner), a chimney met when the new marks, grown by one cell, touch it.    python ablate_read28_check.py"""
import csv, glob, json, os
import numpy as np
from scipy import ndimage

H = os.path.dirname(os.path.abspath(__file__)); RD = os.path.join(H, "..", "marking", "ablate_read", "out")
new = {}
for f in sorted(glob.glob(os.path.join(RD, "batch_*.json"))):
    for n, r in json.load(open(f, encoding="utf-8")).items():
        a = np.zeros((48, 48), bool)
        for r0, r1, c0, c1 in r["chimney"]:
            a[r0:r1 + 1, c0:c1 + 1] = True
        assert n not in new; new[n] = a
z = np.load(os.path.join(H, "..", "handoff", "ablate", "ablate_cells.npz")); ref = {str(t): z["chimney"][i].reshape(48, 48) for i, t in enumerate(z["tile_id"])}
eight = np.ones((3, 3), bool); tot = {}; n_ref = 0
for k in csv.DictReader(open(os.path.join(H, "ablate_read", "key.csv"), encoding="utf-8")):
    lab, n = ndimage.label(ref[k["tile_id"]], structure=eight); grown = ndimage.binary_dilation(new[k["name"]], structure=eight)
    met = sum(bool((grown & (lab == i)).any()) for i in range(1, n + 1)); t = tot.setdefault(k["arm"], [0, 0]); t[0] += met; t[1] += n
first = json.load(open(os.path.join(H, "ablate_read", "ablate_read28.json")))["arms"]; ok = True
for a, (m, n) in tot.items():
    same = (m == first[a]["met"] and n == first[a]["chimneys"]); ok &= same; print(f"{a:8s} {m} of {n}  first count {first[a]['met']} of {first[a]['chimneys']}  {'same' if same else 'DIFFERS'}")
json.dump(dict(what="second count by separate code", arms={a: dict(met=m, chimneys=n) for a, (m, n) in tot.items()}, same_as_first_count=bool(ok)), open(os.path.join(H, "ablate_read", "ablate_read28_check.json"), "w"), indent=1)
assert ok
