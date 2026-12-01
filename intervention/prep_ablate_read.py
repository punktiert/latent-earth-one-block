"""The 440 pictures of the ablation on the workstation (40 test pictures x 11 arms), made ready for a blind reading (27 Nov 2026).

Each picture gets a name that says nothing (q001 ... q440) and is written as a ruler picture (the readers' grid of 24 November,
readers/ruler.py). 20 lists of 22 pictures: every list holds two pictures of each arm and 22 different scenes, so no reader sees
one scene twice and every reader sees every arm. The key (which name is which picture of which arm) is written outside the
folder the readers work in.

    python prep_ablate_read.py      -> marking/ablate_read/ruler/qNNN.jpg, ablate_read/batches.json, ablate_read/brief.md
                                       analysis/ablate_read/key.csv (closed until the reading is done)
"""
import csv, hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "readers"))
from ruler import ruler  # noqa: E402

NAS = "//DATA"; CAP = NAS + "/flux_hook/ablate"
ARMS = ["none", "n1", "n38", "n100", "r38_0", "r38_1", "r38_2", "dir", "rdir_0", "rdir_1", "rdir_2"]; SEED = 20261127
OUT = os.path.join(HERE, "ablate_read"); KEYDIR = os.path.join(HERE, "..", "analysis", "ablate_read")

tiles = [r["tile_id"] for r in csv.DictReader(open(os.path.join(HERE, "..", "handoff", "ablate", "ablate_pictures.csv"), encoding="utf-8"))]
assert len(tiles) == 40 and len(set(tiles)) == 40
rng = np.random.default_rng(SEED); os.makedirs(os.path.join(OUT, "ruler"), exist_ok=True); os.makedirs(os.path.join(OUT, "out"), exist_ok=True); os.makedirs(KEYDIR, exist_ok=True)

# 20 pairs of scenes; arm a's pair p goes to list (p + shift[a]) mod 20, the 11 shifts all different
pairs = rng.permutation(40).reshape(20, 2); shift = rng.choice(20, len(ARMS), replace=False); lists = [[] for _ in range(20)]
for a, arm in enumerate(ARMS):
    for p in range(20):
        for s in pairs[p]:
            lists[(p + int(shift[a])) % 20].append((arm, tiles[int(s)]))
for L in lists:
    assert len(L) == 22 and len({t for _, t in L}) == 22 and all(sum(1 for a, _ in L if a == arm) == 2 for arm in ARMS)
for L in lists:
    rng.shuffle(L)
order = rng.permutation(20); n = 0; key = []; batches = []
for b, i in enumerate(order, 1):
    names = []
    for arm, t in lists[int(i)]:
        n += 1; name = f"q{n:03d}"; src = f"{CAP}/{arm}/img768/{t}.jpg"; dst = os.path.join(OUT, "ruler", name + ".jpg")
        if not os.path.exists(dst):
            ruler(src).save(dst, quality=88)
        key.append(dict(name=name, batch=b, arm=arm, tile_id=t, md5_source=hashlib.md5(open(src, "rb").read()).hexdigest())); names.append(name)
    batches.append(names)
assert n == 440 and len({(k["arm"], k["tile_id"]) for k in key}) == 440
with open(os.path.join(KEYDIR, "key.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(key[0])); w.writeheader(); w.writerows(key)
json.dump(batches, open(os.path.join(OUT, "batches.json"), "w"))

# the brief of 24 November, word for word, with the folder and the example name changed
brief = open(os.path.join(HERE, "readers", "brief.md"), encoding="utf-8").read()
old = r"`ROOT\Paper\marking\readers\ruler\<name>.jpg`, one per picture (for example `p003.jpg`)."
assert old in brief and brief.count('"p000"') == 1 and brief.count("`p000`") == 1
brief = brief.replace(old, r"`ROOT\Paper\marking\ablate_read\ruler\<name>.jpg`, one per picture (for example `q003.jpg`).").replace('"p000"', '"q000"').replace("`p000`", "`q000`")
open(os.path.join(OUT, "brief.md"), "w", encoding="utf-8").write(brief)
print(f"{n} ruler pictures in {OUT}/ruler; 20 lists of 22; key in {KEYDIR}/key.csv; shifts {shift.tolist()}")
