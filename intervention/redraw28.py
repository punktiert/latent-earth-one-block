"""27 Nov: the three draws of 38 other neurons again, matched by spread instead of threshold, and the random vectors from
their own generator, without reading the train pictures again (pick_ablate28.py now draws them the same way, so a full
run of it gives these files). Reads the 40 test pictures for the doses.    python redraw28.py"""
import json, os, shutil, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pick_ablate28 as P
from marks28 import index_capture, read_picture

A = P.OUT; f = os.path.join(A, "ablate_units.npz"); z = dict(np.load(f)); shutil.copy(f, os.path.join(A, "ablate_units_first_draw.npz"))
t = np.load(P.THR); thr = t["thr"][[str(k) for k in t["keys"]].index("single2.step7")]; live = thr > 0; n1 = int(z["n1"][0])
taken = set(z["n38"].tolist()) | set(z["n100"].tolist()) | {n1} | set(np.nonzero(~live)[0].tolist())
z["r38"] = P.draw_r38(z["n38"], z["sd_unmarked"], taken, P.SEED + 1); z["rdir"] = P.draw_rdir(len(thr), P.SEED + 2); np.savez(f, **z)
c = np.load(os.path.join(A, "ablate_cells.npz")); idx = index_capture(P.CAP); dev = "cuda" if torch.cuda.is_available() else "cpu"; d = {k: ([], []) for k in ("n38", "r38_0", "r38_1", "r38_2")}
for p, tile in enumerate(c["tile_id"]):
    X = torch.from_numpy(read_picture(idx[str(tile)], P.MOD).astype(np.float32)).to(dev); Xc = X - X.mean(0, keepdim=True)
    for k, S in dict(n38=z["n38"], r38_0=z["r38"][0], r38_1=z["r38"][1], r38_2=z["r38"][2]).items():
        v = Xc[:, torch.from_numpy(S).to(dev)].norm(dim=1).cpu().numpy(); d[k][0].append(v[c["chimney"][p]]); d[k][1].append(v[~c["near_any_mark"][p]])
J = json.load(open(os.path.join(A, "ablate_pick.json"), encoding="utf-8")); D = J["dose_at_step7_median_norm_of_what_the_edit_takes_away"]
for k, v in d.items():
    new = dict(at_chimney_cells=float(np.median(np.concatenate(v[0]))), at_unmarked_cells=float(np.median(np.concatenate(v[1])))); print(k, "was", D[k], "now", new); D[k] = new
J["r38"] = "three draws, each neuron near one of the 38 in the order of the spread over unmarked cells of the train pictures (seed + 1); a first draw matched by threshold is kept as ablate_units_first_draw.npz"
J["rdir"] = "three random unit vectors (seed + 2)"; json.dump(J, open(os.path.join(A, "ablate_pick.json"), "w", encoding="utf-8"), indent=1)
assert not (set(z["r38"].ravel().tolist()) & taken) and all(len(set(r.tolist())) == 38 for r in z["r38"])
