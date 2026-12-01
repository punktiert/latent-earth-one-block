"""The blind reading of the ablation's 440 pictures, counted (paper; 27 Nov 2026).

Readers (agents that saw only a picture with a grid, under a name that says nothing; brief and prompt of 24 November) marked five
elements in every picture. Here: of the chimneys the readers marked on 24 November in the 40 unchanged test pictures (132), how many
are marked again in each arm's picture. The rule of 24 November (marks28.agree): a chimney is met when one of its cells lies within
one cell of a cell marked as chimney in the other reading.

    python ablate_read28.py      -> ablate_read/marks_ablate_readers.json, ablate_read/ablate_read28.json, ablate_read_pictures.csv
"""
import csv, json, os, sys
import numpy as np
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from marks28 import G, ELEMENTS, instances, near  # noqa: E402

RD = os.path.join(HERE, "..", "marking", "ablate_read"); OUT = os.path.join(HERE, "ablate_read"); ABL = os.path.join(HERE, "..", "handoff", "ablate")
ARMS = ["none", "n1", "n38", "n100", "r38_0", "r38_1", "r38_2", "dir", "rdir_0", "rdir_1", "rdir_2"]


def read_batches():
    batches = json.load(open(os.path.join(RD, "batches.json"))); marks = {}; bad = []; flags = dict(unsure=0, off=0); extra = []
    for b, names in enumerate(batches, 1):
        J = json.load(open(os.path.join(RD, "out", f"batch_{b:02d}.json"), encoding="utf-8")); assert set(J) == set(names), (b, sorted(set(names) ^ set(J)))
        for n, r in J.items():
            cells = {}
            for e in ELEMENTS:
                s = set()
                for bx in r.get(e, []):
                    if len(bx) != 4 or not all(isinstance(v, int) for v in bx) or not (0 <= bx[0] <= bx[1] < G and 0 <= bx[2] <= bx[3] < G):
                        bad.append((n, e, bx)); continue
                    s |= {y * G + x for y in range(bx[0], bx[1] + 1) for x in range(bx[2], bx[3] + 1)}
                cells[e] = sorted(s)
            marks[n] = cells; flags["unsure"] += bool(r.get("unsure")); flags["off"] += bool(r.get("off")); extra += [k for k in r if k not in ELEMENTS + ["unsure", "off", "note"]]
    return marks, bad, flags, extra


def sign(a, b):
    a, b = np.asarray(a), np.asarray(b); lo, hi = int((a < b).sum()), int((a > b).sum())
    return dict(first_smaller=lo, first_larger=hi, equal=int((a == b).sum()), p=(float(binomtest(lo, lo + hi, 0.5).pvalue) if lo + hi else 1.0))


def main():
    os.makedirs(OUT, exist_ok=True); marks, bad, flags, extra = read_batches(); assert len(marks) == 440
    key = list(csv.DictReader(open(os.path.join(OUT, "key.csv"), encoding="utf-8"))); assert len(key) == 440
    z = np.load(os.path.join(ABL, "ablate_cells.npz")); tiles = [str(t) for t in z["tile_id"]]; ref = {t: np.nonzero(z["chimney"][i])[0].tolist() for i, t in enumerate(tiles)}
    name = {(k["arm"], k["tile_id"]): k["name"] for k in key}; batch = {k["name"]: int(k["batch"]) for k in key}
    json.dump(dict(what="elements marked by readers in the ablation's pictures (rectangles of cells); names as in key.csv", grid=G, elements=ELEMENTS, marks=marks), open(os.path.join(OUT, "marks_ablate_readers.json"), "w"))
    rows = []; per = {a: {} for a in ARMS}
    for a in ARMS:
        for t in tiles:
            n = name[(a, t)]; A = set(marks[n]["chimney"]); nA = set(near(sorted(A))); R = instances(ref[t]); nR = set(near(ref[t])); iA = instances(sorted(A))
            met = [bool(set(c) & nA) for c in R]; small = [len(c) <= 4 for c in R]
            r = dict(arm=a, tile_id=t, name=n, batch=batch[n], ref_chimneys=len(R), met=sum(met), ref_small=sum(small), met_small=sum(m for m, s in zip(met, small) if s),
                     ref_cells=len(ref[t]), ref_cells_marked_again=len(set(ref[t]) & A), cells_marked=len(A), chimneys_marked=len(iA), of_them_at_a_ref_chimney=sum(bool(set(c) & nR) for c in iA),
                     **{e + "_marked": len(instances(marks[n][e])) for e in ELEMENTS if e != "chimney"})
            rows.append(r); per[a][t] = r
    with open(os.path.join(OUT, "ablate_read_pictures.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    rng = np.random.default_rng(28); boot = rng.integers(0, len(tiles), (4000, len(tiles))); S = {}
    def col(a, k):
        return np.array([per[a][t][k] for t in tiles], float)
    for a in ARMS:
        m, n = col(a, "met"), col(a, "ref_chimneys"); b = m[boot].sum(1) / n[boot].sum(1); ms, ns = col(a, "met_small"), col(a, "ref_small"); c, rc = col(a, "ref_cells_marked_again"), col(a, "ref_cells")
        S[a] = dict(chimneys=int(n.sum()), met=int(m.sum()), share=float(m.sum() / n.sum()), share_95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                    pictures_with_all_met=int((m == n).sum()), pictures_with_none_met=int((m == 0).sum()), small_chimneys=int(ns.sum()), small_met=int(ms.sum()), large_chimneys=int(n.sum() - ns.sum()), large_met=int(m.sum() - ms.sum()),
                    ref_cells=int(rc.sum()), ref_cells_marked_again=int(c.sum()), cells_marked=int(col(a, "cells_marked").sum()), chimneys_marked=int(col(a, "chimneys_marked").sum()),
                    marked_not_at_a_ref_chimney=int(col(a, "chimneys_marked").sum() - col(a, "of_them_at_a_ref_chimney").sum()),
                    other_elements_marked={e: int(col(a, e + "_marked").sum()) for e in ELEMENTS if e != "chimney"})
    C = {}
    for a, b in [(x, "none") for x in ARMS[1:]] + [("n38", f"r38_{k}") for k in range(3)] + [("dir", f"rdir_{k}") for k in range(3)] + [("n100", "n38"), ("dir", "n38")]:
        C[f"{a} against {b}"] = dict(chimneys_met=sign(col(a, "met"), col(b, "met")), cells_marked=sign(col(a, "cells_marked"), col(b, "cells_marked")),
                                     difference_in_share=float(S[a]["share"] - S[b]["share"]),
                                     difference_95=[float(np.percentile(d, q)) for d in [col(a, "met")[boot].sum(1) / col(a, "ref_chimneys")[boot].sum(1) - col(b, "met")[boot].sum(1) / col(b, "ref_chimneys")[boot].sum(1)] for q in (2.5, 97.5)])
    for a, ctrl in (("n38", "r38"), ("dir", "rdir")):
        mc = np.mean([col(f"{ctrl}_{k}", "met") for k in range(3)], 0); C[f"{a} against the mean of the three {ctrl}"] = dict(chimneys_met=sign(col(a, "met"), mc))
    R = dict(what="blind reading of the ablation's 440 pictures; reference = the readers' chimneys of 24 November in the unchanged pictures; met = within one cell", pictures=len(tiles),
             rectangles_left_out_as_malformed=bad, flags=flags, extra_keys=extra, arms=S, paired_over_the_40_pictures=C)
    json.dump(R, open(os.path.join(OUT, "ablate_read28.json"), "w"), indent=1)
    print(f"malformed rectangles {len(bad)} {bad[:6]}; flags {flags}; extra keys {sorted(set(extra))}")
    print(f"{'arm':8s} met of 132   share (95%)        all/none met  small  large   cells again   cells marked  chimneys marked (elsewhere)")
    for a in ARMS:
        s = S[a]; print(f"{a:8s} {s['met']:4d}        {s['share']:.3f} ({s['share_95'][0]:.2f}-{s['share_95'][1]:.2f})   {s['pictures_with_all_met']:2d}/{s['pictures_with_none_met']:2d}       "
                        f"{s['small_met']:2d}/{s['small_chimneys']:2d}  {s['large_met']:2d}/{s['large_chimneys']:2d}   {s['ref_cells_marked_again']:5d}/{s['ref_cells']}   {s['cells_marked']:5d}        {s['chimneys_marked']:4d} ({s['marked_not_at_a_ref_chimney']})   {s['other_elements_marked']}")
    for k, v in C.items():
        m = v["chimneys_met"]; print(f"{k}: fewer met in {m['first_smaller']}, more in {m['first_larger']}, equal {m['equal']}, p {m['p']:.3g}" + (f"; difference in share {v['difference_in_share']:+.3f} ({v['difference_95'][0]:+.3f} to {v['difference_95'][1]:+.3f})" if "difference_in_share" in v else ""))


if __name__ == "__main__":
    main()
