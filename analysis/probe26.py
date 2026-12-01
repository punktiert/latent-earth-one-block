"""Tests asked for by the referee of draft v0 (23 Nov 2026, laptop), from the points capture already on disk:
all 18,432 neurons of single block 2 (step 7) at 34,515 listed tokens of 461 pictures.

  1  size of the activation and neurons on at the token itself: chimney tokens, the three neurons' other points, other tokens
  2  the same count in random directions under one rule for both (a unit is "up" above its 99.9th percentile of the other tokens)
  3  one neuron against fitted combinations: 20 splits of the places in halves; found at 1 in 1,000 and 1 in 100, AUC,
     against other tokens and against the three neurons' other points (hard)
  4  how alike the neurons on at a quarter of the chimney spots are (correlations, participation ratio)
  5  the negative side under the same rule (below the 0.1th percentile)

Reads only. Writes <out>/probe26.json and prints.    python probe26.py --selftest | python probe26.py <repo> <tiles.json> <out>
"""
import json, os, sys, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

G = 48


def found(pos, neg, let):
    """share of pos above the value that lets the share `let` of neg through"""
    t = np.quantile(neg, 1 - let); return float((pos > t).mean())


def one_split(X, y, hard, tr, te, ks=(1, 2, 3, 5, 10, 100, 1000), C=1.0):
    """X tokens x units (float32), y 1 = feature token, hard = bool (other features' tokens), tr/te bool. Returns dict of readings on te."""
    P, E, H = (y == 1), (y == 0) & ~hard, hard
    mu = X[tr & E].mean(0); sd = X[tr & E].std(0) + 1e-6
    w = (X[tr & P].mean(0) - mu) / sd                                   # the difference of means of draft v0
    order = np.argsort(-w); out = {}

    def read(score, name):
        s = score[te]; p, e, h = s[P[te]], s[E[te]], s[H[te]]
        out[name] = dict(f1000=found(p, e, 0.001), f100=found(p, e, 0.01), auc=float(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(e))], np.r_[p, e])),
                         auc_hard=(float(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(h))], np.r_[p, h])) if len(h) else float("nan")))

    # the best single neuron, chosen on the training half by what it finds there at 1 in 1,000
    thr_tr = np.quantile(X[tr & E], 0.999, axis=0); det_tr = (X[tr & P] > thr_tr).mean(0); b = int(det_tr.argmax())
    read(X[:, b], "best_single"); out["best_single"]["unit"] = b
    for k in ks:
        sel = order[:k]; Z = (X[:, sel] - mu[sel]) / sd[sel]
        read(Z @ w[sel], f"sum{k}")                                     # v0's sum with weights
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Z[tr], y[tr])
        read(m.decision_function(Z), f"fit{k}")
    out["neg_among_top100"] = int((w[np.argsort(-np.abs(w))[:100]] < 0).sum())
    return out


def splits(place, n, seed=26):
    r = np.random.default_rng(seed); u = np.unique(place)
    for _ in range(n):
        a = r.permutation(u)[: len(u) // 2]; tr = np.isin(place, a); yield tr, ~tr; yield ~tr, tr


def summarise(runs):
    keys = [k for k in runs[0] if isinstance(runs[0][k], dict)]; S = {}
    for k in keys:
        S[k] = {m: [float(np.nanmean([r[k][m] for r in runs])), float(np.nanstd([r[k][m] for r in runs])), float(np.nanmin([r[k][m] for r in runs])), float(np.nanmax([r[k][m] for r in runs]))]
                for m in ("f1000", "f100", "auc", "auc_hard")}
    return S


def selftest():
    r = np.random.default_rng(0); n, U, npos = 12000, 600, 240
    place = r.integers(0, 120, n); y = np.zeros(n, int); y[r.choice(n, npos, replace=False)] = 1; hard = np.zeros(n, bool)
    res = {}
    for case in ("one_neuron", "direction"):
        X = r.standard_normal((n, U)).astype(np.float32)
        if case == "one_neuron":
            X[y == 1, 7] += 6.0; X[np.ix_(y == 1, np.arange(20, 50))] += 1.0
        else:
            X[np.ix_(y == 1, np.arange(100, 300))] += 0.6                # no single unit shows it; the sum does
        runs = [one_split(X, y, hard, tr, te, ks=(1, 5, 100, 600)) for tr, te in splits(place, 3)]; res[case] = summarise(runs)
    a, b = res["one_neuron"], res["direction"]
    assert a["best_single"]["f1000"][0] > 0.9, a["best_single"]
    assert b["best_single"]["f1000"][0] < 0.2 and b["fit600"]["f1000"][0] > 0.7 and b["sum600"]["f1000"][0] > 0.7, (b["best_single"], b["fit600"], b["sum600"])
    assert a["fit100"]["f1000"][0] > 0.9
    print("probe26 selftest ok: a planted single-neuron feature is found by its neuron (%.2f); a planted direction over 200 units is missed by the best "
          "neuron (%.2f) and found by the fitted combination (%.2f) and the sum (%.2f)" % (a["best_single"]["f1000"][0], b["best_single"]["f1000"][0], b["fit600"]["f1000"][0], b["sum600"]["f1000"][0]))


def main(repo, tiles_json, out):
    t0 = time.time(); os.makedirs(out, exist_ok=True); F = os.path.join(repo, "compose", "feature")
    I = np.load(os.path.join(F, "units", "index.npz")); A = np.load(os.path.join(F, "units", "act.npy"), mmap_mode="r"); thr = np.load(os.path.join(F, "units", "counts.npz"))["thr"].astype(np.float32)
    cnt_feature = np.load(os.path.join(F, "units", "counts.npz"))["feature"]
    Z = np.load(os.path.join(F, "space", "points.npz")); tiles = json.load(open(tiles_json))["tiles"]; row_of = {t: i for i, t in enumerate(tiles)}
    pic_row = np.array([row_of[str(t)] for t in I["tile_id"]]); at = {(int(pic_row[p]), int(q)): i for i, (p, q) in enumerate(zip(I["pic"], I["tok"]))}
    place_of_pic = np.unique([str(t).split("__")[0] for t in I["tile_id"]], return_inverse=True)[1]; place = place_of_pic[I["pic"]]
    marks = ["1", "1+2+3", "0+2+3"]                                       # the chimney groups of the three neurons, as in the run of 18 November
    feat = np.any([np.isin(Z["group"][:, i], [int(g) for g in m.split("+")]) for i, m in enumerate(marks)], 0)
    own = np.array([at[(int(t), int(y) * G + int(x))] for t, y, x in zip(Z["tile"], Z["y"], Z["x"])])
    cls_other = np.full(len(feat), -1);
    for i in range(3):
        cls_other[(Z["group"][:, i] >= 0) & ~feat] = i
    T = A.shape[0]; y = np.zeros(T, int); hard = np.zeros(T, bool); y[own[feat]] = 1; hard[own[~feat]] = True
    other = (I["kind"] == 2); other &= (y == 0) & ~hard; keep = (y == 1) | hard | other
    print(f"tokens {T}: chimney {int(y.sum())}, the three neurons' other points {int(hard.sum())}, other tokens {int(other.sum())}; places {len(np.unique(place))}", flush=True)
    assert int(y.sum()) == 209 and int(hard.sum()) == 226, "the classes are not those of 18 November"
    X = np.asarray(A).astype(np.float32); print(f"  capture read, {time.time() - t0:.0f} s", flush=True); R = {"tokens": dict(chimney=209, hard=226, other=int(other.sum()))}
    P, E = (y == 1), other; live = thr > 0

    # 1. size and neurons on at the token itself
    norm = np.linalg.norm(X, axis=1); non = ((X >= thr) & live).sum(1); q = lambda v: [float(np.percentile(v, p)) for p in (25, 50, 75)]
    R["1_size"] = {"norm_chimney": q(norm[P]), "norm_other": q(norm[E]), "norm_hard": {str(i): q(norm[own[cls_other == i]]) for i in range(3)},
                   "on_chimney": q(non[P]), "on_other": q(non[E]), "on_hard": {str(i): q(non[own[cls_other == i]]) for i in range(3)}}
    from scipy.stats import spearmanr
    R["1_size"]["rank_corr_norm_on_other_tokens"] = float(spearmanr(norm[E], non[E]).statistic)
    hi = norm[E] >= np.percentile(norm[P], 25); R["1_size"]["on_other_tokens_as_large_as_chimney_q25"] = dict(tokens=int(hi.sum()), on=q(non[E][hi]))
    print("  1 size:", json.dumps(R["1_size"]), flush=True)

    # 2 and 5. one rule for neurons and random directions: up = above the unit's 99.9th percentile of the other tokens; down = below its 0.1th
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"; g = torch.Generator().manual_seed(26); Xe = torch.from_numpy(X[E]); Xp = torch.from_numpy(X[P]); ph = place[P]
    half = np.isin(ph, np.random.default_rng(26).permutation(np.unique(ph))[: len(np.unique(ph)) // 2])

    def rule(proj):
        ups, dns = [], []
        for s in range(0, 18432, 2048):
            if proj is None:
                e, p = Xe[:, s:s + 2048].to(dev), Xp[:, s:s + 2048].to(dev)
            else:
                D = torch.randn(18432, 2048, generator=g); D /= D.norm(dim=0, keepdim=True); D = D.to(dev)
                e = torch.cat([Xe[i:i + 4096].to(dev) @ D for i in range(0, len(Xe), 4096)]); p = Xp.to(dev) @ D
            n = e.shape[0]; hi_ = e.kthvalue(n - int(round(n * 0.001)), dim=0).values; lo_ = e.kthvalue(int(round(n * 0.001)) + 1, dim=0).values
            ups.append((p > hi_).cpu().numpy()); dns.append((p < lo_).cpu().numpy())
        up, dn = np.concatenate(ups, 1), np.concatenate(dns, 1); o = {}
        for nm, m in (("up", up), ("down", dn)):
            share = m.mean(0); b = int(m[half].mean(0).argmax())
            o[nm] = dict(units_per_chimney_token=q(m.sum(1)), expected_per_other_token=18432 * 0.001, units_at_10pct=int((share >= 0.10).sum()), units_at_25pct=int((share >= 0.25).sum()),
                         units_at_50pct=int((share >= 0.50).sum()), best_unit_chosen_on_one_half_read_on_the_other=float(m[~half][:, b].mean()), best_unit=b, largest_share=float(share.max()))
        return o
    R["2_neurons"] = rule(None); print("  2 neurons:", json.dumps(R["2_neurons"]), flush=True)
    R["2_random_directions"] = rule(True); print("  2 random directions:", json.dumps(R["2_random_directions"]), flush=True)
    del Xe, Xp

    # 3. one neuron against combinations
    Xk, yk, hk, pk = X[keep], y[keep], hard[keep], place[keep]; runs = []
    for j, (tr, te) in enumerate(splits(pk, 10)):
        runs.append(one_split(Xk, yk, hk, tr, te)); print(f"    split {j}: best single {runs[-1]['best_single']['unit']} {runs[-1]['best_single']['f1000']:.3f}; fit5 {runs[-1]['fit5']['f1000']:.3f}; "
                                                          f"fit100 {runs[-1]['fit100']['f1000']:.3f}; fit1000 {runs[-1]['fit1000']['f1000']:.3f}  ({time.time() - t0:.0f} s)", flush=True)
    R["3_probes"] = summarise(runs); R["3_best_single_units"] = [r["best_single"]["unit"] for r in runs]; R["3_negative_weights_among_100_largest"] = [r["neg_among_top100"] for r in runs]
    for k, v in R["3_probes"].items():
        print(f"  3 {k:12s} found at 1 in 1,000: {v['f1000'][0]:.3f} (sd {v['f1000'][1]:.3f}, {v['f1000'][2]:.3f} to {v['f1000'][3]:.3f}) | at 1 in 100: {v['f100'][0]:.3f} (sd {v['f100'][1]:.3f}) | "
              f"AUC {v['auc'][0]:.4f} | AUC against the other points {v['auc_hard'][0]:.3f} (sd {v['auc_hard'][1]:.3f})", flush=True)

    # 4. how alike the neurons on at a quarter of the spots are
    S = np.nonzero(cnt_feature >= 0.25 * 209)[0]; mu, sd = X[E].mean(0), X[E].std(0) + 1e-6; r = np.random.default_rng(26)

    def alike(sel):
        zp = (X[P][:, sel] - mu[sel]) / sd[sel]; ze = (X[E][:, sel] - mu[sel]) / sd[sel]; iu = np.triu_indices(len(sel), 1)
        s = np.linalg.svd(zp - zp.mean(0), compute_uv=False) ** 2; se = np.linalg.svd(ze - ze.mean(0), compute_uv=False) ** 2
        return dict(corr_at_chimney=float(np.corrcoef(zp.T)[iu].mean()), corr_at_other=float(np.corrcoef(ze.T)[iu].mean()), participation_chimney=float(s.sum() ** 2 / (s ** 2).sum()),
                    participation_other=float(se.sum() ** 2 / (se ** 2).sum()), var_in_first_component_chimney=float(s[0] / s.sum()))
    R["4_alike"] = {"neurons": [int(u) for u in S], "the_set": alike(S)}
    pool = np.nonzero(live & (X[E].std(0) > 0))[0]; draws = [alike(r.choice(pool, len(S), replace=False)) for _ in range(100)]
    R["4_alike"]["random_sets_mean"] = {k: float(np.mean([d[k] for d in draws])) for k in draws[0]}; R["4_alike"]["random_sets_max"] = {k: float(np.max([d[k] for d in draws])) for k in draws[0]}
    print("  4 alike:", json.dumps(R["4_alike"]["the_set"]), "| random sets of as many:", json.dumps(R["4_alike"]["random_sets_mean"]), flush=True)
    json.dump(R, open(os.path.join(out, "probe26.json"), "w"), indent=1); print(f"written {out}/probe26.json, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    selftest() if sys.argv[1] == "--selftest" else main(*sys.argv[1:4])
