"""The count of dict_marks28.py: the workstation's dictionaries at the readers' chimneys of the 307 pictures.

Pictures as the ablation split them: 238 train (other places), 40 test; 29 belong to neither and count only in the totals over all 503
chimneys. Every "found" is the share of the test pictures' marked chimney cells above the value that 1 in 1,000 (or 1 in 100) of the
test pictures' unmarked cells exceed; what is chosen or fitted is chosen or fitted on the train pictures.
"""
import json, os, sys, time
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from marks28 import G, ELEMENTS, instances, near  # noqa: E402
import dict_marks28 as D  # noqa: E402

C = G * G


def cut_of(A_un, rate):
    """per latent the value that at most a share `rate` of the unmarked cells exceed (0 when it fires at fewer)"""
    A = A_un.tocsc(); k = int(np.floor(rate * A.shape[0])); cut = np.zeros(A.shape[1], np.float32); nnz = np.diff(A.indptr)
    for j in np.nonzero(nnz > k)[0]:
        d = A.data[A.indptr[j]:A.indptr[j + 1]]; cut[j] = np.partition(d, len(d) - k - 1)[len(d) - k - 1]
    return cut


def det_of(A_ch, cut, inst=None):
    A = A_ch.tocoo(); m = A.data > cut[A.col]; F = A.shape[1]; cells = np.bincount(A.col[m], minlength=F) / A.shape[0]
    if inst is None:
        return cells
    pairs = np.unique(np.stack([inst[A.row[m]], A.col[m]]), axis=1); return cells, np.bincount(pairs[1], minlength=F) / (inst.max() + 1)


def found(p, e, rate):
    k = int(np.floor(rate * len(e))); c = np.partition(e, len(e) - k - 1)[len(e) - k - 1]; return float((p > c).mean())


def found_chimneys(p, e, rate, inst):
    """the share of chimneys with a cell above the value that `rate` of the unmarked cells exceed"""
    k = int(np.floor(rate * len(e))); c = np.partition(e, len(e) - k - 1)[len(e) - k - 1]; return float(len(np.unique(inst[p > c])) / len(np.unique(inst)))


def main():
    t0 = time.time(); M, idx, tiles, u, sel = D.setup(); test = set(str(t) for t in u["test_tiles"]); train = set(str(t) for t in u["train_tiles"]); n38, n100, n1 = u["n38"], u["n100"], int(u["n1"][0])
    N = len(tiles); chim = np.zeros((N, C), bool); unm = np.zeros((N, C), bool); inst = -np.ones((N, C), np.int64); ninst = 0; part = np.zeros(N, np.int8)
    for i, t in enumerate(tiles):
        chim[i, M[t]["chimney"]] = True; unm[i] = True; unm[i, near(sorted(set().union(*[M[t][e] for e in ELEMENTS])))] = False; part[i] = 1 if t in train else 2 if t in test else 0
        for c in instances(M[t]["chimney"]):
            inst[i, c] = ninst; ninst += 1
    Z = [np.load(os.path.join(D.ENC, t + ".npz")) for t in tiles]; rows_of = lambda mask: np.nonzero(mask.reshape(-1))[0]
    tr, te = (part == 1)[:, None], (part == 2)[:, None]; r_trc, r_tru, r_tec, r_teu, r_allc, r_allu = (rows_of(m) for m in (chim & tr, unm & tr, chim & te, unm & te, chim, unm))
    rng = np.random.default_rng(28); r_trs = np.sort(np.concatenate([i * C + rng.choice(np.nonzero(unm[i])[0], 200, replace=False) for i in range(N) if part[i] == 1]))
    print(f"chimneys {ninst} (train {len(np.unique(inst.reshape(-1)[r_trc]))}, test {len(np.unique(inst.reshape(-1)[r_tec]))}); cells: train {len(r_trc)} / {len(r_tru)}, test {len(r_tec)} / {len(r_teu)} ({time.time() - t0:.0f} s)", flush=True)
    R = dict(what="the workstation's dictionaries on single 2, step 7, read at the readers' chimneys of the 307 pictures", chimneys=int(ninst), test_chimney_cells=int(len(r_tec)), test_unmarked_cells=int(len(r_teu)), train_chimney_cells=int(len(r_trc)))

    # the neurons and the direction on the same cells, for the same counting
    sv = np.concatenate([z["sel_val"] for z in Z]).astype(np.float32); pos = {int(s): k for k, s in enumerate(sel)}; proj = np.stack([z["proj"] for z in Z]); pc = (proj - proj.mean(1, keepdims=True)).reshape(-1)
    ite = inst.reshape(-1)[r_tec]
    R["direction"] = dict(chimneys=found_chimneys(pc[r_tec], pc[r_teu], 0.001, ite), f1000=found(pc[r_tec], pc[r_teu], 0.001), f100=found(pc[r_tec], pc[r_teu], 0.01), auc=float(roc_auc_score(np.r_[np.ones(len(r_tec)), np.zeros(len(r_teu))], np.r_[pc[r_tec], pc[r_teu]])))
    x1 = sv[:, pos[n1]]; R["best_neuron_chosen_on_train"] = dict(neuron=n1, chimneys=found_chimneys(x1[r_tec], x1[r_teu], 0.001, ite), f1000=found(x1[r_tec], x1[r_teu], 0.001), f100=found(x1[r_tec], x1[r_teu], 0.01))
    cols = [pos[int(v)] for v in n100]; fit_rows = np.r_[r_trc, r_trs]; y = np.r_[np.ones(len(r_trc)), np.zeros(len(r_trs))]; mu = sv[r_trs][:, cols].mean(0); sd = sv[r_trs][:, cols].std(0) + 1e-6
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit((sv[fit_rows][:, cols] - mu) / sd, y); s = m.decision_function((sv[np.r_[r_tec, r_teu]][:, cols] - mu) / sd); sp_, se_ = s[:len(r_tec)], s[len(r_tec):]
    R["hundred_neurons_fitted"] = dict(chimneys=found_chimneys(sp_, se_, 0.001, ite), f1000=found(sp_, se_, 0.001), f100=found(sp_, se_, 0.01), auc=float(roc_auc_score(np.r_[np.ones(len(sp_)), np.zeros(len(se_))], s)))
    nt = os.path.join(D.OUT, "neurons_test.npz")
    if os.path.exists(nt):
        q = np.load(nt); b = int(q["f1000"].argmax()); bc = int(q["f1000_chimneys"].argmax())
        R["best_neuron_on_the_test_pictures_themselves"] = dict(neuron=b, f1000=float(q["f1000"][b]), f100=float(q["f100"][b]), chimneys=float(q["f1000_chimneys"][b]), n1_f1000=float(q["f1000"][n1]), n1_chimneys=float(q["f1000_chimneys"][n1]),
                                                                neurons_finding_a_quarter=int((q["f1000"] >= 0.25).sum()), neuron_with_a_cell_in_most_chimneys=bc, its_chimneys=float(q["f1000_chimneys"][bc]),
                                                                neurons_with_a_cell_found_in_half_of_the_chimneys=int((q["f1000_chimneys"] >= 0.5).sum()), in_a_quarter=int((q["f1000_chimneys"] >= 0.25).sum()))
    print(json.dumps({k: R[k] for k in ("direction", "best_neuron_chosen_on_train", "hundred_neurons_fitted") if k in R}), flush=True); print(json.dumps(R.get("best_neuron_on_the_test_pictures_themselves")), flush=True)

    R["dictionaries"] = {}; tops = {}
    for name in D.DICTS:
        F = int(name[1:].split("_")[0]); ii = np.concatenate([z[name + "_idx"] for z in Z]).astype(np.int64); vv = np.concatenate([z[name + "_val"] for z in Z]).astype(np.float32)
        A = sp.csr_matrix((vv.reshape(-1), ii.reshape(-1), np.arange(0, ii.size + 1, D.K)), shape=(N * C, F)); A.eliminate_zeros(); iv = inst.reshape(-1)
        def renum(r):
            _, x = np.unique(iv[r], return_inverse=True); return x
        c_tr = cut_of(A[r_tru], 0.001); d_tr = det_of(A[r_trc], c_tr); best = int(d_tr.argmax()); c_te = cut_of(A[r_teu], 0.001); c_te100 = cut_of(A[r_teu], 0.01)
        d_te, di_te = det_of(A[r_tec], c_te, renum(r_tec)); d_te100 = det_of(A[r_tec], c_te100); orc = int(d_te.argmax())
        xb = np.asarray(A[np.r_[r_tec, r_teu]][:, best].todense()).ravel(); auc = float(roc_auc_score(np.r_[np.ones(len(r_tec)), np.zeros(len(r_teu))], xb))
        # latents at the chimneys of all 307 pictures: fires at a cell of the chimney; and how often it fires at unmarked cells
        fires_c, fires_i = det_of(A[r_allc], np.zeros(F, np.float32), renum(r_allc)); base = np.bincount(A[r_allu].tocoo().col, minlength=F) / len(r_allu)
        counts = {f"at_{nm}_of_the_chimneys": dict(all=int((fires_i >= th).sum()), firing_at_under_1_in_100_unmarked_cells=int(((fires_i >= th) & (base < 0.01)).sum()), under_1_in_1000=int(((fires_i >= th) & (base < 0.001)).sum()))
                  for nm, th in (("a_tenth", 0.1), ("a_quarter", 0.25), ("half", 0.5))}
        act = np.asarray((A[r_allc] > 0).sum(1)).ravel()
        # a hundred latents fitted (the hundred that find most on the train pictures at 1 in 1,000)
        top = np.argsort(-d_tr)[:100]; Xf = A[fit_rows][:, top].toarray(); sdl = Xf.std(0) + 1e-3; m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(Xf / sdl, y)
        s = m.decision_function(A[np.r_[r_tec, r_teu]][:, top].toarray() / sdl); sp_, se_ = s[:len(r_tec)], s[len(r_tec):]
        res = dict(latents=F, best_latent_chosen_on_train=dict(latent=best, found_on_train=float(d_tr[best]), f1000=float(d_te[best]), f100=float(d_te100[best]), auc=auc, test_chimneys_with_a_cell_found=float(di_te[best]),
                                                               fires_at_share_of_all_chimneys=float(fires_i[best]), fires_at_share_of_unmarked_cells=float(base[best])),
                   best_latent_on_the_test_pictures_themselves=dict(latent=orc, f1000=float(d_te[orc]), f100=float(d_te100[orc])), latents_finding_a_quarter_of_test_chimney_cells=int((d_te >= 0.25).sum()),
                   latents_with_a_cell_found_in_half_of_the_test_chimneys=int((di_te >= 0.5).sum()), in_a_quarter=int((di_te >= 0.25).sum()),
                   hundred_latents_fitted=dict(chimneys=found_chimneys(sp_, se_, 0.001, ite), f1000=found(sp_, se_, 0.001), f100=found(sp_, se_, 0.01), auc=float(roc_auc_score(np.r_[np.ones(len(sp_)), np.zeros(len(se_))], s))),
                   latents_firing_at_a_chimney=counts, latents_firing_at_a_chimney_cell_median=float(np.median(act)), latents_that_fire_anywhere_in_the_307=int((np.diff(A.tocsc().indptr) > 0).sum()))
        if name in D.RECON:
            se = np.concatenate([z[name + "_se"] for z in Z]).reshape(-1).astype(np.float64); sq = np.concatenate([z[name + "_sq"] for z in Z]).reshape(-1).astype(np.float64)
            res["explained_about_the_training_mean"] = dict(all_cells=float(1 - se.sum() / sq.sum()), chimney_cells=float(1 - se[r_allc].sum() / sq[r_allc].sum()), unmarked_cells=float(1 - se[r_allu].sum() / sq[r_allu].sum()))
        R["dictionaries"][name] = res; tops[name] = np.argsort(-d_tr)[:5].tolist() + [orc]
        b = res["best_latent_chosen_on_train"]; print(f"{name}: best latent {best} finds {b['f1000']:.3f} at 1 in 1,000, {b['f100']:.3f} at 1 in 100 (auc {b['auc']:.3f}; {b['test_chimneys_with_a_cell_found']:.2f} of test chimneys; fires at {b['fires_at_share_of_all_chimneys']:.2f} of all chimneys, "
                                                         f"{b['fires_at_share_of_unmarked_cells']:.4f} of unmarked cells); on test itself {res['best_latent_on_the_test_pictures_themselves']}; 100 fitted {res['hundred_latents_fitted']}; {json.dumps(counts)}; "
                                                         f"{res.get('explained_about_the_training_mean', '')} ({time.time() - t0:.0f} s)", flush=True)
        del A, ii, vv
    json.dump(R, open(os.path.join(D.OUT, "dict_marks28.json"), "w"), indent=1)

    # what the leading latents are: their decoder directions against the neurons, the chimney direction and the other seed
    direction = u["direction"].astype(np.float32)
    for a, b in (("F9216_s0", "F9216_s1"), ("F18432_s0", "F18432_s1"), ("F36864_s0", "F36864_s1"), ("F18432_s0_half", "F18432_s1_half")):
        Da, Db = (np.load(f"{D.DIC}/{n}/dec.npy").astype(np.float32) for n in (a, b)); Da /= np.linalg.norm(Da, axis=1, keepdims=True); Db /= np.linalg.norm(Db, axis=1, keepdims=True)
        for n, P, Q in ((a, Da, Db), (b, Db, Da)):
            rows = []
            for j in tops[n]:
                d = P[j]; k = int(np.abs(d).argmax()); rows.append(dict(latent=int(j), cosine_with_the_chimney_direction=float(d @ direction), participation_ratio=float(1 / (d ** 4).sum()), largest_neuron=k, its_weight=float(d[k]),
                                                                        largest_neuron_among_the_38=bool(k in n38), among_the_100=bool(k in n100), squared_weight_on_the_38=float((d[n38] ** 2).sum()), on_the_100=float((d[n100] ** 2).sum()),
                                                                        largest_cosine_with_the_other_seed=float((Q @ d).max())))
            R["dictionaries"][n]["leading_latents_first_five_by_train_then_best_on_test"] = rows; print(n, json.dumps(rows[0]), flush=True)
        del Da, Db
    json.dump(R, open(os.path.join(D.OUT, "dict_marks28.json"), "w"), indent=1); print(f"written, {time.time() - t0:.0f} s")
