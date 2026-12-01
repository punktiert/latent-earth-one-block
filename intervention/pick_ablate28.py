"""What the laptop fixes for the ablation on the workstation (paper, pending measurement 8; 27 Nov 2026).

From the outside capture (single block 2, step 7) and the readers' marks:
  test pictures   40 old pictures with a marked chimney, none of them a picture of the first study's spots, one per place
  train pictures  every other marked picture whose place is not a test place
  from the train pictures only:
    direction     the difference of means of the 18,432 neurons, marked chimney cells less unmarked cells, as a unit vector
    n1            the rising neuron that finds most chimney cells above the 99.9th percentile of unmarked cells
    n100          the 100 rising neurons with the largest standardised difference of means
  n38             the 38 neurons of the first study (counts.npz, feature >= a quarter of the 209 spots)
  r38             3 draws of 38 other neurons, each near one of the 38 in the order of the spread over unmarked cells
  rdir            3 random unit vectors
  and, read on the test pictures (which the direction never saw): how well the direction finds their chimney cells,
  and how much each edit would move the activation at step 7 (the dose), at chimney cells and elsewhere.

    python pick_ablate28.py            (reads the NAS; about 15 minutes)
"""
import csv, json, os, sys, time
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
from marks28 import G, ELEMENTS, index_capture, read_picture, load_marks, instances, near  # noqa: E402

NAS = "//DATA"
CAP = NAS + "/flux_hook/outside"; THR = NAS + "/feature_atlas/thr160_step7.npz"
MARKS = os.path.join(HERE, "..", "marking", "readers", "out", "marks_readers_all.json"); KEY = os.path.join(HERE, "..", "marking", "key.csv")
IMAGES = os.path.join(HERE, "out", "outside_images.csv"); CARR = os.path.join(HERE, "..", "..", "repo", "compose", "feature", "units", "counts.npz")
OUT = os.path.join(HERE, "ablate"); SEED = 20261128; MOD = "single_transformer_blocks.2.attn.mlp_act_fn@7"; NTEST = 40


def draw_r38(n38, sd_un, taken, seed, half=10):
    rng = np.random.default_rng(seed); order = np.argsort(sd_un); rank = np.empty(len(sd_un), int); rank[order] = np.arange(len(sd_un)); out = []
    for _ in range(3):
        used = set(); row = []
        for u in n38:
            pool = [int(v) for v in order[max(0, rank[u] - half): rank[u] + half + 1] if int(v) not in taken and int(v) not in used]; v = int(rng.choice(pool)); used.add(v); row.append(v)
        out.append(row)
    return np.array(out)


def draw_rdir(U, seed):
    r = np.random.default_rng(seed).standard_normal((3, U)).astype(np.float32); return r / np.linalg.norm(r, axis=1, keepdims=True)


def main():
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(SEED); dev = "cuda" if torch.cuda.is_available() else "cpu"
    M, off, who = load_marks(MARKS, KEY); info = {r["tile_id"]: r for r in csv.DictReader(open(IMAGES, encoding="utf-8"))}
    idx = index_capture(CAP); tiles = sorted(t for t in M if t in idx); assert len(tiles) == 307, len(tiles)
    z = np.load(THR); thr = z["thr"][[str(k) for k in z["keys"]].index("single2.step7")].astype(np.float32); U = len(thr); live = thr > 0
    n38 = np.nonzero(np.load(CARR)["feature"] >= 0.25 * 209)[0]; assert len(n38) == 38, len(n38)

    # test pictures: old, a marked chimney, not a picture of the first study's spots; one per place
    cand = [t for t in tiles if info[t]["set"] == "old" and M[t]["chimney"] and info[t]["in_old_chimney_spots"] != "True"]
    by_place = {}
    for t in cand:
        by_place.setdefault(info[t]["place_id"], []).append(t)
    places = sorted(by_place); pick = rng.choice(len(places), NTEST, replace=False); test = sorted(str(rng.choice(sorted(by_place[places[i]]))) for i in pick)
    test_places = {info[t]["place_id"] for t in test}; train = [t for t in tiles if info[t]["place_id"] not in test_places]
    print(f"candidates {len(cand)} pictures of {len(places)} places; test {len(test)}; train {len(train)} pictures "
          f"({sum(1 for t in train if M[t]['chimney'])} with a chimney); neither {len(tiles) - len(test) - len(train)}", flush=True)

    # train: sums over marked chimney cells and over unmarked cells; a sample of both for the best single neuron
    s_ch = torch.zeros(U, dtype=torch.float64, device=dev); n_ch = 0; s_un = torch.zeros_like(s_ch); q_un = torch.zeros_like(s_ch); n_un = 0; keep_ch, keep_un = [], []
    for p, t in enumerate(train):
        X = torch.from_numpy(read_picture(idx[t], MOD).astype(np.float32)).to(dev); ch = M[t]["chimney"]
        un = np.setdiff1d(np.arange(G * G), near(sorted(set().union(*[M[t][e] for e in ELEMENTS]))))
        if ch:
            s_ch += X[ch].double().sum(0); n_ch += len(ch)
            for comp in instances(ch):
                keep_ch.append(X[comp if len(comp) <= 12 else rng.choice(comp, 12, replace=False).tolist()].cpu().numpy().astype(np.float16))
        Xu = X[un].double(); s_un += Xu.sum(0); q_un += (Xu * Xu).sum(0); n_un += len(un)
        keep_un.append(X[rng.choice(un, min(200, len(un)), replace=False)].cpu().numpy().astype(np.float16))
        if p % 25 == 0:
            print(f"  train picture {p + 1} of {len(train)} ({time.time() - t0:.0f} s)", flush=True)
    mu_ch = (s_ch / n_ch).float().cpu().numpy(); mu_un = (s_un / n_un).float().cpu().numpy(); sd_un = np.sqrt(np.maximum((q_un / n_un).cpu().numpy() - mu_un.astype(np.float64) ** 2, 0)).astype(np.float32) + 1e-6
    d = mu_ch - mu_un; direction = (d / np.linalg.norm(d)).astype(np.float32); w = d / sd_un; w[~live] = -np.inf; n100 = np.argsort(-w)[:100]
    Kc = np.concatenate(keep_ch).astype(np.float32); Ku = np.concatenate(keep_un).astype(np.float32); q999 = np.quantile(Ku, 0.999, axis=0); det = (Kc > q999).mean(0); det[~live] = -1
    n1 = int(det.argmax())
    print(f"train: {n_ch} chimney cells, {n_un} unmarked cells; |difference of means| {np.linalg.norm(d):.3f}; best rising neuron {n1} finds {det[n1]:.3f} of {len(Kc)} kept chimney cells; "
          f"of the 38, {int(np.isin(n38, n100).sum())} are among the 100; neuron {n1} among the 38: {bool(n1 in n38)}", flush=True)

    # 38 other neurons, each near one of the 38 in the order of the spread over unmarked cells (so that the edit moves a token about as far), three draws;
    # three random unit vectors. Each from its own generator (27 Nov: a first draw, matched by threshold, moved tokens up to 1.8 times less than the 38)
    taken = set(n38.tolist()) | set(n100.tolist()) | {n1} | set(np.nonzero(~live)[0].tolist()); r38 = draw_r38(n38, sd_un, taken, SEED + 1); rdir = draw_rdir(U, SEED + 2)

    # the test pictures: the marks the workstation needs, and what each edit would do at step 7
    cells = np.zeros((len(test), G * G), bool); anymark = np.zeros((len(test), G * G), bool); rows = []; proj_ch, proj_un = [], []
    dose = {k: ([], []) for k in ("n1", "n38", "n100", "r38_0", "r38_1", "r38_2", "dir")}; sets = dict(n1=np.array([n1]), n38=n38, n100=n100, r38_0=r38[0], r38_1=r38[1], r38_2=r38[2])
    dir_t = torch.from_numpy(direction).to(dev)
    for p, t in enumerate(test):
        X = torch.from_numpy(read_picture(idx[t], MOD).astype(np.float32)).to(dev); ch = M[t]["chimney"]; cells[p, ch] = True
        am = near(sorted(set().union(*[M[t][e] for e in ELEMENTS]))); anymark[p, am] = True; un = ~anymark[p]
        Xc = X - X.mean(0, keepdim=True); a = (Xc @ dir_t).cpu().numpy(); proj_ch.append(a[cells[p]]); proj_un.append(a[un])
        for k, S in sets.items():
            v = Xc[:, torch.from_numpy(S).to(dev)].norm(dim=1).cpu().numpy(); dose[k][0].append(v[cells[p]]); dose[k][1].append(v[un])
        dose["dir"][0].append(np.abs(a[cells[p]])); dose["dir"][1].append(np.abs(a[un]))
        rows.append(dict(tile_id=t, place_id=info[t]["place_id"], row=info[t]["row"], chosen_for=info[t]["chosen_for"], chimneys=len(instances(ch)), chimney_cells=len(ch)))
    pc, pu = np.concatenate(proj_ch), np.concatenate(proj_un); cut = np.quantile(pu, 0.999); cut100 = np.quantile(pu, 0.99)
    from sklearn.metrics import roc_auc_score
    auc = float(roc_auc_score(np.r_[np.ones(len(pc)), np.zeros(len(pu))], np.r_[pc, pu]))
    doses = {k: dict(at_chimney_cells=float(np.median(np.concatenate(v[0]))), at_unmarked_cells=float(np.median(np.concatenate(v[1])))) for k, v in dose.items()}
    summary = dict(what="fixed by the laptop for the ablation on the workstation; nothing here was fitted on the test pictures", seed=SEED, block="single2", step=7, marks=who,
                   test_pictures=len(test), test_places=len(test_places), test_chimneys=int(sum(r["chimneys"] for r in rows)), test_chimney_cells=int(cells.sum()),
                   train_pictures=len(train), train_chimney_cells=int(n_ch), train_unmarked_cells=int(n_un), norm_of_difference_of_means=float(np.linalg.norm(d)),
                   n1=n1, n1_found_on_train=float(det[n1]), n1_among_the_38=bool(n1 in n38), n38_among_n100=int(np.isin(n38, n100).sum()),
                   direction_on_test=dict(chimney_cells=int(len(pc)), unmarked_cells=int(len(pu)), found_at_1_in_1000=float((pc > cut).mean()), found_at_1_in_100=float((pc > cut100).mean()), auc=auc,
                                          note="all marked chimney cells of the test pictures, not 12 per chimney; the picture's mean taken off first, as the edit does"),
                   dose_at_step7_median_norm_of_what_the_edit_takes_away=doses)
    np.savez(os.path.join(OUT, "ablate_units.npz"), n1=np.array([n1]), n38=n38, n100=n100, r38=r38, direction=direction, rdir=rdir,
             mean_chimney=mu_ch, mean_unmarked=mu_un, sd_unmarked=sd_un, test_tiles=np.array(test), train_tiles=np.array(train))
    np.savez(os.path.join(OUT, "ablate_cells.npz"), tile_id=np.array(test), chimney=cells, near_any_mark=anymark)
    with open(os.path.join(OUT, "ablate_pictures.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    with open(os.path.join(OUT, "ablate_pick.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1)); print(f"written to {OUT}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
