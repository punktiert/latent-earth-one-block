"""The shape of an element's shift over the neurons, and the count of "its neurons" as a function of the bar (paper v6; 29 Nov 2026).

One pass over the outside capture (single block 2, step 7, every neuron at every cell of the 307 pictures) with the readers' marks:
  per picture and element the sum over its marked cells; per picture the sum and the sum of squares over unmarked cells;
  per marked chimney, pole and lamp the largest value of every neuron over its cells, and the same over a window of the same
  shape laid at random on unmarked cells of the same picture; 200 unmarked cells a picture for the bars.

    python profile29.py gather     (about 25 minutes; profile29/gather.npz and inst_*.npy)
    python profile29.py read       (profile29/profile29.json)
"""
import csv, json, os, sys, time
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from marks28 import G, ELEMENTS, index_capture, read_picture, load_marks, instances, near  # noqa: E402

NAS = "//DATA"; CAP = NAS + "/flux_hook/outside"; THR = NAS + "/feature_atlas/thr160_step7.npz"
MARKS = os.path.join(HERE, "..", "marking", "readers", "out", "marks_readers_all.json"); KEY = os.path.join(HERE, "..", "marking", "key.csv")
IMAGES = os.path.join(HERE, "..", "handoff", "out", "outside_images.csv"); OUT = os.path.join(HERE, "profile29")
MOD = "single_transformer_blocks.2.attn.mlp_act_fn@7"; INST = ["chimney", "pole", "lamp"]; U = 18432; SEED = 20261129


def cmd_gather():
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); dev = "cuda"; rng = np.random.default_rng(SEED)
    M, off, who = load_marks(MARKS, KEY); idx = index_capture(CAP); tiles = sorted(t for t in M if t in idx); assert len(tiles) == 307
    N = len(tiles); S = np.zeros((N, len(ELEMENTS), U), np.float32); n = np.zeros((N, len(ELEMENTS)), np.int64); Su = np.zeros((N, U), np.float32); Qu = np.zeros((N, U), np.float32); nu = np.zeros(N, np.int64)
    samp = []; imax = {e: [] for e in INST}; cmax = {e: [] for e in INST}; meta = {e: [] for e in INST}
    for p, t in enumerate(tiles):
        X = torch.from_numpy(read_picture(idx[t], MOD).astype(np.float32)).to(dev); un = np.ones(G * G, bool); un[near(sorted(set().union(*[M[t][e] for e in ELEMENTS])))] = False; ui = np.nonzero(un)[0]
        Xu = X[torch.from_numpy(ui).to(dev)]; Su[p] = Xu.sum(0).cpu().numpy(); Qu[p] = (Xu * Xu).sum(0).cpu().numpy(); nu[p] = len(ui)
        samp.append(X[torch.from_numpy(rng.choice(ui, min(200, len(ui)), replace=False)).to(dev)].half().cpu().numpy())
        for k, e in enumerate(ELEMENTS):
            c = M[t][e]
            if c:
                S[p, k] = X[torch.tensor(c, device=dev)].sum(0).cpu().numpy(); n[p, k] = len(c)
            if e in INST:
                un2 = un.reshape(G, G)
                for comp in instances(c):
                    ys, xs = np.divmod(np.array(comp), G); imax[e].append(X[torch.tensor(comp, device=dev)].amax(0).half().cpu().numpy()); win = None
                    for _ in range(400):                                        # the same shape laid on unmarked cells of the same picture
                        dy = int(rng.integers(-ys.min(), G - ys.max())); dx = int(rng.integers(-xs.min(), G - xs.max()))
                        if un2[ys + dy, xs + dx].all():
                            win = ((ys + dy) * G + xs + dx).tolist(); break
                    cmax[e].append(X[torch.tensor(win, device=dev)].amax(0).half().cpu().numpy() if win else np.full(U, np.nan, np.float16)); meta[e].append((p, len(comp), win is not None))
        if p % 25 == 0:
            print(f"  picture {p + 1} of {N} ({time.time() - t0:.0f} s)", flush=True)
    info = {r["tile_id"]: r for r in csv.DictReader(open(IMAGES, encoding="utf-8"))}
    np.savez(os.path.join(OUT, "gather.npz"), tiles=np.array(tiles), place=np.array([info[t]["place_id"] for t in tiles]), S=S, n=n, Su=Su, Qu=Qu, nu=nu, sample=np.concatenate(samp),
             **{f"meta_{e}": np.array(meta[e]) for e in INST})
    for e in INST:
        np.save(os.path.join(OUT, f"inst_{e}.npy"), np.stack(imax[e])); np.save(os.path.join(OUT, f"ctrl_{e}.npy"), np.stack(cmax[e]))
        print(f"{e}: {len(imax[e])} marked, {int(sum(m[2] for m in meta[e]))} with a window on unmarked cells", flush=True)
    print(f"gathered, {time.time() - t0:.0f} s", flush=True)


def half_on(c, share=0.5):
    """the smallest number of entries of c (non-negative) that hold `share` of its sum"""
    s = np.sort(c)[::-1].cumsum(); return int(np.searchsorted(s, share * s[-1]) + 1)


def shape(d, sd, mean_e):
    c = d.astype(np.float64) ** 2; z = (d / sd).astype(np.float64) ** 2; fall = d < 0
    return dict(half_on=half_on(c), three_quarters_on=half_on(c, 0.75), nine_tenths_on=half_on(c, 0.9), participation_ratio=float(c.sum() ** 2 / (c ** 2).sum()),
                half_on_in_units_of_spread=half_on(z), share_on_falling=float(c[fall].sum() / c.sum()), share_on_falling_in_units_of_spread=float(z[fall].sum() / z.sum()),
                of_the_falling_part_below_zero_at_the_element=float(c[fall & (mean_e < 0)].sum() / max(c[fall].sum(), 1e-30)), norm=float(np.sqrt(c.sum())),
                largest=[dict(neuron=int(k), share=float(c[k] / c.sum()), falls=bool(d[k] < 0)) for k in np.argsort(-c)[:5]],
                rising_among_the_first_half=int((~fall[np.argsort(-c)[:half_on(c)]]).sum()))


def cmd_read():
    z = np.load(os.path.join(OUT, "gather.npz")); S, n, Su, Qu, nu, place = z["S"], z["n"], z["Su"], z["Qu"], z["nu"], z["place"]; rng = np.random.default_rng(SEED + 1); R = dict(what="single block 2, step 7; the readers' marks on the 307 pictures", elements={})
    mu_un = Su.sum(0) / nu.sum(); sd = np.sqrt(np.maximum(Qu.sum(0) / nu.sum() - mu_un ** 2, 0)) + 1e-6; places = np.unique(place); by = [np.nonzero(place == q)[0] for q in places]
    base = dict(random_direction=int(np.median([half_on(rng.standard_normal(U) ** 2) for _ in range(20)])), random_with_the_neurons_spreads=int(np.median([half_on((sd * rng.standard_normal(U)) ** 2) for _ in range(20)])),
                participation_ratio_random=float(np.median([(lambda c: c.sum() ** 2 / (c ** 2).sum())(rng.standard_normal(U) ** 2) for _ in range(20)])),
                participation_ratio_random_with_spreads=float(np.median([(lambda c: c.sum() ** 2 / (c ** 2).sum())((sd * rng.standard_normal(U)) ** 2) for _ in range(20)])), neurons_spread_half_on=half_on(sd.astype(np.float64) ** 2))
    R["baselines_half_on"] = base; D = {}
    for k, e in enumerate(ELEMENTS):
        if n[:, k].sum() == 0:
            continue
        me = S[:, k].sum(0) / n[:, k].sum(); d = me - mu_un; D[e] = d; r = shape(d, sd, me); r.update(cells=int(n[:, k].sum()), pictures=int((n[:, k] > 0).sum()), unmarked_cells=int(nu.sum())); boot = []
        for _ in range(300):                                                    # places drawn again with replacement
            ii = np.concatenate([by[j] for j in rng.integers(0, len(by), len(by))]); nb = n[ii, k].sum()
            if nb == 0:
                continue
            mb = S[ii, k].sum(0) / nb; db = mb - Su[ii].sum(0) / nu[ii].sum(); cb = db.astype(np.float64) ** 2; boot.append((half_on(cb), cb[db < 0].sum() / cb.sum(), half_on((db / sd).astype(np.float64) ** 2)))
        b = np.array(boot); r["interval_over_places_95"] = dict(half_on=[float(np.percentile(b[:, 0], q)) for q in (2.5, 97.5)], share_on_falling=[float(np.percentile(b[:, 1], q)) for q in (2.5, 97.5)],
                                                             half_on_in_units_of_spread=[float(np.percentile(b[:, 2], q)) for q in (2.5, 97.5)])
        R["elements"][e] = r; print(e, json.dumps({a: v for a, v in r.items() if a != "largest"}), flush=True)
    names = [e for e in ELEMENTS if e in D]; R["cosine_between_shifts"] = {f"{a} and {b}": float(D[a] @ D[b] / np.linalg.norm(D[a]) / np.linalg.norm(D[b])) for i, a in enumerate(names) for b in names[i + 1:]}
    R["shared_among_the_neurons_holding_half"] = {f"{a} and {b}": int(len(set(np.argsort(-D[a] ** 2)[:half_on(D[a].astype(np.float64) ** 2)]) & set(np.argsort(-D[b] ** 2)[:half_on(D[b].astype(np.float64) ** 2)]))) for i, a in enumerate(names) for b in names[i + 1:]}
    np.savez(os.path.join(OUT, "shifts.npz"), sd_unmarked=sd, mean_unmarked=mu_un, **{f"shift_{e}": D[e] for e in D})

    # the bar: how many neurons are above a bar at a share of the marked instances, for several bars, against windows on unmarked cells
    samp = torch.from_numpy(z["sample"]).cuda().float(); bars = {}
    for name, q in (("1 in 10", 0.9), ("1 in 100", 0.99), ("1 in 1,000", 0.999)):
        k = int(np.ceil(q * len(samp))); bars[name] = torch.cat([torch.kthvalue(samp[:, a:a + 1024], k, dim=0).values for a in range(0, U, 1024)]).cpu().numpy()
    t = np.load(THR); bars["the study's threshold"] = t["thr"][[str(x) for x in t["keys"]].index("single2.step7")].astype(np.float32); shares = np.round(np.arange(0.05, 1.0001, 0.05), 2); R["the_bar"] = dict(shares=shares.tolist(), elements={})
    R["the_bar"]["unmarked_cells_above_the_study_threshold"] = float((samp.cpu().numpy() > bars["the study's threshold"]).mean())
    for e in INST:
        I = np.load(os.path.join(OUT, f"inst_{e}.npy")).astype(np.float32); C = np.load(os.path.join(OUT, f"ctrl_{e}.npy")).astype(np.float32); ok = ~np.isnan(C[:, 0]); out = {}
        for name, b in bars.items():
            fi = (I > b).mean(0); fc = (C[ok] > b).mean(0)
            out[name] = dict(neurons_at_this_share_of_the_marked=[int((fi >= s).sum()) for s in shares], of_windows_on_unmarked_cells=[int((fc >= s).sum()) for s in shares],
                             neurons_above_at_an_instance_median=float(np.median((I > b).sum(1))), at_a_window_median=float(np.median((C[ok] > b).sum(1))), most_regular_neuron=int(fi.argmax()), its_share=float(fi.max()),
                             its_share_of_windows=float(fc[int(fi.argmax())]))
        R["the_bar"]["elements"][e] = dict(instances=int(len(I)), windows=int(ok.sum()), bars=out)
        print(e, {nm: (o["neurons_at_this_share_of_the_marked"][1], o["neurons_at_this_share_of_the_marked"][4], o["neurons_at_this_share_of_the_marked"][9], round(o["its_share"], 3), round(o["its_share_of_windows"], 3)) for nm, o in out.items()}, flush=True)
    json.dump(R, open(os.path.join(OUT, "profile29.json"), "w"), indent=1); print(json.dumps(R["baselines_half_on"]), json.dumps(R["cosine_between_shifts"]), json.dumps(R["shared_among_the_neurons_holding_half"]))


if __name__ == "__main__":
    dict(gather=cmd_gather, read=cmd_read)[sys.argv[1]]()
