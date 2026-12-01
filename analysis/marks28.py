"""Counts at elements marked from outside the model (paper, pending measurement 1; laptop, 24 Nov 2026).

  count   one block and step of the outside capture against one marks file (the page's JSON): per element
            A  neurons above their threshold at marked tokens (at the token, within one token), at unmarked tokens, and at
               unmarked tokens as large; instances (connected groups of marked cells) with no neuron above threshold;
               neurons above threshold at a share of the instances
            B  one rule for neurons and random directions (above the 99.9th / below the 0.1th percentile of unmarked tokens)
            C  the best single neuron against fitted combinations (probe26.one_split), splits by place
            D  listed neurons (the 38 of the first study): how much of where they are above threshold is the element
          each for all pictures and without the pictures of the first study's chimney spots
  agree   two marks files against each other: per element the overlap of marked cells and of instances
  --selftest   a planted capture written in the format of the real one, counted, and checked

Reads the capture in place, one picture and block/step at a time (84.9 MB), straight from the stored .npz.
    python marks28.py count --cap <outside> --marks <json> --key <key.csv> --images <outside_images.csv> --thr <npz> --block single2 --step 7 --out <dir> [--carriers <counts.npz>]
"""
import argparse, csv, glob, json, os, struct, sys, time, zipfile
import numpy as np

G = 48
ELEMENTS = ["chimney", "pole", "downpipe", "dormer", "lamp"]


def member_offset(path, member="act.npy"):
    """absolute offset of the array data of a stored .npy inside an .npz, and its shape"""
    with zipfile.ZipFile(path) as z:
        i = z.getinfo(member); assert i.compress_type == 0, "the capture is not stored uncompressed"
    with open(path, "rb") as f:
        f.seek(i.header_offset); h = f.read(30); assert h[:4] == b"PK\x03\x04"; fn, ex = struct.unpack("<HH", h[26:30]); f.seek(i.header_offset + 30 + fn + ex)
        v = np.lib.format.read_magic(f); shape, fortran, dt = np.lib.format.read_array_header_1_0(f) if v == (1, 0) else np.lib.format.read_array_header_2_0(f)
        assert not fortran and dt == np.float16; return f.tell(), shape


def index_capture(cap):
    """tile -> (file, picture in file, keys, data offset, shape)"""
    idx = {}
    for f in sorted(glob.glob(os.path.join(cap, "*", "pts-*.npz"))):
        if os.sep + "check5" + os.sep in f or "/check5/" in f.replace("\\", "/"):
            continue
        with np.load(f) as z:
            tiles = [str(t) for t in z["tile_id"]]; keys = [str(k) for k in z["keys"]]; assert np.array_equal(z["tokens"], np.tile(np.arange(G * G), (len(tiles), 1))), f
        off, shape = member_offset(f)
        for p, t in enumerate(tiles):
            idx[t] = (f, p, keys, off, shape)
    return idx


def read_picture(entry, key):
    f, p, keys, off, shape = entry; k = keys.index(key); n = shape[2] * shape[3]
    with open(f, "rb") as fh:
        fh.seek(off + (p * shape[1] + k) * n * 2); a = np.frombuffer(fh.read(n * 2), dtype=np.float16)
    assert a.size == n, f"short read from {f}"; return a.reshape(shape[2], shape[3])


def load_marks(path, key_csv):
    J = json.load(open(path, encoding="utf-8")); name_to_tile = {r["name"]: r["tile_id"] for r in csv.DictReader(open(key_csv, encoding="utf-8"))}; M = {}
    for nm, r in J["marks"].items():
        if r.get("done") and not r.get("off"):
            M[name_to_tile[nm]] = {e: sorted(set(int(t) for t in r.get("cells", {}).get(e, []))) for e in ELEMENTS}
    off = [name_to_tile[nm] for nm, r in J["marks"].items() if r.get("off")]
    return M, off, J.get("who", "")


def instances(tokens):
    """connected groups of marked cells (touching at a side or a corner)"""
    left = set(tokens); out = []
    while left:
        s = [left.pop()]; comp = []
        while s:
            t = s.pop(); comp.append(t); y, x = divmod(t, G)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    u = (y + dy) * G + (x + dx)
                    if 0 <= y + dy < G and 0 <= x + dx < G and u in left:
                        left.remove(u); s.append(u)
        out.append(sorted(comp))
    return out


def near(tokens):
    out = set()
    for t in tokens:
        y, x = divmod(t, G); out |= {(y + dy) * G + (x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if 0 <= y + dy < G and 0 <= x + dx < G}
    return sorted(out)


def near_any_of(m):
    out = np.zeros(G * G, bool); out[near(sorted(set().union(*[m[e] for e in ELEMENTS])))] = True; return out


def q3(v):
    return [float(np.percentile(v, p)) for p in (25, 50, 75)] if len(v) else [float("nan")] * 3


def count(a):
    from probe26 import one_split, splits, summarise
    import torch
    t0 = time.time(); os.makedirs(a.out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
    M, off, who = load_marks(a.marks, a.key); info = {r["tile_id"]: r for r in csv.DictReader(open(a.images, encoding="utf-8"))}
    z = np.load(a.thr); key = f"{a.block}.step{a.step}"; thr = z["thr"][[str(k) for k in z["keys"]].index(key)].astype(np.float32); live = thr > 0
    mod = ("single_transformer_blocks.%d.attn.mlp_act_fn" % int(a.block[6:]) if a.block.startswith("single") else "transformer_blocks.%d.ff.act_fn" % int(a.block[6:])) + f"@{a.step}"
    idx = index_capture(a.cap); tiles = sorted(t for t in M if t in idx); missing = sorted(t for t in M if t not in idx); assert not missing, f"marked pictures not in the capture: {missing[:3]}"
    U = len(thr); thr_t = torch.from_numpy(thr).to(dev); live_t = torch.from_numpy(live).to(dev); rng = np.random.default_rng(28)
    carriers = np.nonzero(np.load(a.carriers)["feature"] >= 0.25 * 209)[0] if a.carriers else np.array([], int)
    print(f"{key}: {len(tiles)} pictures marked and done by '{who}', {len(off)} taken off; {U} neurons; carriers listed {len(carriers)}", flush=True)
    P = len(tiles); norm = np.zeros((P, G * G), np.float32); on0 = np.zeros((P, G * G), np.int32); on1 = np.zeros((P, G * G), np.int32)
    keepX, keepM, inst_on0, inst_on1, inst_meta, inst_cells = [], [], [], [], [], []          # activations at marked tokens and at a sample of unmarked ones
    above_marked = {e: np.zeros(U, np.int64) for e in ELEMENTS}; above_near = {e: np.zeros(U, np.int64) for e in ELEMENTS}; above_all = np.zeros(U, np.int64)
    for p, t in enumerate(tiles):
        X = torch.from_numpy(read_picture(idx[t], mod).astype(np.float32)).to(dev); ab = (X >= thr_t) & live_t
        Xn = torch.nn.functional.max_pool2d(X.T.reshape(1, U, G, G), 3, 1, 1).reshape(U, G * G).T; ab1 = (Xn >= thr_t) & live_t
        norm[p] = X.norm(dim=1).cpu().numpy(); on0[p] = ab.sum(1).cpu().numpy(); on1[p] = ab1.sum(1).cpu().numpy(); above_all += ab.sum(0).cpu().numpy()
        any_mark = sorted(set().union(*[M[t][e] for e in ELEMENTS])); cls = np.zeros(G * G, np.int8); keep_mark = set()
        for ei, e in enumerate(ELEMENTS):
            tk = M[t][e]
            if tk:
                cls[tk] = ei + 1; above_marked[e] += ab[tk].sum(0).cpu().numpy(); above_near[e] += ab[near(tk)].sum(0).cpu().numpy()
                for comp in instances(tk):
                    inst_on0.append(ab[comp].any(0).cpu().numpy()); inst_on1.append(ab[near(comp)].any(0).cpu().numpy()); inst_meta.append((p, ei, len(comp))); inst_cells.append(comp)
                    keep_mark |= set(comp if not a.per_instance or len(comp) <= a.per_instance else rng.choice(comp, a.per_instance, replace=False).tolist())
        un = np.setdiff1d(np.arange(G * G), near(any_mark)); smp = rng.choice(un, min(a.sample, len(un)), replace=False)
        rows = np.r_[np.array(sorted(keep_mark), int), smp]; keepX.append(X[rows].cpu().numpy().astype(np.float16)); keepM += [(p, int(q), int(cls[q])) for q in rows]
        if p % 20 == 0:
            print(f"  picture {p + 1} of {P} ({time.time() - t0:.0f} s)", flush=True)
    X = np.concatenate(keepX).astype(np.float32); meta = np.array(keepM); inst_on0 = np.array(inst_on0, bool).reshape(-1, U); inst_on1 = np.array(inst_on1, bool).reshape(-1, U); inst_meta = np.array(inst_meta).reshape(-1, 3)
    place = np.unique([info[t]["place_id"] for t in tiles], return_inverse=True)[1]; old_spot = np.array([info[t]["in_old_chimney_spots"] == "True" for t in tiles]); is_new = np.array([info[t]["set"] != "old" for t in tiles])
    marked_any = np.zeros((P, G * G), bool); near_any = np.zeros((P, G * G), bool); mk = {e: np.zeros((P, G * G), bool) for e in ELEMENTS}
    for p, t in enumerate(tiles):
        for e in ELEMENTS:
            mk[e][p, M[t][e]] = True
        am = sorted(set().union(*[M[t][e] for e in ELEMENTS])); marked_any[p, am] = True; near_any[p, near(am)] = True
    R = dict(block=a.block, step=a.step, who=who, pictures=P, taken_off=len(off), sample_per_picture=a.sample, cells_kept_per_instance_for_B_and_C=a.per_instance, subsets={})
    best = np.array([on0[inst_meta[k, 0], c].max() for k, c in enumerate(inst_cells)]) if len(inst_cells) else np.zeros(0); ctrl = np.full(len(inst_cells), np.nan)
    for k, c in enumerate(inst_cells):             # a window of the instance's height and width at a random place of the same picture, clear of every mark
        ys, xs = np.divmod(np.array(c), G); h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1; pp = inst_meta[k, 0]; free = ~near_any_of(M[tiles[pp]])
        for _ in range(60):
            y0, x0 = int(rng.integers(0, G - h + 1)), int(rng.integers(0, G - w + 1)); win = (np.arange(y0, y0 + h)[:, None] * G + np.arange(x0, x0 + w)[None, :]).ravel()
            if free[win].all():
                ctrl[k] = on0[pp, win].max(); break
    for sub, pm in (("all", np.ones(P, bool)), ("without_first_study_pictures", ~old_spot), ("old_pictures", ~is_new), ("new_pictures", is_new)):
        S = {}; unm = ~near_any & pm[:, None]
        for ei, e in enumerate(ELEMENTS):
            m = mk[e] & pm[:, None]; im = (inst_meta[:, 1] == ei) & pm[inst_meta[:, 0]] if len(inst_meta) else np.zeros(0, bool); ni = int(im.sum())
            if not m.any():
                S[e] = dict(tokens=0); continue
            big = unm & (norm >= np.percentile(norm[m], 25)); share1 = inst_on1[im].mean(0) if ni else np.zeros(U)
            S[e] = dict(tokens=int(m.sum()), instances=ni, pictures=int(m.any(1).sum()), places=int(len(set(place[m.any(1)]))), norm_marked=q3(norm[m]), norm_unmarked=q3(norm[unm]),
                        above_at_token_marked=q3(on0[m]), above_at_token_unmarked=q3(on0[unm]), above_at_token_unmarked_as_large=q3(on0[big]), unmarked_as_large=int(big.sum()),
                        above_within_one_marked=q3(on1[m]), above_within_one_unmarked=q3(on1[unm]),
                        instances_with_no_neuron_above=int((~inst_on0[im].any(1)).sum()) if ni else 0, instances_with_no_neuron_above_within_one=int((~inst_on1[im].any(1)).sum()) if ni else 0,
                        neurons_per_instance_within_one=q3(inst_on1[im].sum(1)) if ni else None,
                        above_at_the_strongest_cell_of_an_instance=q3(best[im]) if ni else None, above_at_the_strongest_cell_of_a_random_window_as_large=q3(ctrl[im][~np.isnan(ctrl[im])]) if ni else None,
                        random_windows_found=int((~np.isnan(ctrl[im])).sum()) if ni else 0,
                        **{f"neurons_above_at_{int(s * 100)}pct_of_instances": int((share1 >= s).sum()) for s in (0.05, 0.10, 0.25, 0.50)})
        R["subsets"][sub] = S; print(f"A {sub}: " + "; ".join(f"{e} {S[e].get('tokens', 0)} tokens, {S[e].get('instances', 0)} instances, at the token {S[e].get('above_at_token_marked', ['-'] * 3)[1]} against {S[e].get('above_at_token_unmarked', ['-'] * 3)[1]}" for e in ELEMENTS), flush=True)

    # B, C, D for the element asked for (default chimney), on all pictures and without the first study's pictures
    for e in a.element.split(","):
        ei = ELEMENTS.index(e) + 1; R["element"] = e; R["BC"] = {}; R.pop("D_listed_neurons", None)
        for sub, pm in (("all", np.ones(P, bool)), ("without_first_study_pictures", ~old_spot)):
            rows = pm[meta[:, 0]]; y = (meta[rows, 2] == ei).astype(int); hard = (meta[rows, 2] > 0) & (meta[rows, 2] != ei); Xs = X[rows]; pl = place[meta[rows, 0]]
            if y.sum() < 20 or len(np.unique(pl[y == 1])) < 6:
                R["BC"][sub] = dict(skipped=f"{int(y.sum())} marked tokens in {len(np.unique(pl[y == 1]))} places: too few"); print(f"B, C {sub}: too few marked tokens", flush=True); continue
            E = (y == 0) & ~hard; n = int(E.sum()); g = torch.Generator().manual_seed(28); Xe = torch.from_numpy(Xs[E]); Xp = torch.from_numpy(Xs[y == 1]); ph = pl[y == 1]
            half = np.isin(ph, np.random.default_rng(28).permutation(np.unique(ph))[: len(np.unique(ph)) // 2]); B = {}
            for basis in ("neurons", "random_directions"):
                ups, dns = [], []
                for s in range(0, U, 2048):
                    w = min(2048, U - s)
                    if basis == "neurons":
                        ee, pp = Xe[:, s:s + w].to(dev), Xp[:, s:s + w].to(dev)
                    else:
                        D = torch.randn(U, w, generator=g); D /= D.norm(dim=0, keepdim=True); D = D.to(dev); ee = torch.cat([Xe[i:i + 4096].to(dev) @ D for i in range(0, n, 4096)]); pp = Xp.to(dev) @ D
                    k = max(1, int(round(n * 0.001))); hi = ee.kthvalue(n - k, dim=0).values; lo = ee.kthvalue(k + 1, dim=0).values; ups.append((pp > hi).cpu().numpy()); dns.append((pp < lo).cpu().numpy())
                B[basis] = {}
                for nm, mm in (("up", np.concatenate(ups, 1)), ("down", np.concatenate(dns, 1))):
                    sh = mm.mean(0); b = int(mm[half].mean(0).argmax()) if half.any() and (~half).any() else int(sh.argmax())
                    B[basis][nm] = dict(units_per_marked_token=q3(mm.sum(1)), chance=U * 0.001, units_at_25pct=int((sh >= 0.25).sum()), units_at_50pct=int((sh >= 0.50).sum()),
                                        best_unit_chosen_on_one_half_read_on_the_other=float(mm[~half][:, b].mean()) if (~half).any() else float("nan"), best_unit=b)
            runs = [one_split(Xs, y, hard, tr, te) for tr, te in splits(pl, a.splits) if y[tr].sum() >= 8 and y[te].sum() >= 8]
            R["BC"][sub] = dict(marked_tokens=int(y.sum()), unmarked_sample=n, other_elements=int(hard.sum()), places=int(len(np.unique(pl))), basis=B, probes=summarise(runs) if runs else None, splits=len(runs))
            print(f"B {sub}: up, neurons {B['neurons']['up']['units_per_marked_token'][1]:.0f} against random directions {B['random_directions']['up']['units_per_marked_token'][1]:.0f} (chance {U * 0.001:.1f}); best unit "
                  f"{B['neurons']['up']['best_unit_chosen_on_one_half_read_on_the_other']:.3f} against {B['random_directions']['up']['best_unit_chosen_on_one_half_read_on_the_other']:.3f}", flush=True)
            if runs:
                pr = R["BC"][sub]["probes"]; print(f"C {sub}: found at 1 in 1,000: best single {pr['best_single']['f1000'][0]:.3f} (sd {pr['best_single']['f1000'][1]:.3f}), 5 fitted {pr['fit5']['f1000'][0]:.3f} (sd {pr['fit5']['f1000'][1]:.3f}), "
                                                    f"1,000 fitted {pr['fit1000']['f1000'][0]:.3f}; at 1 in 100: {pr['best_single']['f100'][0]:.3f}, {pr['fit5']['f100'][0]:.3f}", flush=True)
        if len(carriers):
            tot = np.maximum(above_all[carriers], 1); im = inst_meta[:, 1] == ei - 1 if len(inst_meta) else np.zeros(0, bool)
            R["D_listed_neurons"] = dict(neurons=[int(u) for u in carriers], share_of_their_tokens_above_threshold_on_the_element=q3(above_marked[e][carriers] / tot),
                                         share_within_one_token_of_it=q3(np.minimum(above_near[e][carriers] / tot, 1.0)), share_of_instances_where_above_within_one=q3(inst_on1[im][:, carriers].mean(0)) if im.any() else None,
                                         tokens_above_threshold_per_neuron=q3(above_all[carriers]))
            print("D listed neurons:", json.dumps(R["D_listed_neurons"]["share_within_one_token_of_it"]), flush=True)
        json.dump(R, open(os.path.join(a.out, f"marks28_{key}_{e}.json"), "w"), indent=1); print(f"written {a.out}/marks28_{key}_{e}.json, {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(os.path.join(a.out, f"maps_{key}.npz"), tile_id=np.array(tiles), norm=norm, above_at_token=on0, above_within_one=on1, marked=np.stack([mk[e] for e in ELEMENTS]), elements=np.array(ELEMENTS))
    return R


def agree(a):
    A, offA, wa = load_marks(a.marks, a.key); B, offB, wb = load_marks(a.other, a.key); both = sorted(set(A) & set(B)); R = dict(a=wa, b=wb, pictures_both=len(both), off_a=len(offA), off_b=len(offB), elements={})
    for e in ELEMENTS:
        inter = union = hitA = nA = hitB = nB = 0
        for t in both:
            sa, sb = set(A[t][e]), set(B[t][e]); inter += len(sa & sb); union += len(sa | sb); na, nb = set(near(sorted(sa))), set(near(sorted(sb)))
            ia, ib = instances(sorted(sa)), instances(sorted(sb)); nA += len(ia); nB += len(ib); hitA += sum(bool(set(c) & nb) for c in ia); hitB += sum(bool(set(c) & na) for c in ib)
        R["elements"][e] = dict(cells_a_and_b=inter, cells_a_or_b=union, overlap=(inter / union if union else None), instances_a=nA, of_them_met_by_b=hitA, instances_b=nB, of_them_met_by_a=hitB)
        print(f"{e}: cells in both {inter} of {union}; instances of {wa or 'a'} {nA}, met by the other {hitA}; instances of {wb or 'b'} {nB}, met {hitB}")
    json.dump(R, open(a.out, "w"), indent=1)


def selftest():
    import tempfile
    d = tempfile.mkdtemp(prefix="marks28_"); U = 96; r = np.random.default_rng(0); keys = ["single_transformer_blocks.2.attn.mlp_act_fn@7", "single_transformer_blocks.2.attn.mlp_act_fn@13"]
    os.makedirs(f"{d}/cap/old"); tiles = [f"t{i:02d}__0" for i in range(24)]; marks = {}; rows = []; truth = {}
    for s in range(0, 24, 2):
        act = r.standard_normal((2, 2, G * G, U)).astype(np.float16)
        for j in range(2):
            t = tiles[s + j]; y0, x0 = int(r.integers(4, 40)), int(r.integers(4, 40)); cells = [(y0 + dy) * G + x0 + dx for dy in range(3) for dx in range(2)]
            act[j, 0, cells, 5] += 9.0; act[j, 0][np.ix_(cells, np.arange(20, 30))] += 3.0; act[j, 1, cells, 5] -= 50.0      # neuron 5 and ten weaker ones rise at the element at step 7 only
            pole = [(y0 - 3) * G + x0 + 10, (y0 - 2) * G + x0 + 10]; act[j, 0, pole, 7] += 9.0; truth[t] = cells
            marks[f"p{s + j:03d}"] = dict(cells=dict(chimney=cells, pole=pole), done=True, off=False, unsure=False, note="")
            rows.append(dict(tile_id=t, set="old", row=s + j, place_id=f"place{(s + j) // 2}", chosen_for="chimney", in_old_chimney_spots=str(s + j < 4), in_points_capture="False"))
        np.savez(f"{d}/cap/old/pts-{s // 2:05d}.npz", tile_id=np.array(tiles[s:s + 2]), keys=np.array(keys), tokens=np.tile(np.arange(G * G, dtype=np.int32), (2, 1)), act=act)
    marks["p023"]["off"] = True
    with open(f"{d}/marks.json", "w") as fh:
        json.dump(dict(who="test", marks=marks), fh)
    with open(f"{d}/key.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["name", "tile_id", "set", "md5"]); w.writeheader(); w.writerows(dict(name=f"p{i:03d}", tile_id=t, set="old", md5="") for i, t in enumerate(tiles))
    with open(f"{d}/images.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez(f"{d}/thr.npz", keys=np.array(["single2.step7"]), thr=np.full((1, U), 4.0, np.float32))
    e = read_picture(index_capture(f"{d}/cap")[tiles[3]], keys[0]); z = np.load(f"{d}/cap/old/pts-00001.npz"); assert np.array_equal(e, z["act"][1, 0]), "a picture read by offset is not the array in the file"
    a = argparse.Namespace(cap=f"{d}/cap", marks=f"{d}/marks.json", key=f"{d}/key.csv", images=f"{d}/images.csv", thr=f"{d}/thr.npz", block="single2", step=7, out=f"{d}/out", carriers=None, sample=200, splits=3, element="chimney", per_instance=0)
    R = count(a); S = R["subsets"]["all"]["chimney"]; W = R["subsets"]["without_first_study_pictures"]["chimney"]
    assert R["pictures"] == 23 and R["taken_off"] == 1 and S["tokens"] == 23 * 6 and S["instances"] == 23 and W["instances"] == 19, (R["pictures"], S["tokens"], S["instances"], W["instances"])
    assert S["above_at_the_strongest_cell_of_an_instance"][1] >= 1 and S["above_at_the_strongest_cell_of_a_random_window_as_large"][1] == 0, S
    assert S["above_at_token_marked"][1] >= 1 and S["above_at_token_unmarked"][1] == 0 and S["instances_with_no_neuron_above"] == 0 and S["neurons_above_at_50pct_of_instances"] >= 1, S
    assert R["subsets"]["all"]["pole"]["instances"] == 23 and R["subsets"]["all"]["pole"]["tokens"] == 46
    pr = R["BC"]["all"]["probes"]; assert pr["best_single"]["f1000"][0] > 0.9 and pr["best_single"]["auc_hard"][0] > 0.95, pr["best_single"]
    assert R["BC"]["all"]["basis"]["neurons"]["up"]["best_unit"] == 5, R["BC"]["all"]["basis"]["neurons"]["up"]
    m2 = json.load(open(f"{d}/marks.json")); m2["who"] = "second"; m2["marks"]["p000"]["cells"]["chimney"] = []
    with open(f"{d}/marks2.json", "w") as fh:
        json.dump(m2, fh)
    agree(argparse.Namespace(marks=f"{d}/marks.json", other=f"{d}/marks2.json", key=f"{d}/key.csv", out=f"{d}/agree.json")); J = json.load(open(f"{d}/agree.json"))["elements"]["chimney"]
    assert J["instances_a"] == 23 and J["of_them_met_by_b"] == 22 and J["instances_b"] == 22 and J["of_them_met_by_a"] == 22, J
    print(f"marks28 selftest ok: 23 of 24 planted pictures counted (one taken off), every planted element found at its marked cells and none elsewhere, the planted neuron is the best unit, "
          f"a picture read by its offset equals the file's array, two marks files compared ({d})")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest(); sys.exit()
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("count"); p.add_argument("--cap", required=True); p.add_argument("--marks", required=True); p.add_argument("--key", required=True); p.add_argument("--images", required=True); p.add_argument("--thr", required=True)
    p.add_argument("--block", default="single2"); p.add_argument("--step", type=int, default=7); p.add_argument("--out", required=True); p.add_argument("--carriers"); p.add_argument("--sample", type=int, default=200)
    p.add_argument("--splits", type=int, default=10); p.add_argument("--element", default="chimney", help="one or more of the five, with commas"); p.add_argument("--per-instance", type=int, default=12, help="cells kept per instance for B and C (0 = all)")
    p = sub.add_parser("agree"); p.add_argument("--marks", required=True); p.add_argument("--other", required=True); p.add_argument("--key", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args(); count(a) if a.cmd == "count" else agree(a)
