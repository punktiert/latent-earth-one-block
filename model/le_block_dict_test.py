"""Planted test of le_block_dict.py: toy captures in the format of le_flux_hook.py --points (all cells), whose tokens are sparse
sums of planted features, half of them single neurons and half spread over many, and a planted 'chimney' feature.
Checks: index (excluded pictures and their groups out, a duplicate taken once, held-out by group, half of the training groups,
cells per picture), dims (the planted rank), fit (explained on held-out pictures, the files), read (the planted features found
again by both seeds; the single-neuron features one neuron, the spread ones spread, and not so after the rotation; the chimney
feature the nearest latent to the chimney direction).    python le_block_dict_test.py <empty folder>"""
import csv, json, os, shutil, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
U, CELLS, F_TRUE, K_TRUE, PER_FILE = 48, 256, 24, 3, 4         # 48 neurons, 256 'cells' a picture, 24 planted features, 3 on a token


def run(*args):
    r = subprocess.run([sys.executable, os.path.join(HERE, "le_block_dict.py"), *args], capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit(f"le_block_dict.py {args[0]} failed")
    return r.stdout


def sparse_equals_dense():
    """forward_sparse gives TopKSAE.forward's reconstruction, and the same gradients, on random data"""
    import torch
    sys.path.insert(0, HERE); import le_block_dict as B
    for seed in (0, 1):
        sae = B.new_sae(40, 96, 5, seed, torch.device("cpu")); sae.b_pre.data.normal_(); sae.enc.bias.data.normal_(0, 0.1)
        x = torch.randn(64, 40)
        xd, z, pre = sae(x); xs, v, i, pre2 = B.forward_sparse(sae, x, 5)
        assert torch.allclose(xd, xs, atol=1e-5) and torch.equal(pre, pre2) and torch.equal((z > 0).sum(0), torch.bincount(i[v > 0], minlength=96))
        gd = torch.autograd.grad(((xd - x) ** 2).mean(), [sae.dec, sae.enc.weight, sae.b_pre])
        gs = torch.autograd.grad(((B.forward_sparse(sae, x, 5)[0] - x) ** 2).mean(), [sae.dec, sae.enc.weight, sae.b_pre])
        assert all(torch.allclose(p, q, atol=1e-6) for p, q in zip(gd, gs))


def main(d):
    sparse_equals_dense()
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(d); rng = np.random.default_rng(0)
    # planted features: 12 single neurons (signed), 12 spread over all 48 neurons (random unit vectors); feature 23 is the 'chimney'
    feats = np.zeros((F_TRUE, U), np.float32)
    single = rng.choice(U, 12, replace=False)
    for i, u in enumerate(single):
        feats[i, u] = 1.0 if i % 2 == 0 else -1.0
    sp = rng.standard_normal((12, U)); feats[12:] = sp / np.linalg.norm(sp, axis=1, keepdims=True)
    chim = feats[23].copy()

    def picture():
        z = np.zeros((CELLS, F_TRUE), np.float32)
        for c in range(CELLS):
            m = int(rng.integers(1, 2 * K_TRUE)); on = rng.choice(F_TRUE, m, replace=False); z[c, on] = rng.uniform(1, 3, m)   # 1 to 5 a token: with exactly 3 a shared offset in every row costs nothing (b_pre takes it back)
        return (z @ feats + 0.01 * rng.standard_normal((CELLS, U)) + 0.3).astype(np.float16)    # a constant offset (the mean to be taken off)
    # three capture folders; groups: places (old) and prompts (new); a duplicate; excluded pictures and one more picture of an excluded group
    tiles = {"a": [f"place{i:03d}__{s}" for i in range(30) for s in (0, 1)], "b": [f"comp1_thing_{i:02d}__{s}" for i in range(20) for s in (0, 1)],
             "c": ["place000__0", "place100__0", "place100__2"]}
    acts = {}
    for name, ts in tiles.items():
        f = os.path.join(d, "cap", name); os.makedirs(f)
        for i in range(0, len(ts), PER_FILE):
            part = ts[i:i + PER_FILE]; act = np.zeros((len(part), 2, CELLS, U), np.float16)
            for j, t in enumerate(part):
                if t not in acts:
                    acts[t] = picture()
                act[j, 1] = acts[t]; act[j, 0] = rng.standard_normal((CELLS, U))           # another block/step first: the key must be found
            np.savez(os.path.join(f, f"pts-{i // PER_FILE:05d}.npz"), tile_id=np.array(part), keys=np.array(["other@7", "blk@7"]),
                     tokens=np.tile(np.arange(CELLS), (len(part), 1)).astype(np.int32), act=act)
    excl = os.path.join(d, "excl.json"); json.dump(["place005__0", "comp1_thing_03__1", "place100__2"], open(excl, "w"))
    srcs = ",".join(os.path.join(d, "cap", n) for n in "abc"); D = os.path.join(d, "dict")
    run("index", "--sources", srcs, "--exclude", excl, "--key", "blk@7", "--cells", "192", "--cells-all", str(CELLS), "--holdout", "0.2", "--seed", "3", "--out", D)
    info = json.load(open(os.path.join(D, "index.json"))); ix = np.load(os.path.join(D, "index.npz"))
    t = [str(x) for x in ix["tile_id"]]
    for gone in ("place005__0", "place005__1", "comp1_thing_03__0", "comp1_thing_03__1", "place100__0", "place100__2"):
        assert gone not in t, gone                                   # excluded, and every picture of an excluded group
    assert t.count("place000__0") == 1 and ix["source"][t.index("place000__0")].endswith("a"), "a duplicate is taken once, from the first folder"
    assert len(t) == 96 and info["skipped"] == dict(excluded=3, excluded_group=3, duplicate=1), (len(t), info["skipped"])
    g = np.array([s.rsplit("__", 1)[0] for s in t]); ho = ix["split"] == "heldout"
    assert not set(g[ho]) & set(g[~ho]), "a group is either held out or trained on"
    assert 0.1 < ho.mean() < 0.3 and ix["cells"].shape == (len(t), 192) and all(len(set(r)) == 192 for r in ix["cells"])
    hg = set(g[ix["half"]]); assert hg <= set(g[~ho]) and 0.4 < len(hg) / len(set(g[~ho])) < 0.6 and not set(g[~ix["half"] & ~ho]) & hg
    # fit: dims and two dictionaries of 24 and 32 latents (two seeds each), and two on half the data
    out = run("fit", "--dir", D, "--sizes", "24,32", "--seeds", "0,1", "--half", "32", "--k", str(2 * K_TRUE - 1), "--bs", "256", "--lr", "3e-3",
              "--max-passes", "80", "--patience", "4", "--dims-tokens", "12000", "--dead-after", "2000", "--cpu")
    dims = json.load(open(os.path.join(D, "dims.json")))
    assert dims["raw"]["components_999"] <= F_TRUE + 2 and dims["raw"]["components_90"] < F_TRUE, dims["raw"]
    assert abs(dims["eig_sum"] - dims["trace"]) < 1e-6 * dims["trace"]
    for n in ("F24_s0", "F24_s1", "F32_s0", "F32_s1", "F32_s0_half", "F32_s1_half"):
        lg = json.load(open(os.path.join(D, n, "log.json"))); assert lg["heldout_explained"] > 0.9, (n, lg["heldout_explained"])
        dec = np.load(os.path.join(D, n, "dec.npy")); assert dec.dtype == np.float16 and dec.shape == (lg["F"], U)
        assert np.allclose(np.linalg.norm(dec.astype(np.float32), axis=1), 1, atol=2e-3)
        sel = (ix["split"] == "train") & (ix["half"] if n.endswith("_half") else True)     # the mean and the scalar, by hand
        Xh = np.concatenate([acts[t[j]][ix["cells"][j].astype(int)].astype(np.float64) for j in np.nonzero(sel)[0]])
        mu = Xh.mean(0); sc = np.sqrt(((Xh - mu) ** 2).sum(1).mean()); z = np.load(os.path.join(D, n, "norm.npz"))
        assert np.allclose(z["mean"], mu, atol=1e-5) and abs(float(z["scalar"]) - sc) < 1e-4 * sc and lg["train_tokens"] == len(Xh), (n, float(z["scalar"]), sc)
    assert "fit: 6 dictionaries, 0 to train" in run("fit", "--dir", D, "--sizes", "24,32", "--seeds", "0,1", "--half", "32", "--cpu"), "a second run trains nothing"
    # read
    np.savez(os.path.join(d, "dir.npz"), direction=chim, n38=np.array([int(single[0]), int(single[1])]))
    R = os.path.join(d, "out")
    run("read", "--dir", D, "--out", R, "--direction", os.path.join(d, "dir.npz") + ":direction", "--list", os.path.join(d, "dir.npz") + ":n38", "--cpu")
    sm = {r["dictionary"]: r for r in csv.DictReader(open(os.path.join(R, "dict_summary.csv")))}
    assert int(sm["F24_s0"]["found_again_09"]) >= 20 and int(sm["F24_s1"]["found_again_09"]) == int(sm["F24_s0"]["found_again_09"]), sm["F24_s0"]
    al = {(r["dictionary"], r["axes"]): r for r in csv.DictReader(open(os.path.join(R, "dict_alignment.csv")))}
    r0, rr = al[("F24_s0", "neurons")], al[("F24_s0", "rotated")]
    assert int(r0["one_neuron"]) >= 10 and int(rr["one_neuron"]) <= 1, (r0, rr)                 # the planted single neurons, gone after the rotation
    assert int(r0["spread_over_10"]) >= 10 and int(rr["spread_over_10"]) >= int(r0["found_again_07"]) - 2, (r0, rr)
    assert int(r0["neurons_with_own_latent_09"]) >= 10 and int(rr["neurons_with_own_latent_09"]) <= 1
    ch = [r for r in csv.DictReader(open(os.path.join(R, "dict_chimney.csv"))) if r["dictionary"] == "F24_s0"]
    assert float(ch[0]["cosine"]) > 0.95 and float(ch[0]["participation_ratio"]) > 10 and float(ch[1]["cosine"]) < 0.8, ch[:2]
    assert os.path.exists(os.path.join(R, "dict_pr.png"))
    print(f"le_block_dict test ok: index (excluded pictures and their groups out, a duplicate once, held-out by group, half of the training groups); "
          f"dims (99.9% in {dims['raw']['components_999']} components for {F_TRUE} planted features); 6 dictionaries explained > 0.9 on held-out; "
          f"found again at 0.9: {sm['F24_s0']['found_again_09']} of 24; one neuron {r0['one_neuron']} (rotated {rr['one_neuron']}), spread over 10 {r0['spread_over_10']} "
          f"(rotated {rr['spread_over_10']}); the chimney's nearest latent at cosine {float(ch[0]['cosine']):.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "_scratch", "t", "block_dict"))
