#!/usr/bin/env python
r"""
le_block_dict.py — a dictionary on one block's neurons, and whether its features are neurons (27 November 2026).

HANDOFF_WS4_ablate.md, part B. The data are captures of `le_flux_hook.py --points` (or `--all-cells`) that hold every
neuron of a block/step at all 2,304 cells of a picture (pts-*.npz: tile_id, keys, tokens, act (tiles, keys, P, units)).

    index    which pictures and cells: the capture folders given (the first folder that holds a picture wins), less the
             excluded pictures and every picture of an excluded group (a group = a place for old pictures, a prompt for new
             ones: the tile id without `__<sample>`); a tenth of the groups held out (seeded); half of the training groups
             marked (for dictionaries on half the data); per picture `--cells` random cells (seeded; all 2,304 if 0)
    fit      reads the index's cells once into memory (float16) and then, each written as it finishes and skipped when done:
               dims.json   the spectrum of the covariance of `--dims-tokens` training tokens, each neuron's mean taken off:
                           components for 90, 99, 99.9% of the variance and the participation ratio; the same with every
                           neuron scaled to unit variance (neurons with no variance left out and counted)
               F<size>_s<seed>[_half]/  a TopK sparse autoencoder (le_generator_sae.TopKSAE) per size and seed: input = the
                           mean over training tokens taken off and one scalar so that the mean squared norm is 1; decoder
                           rows of unit norm; encoder started as the decoder's transpose; trained by passes over the
                           training tokens until the loss on held-out pictures has not improved for `--patience` passes, at
                           most `--max-passes`; the best pass kept. Held-out: variance explained, dead latents (never among
                           the k). Files: dec.npy, enc_w.npy (float16, each under 2 GB), enc_b.npy, b_pre.npy, norm.npz
                           (mean, scalar), log.json
    read     the dictionaries against each other and against the neurons:
               dict_summary.csv     per dictionary: explained, dead; found again in the other seed (cosine 0.7 and 0.9,
                                    matched one to one, greedy from the largest cosine)
               dict_alignment.csv   per dictionary, for its latents found again (0.7): largest squared weight, participation
                                    ratio 1 / sum(d^4), how many are one neuron (largest squared weight 0.5 or more), spread
                                    over more than 10 or 100 neurons; from the neurons' side the largest |cosine| of every
                                    neuron with any decoder direction, counts at 0.9, 0.7, 0.5. Each also with the decoder
                                    directions turned by one random rotation of the axes (seeded; not retrained)
               dict_chimney.csv     the cosine of a given direction with every decoder direction: the ten largest per
                                    dictionary with the latent's participation ratio, its largest neuron, whether that neuron
                                    is in a given list
               dict_pr.png          16:10, the distribution of the participation ratio, real axes against rotated

Usage (HANDOFF_WS4_ablate.md, part B):
    python le_block_dict.py index --sources <folder>,<folder>,... --exclude <npz/json of tile ids>,... --cells 1152 --out $DICT
    python le_block_dict.py fit --dir $DICT --sizes 9216,18432,36864 --seeds 0,1 --half 18432
    python le_block_dict.py read --dir $DICT --direction ablate_units.npz:direction --list ablate_units.npz:n38 --out $OUT
"""
import argparse, csv, glob, json, os, sys, threading, time, queue

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from le_generator_sae import TopKSAE  # noqa: E402

KEY = "single_transformer_blocks.2.attn.mlp_act_fn@7"


def group_of(tile):
    return str(tile).rsplit("__", 1)[0]


def read_ids(path):
    """tile ids from an npz (tile_id), a json (a list, or a dict with tile_ids / tiles), or a text file (one a line)"""
    if path.endswith(".npz"):
        with np.load(path) as z:
            return [str(t) for t in z["tile_id"]]
    if path.endswith(".json"):
        j = json.load(open(path, encoding="utf-8"))
        j = j.get("tile_ids", j.get("tiles", j)) if isinstance(j, dict) else j
        return [str(t) for t in j]
    return [l.strip() for l in open(path, encoding="utf-8") if l.strip()]


# ------------------------------------------------------------------------------------------------ index
def cmd_index(a):
    os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(a.seed); excl = set()
    for p in [p for p in a.exclude.split(",") if p]:
        excl.update(read_ids(p))
    excl_groups = {group_of(t) for t in excl} if a.exclude_groups else set()
    rows, seen, skipped = [], {}, dict(excluded=0, excluded_group=0, duplicate=0)
    per_source = {}
    for src in [s for s in a.sources.split(",") if s]:
        files = sorted(glob.glob(os.path.join(src, "pts-*.npz")))
        if not files:
            raise SystemExit(f"no pts-*.npz in {src}")
        n_here = 0
        for f in files:
            with np.load(f) as z:
                keys = [str(k) for k in z["keys"]]; tok = z["tokens"]; tiles = [str(t) for t in z["tile_id"]]
            if a.key not in keys:
                raise SystemExit(f"{f} holds no {a.key} (it holds {keys})")
            for i, t in enumerate(tiles):
                if tok.shape[1] != a.cells_all or not np.array_equal(tok[i], np.arange(a.cells_all)):
                    raise SystemExit(f"{f}: {t} is not captured at all {a.cells_all} cells")
                if t in excl:
                    skipped["excluded"] += 1; continue
                if group_of(t) in excl_groups:
                    skipped["excluded_group"] += 1; continue
                if t in seen:
                    skipped["duplicate"] += 1; continue
                seen[t] = len(rows); rows.append(dict(tile_id=t, group=group_of(t), file=f, row=i, key_index=keys.index(a.key), source=src)); n_here += 1
        per_source[src] = n_here
    groups = sorted({r["group"] for r in rows}); g_perm = rng.permutation(len(groups))
    n_ho = max(1, int(round(a.holdout * len(groups)))); ho = {groups[i] for i in g_perm[:n_ho]}
    tr_groups = [groups[i] for i in g_perm[n_ho:]]; half = set(tr_groups[: len(tr_groups) // 2])
    C = a.cells if a.cells else a.cells_all
    cells = np.stack([np.sort(rng.choice(a.cells_all, C, replace=False)) if C < a.cells_all else np.arange(a.cells_all) for _ in rows]).astype(np.int16)
    split = np.array(["heldout" if r["group"] in ho else "train" for r in rows]); in_half = np.array([r["group"] in half for r in rows])
    np.savez(os.path.join(a.out, "index.npz"), tile_id=np.array([r["tile_id"] for r in rows]), group=np.array([r["group"] for r in rows]),
             path=np.array([r["file"] for r in rows]), row=np.array([r["row"] for r in rows]), key_index=np.array([r["key_index"] for r in rows]),
             source=np.array([r["source"] for r in rows]), cells=cells, split=split, half=in_half)
    info = dict(key=a.key, seed=a.seed, cells_per_picture=C, pictures=len(rows), groups=len(groups), heldout_groups=len(ho),
                train_pictures=int((split == "train").sum()), heldout_pictures=int((split == "heldout").sum()), half_pictures=int(in_half.sum()),
                train_tokens=int((split == "train").sum()) * C, heldout_tokens=int((split == "heldout").sum()) * C, skipped=skipped,
                per_source=per_source, excluded_files=a.exclude.split(",") if a.exclude else [], exclude_groups=bool(a.exclude_groups),
                excluded_tiles=len(excl), excluded_groups=len(excl_groups))
    json.dump(info, open(os.path.join(a.out, "index.json"), "w"), indent=1); print(json.dumps(info, indent=1))


# ------------------------------------------------------------------------------------------------ data
def load_cells(ix, masks, log=print):
    """{name: mask of pictures} -> {name: the index's cells of those pictures, float16 (pictures * cells, units), in the index's
    order}; every file read once, whole (over SMB a whole array, not a strided slice)"""
    C = ix["cells"].shape[1]; t0 = time.time(); by_file = {}; pos = {}; X = {}
    for name, m in masks.items():
        sel = np.nonzero(m)[0]; X[name] = (sel, None)
        for p, j in enumerate(sel):
            by_file.setdefault(str(ix["path"][j]), []).append((name, p, j))
    n_all = sum(len(v[0]) for v in X.values()); done = 0
    for f, js in by_file.items():
        with np.load(f) as z:
            act = z["act"]                                          # (tiles, keys, P, units) float16
        for name, p, j in js:
            sel, arr = X[name]
            if arr is None:
                arr = np.empty((len(sel) * C, act.shape[-1]), np.float16); X[name] = (sel, arr)
            arr[p * C:(p + 1) * C] = act[int(ix["row"][j]), int(ix["key_index"][j])][ix["cells"][j].astype(np.int64)]
        done += len(js); del act
        log(f"  read {done} of {n_all} pictures from {len(by_file)} files ({time.time() - t0:.0f} s)")
    return {name: v[1] for name, v in X.items()}


class Batches:
    """random batches of rows of X (float16, in memory) as float32 on the device, prepared in a thread"""
    def __init__(self, X, bs, device, seed, mu, scale, epochs=1):
        self.X, self.bs, self.device, self.mu, self.scale = X, bs, device, mu, scale
        self.q = queue.Queue(maxsize=3); self.rng = np.random.default_rng(seed); self.n_batches = (len(X) + bs - 1) // bs
        self.th = threading.Thread(target=self._fill, daemon=True); self.th.start()

    def _fill(self):
        perm = self.rng.permutation(len(self.X))
        for i in range(0, len(perm), self.bs):
            idx = np.sort(perm[i:i + self.bs]); self.q.put(torch.from_numpy(self.X[idx]))
        self.q.put(None)

    def __iter__(self):
        while True:
            b = self.q.get()
            if b is None:
                return
            yield (b.to(self.device, non_blocking=True).float() - self.mu) / self.scale


def chunks(X, bs, device, mu, scale):
    for i in range(0, len(X), bs):
        yield (torch.from_numpy(X[i:i + bs]).to(device).float() - mu) / scale


# ------------------------------------------------------------------------------------------------ dims
def spectrum_numbers(ev):
    ev = np.clip(np.sort(np.asarray(ev, np.float64))[::-1], 0, None); c = np.cumsum(ev) / ev.sum()
    return dict(components_90=int(np.searchsorted(c, 0.90) + 1), components_99=int(np.searchsorted(c, 0.99) + 1),
                components_999=int(np.searchsorted(c, 0.999) + 1), participation_ratio=float(ev.sum() ** 2 / (ev ** 2).sum()),
                largest=[float(v) for v in ev[:10]], total=float(ev.sum()))


def cmd_dims(X, out, n_tok, seed, device, log):
    tf = torch.backends.cuda.matmul.allow_tf32; torch.backends.cuda.matmul.allow_tf32 = False       # the covariance in full float32
    try:
        return _dims(X, out, n_tok, seed, device, log)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf


def _dims(X, out, n_tok, seed, device, log):
    rng = np.random.default_rng(seed); idx = np.sort(rng.choice(len(X), min(n_tok, len(X)), replace=False)); U = X.shape[1]
    s = torch.zeros(U, dtype=torch.float64, device=device)
    for i in range(0, len(idx), 8192):
        s += torch.from_numpy(X[idx[i:i + 8192]]).to(device).double().sum(0)
    mu = (s / len(idx)).float(); C = torch.zeros(U, U, dtype=torch.float64, device=device)
    for i in range(0, len(idx), 8192):
        x = torch.from_numpy(X[idx[i:i + 8192]]).to(device).float() - mu; C += (x.T @ x).double()
    C /= len(idx); var = torch.diagonal(C).clone(); tr = float(var.sum())
    ev = torch.linalg.eigvalsh(C).cpu().numpy(); res = dict(tokens=int(len(idx)), units=U, trace=tr, eig_sum=float(ev.sum()), negative_eigenvalues=int((ev < 0).sum()),
                                                          raw=spectrum_numbers(ev))
    live = var > 1e-12 * var.max(); d = torch.rsqrt(var[live]); Cs = C[live][:, live] * d[:, None] * d[None, :]
    evs = torch.linalg.eigvalsh(Cs).cpu().numpy(); res["unit_variance"] = dict(spectrum_numbers(evs), units_left_out_no_variance=int((~live).sum()))
    res["matmul"] = "covariance accumulated in float64 from float32 chunks (no TF32); eigenvalues in float64"
    np.save(os.path.join(out, "dims_eigenvalues.npy"), np.sort(ev)[::-1].astype(np.float64))
    np.save(os.path.join(out, "dims_eigenvalues_unit.npy"), np.sort(evs)[::-1].astype(np.float64))
    json.dump(res, open(os.path.join(out, "dims.json"), "w"), indent=1); log(json.dumps({k: v for k, v in res.items()}, indent=1)[:2000])
    del C, Cs; torch.cuda.empty_cache() if device.type == "cuda" else None
    return res


# ------------------------------------------------------------------------------------------------ fit
def new_sae(U, F, k, seed, device):
    """le_generator_sae.TopKSAE, its decoder rows random unit vectors (seeded), the encoder started as the decoder's transpose"""
    torch.manual_seed(seed); sae = TopKSAE(U, F, k)
    with torch.no_grad():
        g = torch.Generator().manual_seed(seed); dec = torch.randn(F, U, generator=g); dec /= dec.norm(dim=1, keepdim=True)
        sae.dec.data.copy_(dec); sae.enc.weight.data.copy_(dec); sae.enc.bias.data.zero_(); sae.b_pre.data.zero_()
    return sae.to(device)


def forward_sparse(sae, x, k):
    """TopKSAE.forward computed sparsely: the same pre-activations and top k, the decoder applied only to the k latents of each
    token (embedding_bag with their values as weights) instead of a dense (tokens x latents) product; the same reconstruction.
    Returns the reconstruction, the k values (after ReLU), their latents and the pre-activations."""
    pre = sae.pre(x); v, i = torch.topk(pre, k, dim=1); v = torch.relu(v)
    return torch.nn.functional.embedding_bag(i, sae.dec, per_sample_weights=v, mode="sum") + sae.b_pre, v, i, pre


@torch.no_grad()
def evaluate(sae, Xh, device, mu, scale, bs=4096):
    """held-out: summed squared error / summed squared deviation from the held-out mean, and how often each latent was among the k"""
    F = sae.dec.shape[0]; fired = torch.zeros(F, device=device); sse = 0.0; s1 = torch.zeros(sae.dec.shape[1], dtype=torch.float64, device=device); s2 = 0.0; n = 0
    for x in chunks(Xh, bs, device, mu, scale):
        xh, v, i, _ = forward_sparse(sae, x, sae.k); sse += float(((xh - x) ** 2).sum()); fired += torch.bincount(i[v > 0], minlength=F)
        s1 += x.double().sum(0); s2 += float((x.double() ** 2).sum()); n += len(x)
    sst = s2 - float((s1 ** 2).sum()) / n
    return dict(mse=sse / n, explained=1 - sse / sst, dead=int((fired == 0).sum()), fired=fired.cpu().numpy())


def train_one(Xtr, Xh, F, k, seed, device, mu, scale, a, log):
    """le_generator_sae.train_sae's step (AuxK on latents not fired for dead_after samples, decoder rows kept unit, the decoder
    gradient's part along its row taken off, latents that did not fire in a pass started again on high-error tokens unless
    --resample 0), by passes, with the loss on held-out pictures after every pass, the best pass kept and early stopping.
    Changed for speed, not in what is computed: the reconstruction by forward_sparse (the decoder over a token's k latents), Adam
    fused on the GPU, the gradient's projection in place. Added: --warmup (linear), --clip."""
    U = Xtr.shape[1]; sae = new_sae(U, F, k, seed, device); opt = torch.optim.Adam(sae.parameters(), lr=a.lr, fused=device.type == "cuda")
    since = torch.zeros(F, device=device); fired = torch.zeros(F, device=device); best = None; hist = []; bad = 0; t0 = time.time(); step = 0
    for ep in range(a.max_passes):
        tot = 0.0; tot_aux = 0.0; n = 0
        for x in Batches(Xtr, a.bs, device, seed * 1000 + ep, mu, scale):
            xh, zv, zi, pre = forward_sparse(sae, x, k); mse = ((xh - x) ** 2).mean()
            loss = mse * U if a.loss == "token" else mse        # token: the squared error summed over the units, as le_generator_sae's scale on this input
            dead_now = since >= a.dead_after
            if a.auxk_coef > 0 and dead_now.any():
                ka = min(a.k_aux, int(dead_now.sum())); v, j = torch.topk(pre.masked_fill(~dead_now, float("-inf")), ka, dim=1)
                za = torch.zeros_like(pre).scatter_(1, j, torch.relu(v)); e = (x - xh).detach()      # dense, as train_sae (faster than 512 a token sparsely)
                aux = (((za @ sae.dec - e) ** 2).sum(1) / (e ** 2).sum(1).clamp(min=1e-12)).mean(); loss = loss + a.auxk_coef * aux; tot_aux += float(aux) * len(x)
            opt.zero_grad(set_to_none=True); loss.backward()
            with torch.no_grad():
                g = sae.dec.grad; g.sub_((g * sae.dec).sum(1, keepdim=True) * sae.dec)
            if a.clip:
                torch.nn.utils.clip_grad_norm_(sae.parameters(), a.clip)
            if a.warmup:
                for pg in opt.param_groups:
                    pg["lr"] = a.lr * min(1.0, (step + 1) / a.warmup)
            opt.step()
            with torch.no_grad():
                sae.dec.data /= sae.dec.data.norm(dim=1, keepdim=True); f_now = torch.bincount(zi[zv > 0], minlength=F).float(); fired += f_now
                since += len(x); since[f_now > 0] = 0
            tot += float(mse) * len(x) * U; n += len(x); step += 1
            if a.max_steps and step >= a.max_steps:
                break
        ev = evaluate(sae, Xh, device, mu, scale); rec = dict(pass_=ep + 1, steps=step, train_mse=tot / n, aux=tot_aux / max(n, 1), heldout_mse=ev["mse"],
                                                             heldout_explained=ev["explained"], heldout_dead=ev["dead"], seconds=round(time.time() - t0, 1))
        hist.append(rec); log(f"    pass {ep + 1}: train mse {rec['train_mse']:.5f}, held-out mse {ev['mse']:.5f} explained {ev['explained']:.4f} dead {ev['dead']} "
                              f"aux {rec['aux']:.3f} ({rec['seconds']:.0f} s, {step} steps)")
        if best is None or ev["mse"] < best[0] - 1e-9:
            best = (ev["mse"], ep + 1, {k_: v.detach().clone() for k_, v in sae.state_dict().items()}, ev); bad = 0
        else:
            bad += 1
        if bad >= a.patience or (a.max_steps and step >= a.max_steps):
            break
        with torch.no_grad():                                   # latents that did not fire in this pass started again (as train_sae; --resample 0: not)
            dead = (fired == 0).nonzero().flatten()
            if len(dead) and a.resample:
                xb = torch.from_numpy(Xtr[np.sort(np.random.default_rng(seed + ep).choice(len(Xtr), min(len(dead), 4096), replace=False))]).to(device).float()
                xb = (xb - mu) / scale; r = (xb - sae(xb)[0])[: len(dead)]
                sae.dec.data[dead[: len(r)]] = r / (r.norm(dim=1, keepdim=True) + 1e-12); sae.enc.weight.data[dead[: len(r)]] = sae.dec.data[dead[: len(r)]] * 0.1
                sae.enc.bias.data[dead] = 0
            hist[-1]["started_again"] = int(len(dead)); fired.zero_()
    sae.load_state_dict(best[2])
    return sae, dict(best_pass=best[1], passes=len(hist), history=hist, heldout_explained=best[3]["explained"], heldout_dead=best[3]["dead"],
                     heldout_mse=best[3]["mse"], seconds=round(time.time() - t0, 1)), best[3]["fired"]


def save_dict(sae, d, mu, scale, info, fired):
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, "dec.npy"), sae.dec.detach().cpu().numpy().astype(np.float16))
    np.save(os.path.join(d, "enc_w.npy"), sae.enc.weight.detach().cpu().numpy().astype(np.float16))
    np.save(os.path.join(d, "enc_b.npy"), sae.enc.bias.detach().cpu().numpy().astype(np.float32))
    np.save(os.path.join(d, "b_pre.npy"), sae.b_pre.detach().cpu().numpy().astype(np.float32))
    np.save(os.path.join(d, "heldout_fired.npy"), fired.astype(np.int64))
    np.savez(os.path.join(d, "norm.npz"), mean=mu.cpu().numpy().astype(np.float32), scalar=np.float64(scale))
    for f in ("dec.npy", "enc_w.npy"):
        assert os.path.getsize(os.path.join(d, f)) < 2e9, f
    json.dump(info, open(os.path.join(d, "log.json"), "w"), indent=1)           # last: a folder with log.json is done


def cmd_fit(a):
    torch.backends.cuda.matmul.allow_tf32 = bool(a.tf32); torch.backends.cudnn.allow_tf32 = bool(a.tf32)
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu"); out = a.dir
    ix = dict(np.load(os.path.join(out, "index.npz"))); logf = open(os.path.join(out, "fit.log"), "a", encoding="utf-8")

    def log(s):
        line = f"{time.strftime('%H:%M:%S')} {s}"; print(line, flush=True); logf.write(line + "\n"); logf.flush()
    plan = [(F, s, False) for F in [int(v) for v in a.sizes.split(",")] for s in [int(v) for v in a.seeds.split(",")]]
    plan += [(F, s, True) for F in ([int(v) for v in a.half.split(",")] if a.half else []) for s in [int(v) for v in a.seeds.split(",")]]
    todo = [p for p in plan if not os.path.exists(os.path.join(out, f"F{p[0]}_s{p[1]}{'_half' if p[2] else ''}", "log.json"))]
    need_dims = a.dims_tokens and not os.path.exists(os.path.join(out, "dims.json"))
    log(f"fit: {len(plan)} dictionaries, {len(todo)} to train; dims {'to do' if need_dims else 'done or off'}; device {device}, TF32 {bool(a.tf32)}")
    if not todo and not need_dims:
        return
    tr = ix["split"] == "train"; ho = ix["split"] == "heldout"
    if a.pictures:                                                # a piece only (to time it): the first N pictures of each
        tr &= np.cumsum(tr) <= a.pictures; ho &= np.cumsum(ho) <= max(1, a.pictures // 10)
    log(f"reading {int(tr.sum())} training and {int(ho.sum())} held-out pictures, {ix['cells'].shape[1]} cells each")
    XX = load_cells(ix, dict(train=tr, heldout=ho), log); Xtr, Xh = XX["train"], XX["heldout"]; del XX
    half_rows = np.repeat(ix["half"][tr], ix["cells"].shape[1])
    log(f"in memory: train {Xtr.shape} ({Xtr.nbytes / 1e9:.1f} GB), held-out {Xh.shape} ({Xh.nbytes / 1e9:.1f} GB), half {int(half_rows.sum())} training tokens")
    if need_dims:
        log("dims"); cmd_dims(Xtr, out, a.dims_tokens, a.seed, device, log)
    # the input's mean and scalar, from all training tokens (the half dictionaries take theirs from their half)
    def norm_of(X):
        s = torch.zeros(X.shape[1], dtype=torch.float64, device=device); n = 0
        for i in range(0, len(X), 8192):
            s += torch.from_numpy(X[i:i + 8192]).to(device).double().sum(0); n += min(8192, len(X) - i)
        mu = (s / n).float(); q = 0.0
        for i in range(0, len(X), 8192):
            q += float(((torch.from_numpy(X[i:i + 8192]).to(device).float() - mu).double() ** 2).sum())
        return mu, float(np.sqrt(q / n))
    if a.try_:                                                    # a pilot: several settings on the same data, nothing written
        F, seed, _ = plan[0]; mu, scale = norm_of(Xtr); res = []
        for i, cfg in enumerate(json.loads(a.try_)):
            b = argparse.Namespace(**vars(a)); [setattr(b, k_, v) for k_, v in cfg.items()]
            log(f"try {i + 1}: F {F}, seed {seed}, {cfg}")
            sae, info, _ = train_one(Xtr, Xh, F, a.k, seed, device, mu, scale, b, log); res.append(dict(cfg, best_pass=info["best_pass"],
                                                                                                     explained=info["heldout_explained"], dead=info["heldout_dead"]))
            log(f"try {i + 1}: best pass {info['best_pass']}, held-out explained {info['heldout_explained']:.4f}, dead {info['heldout_dead']}")
            del sae; torch.cuda.empty_cache() if device.type == "cuda" else None
        log("tries: " + json.dumps(res)); return
    for F, seed, half in todo:
        name = f"F{F}_s{seed}{'_half' if half else ''}"; X = Xtr[half_rows] if half else Xtr; mu, scale = norm_of(X)
        log(f"{name}: {len(X)} training tokens, scalar {scale:.4f}, k {a.k}, bs {a.bs}, lr {a.lr}")
        sae, info, fired = train_one(X, Xh, F, a.k, seed, device, mu, scale, a, log)
        info.update(name=name, F=F, seed=seed, half=half, k=a.k, bs=a.bs, lr=a.lr, resample=a.resample, clip=a.clip, warmup=a.warmup, loss=a.loss,
                    auxk_coef=a.auxk_coef, k_aux=a.k_aux, dead_after=a.dead_after,
                    patience=a.patience, max_passes=a.max_passes, train_tokens=int(len(X)), heldout_tokens=int(len(Xh)), scalar=scale, tf32=bool(a.tf32))
        if not a.max_steps:
            save_dict(sae, os.path.join(out, name), mu, scale, info, fired)
        log(f"{name}: best pass {info['best_pass']} of {info['passes']}, held-out explained {info['heldout_explained']:.4f}, dead {info['heldout_dead']} ({info['seconds']:.0f} s)")
        del sae; torch.cuda.empty_cache() if device.type == "cuda" else None
        if half:
            del X


# ------------------------------------------------------------------------------------------------ read
def load_dec(d):
    D = np.load(os.path.join(d, "dec.npy")).astype(np.float32); return D / np.linalg.norm(D, axis=1, keepdims=True)


def match(A, B, device, thr=0.5, top=8, bs=4096):
    """greedy one-to-one matching of the rows of A and B by cosine (from the largest down), from each row's `top` largest in
    both directions; returns the matched pairs' cosines (A index, B index, cosine), all at or above thr"""
    At = torch.from_numpy(A).to(device); Bt = torch.from_numpy(B).to(device); cand = {}
    for X, Y, flip in ((At, Bt, False), (Bt, At, True)):
        for i in range(0, len(X), bs):
            c = X[i:i + bs] @ Y.T; v, j = torch.topk(c, min(top, Y.shape[0]), dim=1); v, j = v.cpu().numpy(), j.cpu().numpy()
            for r in range(len(v)):
                for vv, jj in zip(v[r], j[r]):
                    if vv >= thr:
                        key = (int(jj), i + r) if flip else (i + r, int(jj)); cand[key] = float(vv)
    used_a, used_b, out = set(), set(), []
    for (ia, ib), c in sorted(cand.items(), key=lambda kv: -kv[1]):
        if ia not in used_a and ib not in used_b:
            used_a.add(ia); used_b.add(ib); out.append((ia, ib, c))
    return out


def shape_of(D):
    """per row: the largest squared weight and the participation ratio 1 / sum(d^4) (rows of unit norm)"""
    q = D.astype(np.float64) ** 2; return q.max(1), 1.0 / (q ** 2).sum(1)


def neuron_side(D, device, bs=4096):
    """for every axis the largest |cosine| with any row of D"""
    Dt = torch.from_numpy(D).to(device); m = torch.zeros(D.shape[1], device=device)
    for i in range(0, len(D), bs):
        m = torch.maximum(m, Dt[i:i + bs].abs().max(0).values)
    return m.cpu().numpy()


def rotation(U, seed, device):
    """a random rotation of the U axes (Haar: QR of a Gaussian, signs of R's diagonal taken into Q), float32"""
    g = torch.Generator(device="cpu").manual_seed(seed); A = torch.randn(U, U, generator=g).to(device)
    Q, R = torch.linalg.qr(A); Q = Q * torch.sign(torch.diagonal(R))[None, :]; del A, R
    return Q


def cmd_read(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu"); os.makedirs(a.out, exist_ok=True)
    names = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(a.dir, "F*_s*", "log.json")))
    info = {n: json.load(open(os.path.join(a.dir, n, "log.json"))) for n in names}; decs = {n: load_dec(os.path.join(a.dir, n)) for n in names}
    U = next(iter(decs.values())).shape[1]; print(f"{len(names)} dictionaries: {names}", flush=True)
    pair = {}
    for n in names:                                               # the other seed of the same size and data
        i = info[n]; other = [m for m in names if m != n and info[m]["F"] == i["F"] and info[m]["half"] == i["half"]]
        pair[n] = other[0] if other else None
    found = {}; summary = []
    for n in names:
        m = pair[n]; pr = match(decs[n], decs[m], device) if m else []
        f7 = [p for p in pr if p[2] >= 0.7]; f9 = [p for p in pr if p[2] >= 0.9]; found[n] = np.array(sorted(p[0] for p in f7), np.int64)
        summary.append(dict(dictionary=n, latents=info[n]["F"], seed=info[n]["seed"], data="half" if info[n]["half"] else "all", train_tokens=info[n]["train_tokens"],
                            heldout_explained=round(info[n]["heldout_explained"], 4), dead=info[n]["heldout_dead"], best_pass=info[n]["best_pass"], passes=info[n]["passes"],
                            other_seed=m or "", found_again_07=len(f7), found_again_09=len(f9),
                            found_again_07_share=round(len(f7) / info[n]["F"], 4), found_again_09_share=round(len(f9) / info[n]["F"], 4)))
        print(summary[-1], flush=True)
    with open(os.path.join(a.out, "dict_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    Q = rotation(U, a.rot_seed, device); al = []; pr_real, pr_rot = {}, {}
    for n in names:
        D = decs[n]; Dr = (torch.from_numpy(D).to(device) @ Q).cpu().numpy(); Dr /= np.linalg.norm(Dr, axis=1, keepdims=True)
        for axes, M in (("neurons", D), ("rotated", Dr)):
            sel = M[found[n]]; mx, prt = shape_of(sel) if len(sel) else (np.zeros(0), np.zeros(0)); ns = neuron_side(M, device)
            (pr_real if axes == "neurons" else pr_rot)[n] = prt
            al.append(dict(dictionary=n, axes=axes, found_again_07=len(sel), one_neuron=int((mx >= 0.5).sum()), spread_over_10=int((prt > 10).sum()),
                           spread_over_100=int((prt > 100).sum()), median_participation_ratio=round(float(np.median(prt)), 2) if len(prt) else "",
                           median_largest_squared_weight=round(float(np.median(mx)), 5) if len(mx) else "",
                           neurons_with_own_latent_09=int((ns >= 0.9).sum()), neurons_with_own_latent_07=int((ns >= 0.7).sum()),
                           neurons_with_own_latent_05=int((ns >= 0.5).sum()), median_largest_cos_per_neuron=round(float(np.median(ns)), 4)))
            print(al[-1], flush=True)
    with open(os.path.join(a.out, "dict_alignment.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(al[0])); w.writeheader(); w.writerows(al)
    np.savez(os.path.join(a.out, "dict_pr.npz"), **{f"real_{n}": v for n, v in pr_real.items()}, **{f"rot_{n}": v for n, v in pr_rot.items()},
             **{f"found_{n}": v for n, v in found.items()})
    if a.direction:
        p, k = a.direction.rsplit(":", 1); u = np.load(p)[k].astype(np.float32); u /= np.linalg.norm(u)
        lst = set()
        if a.list:
            p2, k2 = a.list.rsplit(":", 1); lst = set(int(v) for v in np.load(p2)[k2])
        ch = []
        for n in names:
            D = decs[n]; c = D @ u; top = np.argsort(-c)[:10]; mx, prt = shape_of(D[top]); fs = set(found[n].tolist())
            for r, l in enumerate(top):
                big = int(np.argmax(np.abs(D[l]))); ch.append(dict(dictionary=n, rank=r + 1, latent=int(l), cosine=round(float(c[l]), 4), participation_ratio=round(float(prt[r]), 1),
                                                                largest_neuron=big, largest_weight=round(float(D[l, big]), 4), largest_squared_weight=round(float(mx[r]), 4),
                                                                largest_neuron_in_list=big in lst, found_again_07=int(l) in fs))
            print(n, [(d_["latent"], d_["cosine"], d_["participation_ratio"]) for d_ in ch[-10:]], flush=True)
        with open(os.path.join(a.out, "dict_chimney.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ch[0])); w.writeheader(); w.writerows(ch)
    draw_pr(pr_real, pr_rot, info, os.path.join(a.out, "dict_pr.png"))


def draw_pr(pr_real, pr_rot, info, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    names = [n for n in pr_real if len(pr_real[n])]
    fig, ax = plt.subplots(figsize=(16, 10), dpi=150); bins = np.logspace(0, np.log10(max(10, max(max(pr_real[n].max(), pr_rot[n].max()) for n in names)) * 1.2), 70)
    cols = plt.cm.viridis(np.linspace(0.05, 0.85, len(names)))
    for c, n in zip(cols, names):
        ax.hist(pr_real[n], bins=bins, histtype="step", lw=2.0, color=c, label=f"{n}: neurons as axes ({len(pr_real[n])} latents found again)")
        ax.hist(pr_rot[n], bins=bins, histtype="step", lw=1.2, ls="--", color=c, label=f"{n}: rotated axes")
    ax.set_xscale("log"); ax.set_xlabel("participation ratio 1 / sum(d^4): over how many axes a latent's decoder direction is spread", fontsize=14)
    ax.set_ylabel("latents found again (cosine 0.7 with the other seed)", fontsize=14)
    ax.set_title("Decoder directions of the dictionaries on single block 2, step 7: against the neurons (solid) and against one random rotation of the axes (dashed)", fontsize=13)
    ax.axvline(2, color="0.5", lw=0.8); ax.legend(fontsize=9, ncol=2, frameon=False); ax.tick_params(labelsize=12); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index"); p.add_argument("--sources", required=True); p.add_argument("--exclude", default="")
    p.add_argument("--exclude-groups", type=int, default=1, help="1 = every picture of an excluded picture's group (place or prompt) is left out too")
    p.add_argument("--key", default=KEY); p.add_argument("--cells", type=int, default=1152); p.add_argument("--cells-all", type=int, default=2304)
    p.add_argument("--holdout", type=float, default=0.1); p.add_argument("--seed", type=int, default=20261127); p.add_argument("--out", required=True)
    p = sub.add_parser("fit"); p.add_argument("--dir", required=True); p.add_argument("--sizes", default="9216,18432,36864"); p.add_argument("--seeds", default="0,1")
    p.add_argument("--half", default="18432"); p.add_argument("--k", type=int, default=32); p.add_argument("--bs", type=int, default=4096); p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--auxk-coef", type=float, default=1 / 32); p.add_argument("--k-aux", type=int, default=512); p.add_argument("--dead-after", type=int, default=100_000)
    p.add_argument("--max-passes", type=int, default=20); p.add_argument("--patience", type=int, default=2); p.add_argument("--max-steps", type=int, default=0, help="time a piece: stop after N steps, write nothing")
    p.add_argument("--pictures", type=int, default=0, help="time a piece: only the first N training pictures (and N/10 held-out); use with --max-steps")
    p.add_argument("--resample", type=int, default=1, help="1 = latents that did not fire in a pass are started again (le_generator_sae.train_sae); 0 = not (AuxK only)")
    p.add_argument("--clip", type=float, default=0.0, help="clip the gradient norm (0 = off)")
    p.add_argument("--loss", choices=["token", "element"], default="token",
                   help="token = the squared error summed over the units, mean over tokens (default; with the input at mean squared norm 1 this is "
                        "le_generator_sae's scale, mean over elements of input at mean norm sqrt(d), against AuxK and Adam's eps); element = the mean "
                        "over elements (le_generator_sae's code as written: on this input 18,432 times smaller, AuxK outweighs it)")
    p.add_argument("--warmup", type=int, default=0, help="steps of linear warm-up of the learning rate (0 = none)")
    p.add_argument("--try", dest="try_", default="", help="a pilot: a json list of settings to override (lr, bs, resample, clip, warmup, max_passes), each "
                                                         "trained on the same data with the first size and seed; nothing written but fit.log")
    p.add_argument("--dims-tokens", type=int, default=500_000); p.add_argument("--seed", type=int, default=20261127); p.add_argument("--tf32", type=int, default=1); p.add_argument("--cpu", action="store_true")
    p = sub.add_parser("read"); p.add_argument("--dir", required=True); p.add_argument("--out", required=True); p.add_argument("--direction", default="")
    p.add_argument("--list", default=""); p.add_argument("--rot-seed", type=int, default=20261127); p.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    {"index": cmd_index, "fit": cmd_fit, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    main()
