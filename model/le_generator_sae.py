#!/usr/bin/env python
"""
le_generator_sae.py — a dictionary on the generator's own state.

The release records FLUX.2's residual stream (`flux_residual`, 6144-d, final
block, last denoising step) for every image. This script fits a TopK sparse
autoencoder (or plain PCA) on that channel and documents every latent the way
le_microscope.py documents a neuron, in the same JSON schema:

    pos / neg   strongest tiles (positive pole) / most negative pre-activations (negative pole)
    geo         response by UN region / Köppen / documentation bin / population band / view
    words       caption words over-represented among its strongest tiles
    spread      distinct places among its top tiles (low = per-place memory, high = a type)

It also writes words.json: for every caption word, how concentrated it is
across latents — a dictionary-clean word has one latent, a recursively
generalized one is spread over many.

Usage
-----
  python le_generator_sae.py --prep ./prepared --emb /path/to/Latent-Earth/embeddings --out ./microscope
  python le_generator_sae.py --prep ./prepared --hf --out ./microscope           # download the channel (~2.5 GB)
  python le_generator_sae.py ... --channel siglip --F 8192 --k 32 --epochs 50
  python le_generator_sae.py ... --method pca --F 256                            # far-view baseline
"""
import argparse, glob, json, os, sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from le_microscope import GEO, install_viewer, write_thumbs, write_tile_meta  # noqa: E402

REPO = "Punktiert/Latent-Earth"


def load_channel(args):
    if args.rows:  # output of le_flux_hook.py: a rows-*.parquet shard dir (or one file): tile_id · block · step · vector
        import pyarrow.parquet as pq
        files = sorted(glob.glob(os.path.join(args.rows, "rows-*.parquet"))) if os.path.isdir(args.rows) else [args.rows]
        ids, mats = [], []
        for f in files:
            t = pq.read_table(f, filters=[("block", "==", args.block), ("step", "==", args.step)])
            if t.num_rows:
                v = t.column("vector").combine_chunks()
                ids.append(np.asarray(t.column("tile_id").to_pylist()))
                mats.append(v.flatten().to_numpy(zero_copy_only=False).reshape(t.num_rows, -1).astype(np.float16))
        if not ids:
            avail = pq.read_table(files[0], columns=["block", "step"]).to_pandas().drop_duplicates().values.tolist()
            raise SystemExit(f"no rows for block={args.block!r} step={args.step}; available: {avail}")
        return np.concatenate(ids), np.concatenate(mats)
    if args.hf:
        from huggingface_hub import snapshot_download
        root = snapshot_download(REPO, repo_type="dataset", allow_patterns=[f"embeddings/{args.channel}/*"],
                                 local_dir=os.path.join(args.out, "_hf"))
        files = sorted(glob.glob(os.path.join(root, "embeddings", args.channel, "*.parquet")))
    else:
        files = sorted(glob.glob(os.path.join(args.emb, args.channel, "*.parquet")))
    if not files:
        raise SystemExit("no embedding shards found")
    ids, mats = [], []
    for f in files:
        t = pd.read_parquet(f)
        col = args.channel if args.channel in t.columns else [c for c in t.columns if c != "tile_id"][0]
        ids.append(t["tile_id"].values)
        mats.append(np.stack(t[col].values).astype(np.float16))
        print(f"  {os.path.basename(f)} {mats[-1].shape}", file=sys.stderr)
    return np.concatenate(ids), np.concatenate(mats)


def standardize(X: np.ndarray) -> torch.Tensor:
    """centre, scale to mean row norm sqrt(d); fp16. The SAE and PCA are fitted on this."""
    Xt = torch.from_numpy(X).float()
    Xt = Xt - Xt.mean(0, keepdim=True)
    Xt = Xt / (Xt.norm(dim=1).mean() / np.sqrt(X.shape[1]))
    return Xt.half()


class TopKSAE(nn.Module):
    def __init__(self, d, F_, k):
        super().__init__()
        self.k = k
        self.b_pre = nn.Parameter(torch.zeros(d))
        self.enc = nn.Linear(d, F_, bias=True)
        dec = self.enc.weight.detach().clone()
        self.dec = nn.Parameter(dec / dec.norm(dim=1, keepdim=True))  # (F, d), unit rows

    def pre(self, x):
        return self.enc(x - self.b_pre)

    def encode(self, x):
        pre = self.pre(x)
        v, i = torch.topk(pre, self.k, dim=1)
        z = torch.zeros_like(pre).scatter_(1, i, torch.relu(v))
        return z, pre

    def decode(self, z):
        return z @ self.dec + self.b_pre

    def forward(self, x):
        z, pre = self.encode(x)
        return self.decode(z), z, pre


def train_sae(X, F_, k, epochs, device, bs=2048, lr=1e-3, auxk_coef=1 / 32, k_aux=512, dead_after=100_000):
    """TopK SAE. With auxk_coef > 0 (Gao et al. 2024, "Scaling and evaluating sparse autoencoders"):
    latents that have not fired for `dead_after` samples are dead; the top `k_aux` of them by
    pre-activation reconstruct the main reconstruction's (detached) residual, and that error,
    normalized by the residual's energy, is added with weight auxk_coef. Latents that did not fire in
    an epoch are also re-initialised on high-residual examples: on flux_residual, AuxK alone left
    them with negative pre-activations, so ReLU zeroed the auxiliary term (aux loss stuck at 1.000)
    and 13.9k latents died; resampling gives them positive pre-activations for AuxK to train."""
    d = X.shape[1]
    sae = TopKSAE(d, F_, k).to(device)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    N = X.shape[0]
    fired = torch.zeros(F_, device=device)
    since = torch.zeros(F_, device=device)            # samples since each latent last fired
    for ep in range(epochs):
        perm = torch.randperm(N)
        tot = 0.0; tot_aux = 0.0
        for i in range(0, N, bs):
            x = X[perm[i:i + bs]].to(device).float()
            xh, z, pre = sae(x)
            mse = ((xh - x) ** 2).mean()
            loss = mse
            dead_now = since >= dead_after
            if auxk_coef > 0 and dead_now.any():
                ka = min(k_aux, int(dead_now.sum()))
                v, j = torch.topk(pre.masked_fill(~dead_now, float("-inf")), ka, dim=1)
                za = torch.zeros_like(pre).scatter_(1, j, torch.relu(v))
                e = (x - xh).detach()
                aux = (((za @ sae.dec - e) ** 2).sum(1) / (e ** 2).sum(1).clamp(min=1e-6)).mean()
                loss = loss + auxk_coef * aux
                tot_aux += aux.item() * x.shape[0]
            opt.zero_grad(); loss.backward()
            with torch.no_grad():  # keep decoder rows unit-norm (remove gradient component along the row)
                g = sae.dec.grad; sae.dec.grad = g - (g * sae.dec).sum(1, keepdim=True) * sae.dec
            opt.step()
            with torch.no_grad():
                sae.dec.data /= sae.dec.data.norm(dim=1, keepdim=True)
                f_now = (z > 0).float().sum(0)
                fired += f_now
                since += x.shape[0]; since[f_now > 0] = 0
            tot += mse.item() * x.shape[0]
        with torch.no_grad():
            dead = (fired == 0).nonzero().flatten()
            if len(dead):                              # re-initialise dead latents on high-residual examples
                xb = X[torch.randint(0, N, (min(len(dead), 4096),))].to(device).float()
                r = xb - sae(xb)[0]
                r = r[: len(dead)]
                sae.dec.data[dead[: len(r)]] = r / (r.norm(dim=1, keepdim=True) + 1e-6)
                sae.enc.weight.data[dead[: len(r)]] = sae.dec.data[dead[: len(r)]] * 0.1
                sae.enc.bias.data[dead] = 0
            fired.zero_()
        var = ((X[:20000].to(device).float() - X[:20000].to(device).float().mean(0)) ** 2).mean()
        print(f"epoch {ep+1}/{epochs} mse {tot/N:.4f} (explained {1 - tot/N/var.item():.3f}) dead {len(dead)}"
              + (f" aux {tot_aux/N:.4f}" if auxk_coef > 0 else ""), flush=True)
    return sae


@torch.no_grad()
def encode_all(sae, X, device, bs=8192):
    Z, P = [], []
    for i in range(0, X.shape[0], bs):
        z, pre = sae.encode(X[i:i + bs].to(device).float())
        Z.append(z.half().cpu()); P.append(pre.half().cpu())
    return torch.cat(Z).numpy(), torch.cat(P).numpy()


def latent_stats(Z, P, idx, vocab, base, topk, min_fire=50):
    N, F_ = Z.shape
    tile = idx["tile_id"].values; place = idx["place_id"].values
    cats = {g: idx[g + "_id"].values for g in GEO}
    views = idx["view"].values.astype(int)
    feat = idx["feature_ids"].values
    Z32 = Z.astype(np.float32); P32 = P.astype(np.float32)
    mean_all = Z32.mean(0) + 1e-9
    k = min(topk, N); kw = min(500, N); ks = min(1000, N)
    units = []
    alive = np.where((Z32 > 0).sum(0) >= min_fire)[0]
    print(f"  {len(alive)}/{F_} latents fire on >= {min_fire} tiles", file=sys.stderr)
    for c in alive:
        col = Z32[:, c]
        p = np.argpartition(-col, ks - 1)[:ks]; p = p[np.argsort(-col[p])]
        n = np.argpartition(P32[:, c], k - 1)[:k]; n = n[np.argsort(P32[n, c])]
        geo = {}
        for g, arr in cats.items():
            ncls = int(arr.max()) + 1
            geo[g] = (np.bincount(arr, weights=col, minlength=ncls) / (np.bincount(arr, minlength=ncls) + 1e-9) / mean_all[c]).round(3).tolist()
        geo["view"] = (np.bincount(views + 1, weights=col, minlength=5) / (np.bincount(views + 1, minlength=5) + 1e-9) / mean_all[c]).round(3).tolist()
        wc = np.zeros(len(vocab), dtype=np.int32)
        for r in p[:kw]:
            ids = feat[r]
            if len(ids): wc[np.asarray(ids)] += 1
        lift = (wc / kw) / (base + 1e-6)
        top_w = np.argsort(-lift * (wc >= 5))[:12]
        units.append(dict(
            i=int(c),
            pos=[[str(tile[r]), round(float(col[r]), 3)] for r in p[:k]],
            neg=[[str(tile[r]), round(float(P32[r, c]), 3)] for r in n],
            sparsity=round(float((col > 0).mean()), 5), amax=round(float(col.max()), 3), amin=round(float(P32[:, c].min()), 3),
            spread=round(float(len(set(place[p[:ks]])) / ks), 3),
            geo=geo, words=[[vocab[w], round(float(lift[w]), 2), int(wc[w])] for w in top_w if wc[w] >= 5]))
    return units


def word_stats(Z, idx, vocab, top=8, min_fire=50):
    """per caption word: mean latent profile among its tiles, concentration (HHI) and top latents.

    Only latents firing on >= min_fire tiles count (the set the unit tables document): a latent
    that fires on one tile carrying the word has lift N / n_word and would swamp the profile."""
    Z32 = Z.astype(np.float32)
    feat = idx["feature_ids"].values
    mean_all = Z32.mean(0) + 1e-9
    alive = (Z32 > 0).sum(0) >= min_fire
    sums = np.zeros((len(vocab), Z32.shape[1]), dtype=np.float64); cnt = np.zeros(len(vocab))
    for r, ids in enumerate(feat):
        if len(ids):
            sums[np.asarray(ids)] += Z32[r]; cnt[np.asarray(ids)] += 1
    out = []
    for w in range(len(vocab)):
        if cnt[w] < 20: continue
        prof = sums[w] / cnt[w] / mean_all          # lift per latent
        prof = np.maximum(prof - 1, 0) * alive      # only over-representation, only documented latents
        if prof.sum() <= 0: continue
        share = prof / prof.sum()
        hhi = float((share ** 2).sum())
        tl = np.argsort(-prof)[:top]
        out.append(dict(word=vocab[w], n=int(cnt[w]), concentration=round(hhi, 4), eff_latents=round(1 / hhi, 1),
                        latents=[[int(i), round(float(prof[i]), 2)] for i in tl]))
    out.sort(key=lambda d: -d["concentration"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--emb", help="local embeddings/ directory of the release")
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--channel", default="flux_residual")
    ap.add_argument("--rows", help="parquet from le_flux_hook.py (tile_id · block · step · vector)")
    ap.add_argument("--block", help="with --rows: block name to read")
    ap.add_argument("--step", type=int, help="with --rows: denoising step to read")
    ap.add_argument("--method", default="sae", choices=["sae", "pca", "neurons"],
                    help="neurons: treat each input dimension as a unit (for MLP activations from --rows)")
    ap.add_argument("--F", type=int, default=16384, help="dictionary size (or PCA components)")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--load-sae", help="state dict from an earlier run: skip training, rebuild the tables")
    ap.add_argument("--auxk-coef", type=float, default=1 / 32, help="AuxK loss weight for dead latents (0 = off, resample instead)")
    ap.add_argument("--k-aux", type=int, default=512, help="dead latents used by the AuxK loss per example")
    ap.add_argument("--dead-after", type=int, default=100_000, help="a latent is dead after this many samples without firing")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=2048)
    ap.add_argument("--min-fire", type=int, default=50, help="document latents that fire on at least N tiles")
    ap.add_argument("--topk", type=int, default=24)
    ap.add_argument("--size", type=int, default=160, help="image cache size used for thumbnails")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if not (args.emb or args.hf or args.rows):
        ap.error("give --emb DIR, --hf, or --rows FILE")
    if args.rows and (args.block is None or args.step is None):
        ap.error("--rows needs --block and --step")
    if args.rows:
        args.channel = f"{args.block}.step{args.step}"
    os.makedirs(args.out, exist_ok=True)       # torch.save below runs before anything else creates it
    device =torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx = pd.read_parquet(os.path.join(args.prep, "index.parquet"))
    labels = json.load(open(os.path.join(args.prep, "labels.json")))
    vocab = json.load(open(os.path.join(args.prep, "vocab.json")))["vocab"]

    ids, X = load_channel(args)
    pos = {t: i for i, t in enumerate(idx["tile_id"].values)}
    keep = np.array([t in pos for t in ids]); ids, X = ids[keep], X[keep]
    order = np.array([pos[t] for t in ids]); idx = idx.iloc[order].reset_index(drop=True)
    print(f"{args.channel}: {X.shape[0]} tiles x {X.shape[1]} dims")

    Xt = standardize(X) if args.method != "neurons" else torch.from_numpy(X)

    if args.method == "neurons":
        # centred per unit: a mean-pooled SwiGLU unit carries an offset that would flatten its geo lifts;
        # poles, words and spread (rankings) are unchanged by it
        Xf = Xt.float(); P = (Xf - Xf.mean(0, keepdim=True)).numpy().astype(np.float16); Z = np.maximum(P, 0)
        layer = f"{args.channel}.neurons"
    elif args.method == "sae":
        if args.load_sae:                                   # rebuild the tables without retraining
            sd = torch.load(args.load_sae, map_location="cpu")
            sae = TopKSAE(sd["enc.weight"].shape[1], sd["enc.weight"].shape[0], args.k).to(device)
            sae.load_state_dict(sd)
        else:
            sae = train_sae(Xt, args.F, args.k, args.epochs, device, bs=args.bs,
                            auxk_coef=args.auxk_coef, k_aux=args.k_aux, dead_after=args.dead_after)
            torch.save(sae.state_dict(), os.path.join(args.out, f"sae_{args.channel}_F{args.F}_k{args.k}.pt"))
        Z, P = encode_all(sae, Xt, device)
        layer = f"{args.channel}.sae{sae.enc.out_features}k{args.k}"
    else:
        Xf = Xt.float()
        U, S, Vt = torch.pca_lowrank(Xf, q=args.F, center=False)
        P = (Xf @ Vt[:, :args.F]).numpy(); Z = np.maximum(P, 0)
        layer = f"{args.channel}.pca{args.F}"
        P = P.astype(np.float16); Z = Z.astype(np.float16)

    base = np.zeros(len(vocab))
    for f_ in idx["feature_ids"].values:
        if len(f_): base[np.asarray(f_)] += 1
    base /= len(idx)
    units = latent_stats(Z, P, idx, vocab, base, args.topk, min_fire=args.min_fire)
    run = "generator"
    rel = f"{run}/{args.channel}/{layer}.json"
    os.makedirs(os.path.dirname(os.path.join(args.out, rel)), exist_ok=True)
    json.dump(dict(run=run, ckpt=args.channel, layer=layer, n_images=int(len(idx)), n_units=len(units), units=units),
              open(os.path.join(args.out, rel), "w"))
    json.dump(word_stats(Z, idx, vocab, min_fire=args.min_fire), open(os.path.join(args.out, run, args.channel, f"words_{layer}.json"), "w"), indent=0)

    index_path = os.path.join(args.out, "index.json")
    index = json.load(open(index_path)) if os.path.exists(index_path) else {"layers": [], "labels": labels,
                                                                             "views": ["unframed", "close-up eaves", "interior", "house + ground", "city building"]}
    index["layers"] = [l for l in index["layers"] if l["file"] != rel]
    index["layers"].append(dict(run=run, ckpt=args.channel, layer=layer, n_units=len(units), file=rel))
    index["layers"].sort(key=lambda l: (l["run"], l["layer"], l["ckpt"]))
    json.dump(index, open(index_path, "w"), indent=1)

    full = pd.read_parquet(os.path.join(args.prep, "index.parquet"))
    referenced = {t for u in units for t, _ in u["pos"]} | {t for u in units for t, _ in u["neg"]}
    write_tile_meta(full, sorted(referenced), args.out)
    cache = os.path.join(args.prep, f"images_{args.size}.u8")
    if os.path.exists(cache):
        mm = np.load(cache, mmap_mode="r")
        n = write_thumbs(mm, full, sorted(referenced), os.path.join(args.out, "thumbs"))
        print(f"{n} new thumbnails")
    install_viewer(args.out)
    print(f"wrote {rel}: {len(units)} latents; open {args.out}/microscope.html via http.server")


if __name__ == "__main__":
    main()
