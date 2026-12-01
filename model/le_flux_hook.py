#!/usr/bin/env python
r"""
le_flux_hook.py — capture FLUX.2's own MLP units while it redraws published tiles.

`flux_residual` in the release is the residual stream: a sum, with no privileged basis, so a
dictionary on it yields directions, not neurons. The generator's *neurons* are the hidden
units of its MLPs. This script re-runs the production Step-2 pass (same model, prompt, seed,
size, steps, guidance) on chosen tiles and records them, so every captured state belongs to a
published tile.

FLUX.2 [dev] (diffusers 0.36, Flux2Transformer2DModel, 32.2B): 8 double-stream blocks
(`transformer_blocks.N`) and 48 single-stream blocks (`single_transformer_blocks.N`), hidden
6144. Every MLP is a SwiGLU with 18,432 units, silu(gate) * up, computed in a parameter-free
`Flux2SwiGLU` module:
    transformer_blocks.N.ff.act_fn                  image stream only (text has ff_context)
    single_transformer_blocks.N.attn.mlp_act_fn     text + image tokens; we keep the image tokens
The unit is signed (the `up` half carries the sign), so each neuron has two poles.

Contract (what le_generator_sae.py --rows reads)
    parquet shards rows-*.parquet: tile_id (str) · block (str) · step (int16) ·
    vector (fixed_size_list<halffloat>[18432]) = mean over the image tokens of the SwiGLU
    output at that denoising step (0-based, of 14). Plus repro-*.parquet per shard:
    tile_id · residual_cos (our last-step transformer_blocks.7 image-stream mean vs the
    release's flux_residual) · image_mad (mean |diff| to the published JPEG, 0-255; only
    for the first --check tiles) · seconds.

Production settings (DAM-Atlas lca/gen: flux.py RealFlux2Bnb4BitPipeline, config.py, workers.py):
    diffusers/FLUX.2-dev-bnb-4bit (NF4 transformer + Mistral; VAE cast to the transformer dtype),
    768 x 768, 14 steps, guidance 4.0, prompt = data/<WS>/prompts/<place>/sample_<i>.txt (also for
    sample 4, whose step2_prompt the release leaves empty), seed = manifest seed_step2
    (= blake2s(place:idx:step2), checked).

All blocks (2026-11-12): `--blocks all` takes every MLP of the pass in order (8 double, 48 single:
1,032,192 units per step). With `--tokens --no-maps --no-rows` a tile costs 8 bytes per unit and block/step
(max, min and their tokens): 8.3 MB for all blocks at one step, 16.5 MB at two. `--selftest` runs the capture
and the shard writer on a toy transformer with the same module names (no weights, no GPU).

Per-token sizes (2026-11-16): `--norms` (with `--tokens`) also writes norm-*.npz. Per block/step and image
token: the L2 norm of the SwiGLU output (`anorm`), its mean (`amean`), the share of positive units (`apos`),
and the L2 norm of the block's output hidden state (`rnorm`); per unit: the maximum over the tokens and its
token after every token's activation is divided by its norm (`vmax_n`, `amax_n`). This says whether the units
of single 3 to 10 pile onto a few tokens because the whole activation is large there. 12.4 MB per tile for
all 56 blocks at two steps (4.1 MB for the four per-token arrays, 8.3 MB for vmax_n and amax_n).

Edits (2026-11-16): `--edit none|mean2|mlp0` changes the pass at K image tokens (`--edit-k`, default 64), chosen
anew at every step: `--edit-where small` = the K tokens whose hidden state is smallest after single block 2,
`random` = K other tokens (the control), `held` = K random tokens that stay the same over all steps, `moved` = the
tokens another arm chose (`--edit-from <its folder>`, e.g. the arm at the small tokens), step by step, shifted on the
grid to where the pattern meets itself least: the same number of tokens, the same stay over the steps and the same
shape, at another place (the fair control). `mean2`: at these tokens single block 2 writes what it writes on
average over the image tokens. `mlp0`: at these tokens the MLPs of single blocks 3 to 9 write nothing. `none`
changes nothing and records the tokens and, per step, what single block 2 and single block 10 write
(edit-*.npz). `--png` keeps every image at full size (png/), `--per-place N` takes the first N tiles of a place.
Each arm goes to its own folder (`edit.json` says which).

Points (2026-11-18): `--points <npz>` records the whole activation at listed image tokens: for every tile of the
file (`tile_id`, `tokens` = (tiles, P) token numbers, row * 48 + col, padded with -1) and every block/step of
`--blocks` and `--steps`, the SwiGLU output of all 18,432 units at those tokens (pts-*.npz: `act` (tiles,
block/steps, P, 18432) float16, `tokens`, `keys`; a padded place holds the activation of token 0 and is to be
ignored). Only the tiles of the file are run. 36.9 kB per token and block/step. The other captures keep, per unit
and picture, one value and one token; this says what every unit does at a given spot. The folder is bound to the
file (`points.json` holds its checksum). `le_feature_space.py tokens` writes such a file, `measured` reads the result.

New pictures (2026-11-20 and 22): `--prompts <table>` (tile_id, prompt, seed; `le_prompts.py` writes it) draws them
instead of the archive's. The folder is bound to the table (`prompts.json`: file name, md5, rows) and refuses another
table, a run without `--prompts`, or a folder that holds a capture of the archive. `--jpg768` keeps every picture at
768 px as `img768/<tile>.jpg` (quality 95) instead of `png/`; the 384 px `img/` of `--tokens` is written as before.

Ablations (2026-11-27): `--ablate units|dir|rdir|none` changes the output of one SwiGLU (`--ablate-module`, default
single block 2) at the image tokens only, at every step, for every picture of the batch by itself. With X the picture's
(2,304, 18,432) values at that step and m their mean over the image tokens: `units` (a list S of neurons, `--ablate-key`
in `--ablate-file`) sets X[:, S] = m[S]; `dir` (a unit vector u) sets X = X - ((X - m) . u) u, the part along u to its
mean; `rdir` (u and a unit vector r, `--ablate-r`) sets X = X - ((X - m) . u) r, every token moved as far as under `dir`
along r (the control for size); `none` changes nothing. In float32, cast back to the pass's type; text tokens are not
touched. Per step and picture abl-*.npz keeps the dose (the norm of new - old at every image token, before the cast:
`dose`, after it: `dose_cast`, float16), the coefficient (X - m) . u (`coef`, dir and rdir) and m (`mean`). A folder is
bound to its arm (`ablate.json`). `--arms name=how[:key[:rkey]],...` runs several arms into `<out>/<name>` with the
model loaded once. A key is an array of the file, `name` or `name[i]` for a row.

Usage
    python le_flux_hook.py --selftest
    python le_flux_hook.py --list --model diffusers/FLUX.2-dev-bnb-4bit          # module names, no weights
    python le_flux_hook.py --run --model $MODEL_DIR --tiles $DATA_ROOT/lite/data/tiles \
        --archive $ARCHIVE_ROOT/data --emb $EMB_ROOT --out ./flux_hook/lite --places 50 --check 20
    python le_generator_sae.py --prep ./prepared --rows ./flux_hook/lite \
        --block transformer_blocks.7.ff.act_fn --step 13 --method neurons --out ./microscope
"""
import argparse, glob, hashlib, json, os, re, sys, time

import numpy as np
import torch
import torch.nn as nn

BLOCKS = ("transformer_blocks.2.ff.act_fn,transformer_blocks.7.ff.act_fn,"
          "single_transformer_blocks.23.attn.mlp_act_fn,single_transformer_blocks.47.attn.mlp_act_fn")
SIZE, STEPS, GUIDANCE = 768, 14, 4.0
RESIDUAL_BLOCK = "transformer_blocks.7"      # the release's flux_residual: last double block, image stream, last step


def derive_seed(place_id: str, sample_idx: int, phase: str = "step2") -> int:
    """= DAM-Atlas lca/gen/seeds.py derive_seed (blake2s, 63 bits)."""
    d = hashlib.blake2s(f"{place_id}:{sample_idx}:{phase}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(d, "big") & ((1 << 63) - 1)


def list_activation_modules(module: nn.Module, out=sys.stdout):
    """Print every activation module (incl. FLUX.2's Flux2SwiGLU) with its parent's Linear shapes."""
    parents = {name: m for name, m in module.named_modules()}
    rows = []
    for name, m in module.named_modules():
        cls = type(m).__name__
        if isinstance(m, (nn.GELU, nn.SiLU, nn.Mish, nn.ReLU)) or re.search(r"GELU|SiLU|SwiGLU|GLU|Activation", cls):
            parent = parents.get(name.rsplit(".", 1)[0], None)
            shapes = []
            if parent is not None:
                for cn, c in parent.named_children():
                    if hasattr(c, "in_features"):
                        shapes.append(f"{cn}:{c.in_features}->{c.out_features}")
            rows.append((name, cls, " ".join(shapes)))
    for name, cls, shapes in rows:
        print(f"{name:60s} {cls:14s} {shapes}", file=out)
    print(f"{len(rows)} activation modules", file=out)
    return [r[0] for r in rows]


def expand_blocks(transformer: nn.Module, spec: str):
    """'all' = the SwiGLU of every block in the order of the pass (double blocks, then single blocks);
    otherwise the comma list as given."""
    if spec.strip() != "all":
        return [b for b in spec.split(",") if b]
    found = {}
    for name, _ in transformer.named_modules():
        m = re.fullmatch(r"(transformer_blocks\.(\d+)\.ff\.act_fn|single_transformer_blocks\.(\d+)\.attn\.mlp_act_fn)", name)
        if m:
            found[name] = (0, int(m.group(2))) if m.group(2) is not None else (1, int(m.group(3)))
    if not found:
        raise ValueError("no SwiGLU modules found; run --list")
    return sorted(found, key=found.get)


class ActivationCapture:
    """Mean-pools chosen modules' outputs over the image tokens, per image, at chosen steps.

    The denoising step is counted by a pre-hook on the transformer (one forward per step:
    FLUX.2 [dev] is guidance-distilled, no CFG batch). Also keeps the last-step image-stream
    mean of RESIDUAL_BLOCK's output, to compare with the release's flux_residual."""

    def __init__(self, transformer: nn.Module, names, steps, n_img: int, tokens: bool = False, maps: bool = True,
                 rows: bool = True, norms: bool = False):
        self.steps, self.n_img, self.tokens, self.maps, self.rows, self.norms = set(steps), n_img, tokens, maps, rows, norms
        self.step = -1; self.buf = {}; self.tok = {}; self.nrm = {}; self.res_tok = {}; self.residual = None; self.handles = []
        self.pts = None; self.pt = {}                              # --points: (B, P) tokens of the batch, and what was read there
        mods = dict(transformer.named_modules())
        missing = [n for n in names if n not in mods]
        if missing:
            raise ValueError(f"no such modules: {missing}; run --list")
        self.names = list(names)
        for n in self.names:
            self.handles.append(mods[n].register_forward_hook(self._hook(n)))
            if norms:                                          # the block's output hidden state, per token
                block = re.sub(r"\.(ff\.act_fn|attn\.mlp_act_fn)$", "", n)
                if block == n or block not in mods:
                    raise ValueError(f"--norms: no block module for {n}")
                self.handles.append(mods[block].register_forward_hook(self._block_hook(n)))
        self.handles.append(mods[RESIDUAL_BLOCK].register_forward_hook(self._res_hook))
        self.handles.append(transformer.register_forward_pre_hook(self._tick))

    def _tick(self, mod, args):
        self.step += 1

    def _hook(self, name):
        def fn(mod, inp, out):
            if self.step not in self.steps:
                return
            a = out if torch.is_tensor(out) else out[0]          # (B, T, H)
            a = a[:, -self.n_img:]                               # single-stream: text tokens come first
            if self.rows:
                self.buf[(name, self.step)] = a.float().mean(1).half().cpu()
            if self.pts is not None:                            # the whole activation at the listed tokens
                self.pt[(name, self.step)] = a.gather(1, self.pts.to(a.device)[:, :, None].expand(-1, -1, a.shape[2])).half().cpu()
            if self.tokens:
                # per unit: max / min over the image tokens and where (token = row * G + col, 16 px cells),
                # and the positive map max-pooled to 12 x 12 (4 x 4 tokens = 64 px), / its maximum, uint8
                G = int(round(self.n_img ** 0.5)); B, T, H = a.shape
                vmax, amax = a.max(1); vmin, amin = a.min(1)
                t = [vmax.half().cpu(), amax.to(torch.int32).cpu(), vmin.half().cpu(), amin.to(torch.int32).cpu()]
                if self.maps:
                    x = a.float().clamp_min(0).view(B, G // 4, 4, G // 4, 4, H).amax(dim=(2, 4))      # B 12 12 H
                    x = x / x.amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
                    t.append((x * 255).round().to(torch.uint8).view(B, -1, H).transpose(1, 2).contiguous().cpu())  # B H 144
                self.tok[(name, self.step)] = tuple(t)
            if self.norms:
                # per token: size, mean and share of positive units of the activation; per unit: its maximum and
                # where, after every token's activation is divided by its size
                af = a.float(); nrm = af.norm(dim=2)                                        # (B, T)
                vn, an = (af / nrm[..., None].clamp_min(1e-6)).max(1)                       # (B, H)
                self.nrm[(name, self.step)] = (nrm.cpu(), af.mean(2).cpu(), (af > 0).float().mean(2).cpu(),
                                               vn.half().cpu(), an.to(torch.int32).cpu())
        return fn

    def _block_hook(self, name):
        def fn(mod, inp, out):
            if self.step not in self.steps:
                return
            ts = [t for t in (out if isinstance(out, (tuple, list)) else (out,)) if torch.is_tensor(t) and t.dim() == 3]
            if not ts:
                raise RuntimeError(f"--norms: {name}: the block returned no (B, T, D) tensor")
            h = max(ts, key=lambda t: t.shape[1])                # the image stream, or text + image in a single block
            if h.shape[1] < self.n_img:
                raise RuntimeError(f"--norms: {name}: the block's output has {h.shape[1]} tokens, fewer than {self.n_img}")
            self.res_tok[(name, self.step)] = h[:, -self.n_img:].float().norm(dim=2).cpu()
        return fn

    def _res_hook(self, mod, inp, out):
        ts = [t for t in (out if isinstance(out, tuple) else (out,)) if torch.is_tensor(t) and t.dim() == 3]
        self.residual = max(ts, key=lambda t: t.shape[1]).float().mean(1).cpu()   # image stream = more tokens

    def reset(self):
        self.step = -1; self.buf = {}; self.tok = {}; self.nrm = {}; self.res_tok = {}; self.residual = None; self.pts = None; self.pt = {}

    def begin_points(self, tokens):
        """tokens: (B, P) int, -1 = no token (read as token 0, to be ignored). Call after reset()."""
        t = torch.as_tensor(np.asarray(tokens), dtype=torch.long)
        if t.dim() != 2 or int(t.max()) >= self.n_img:
            raise ValueError(f"--points: tokens of shape {tuple(t.shape)}, largest {int(t.max())}, for {self.n_img} image tokens")
        self.pts = t.clamp_min(0)

    def flush_points(self, keys):
        """per tile in the batch: (block/steps, P, units) float16"""
        missing = [k for k in keys if k not in self.pt]
        if missing:
            raise RuntimeError(f"{len(missing)} block/steps have no activations at the points, e.g. {missing[0]}")
        return [np.stack([self.pt[k][j].numpy() for k in keys]) for j in range(self.pts.shape[0])]

    def flush_norms(self, keys):
        """per tile in the batch: (anorm, amean, apos, rnorm, vmax_n, amax_n), each stacked over `keys`."""
        missing = [k for k in keys if k not in self.nrm or k not in self.res_tok]
        if missing:
            raise RuntimeError(f"{len(missing)} block/steps have no per-token sizes, e.g. {missing[0]}")
        out = []
        for j in range(next(iter(self.nrm.values()))[0].shape[0]):
            z = list(zip(*[tuple(t[j].numpy() for t in self.nrm[k]) + (self.res_tok[k][j].numpy(),) for k in keys]))
            out.append((np.stack(z[0]).astype(np.float32), np.stack(z[1]).astype(np.float32), np.stack(z[2]).astype(np.float32),
                        np.stack(z[5]).astype(np.float32), np.stack(z[3]), np.stack(z[4]).astype(np.uint16)))
        return out

    def flush_tokens(self, keys):
        """per tile in the batch: (vmax, amax, vmin, amin[, maps]), each stacked over `keys` = [(name, step)]."""
        missing = [k for k in keys if k not in self.tok]
        if missing:
            raise RuntimeError(f"{len(missing)} block/steps were not captured, e.g. {missing[0]}")
        out = []
        for j in range(next(iter(self.tok.values()))[0].shape[0]):
            z = list(zip(*[tuple(t[j].numpy() for t in self.tok[k]) for k in keys]))
            out.append((np.stack(z[0]), np.stack(z[1]).astype(np.uint16), np.stack(z[2]), np.stack(z[3]).astype(np.uint16))
                       + ((np.stack(z[4]),) if self.maps else ()))
        return out

    def flush(self, tile_ids):
        rows = []
        for (name, step), v in self.buf.items():
            for tid, vec in zip(tile_ids, v):
                rows.append((tid, name, step, vec.numpy()))
        return rows

    def close(self):
        for h in self.handles:
            h.remove()


EDIT_SRC, EDIT_END = "single_transformer_blocks.2", "single_transformer_blocks.10"
EDIT_MLP = [f"single_transformer_blocks.{i}.attn.mlp_act_fn" for i in range(3, 10)]
EDIT_STATS = ("med_in", "med_out", "kth_out", "min_out", "mean_write", "cos_write", "coef_sel", "coef_all", "end_cos", "end_ratio",
              "cos_in", "cos_in_sel")


def move_schedule(tok, seed, n_img):
    """(steps, K) tokens -> the same pattern shifted on the grid (wrapping round) to a place where the cells it
    covers meet the cells it covered least; among the shifts that are equal in this, the tile's seed picks one.
    Returns the moved tokens, the shift (rows, columns) and how many cells still meet."""
    g = int(round(n_img ** 0.5)); assert g * g == n_img, n_img
    tok = np.asarray(tok).astype(np.int64); u = np.zeros(n_img, bool); u[np.unique(tok)] = True; u = u.reshape(g, g)
    ov = np.array([[int((u & np.roll(u, (dy, dx), (0, 1))).sum()) for dx in range(g)] for dy in range(g)]); ov[0, 0] = n_img + 1
    best = np.argwhere(ov == ov.min()); dy, dx = (int(v) for v in best[np.random.default_rng(int(seed) % (2 ** 32)).integers(len(best))])
    return ((tok // g + dy) % g) * g + (tok % g + dx) % g, (dy, dx), int(ov[dy, dx])


class TokenEdit:
    """Changes the pass at K image tokens, chosen anew at every step, and records them.

    where  'small'  the K image tokens whose hidden state is smallest after EDIT_SRC (single block 2)
           'random' K other image tokens (never one of the K smallest), seeded by the tile's seed and the step
           'held'   K random image tokens, seeded by the tile's seed alone: the same at every step
           'moved'  the tokens of `schedule` (tile_id -> (steps, K), what another arm chose), shifted by move_schedule
    how    'none'   nothing is changed
           'mean2'  at the chosen tokens EDIT_SRC writes what it writes on average over the image tokens
           'mlp0'   at the chosen tokens the SwiGLU output of single blocks 3 to 9 is set to 0
    Per step and tile it keeps the chosen tokens and EDIT_STATS: the median token's size before and after
    EDIT_SRC, the K-th smallest and the smallest size after it, the size of the mean of what EDIT_SRC writes
    (output - input, image tokens), the median cosine of a token's write to that mean, the median share of the
    mean a chosen token received (projection coefficient; `coef_all` for all tokens), and for EDIT_END (single
    block 10) the cosine of its mean write to EDIT_SRC's and their size ratio; last the median cosine of a token's
    write to the token's own state before EDIT_SRC (`cos_in`), and the same at the chosen tokens.

    Register it BEFORE ActivationCapture: forward hooks run in the order they were added, and a hook that
    returns a tensor replaces the output for the hooks after it, so the capture sees the edited pass."""

    def __init__(self, transformer: nn.Module, how: str, where: str, k: int, n_img: int, n_steps: int = 14, schedule=None):
        assert how in ("none", "mean2", "mlp0") and where in ("small", "random", "held", "moved") and 0 < k < n_img // 2
        assert (where == "moved") == (schedule is not None), "--edit-where moved needs the tokens of another arm, and only it"
        self.how, self.where, self.k, self.n_img, self.n_steps, self.schedule = how, where, k, n_img, n_steps, schedule
        self.step = -1; self.seeds = None; self.log = {}; self.h_in = {}; self.sel = None; self.m_src = None; self.handles = []
        self.plan = None; self.extra = None
        mods = dict(transformer.named_modules())
        missing = [n for n in [EDIT_SRC, EDIT_END] + EDIT_MLP if n not in mods]
        if missing:
            raise ValueError(f"--edit: no such modules: {missing}; run --list")
        self.handles.append(transformer.register_forward_pre_hook(self._tick))
        for tag, name, fn in (("src", EDIT_SRC, self._src), ("end", EDIT_END, self._end)):
            self.handles.append(mods[name].register_forward_pre_hook(self._keep(tag), with_kwargs=True))
            self.handles.append(mods[name].register_forward_hook(fn))
        if how == "mlp0":
            for n in EDIT_MLP:
                self.handles.append(mods[n].register_forward_hook(self._mlp))

    def begin(self, seeds, tiles=None):
        self.step = -1; self.seeds = [int(x) for x in seeds]; self.log = {}; self.h_in = {}; self.sel = None; self.m_src = None
        self.plan = None; self.extra = None
        if self.where == "held":                              # (B, 1, K): one draw per tile for the whole pass
            self.plan = torch.stack([torch.randperm(self.n_img, generator=torch.Generator().manual_seed(s % (2 ** 63 - 1)))[:self.k]
                                     for s in self.seeds])[:, None]
        elif self.where == "moved":                           # (B, steps, K)
            plan = []
            for s, t in zip(self.seeds, tiles):
                if str(t) not in self.schedule:
                    raise RuntimeError(f"--edit: {t} is not in the arm given by --edit-from")
                tok = np.asarray(self.schedule[str(t)])
                if tok.shape != (self.n_steps, self.k):
                    raise RuntimeError(f"--edit: {t}: --edit-from holds tokens of shape {tok.shape}, expected {(self.n_steps, self.k)}")
                plan.append(torch.from_numpy(move_schedule(tok, s, self.n_img)[0]))
            self.plan = torch.stack(plan)

    def _tick(self, mod, args):
        self.step += 1

    def _keep(self, tag):
        def fn(mod, args, kwargs):
            h = kwargs.get("hidden_states", args[0] if args else None)
            if not torch.is_tensor(h) or h.dim() != 3 or kwargs.get("encoder_hidden_states") is not None:
                raise RuntimeError(f"--edit: {tag}: expected the block to be called with hidden_states (B, T, D) holding text + image "
                                   f"tokens and encoder_hidden_states=None; got {type(h).__name__} "
                                   f"{tuple(h.shape) if torch.is_tensor(h) else ''}, keywords {sorted(kwargs)}")
            self.h_in[tag] = h
        return fn

    def _write(self, tag, out):
        """what the block writes at the image tokens: (B, n_img, D) float32, and the input and output there"""
        if not torch.is_tensor(out):
            raise RuntimeError(f"--edit: {tag}: the block returned {type(out).__name__}, not one tensor: "
                               f"{[tuple(t.shape) for t in out if torch.is_tensor(t)] if isinstance(out, (tuple, list)) else ''}")
        h = self.h_in.pop(tag); n = self.n_img
        if out.shape != h.shape or out.shape[1] < n:
            raise RuntimeError(f"--edit: {tag}: input {tuple(h.shape)} and output {tuple(out.shape)} of the block do not fit {n} image tokens")
        a, b = h[:, -n:].float(), out[:, -n:].float()
        return b - a, a, b

    def _src(self, mod, inp, out):
        d, a, b = self._write("src", out); B, n, k = d.shape[0], self.n_img, self.k
        m = d.mean(1)                                                         # (B, D) the mean write
        size = b.norm(dim=2)                                                  # (B, n)
        small = size.topk(k, dim=1, largest=False).indices                    # smallest first
        if self.where == "small":
            sel = small
        elif self.plan is not None:
            sel = self.plan[:, min(self.step, self.plan.shape[1] - 1)].to(small.device)
        else:
            sel = torch.empty_like(small)
            for j in range(B):
                g = torch.Generator().manual_seed((self.seeds[j] + 7919 * (self.step + 1)) % (2 ** 63 - 1))
                perm = torch.randperm(n, generator=g); free = torch.ones(n, dtype=torch.bool); free[small[j].cpu()] = False
                sel[j] = perm[free[perm]][:k].to(sel.device)
        coef = (d * m[:, None]).sum(2) / (m * m).sum(1, keepdim=True).clamp_min(1e-12)        # (B, n)
        cos = coef * m.norm(dim=1, keepdim=True) / d.norm(dim=2).clamp_min(1e-12)
        srt = size.sort(dim=1).values
        st = torch.stack([a.norm(dim=2).median(1).values, size.median(1).values, srt[:, k - 1], srt[:, 0], m.norm(dim=1),
                          cos.median(1).values, coef.gather(1, sel).median(1).values, coef.median(1).values], 1)
        cin = (a * d).sum(2) / (a.norm(dim=2) * d.norm(dim=2)).clamp_min(1e-12)               # (B, n) the write against the token itself
        self.extra = torch.stack([cin.median(1).values, cin.gather(1, sel).median(1).values], 1).cpu()
        self.sel, self.m_src = sel, m
        self.log[self.step] = [sel.cpu(), st.cpu()]
        if self.how == "mean2":
            rows = torch.arange(B, device=out.device)[:, None]; new = out.clone()
            new[rows, out.shape[1] - n + sel] = (a[rows, sel] + m[:, None]).to(out.dtype)
            return new

    def _end(self, mod, inp, out):
        d, _, _ = self._write("end", out); m = d.mean(1)
        cos = (m * self.m_src).sum(1) / (m.norm(dim=1) * self.m_src.norm(dim=1)).clamp_min(1e-12)
        self.log[self.step].append(torch.stack([cos, m.norm(dim=1) / self.m_src.norm(dim=1).clamp_min(1e-12)], 1).cpu())
        self.log[self.step].append(self.extra)

    def _mlp(self, mod, inp, out):
        if not torch.is_tensor(out) or out.dim() != 3 or out.shape[1] < self.n_img:
            raise RuntimeError(f"--edit: the SwiGLU returned {type(out).__name__} {tuple(out.shape) if torch.is_tensor(out) else ''}")
        rows = torch.arange(out.shape[0], device=out.device)[:, None]; new = out.clone()
        new[rows, out.shape[1] - self.n_img + self.sel] = 0
        return new

    def flush(self):
        """per tile in the batch: (tokens (steps, K) uint16, stats (steps, len(EDIT_STATS)) float32)"""
        if sorted(self.log) != list(range(self.n_steps)) or any(len(v) != 4 for v in self.log.values()):
            raise RuntimeError(f"--edit: {len(self.log)} of {self.n_steps} steps recorded, or single block 10 did not run")
        tok = torch.stack([self.log[s][0] for s in range(self.n_steps)], 1).numpy().astype(np.uint16)          # (B, steps, K)
        st = torch.stack([torch.cat(self.log[s][1:], 1) for s in range(self.n_steps)], 1).numpy().astype(np.float32)
        return [(tok[j], st[j]) for j in range(tok.shape[0])]

    def close(self):
        for h in self.handles:
            h.remove()


ABLATE_MOD = "single_transformer_blocks.2.attn.mlp_act_fn"


class Ablate:
    """--ablate (27 November): changes one SwiGLU's output at the image tokens, at every step, each picture by itself.

    X = a picture's (n_img, units) values at the step, m = their mean over the image tokens (one value per unit).
        'units'  X[:, S] = m[S]                       the listed units set to their mean over the picture
        'dir'    X = X - ((X - m) . u) u              the part along the unit vector u set to its mean over the picture
        'rdir'   X = X - ((X - m) . u) r              every token moved as far as under 'dir', along r instead of u
        'none'   nothing
    In float32, cast back to the pass's type; the text tokens (they come first) are not touched. Per step and picture:
    `dose` = |new - old| at every image token before the cast, `dose_cast` = the same after it, `coef` = (X - m) . u
    ('dir', 'rdir'), `mean` = m. Register it BEFORE ActivationCapture, so that the capture sees the edited pass."""

    def __init__(self, transformer: nn.Module, how: str, n_img: int, n_steps: int = 14, units=None, u=None, r=None, module: str = ABLATE_MOD):
        assert how in ("none", "units", "dir", "rdir"), how
        assert (units is not None) == (how == "units") and (u is not None) == (how in ("dir", "rdir")) and (r is not None) == (how == "rdir")
        self.how, self.n_img, self.n_steps, self.module = how, n_img, n_steps, module
        self.S = None if units is None else torch.as_tensor(np.asarray(units, dtype=np.int64))
        if self.S is not None and len(set(self.S.tolist())) != len(self.S):
            raise ValueError("--ablate units: an index twice in the list")
        self.u = None if u is None else torch.as_tensor(np.asarray(u, dtype=np.float32))
        self.r = None if r is None else torch.as_tensor(np.asarray(r, dtype=np.float32))
        if self.r is not None and self.r.shape != self.u.shape:
            raise ValueError(f"--ablate rdir: u {tuple(self.u.shape)} and r {tuple(self.r.shape)} differ in size")
        mods = dict(transformer.named_modules())
        if module not in mods:
            raise ValueError(f"--ablate: no such module {module}; run --list")
        self.step = -1; self.log = {}; self.dev = {}
        self.handles = [transformer.register_forward_pre_hook(self._tick), mods[module].register_forward_hook(self._hook)]

    def begin(self):
        self.step = -1; self.log = {}

    def _tick(self, mod, args):
        self.step += 1

    def _on(self, t, device):
        """a list or vector on the device of the pass (kept, not moved again at every step)"""
        k = (id(t), str(device))
        if k not in self.dev:
            self.dev[k] = t.to(device)
        return self.dev[k]

    def _hook(self, mod, inp, out):
        if not torch.is_tensor(out) or out.dim() != 3 or out.shape[1] < self.n_img:
            raise RuntimeError(f"--ablate: {self.module} returned {type(out).__name__} {tuple(out.shape) if torch.is_tensor(out) else ''}, "
                               f"not (B, tokens, units) with {self.n_img} image tokens")
        if self.step in self.log:
            raise RuntimeError(f"--ablate: {self.module} ran twice at step {self.step}")
        n = self.n_img; X = out[:, -n:].float(); m = X.mean(1, keepdim=True); B, _, H = X.shape; c = None
        for name, v in (("units", self.S), ("u", self.u), ("r", self.r)):
            if v is not None and ((name == "units" and len(v) and int(v.max()) >= H) or (name != "units" and v.shape[0] != H)):
                raise RuntimeError(f"--ablate: {name} does not fit {H} units")
        if self.how == "none":
            z = torch.zeros(B, n); self.log[self.step] = (z, z, None, m[:, 0].cpu()); return None
        if self.how == "units":
            S = self._on(self.S, X.device); Y = X.clone(); Y[:, :, S] = m[:, :, S]
        else:
            u = self._on(self.u, X.device); c = ((X - m) * u).sum(2)                       # (B, n): elementwise, no TF32
            Y = X - c[..., None] * (u if self.how == "dir" else self._on(self.r, X.device))
        new = out.clone(); new[:, -n:] = Y.to(out.dtype)
        self.log[self.step] = ((Y - X).norm(dim=2).cpu(), (new[:, -n:].float() - X).norm(dim=2).cpu(), None if c is None else c.cpu(), m[:, 0].cpu())
        return new

    def flush(self):
        """per picture in the batch: (dose (steps, n) float16, dose_cast (steps, n) float16, coef (steps, n) float32 or None,
        mean (steps, units) float32)"""
        if sorted(self.log) != list(range(self.n_steps)):
            raise RuntimeError(f"--ablate: {len(self.log)} of {self.n_steps} steps recorded at {self.module}")
        st = [self.log[s] for s in range(self.n_steps)]; B = st[0][0].shape[0]
        dose = torch.stack([s[0] for s in st], 1).numpy().astype(np.float16); dc = torch.stack([s[1] for s in st], 1).numpy().astype(np.float16)
        coef = None if st[0][2] is None else torch.stack([s[2] for s in st], 1).numpy().astype(np.float32)
        mean = torch.stack([s[3] for s in st], 1).numpy().astype(np.float32)
        return [(dose[j], dc[j], None if coef is None else coef[j], mean[j]) for j in range(B)]

    def close(self):
        for h in self.handles:
            h.remove()
        self.dev = {}


def ablate_key(z, key):
    """an array of a dict of arrays (an npz read whole): 'name' or 'name[i]' (row i)"""
    m = re.fullmatch(r"(\w+)(?:\[(\d+)\])?", key or "")
    if not m or m.group(1) not in z:
        raise SystemExit(f"--ablate: no array {key!r} in the file (it holds {sorted(z)})")
    a = np.asarray(z[m.group(1)])
    if m.group(2) is not None:
        if a.ndim < 2 or int(m.group(2)) >= a.shape[0]:
            raise SystemExit(f"--ablate: {key}: {m.group(1)} has shape {a.shape}")
        a = a[int(m.group(2))]
    return a


def ablate_spec(how, path, key=None, rkey=None, module=ABLATE_MOD, arm=None):
    """what Ablate needs from --ablate-file, and the record for ablate.json (the indices, or the vectors' checksums)"""
    meta = dict(arm=arm, how=how, module=module)
    if how == "none":
        if key or rkey:
            raise SystemExit("--ablate none takes no key")
        return dict(how=how), meta
    if not path:
        raise SystemExit(f"--ablate {how} needs --ablate-file")
    with open(path, "rb") as f:
        meta.update(file=os.path.basename(path), md5=hashlib.md5(f.read()).hexdigest(), key=key)
    with np.load(path) as zf:
        z = {k: np.asarray(zf[k]) for k in zf.files}
    if how == "units":
        S = ablate_key(z, key)
        if S.ndim != 1 or S.dtype.kind not in "iu" or len(set(S.tolist())) != len(S):
            raise SystemExit(f"--ablate units: {key} is not a list of distinct indices ({S.dtype}, {S.shape})")
        meta.update(units=[int(v) for v in S]); return dict(how=how, units=S.astype(np.int64)), meta
    u = ablate_key(z, key).astype(np.float32); vec = [("u", u)]
    if how == "rdir":
        if not rkey:
            raise SystemExit("--ablate rdir needs --ablate-r")
        vec.append(("r", ablate_key(z, rkey).astype(np.float32))); meta["rkey"] = rkey
    elif rkey:
        raise SystemExit(f"--ablate {how} takes no --ablate-r")
    for name, v in vec:
        if v.ndim != 1 or abs(float(np.linalg.norm(v.astype(np.float64))) - 1) > 1e-5:
            raise SystemExit(f"--ablate {how}: {name} is not a unit vector (shape {v.shape}, norm {np.linalg.norm(v):.6f})")
        meta[f"{name}_md5"] = hashlib.md5(v.tobytes()).hexdigest()
    return dict(how=how, **dict(vec)), meta


def parse_arms(spec):
    """--arms 'name=how[:key[:rkey]],...' -> [(name, how, key, rkey)]"""
    out = []
    for part in [p for p in spec.split(",") if p.strip()]:
        name, _, rest = part.strip().partition("="); bits = rest.split(":")
        if not re.fullmatch(r"\w+", name) or bits[0] not in ("none", "units", "dir", "rdir") or len(bits) > 3:
            raise SystemExit(f"--arms: cannot read {part!r} (name=how[:key[:rkey]], how one of none, units, dir, rdir)")
        out.append((name, bits[0], bits[1] if len(bits) > 1 else None, bits[2] if len(bits) > 2 else None))
    if len({o[0] for o in out}) != len(out):
        raise SystemExit("--arms: a name twice")
    return out


def bind_ablate(out, meta):
    """one arm per folder: ablate.json holds what the arm does; a folder of another arm, or a capture without --ablate, is refused"""
    pm = os.path.join(out, "ablate.json"); had = json.load(open(pm)) if os.path.exists(pm) else None
    if meta is None:
        if had is not None:
            raise SystemExit(f"{out} holds the ablation arm {had.get('arm') or had.get('how')}; this run has no --ablate. Use another folder.")
        return
    if had not in (None, meta) or (had is None and glob.glob(os.path.join(out, "repro-*.parquet"))):
        raise SystemExit(f"{out} holds a capture with ablation {had}; this run asks for {meta}. Use another folder.")
    json.dump(meta, open(pm, "w"))


def write_all(out_dir, shard, rows, rep, toks, keys, norms=(), edits=(), edit_meta=None, points=(), point_tokens=(), ablates=(), ablate_meta=None):
    """rows, then the token arrays, then repro last: resume counts a tile as done only by repro."""
    import pandas as pd
    if rows:
        write_shard(rows, os.path.join(out_dir, f"rows-{shard:05d}.parquet"))
    if toks:
        tids = np.array([r["tile_id"] for r in rep])
        z = [np.stack(c) for c in zip(*toks)]
        np.savez(os.path.join(out_dir, f"tok-{shard:05d}.npz"), tile_id=tids, keys=np.array([f"{n}@{s}" for n, s in keys]),
                 vmax=z[0], amax=z[1], vmin=z[2], amin=z[3])
        if len(z) > 4:
            np.save(os.path.join(out_dir, f"maps-{shard:05d}.npy"), z[4])          # (tiles, keys, units, 144) uint8
    if norms:
        z = [np.stack(c) for c in zip(*norms)]
        np.savez(os.path.join(out_dir, f"norm-{shard:05d}.npz"), tile_id=np.array([r["tile_id"] for r in rep]),
                 keys=np.array([f"{n}@{s}" for n, s in keys]), anorm=z[0], amean=z[1], apos=z[2], rnorm=z[3], vmax_n=z[4], amax_n=z[5])
    if edits:
        np.savez(os.path.join(out_dir, f"edit-{shard:05d}.npz"), tile_id=np.array([r["tile_id"] for r in rep]),
                 tokens=np.stack([e[0] for e in edits]), stats=np.stack([e[1] for e in edits]), names=np.array(EDIT_STATS),
                 **{k: np.array(v) for k, v in (edit_meta or {}).items()})
    if points:
        np.savez(os.path.join(out_dir, f"pts-{shard:05d}.npz"), tile_id=np.array([r["tile_id"] for r in rep]),
                 keys=np.array([f"{n}@{s}" for n, s in keys]), tokens=np.stack(point_tokens).astype(np.int32), act=np.stack(points))
    if ablates:
        z = dict(tile_id=np.array([r["tile_id"] for r in rep]), dose=np.stack([a[0] for a in ablates]), dose_cast=np.stack([a[1] for a in ablates]),
                 mean=np.stack([a[3] for a in ablates]))
        if ablates[0][2] is not None:
            z["coef"] = np.stack([a[2] for a in ablates])
        z.update({k: np.array(v) for k, v in (ablate_meta or {}).items() if k in ("arm", "how", "module", "key", "rkey") and v is not None})
        np.savez(os.path.join(out_dir, f"abl-{shard:05d}.npz"), **z)
    pd.DataFrame(rep).to_parquet(os.path.join(out_dir, f"repro-{shard:05d}.parquet"), index=False)


def write_shard(rows, path):
    import pyarrow as pa, pyarrow.parquet as pq
    H = rows[0][3].shape[0]
    flat = pa.array(np.concatenate([r[3] for r in rows]).astype(np.float16), type=pa.float16())
    t = pa.table({"tile_id": [r[0] for r in rows], "block": [r[1] for r in rows],
                  "step": pa.array([r[2] for r in rows], type=pa.int16()),
                  "vector": pa.FixedSizeListArray.from_arrays(flat, H)})
    pq.write_table(t, path)


def load_prompts(path):
    """--prompts: a table (parquet or csv) of tile_id, prompt, seed. tile_id = <prompt id>__<sample>; the seed must be
    derive_seed(prompt id, sample), as the pipeline derives it."""
    import pandas as pd
    t = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    miss = {"tile_id", "prompt", "seed"} - set(t.columns)
    if miss:
        raise SystemExit(f"{path}: columns {sorted(miss)} missing")
    t = t[["tile_id", "prompt", "seed"]].copy(); t["place_id"] = t["tile_id"].str.rsplit("__", n=1).str[0]
    t["sample_idx"] = t["tile_id"].str.rsplit("__", n=1).str[1].astype(int); t["seed"] = t["seed"].astype("int64")
    bad = int(sum(derive_seed(a, int(i)) != int(sd) for a, i, sd in zip(t["place_id"], t["sample_idx"], t["seed"])))
    if bad:
        raise SystemExit(f"{bad} seeds of {path} differ from derive_seed")
    if t["tile_id"].duplicated().any():
        raise SystemExit(f"{path}: tile_id repeats")
    return t.reset_index(drop=True)


def bind_prompts(out, path, table_rows):
    """one table of prompts per folder: prompts.json holds its file name, md5 and rows; a folder that holds another
    table, or a capture of the archive's pictures, is refused, and so is a run without --prompts on such a folder"""
    pm = os.path.join(out, "prompts.json"); had = json.load(open(pm)) if os.path.exists(pm) else None
    if path is None:
        if had is not None:
            raise SystemExit(f"{out} holds pictures of the prompt table {had}; this run has no --prompts. Use another folder.")
        return None
    meta = dict(file=os.path.basename(path), md5=hashlib.md5(open(path, "rb").read()).hexdigest(), rows=int(table_rows))
    if had not in (None, meta) or (had is None and glob.glob(os.path.join(out, "repro-*.parquet"))):
        raise SystemExit(f"{out} holds a capture of {had or 'the archive'}; this run asks for prompts {meta}. Use another folder.")
    json.dump(meta, open(pm, "w")); return meta


def save_full(img, out, tid, jpg768=False, png=False):
    """the picture at full size: img768/<tile>.jpg (quality 95) and/or png/<tile>.png"""
    if jpg768:
        img.convert("RGB").save(os.path.join(out, "img768", f"{tid}.jpg"), quality=95)
    if png:
        img.save(os.path.join(out, "png", f"{tid}.png"))


def load_tiles(args):
    import pandas as pd
    if getattr(args, "prompts", None):
        t = load_prompts(args.prompts)
        if getattr(args, "points", None):                       # --prompts with --points: only the tiles of the points file
            with np.load(args.points) as z:
                want = [str(x) for x in z["tile_id"]]
            gone = sorted(set(want) - set(t["tile_id"]))
            if gone:
                raise SystemExit(f"{len(gone)} tiles of {args.points} are not in {args.prompts}, e.g. {gone[0]}")
            t = t[t["tile_id"].isin(set(want))].reset_index(drop=True)
        return t.head(args.first).reset_index(drop=True) if getattr(args, "first", 0) else t
    t = pd.concat([pd.read_parquet(f, columns=["tile_id", "place_id", "sample_idx"])
                   for f in sorted(glob.glob(os.path.join(args.tiles, "*.parquet")))])
    m = pd.read_parquet(os.path.join(args.archive, "manifest.parquet"),
                        columns=["tile_id", "step2_image_path", "seed_step2"])
    t = t.merge(m, on="tile_id", how="left")
    if t["seed_step2"].isna().any():
        raise SystemExit(f"{int(t['seed_step2'].isna().sum())} tiles missing from the manifest")
    t["seed"] = t["seed_step2"].astype("int64")
    bad = t.apply(lambda r: derive_seed(r.place_id, int(r.sample_idx)) != r.seed, axis=1).sum()
    if bad:
        raise SystemExit(f"{bad} manifest seeds differ from derive_seed")
    t["node"] = t["step2_image_path"].str.split("/").str[0]
    t["prompt_path"] = [os.path.join(args.archive, n, "prompts", p, f"sample_{int(i)}.txt")
                        for n, p, i in zip(t["node"], t["place_id"], t["sample_idx"])]
    places = np.array(sorted(t["place_id"].unique()))
    if args.places and args.places < len(places):
        keep = set(np.random.RandomState(0).choice(places, args.places, replace=False))
        t = t[t["place_id"].isin(keep)]
    t = t.sort_values(["place_id", "sample_idx"])
    if getattr(args, "points", None):                           # only the tiles of the points file, in its order of places
        with np.load(args.points) as z:
            want = [str(x) for x in z["tile_id"]]
        gone = sorted(set(want) - set(t["tile_id"]))
        if gone:
            raise SystemExit(f"{len(gone)} tiles of {args.points} are not among the tiles, e.g. {gone[0]}")
        t = t[t["tile_id"].isin(set(want))]
        if getattr(args, "first", 0):
            t = t.head(args.first)
    if getattr(args, "per_place", 0):
        t = t.groupby("place_id", sort=False).head(args.per_place)
    return t.reset_index(drop=True)


def release_residual(emb, tile_ids):
    """the release's flux_residual for these tiles, from embeddings/flux_residual/*.parquet."""
    import pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa
    want = pa.array(sorted(tile_ids)); out = {}
    for f in sorted(glob.glob(os.path.join(emb, "flux_residual", "*.parquet"))):
        t = pq.read_table(f)
        t = t.filter(pc.is_in(t["tile_id"], value_set=want))
        col = [c for c in t.column_names if c != "tile_id"][0]
        for tid, v in zip(t["tile_id"].to_pylist(), t[col].to_numpy(zero_copy_only=False)):
            out[tid] = np.asarray(v, dtype=np.float32)
    return out


def run(args, pipe=None):
    """one capture (one arm) into args.out; the pipeline is loaded unless one is given, and returned (None if nothing was to do
    and none was given)"""
    import pandas as pd
    from PIL import Image
    from diffusers import DiffusionPipeline
    os.makedirs(args.out, exist_ok=True)
    abl_spec, abl_meta = (ablate_spec(args.ablate, args.ablate_file, args.ablate_key, args.ablate_r, args.ablate_module, getattr(args, "arm", None))
                          if getattr(args, "ablate", None) else (None, None))
    bind_ablate(args.out, abl_meta)
    edit_meta = dict(how=args.edit, where=args.edit_where, k=args.edit_k) if args.edit else None
    schedule = None
    if args.edit and (args.edit_where == "moved") != bool(args.edit_from):
        raise SystemExit("--edit-where moved needs --edit-from <folder of the arm whose tokens are moved>, and only it")
    if args.edit and args.edit_where == "moved":
        edit_meta["source"] = os.path.basename(os.path.normpath(args.edit_from)); schedule = {}
        for f in sorted(glob.glob(os.path.join(args.edit_from, "edit-*.npz"))):
            with np.load(f) as z:
                if int(z["k"]) != args.edit_k:
                    raise SystemExit(f"{f} holds {int(z['k'])} tokens per step; this run asks for {args.edit_k}")
                schedule.update({str(t): z["tokens"][i].astype(np.int64) for i, t in enumerate(z["tile_id"])})
        if not schedule:
            raise SystemExit(f"no edit-*.npz in {args.edit_from}")
    pts = None
    if args.points:                                            # one points file per folder
        with np.load(args.points) as z:
            pts = {str(t): z["tokens"][i].astype(np.int64) for i, t in enumerate(z["tile_id"])}
        pmeta = dict(file=os.path.basename(args.points), md5=hashlib.md5(open(args.points, "rb").read()).hexdigest(), tiles=len(pts),
                     per_tile=int(next(iter(pts.values())).shape[0]))
        pm = os.path.join(args.out, "points.json"); phad = json.load(open(pm)) if os.path.exists(pm) else None
        if phad not in (None, pmeta) or (phad is None and glob.glob(os.path.join(args.out, "repro-*.parquet"))):
            raise SystemExit(f"{args.out} holds a capture with points {phad}; this run asks for {pmeta}. Use another folder.")
        json.dump(pmeta, open(pm, "w"))
    elif os.path.exists(os.path.join(args.out, "points.json")):
        raise SystemExit(f"{args.out} holds a capture with --points; this run has none. Use another folder.")
    mark = os.path.join(args.out, "edit.json")                 # one arm per folder, and never into a plain capture
    had = json.load(open(mark)) if os.path.exists(mark) else None
    if had != edit_meta and (had is not None or glob.glob(os.path.join(args.out, "repro-*.parquet"))):
        raise SystemExit(f"{args.out} holds a capture with edit {had}; this run asks for {edit_meta}. Use another folder.")
    if edit_meta:
        json.dump(edit_meta, open(mark, "w"))
    tiles = load_tiles(args)
    if args.prompts:
        bind_prompts(args.out, args.prompts, len(load_prompts(args.prompts)))
    else:
        bind_prompts(args.out, None, 0)
    done = set()
    for f in glob.glob(os.path.join(args.out, "repro-*.parquet")):
        done.update(pd.read_parquet(f, columns=["tile_id"])["tile_id"])
    todo = tiles[~tiles["tile_id"].isin(done)].reset_index(drop=True)
    print(f"{args.out}: {len(tiles)} tiles ({tiles['place_id'].nunique()} places), {len(done)} done, {len(todo)} to go", flush=True)
    if not len(todo):
        return pipe
    ref = release_residual(args.emb, todo["tile_id"]) if args.emb else {}
    print(f"release flux_residual for {len(ref)} of them", flush=True)

    t0 = time.time()
    if pipe is None:
        pipe = DiffusionPipeline.from_pretrained(args.model, device_map="cuda")
        pipe.vae.to(pipe.transformer.dtype)                       # as production (bnb compute dtype)
        pipe.set_progress_bar_config(disable=True)
        print(f"pipeline loaded in {time.time() - t0:.0f} s; VRAM {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
    else:
        print(f"pipeline kept from the arm before (no load); VRAM {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
    torch.cuda.reset_peak_memory_stats()
    n_img = (SIZE // 16) ** 2
    names, steps = expand_blocks(pipe.transformer, args.blocks), [int(s) for s in args.steps.split(",")]
    keys = [(n, s) for n in names for s in steps]
    if schedule is not None and not set(todo["tile_id"]) <= set(schedule):
        raise SystemExit(f"{len(set(todo['tile_id']) - set(schedule))} of the tiles to run are not in {args.edit_from}")
    edit = TokenEdit(pipe.transformer, args.edit, args.edit_where, args.edit_k, n_img, STEPS, schedule) if args.edit else None   # before the capture
    if edit:
        says = {"small": "smallest tokens after single block 2, chosen at every step", "random": "random tokens, chosen at every step",
                "held": "random tokens, the same at every step", "moved": f"tokens of {edit_meta.get('source')} at every step, moved to another place"}
        print(f"edit: {args.edit} at the {args.edit_k} {says[args.edit_where]}", flush=True)
    abl = (Ablate(pipe.transformer, abl_spec["how"], n_img, STEPS, units=abl_spec.get("units"), u=abl_spec.get("u"), r=abl_spec.get("r"),
                  module=args.ablate_module) if abl_spec else None)                                                   # before the capture
    if abl:
        print(f"ablate: arm {abl_meta.get('arm')}, {abl_spec['how']} at {args.ablate_module}"
              + (f", {len(abl_spec['units'])} units" if abl_spec["how"] == "units" else "")
              + (f", u = {args.ablate_key}" if abl_spec["how"] in ("dir", "rdir") else "") + (f", r = {args.ablate_r}" if abl_spec["how"] == "rdir" else ""), flush=True)
    cap = ActivationCapture(pipe.transformer, names, steps, n_img, tokens=args.tokens, maps=not args.no_maps, rows=not args.no_rows,
                            norms=args.norms)
    print(f"{len(names)} blocks x {len(steps)} steps = {len(keys)} block/steps"
          + (f"; tokens: {len(keys) * 18432 * 8 / 1e6:.1f} MB per tile" + ("" if args.no_maps else f" + maps {len(keys) * 18432 * 144 / 1e6:.0f} MB")
             if args.tokens else "")
          + (f"; points: {pmeta['per_tile']} tokens a tile, {len(keys) * pmeta['per_tile'] * 18432 * 2 / 1e6:.1f} MB per tile" if pts else "")
          + (f"; per-token sizes: {len(keys) * (n_img * 16 + 18432 * 4) / 1e6:.1f} MB per tile" if args.norms else ""), flush=True)
    chk_dir = os.path.join(args.out, "check"); os.makedirs(chk_dir, exist_ok=True)
    img_dir = os.path.join(args.out, "img"); os.makedirs(img_dir, exist_ok=True)
    png_dir = os.path.join(args.out, "png")
    if args.prompts and not args.jpg768:
        args.png = True                                         # new pictures: every one kept at full size
    if args.png:
        os.makedirs(png_dir, exist_ok=True)
    if args.jpg768:
        os.makedirs(os.path.join(args.out, "img768"), exist_ok=True)
    shard = max([int(re.findall(r"\d+", os.path.basename(f))[0]) for f in glob.glob(os.path.join(args.out, "repro-*.parquet"))] + [-1]) + 1
    rows, rep, toks, norms, edits, points, ptoks, ablates = [], [], [], [], [], [], [], []
    from concurrent.futures import ThreadPoolExecutor
    writer, pending = ThreadPoolExecutor(1), None

    n_checked = len(glob.glob(os.path.join(chk_dir, "*.png")))
    for a in range(0, len(todo), args.bs):
        b = todo.iloc[a:a + args.bs]
        prompts = list(b["prompt"]) if "prompt" in b.columns else [open(p, encoding="utf-8").read() for p in b["prompt_path"]]
        gens = [torch.Generator(device="cuda").manual_seed(int(s)) for s in b["seed"]]
        cap.reset(); ts = time.time()
        if pts:
            cap.begin_points(np.stack([pts[t] for t in b["tile_id"]]))
        if edit:
            edit.begin(b["seed"], list(b["tile_id"]))
        if abl:
            abl.begin()
        with torch.inference_mode():
            imgs = pipe(prompt=prompts, width=SIZE, height=SIZE, num_inference_steps=STEPS,
                        guidance_scale=GUIDANCE, generator=gens, output_type="pil").images
        if cap.step != STEPS - 1:
            raise RuntimeError(f"counted {cap.step + 1} transformer calls for {STEPS} steps")
        dt = (time.time() - ts) / len(b)
        if a == 0:
            print(f"first batch ok: {dt:.1f} s/tile at bs={args.bs}, peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        rows += cap.flush(list(b["tile_id"]))
        if pts:
            points += cap.flush_points(keys); ptoks += [pts[t] for t in b["tile_id"]]
        if edit:
            edits += edit.flush()
        if abl:
            ablates += abl.flush()
        if args.png or args.jpg768:
            for tid, img in zip(b["tile_id"], imgs):
                save_full(img, args.out, tid, jpg768=args.jpg768, png=args.png)
        if args.tokens:
            toks += cap.flush_tokens(keys)
            if args.norms:
                norms += cap.flush_norms(keys)
            for tid, img in zip(b["tile_id"], imgs):           # the image these activations belong to, for crops
                img.resize((SIZE // 2, SIZE // 2), Image.LANCZOS).save(os.path.join(img_dir, f"{tid}.jpg"), quality=90)
        for j, (tid, img) in enumerate(zip(b["tile_id"], imgs)):
            r = cap.residual[j].numpy()
            cos = float(r @ ref[tid] / (np.linalg.norm(r) * np.linalg.norm(ref[tid]) + 1e-9)) if tid in ref else np.nan
            mad = np.nan
            if n_checked < args.check and not args.prompts:
                img.save(os.path.join(chk_dir, f"{tid}.png"))
                pub = np.asarray(Image.open(os.path.join(args.archive, b["step2_image_path"].iloc[j])).convert("RGB"), dtype=np.float32)
                mad = float(np.abs(np.asarray(img, dtype=np.float32) - pub).mean()); n_checked += 1
            rep.append(dict(tile_id=tid, residual_cos=cos, image_mad=mad, seconds=round(dt, 2)))
        if len(rep) >= args.shard or a + args.bs >= len(todo):
            if pending is not None:
                pending.result()                                   # one shard write in flight at a time
            pending = writer.submit(write_all, args.out, shard, rows, rep, toks, keys, norms, edits, edit_meta, points, ptoks, ablates, abl_meta)
            r = pd.DataFrame(rep); mads = r["image_mad"].dropna()   # only the first --check tiles get an image
            print(f"shard {shard}: {len(r)} tiles, {dt:.1f} s/tile, residual cos median {r['residual_cos'].median():.4f} "
                  f"min {r['residual_cos'].min():.4f}"
                  + (f", image MAD median {mads.median():.2f} ({len(mads)} checked)" if len(mads) else "")
                  + f" [{a + len(b)}/{len(todo)}, {(time.time() - t0) / 3600:.2f} h]", flush=True)
            rows, rep, toks, norms, edits, points, ptoks, ablates = [], [], [], [], [], [], [], []; shard += 1
    if pending is not None:
        pending.result()
    writer.shutdown()
    cap.close()
    if edit:
        edit.close()
    if abl:
        abl.close()
    return pipe


# ---------------------------------------------------------------- a finished picture read by the model (--image, 26 November)
IMAGE_STEP = 7


def image_rows(args):
    """--image: one picture, or a table (csv/parquet: image, prompt, noise, name, sample) of pictures. Returns the table with
    key and seed. Noise `own` (a picture the study drew): seed = derive_seed(name, sample), the noise its pass started from
    (name = the prompt id or place, sample = the tile's sample); `fresh`: seed = derive_seed("image:" + name, sample).
    The key (the capture's tile_id) is `own-<name>__<sample>` or `fresh-<name>__<sample>`."""
    import pandas as pd
    p = args.image
    if p.endswith((".csv", ".parquet")):
        t = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p, keep_default_na=False, dtype={"prompt": str, "name": str})
        miss = {"image", "prompt", "noise", "name", "sample"} - set(t.columns)
        if miss:
            raise SystemExit(f"{p}: columns {sorted(miss)} missing")
        t = t[["image", "prompt", "noise", "name", "sample"]].copy()
    else:
        prompt = open(args.image_prompt, encoding="utf-8").read() if args.image_prompt else ""
        if args.image_noise == "own":                           # one of the study's pictures: <id>__<sample>.<ext>
            stem = os.path.splitext(os.path.basename(p))[0]
            if "__" not in stem:
                raise SystemExit(f"--image-noise own: {p} is not named <id>__<sample> (a picture the study drew)")
            name, s = stem.rsplit("__", 1); samples = [int(s)]
        else:
            name = args.image_name or os.path.splitext(os.path.basename(p))[0]; samples = list(range(args.image_samples))
        t = pd.DataFrame(dict(image=p, prompt=prompt, noise=args.image_noise, name=name, sample=samples))
    t["sample"] = t["sample"].astype(int); t["prompt"] = t["prompt"].fillna("").astype(str)
    bad = sorted(set(t["noise"]) - {"own", "fresh"})
    if bad:
        raise SystemExit(f"noise must be own or fresh, not {bad}")
    t["seed"] = [derive_seed(n, s) if z == "own" else derive_seed("image:" + n, s) for n, s, z in zip(t["name"], t["sample"], t["noise"])]
    t["seed"] = t["seed"].astype("int64"); t["key"] = [f"{z}-{n}__{s}" for z, n, s in zip(t["noise"], t["name"], t["sample"])]
    if t["key"].duplicated().any():
        raise SystemExit(f"{p}: a key repeats: {t['key'][t['key'].duplicated()].iloc[0]}")
    return t.reset_index(drop=True)


def load_picture(path):
    from PIL import Image
    img = Image.open(path).convert("RGB")
    if img.size != (SIZE, SIZE):
        raise SystemExit(f"{path}: {img.size[0]} x {img.size[1]}, not {SIZE} x {SIZE}: cut it square and bring it to {SIZE} px first")
    return img


def image_latent(pipe, img, device):
    """the picture as the pipeline's latent, unpacked (1, 128, 48, 48): preprocessed as the pipeline preprocesses an input
    picture (to [-1, 1]), encoded by its VAE (the mode, as for its reference pictures), cut into 2 x 2 patches and normalised
    by the VAE's batch norm: Flux2Pipeline._encode_vae_image, the inverse of the decoding at the end of its __call__"""
    x = pipe.image_processor.preprocess(img, height=SIZE, width=SIZE).to(device=device, dtype=pipe.vae.dtype)
    return pipe._encode_vae_image(image=x, generator=None)


def production_schedule(pipe, device):
    """the schedule of the production pass for 768 px and 14 steps, set as Flux2Pipeline.__call__ sets it (its step 6):
    sigmas linspace(1, 1/14, 14), shifted by mu = compute_empirical_mu(2304 image tokens, 14 steps). Returns the timesteps
    and the scheduler's sigmas (15: the last is 0)."""
    from diffusers.pipelines.flux2.pipeline_flux2 import compute_empirical_mu, retrieve_timesteps
    sigmas = np.linspace(1.0, 1 / STEPS, STEPS)
    if getattr(pipe.scheduler.config, "use_flow_sigmas", False):
        sigmas = None
    mu = compute_empirical_mu(image_seq_len=(SIZE // 16) ** 2, num_steps=STEPS)
    timesteps, n = retrieve_timesteps(pipe.scheduler, STEPS, device, sigmas=sigmas, mu=mu)
    if n != STEPS or len(timesteps) != STEPS:
        raise RuntimeError(f"the schedule has {len(timesteps)} timesteps, not {STEPS}")
    return timesteps, pipe.scheduler.sigmas.clone()


def noised(latent, noise, sigma, dtype):
    """(1 - sigma) * latent + sigma * noise, in float32, then in the dtype the pipeline keeps its latents in"""
    return ((1.0 - sigma) * latent.float() + sigma * noise.float()).to(dtype)


def read_pictures(pipe, imgs, prompts, gens, start=IMAGE_STEP, sigma=None):
    """the pass from step `start` (0-based, of 14) to the last, from the pictures noised to that step's sigma; the rest as
    Flux2Pipeline.__call__ (prompt, packing, guidance 4, the denoising loop, decoding). The noise is drawn exactly as the
    pipeline draws its starting latent (randn_tensor of (B, 128, 48, 48) with the generators, in the prompt's dtype), so
    `own` noise is the noise the study's pass started from. `sigma` replaces the schedule's sigma at `start` (the
    self-test's sigma 0 only). Returns the pictures the pass ends on and what was set."""
    from diffusers.utils.torch_utils import randn_tensor
    device = pipe._execution_device; B = len(imgs)
    prompt_embeds, text_ids = pipe.encode_prompt(prompt=list(prompts), device=device, num_images_per_prompt=1, max_sequence_length=512,
                                                 text_encoder_out_layers=(10, 20, 30))
    C = pipe.transformer.config.in_channels // 4; h = 2 * (SIZE // (pipe.vae_scale_factor * 2)); shape = (B, C * 4, h // 2, h // 2)
    lat = torch.cat([image_latent(pipe, im, device) for im in imgs])
    if tuple(lat.shape) != shape:
        raise RuntimeError(f"the picture's latent is {tuple(lat.shape)}, the pipeline draws {shape}")
    noise = randn_tensor(shape, generator=gens, device=device, dtype=prompt_embeds.dtype)        # = Flux2Pipeline.prepare_latents
    timesteps, sig = production_schedule(pipe, device)
    s = float(sig[start]) if sigma is None else float(sigma)
    x = noised(lat, noise, s, prompt_embeds.dtype)
    latents, latent_ids = pipe.prepare_latents(batch_size=B, num_latents_channels=C, height=SIZE, width=SIZE, dtype=prompt_embeds.dtype,
                                               device=device, generator=gens, latents=x)      # packs (B, 2304, 128), ids
    guidance = torch.full([1], GUIDANCE, device=device, dtype=torch.float32).expand(latents.shape[0])
    pipe.scheduler.set_begin_index(start)
    for i, t in enumerate(timesteps):
        if i < start:
            continue
        timestep = t.expand(latents.shape[0]).to(latents.dtype)
        noise_pred = pipe.transformer(hidden_states=latents.to(pipe.transformer.dtype), timestep=timestep / 1000, guidance=guidance,
                                      encoder_hidden_states=prompt_embeds, txt_ids=text_ids, img_ids=latent_ids, joint_attention_kwargs=None,
                                      return_dict=False)[0]
        noise_pred = noise_pred[:, : latents.size(1):]
        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
    latents = pipe._unpack_latents_with_ids(latents, latent_ids)                               # decoding, as __call__
    m = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(latents.device, latents.dtype)
    sd = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps).to(latents.device, latents.dtype)
    latents = pipe._unpatchify_latents(latents * sd + m)
    out = pipe.image_processor.postprocess(pipe.vae.decode(latents, return_dict=False)[0], output_type="pil")
    return out, dict(sigma=s, timestep=float(timesteps[start]), start=start)


def run_image(args, pipe=None):
    """--image: read finished pictures with the model (the pass from step --image-step on) and record as the other captures.
    The folder is bound to its table (image.json) and refuses any other capture."""
    import pandas as pd
    from PIL import Image
    t = image_rows(args); os.makedirs(args.out, exist_ok=True); start = int(args.image_step)
    src = open(args.image, "rb").read() + (b"" if args.image.endswith((".csv", ".parquet")) else
                                           json.dumps(t.drop(columns=["image"]).to_dict("list"), sort_keys=True).encode())
    meta = dict(image=os.path.basename(args.image), md5=hashlib.md5(src).hexdigest(), rows=len(t), start=start,
                blocks=args.blocks, steps=args.steps, all_cells=bool(args.all_cells))
    mark = os.path.join(args.out, "image.json"); had = json.load(open(mark)) if os.path.exists(mark) else None
    other = [f for f in ("prompts.json", "points.json", "edit.json") if os.path.exists(os.path.join(args.out, f))]
    if other or had not in (None, meta) or (had is None and glob.glob(os.path.join(args.out, "repro-*.parquet"))):
        raise SystemExit(f"{args.out} holds another capture ({other or had or 'a capture'}); this run reads {meta}. Use another folder.")
    json.dump(meta, open(mark, "w"), indent=1)
    steps = [int(s) for s in args.steps.split(",")]
    if min(steps) < start:
        raise SystemExit(f"--steps {args.steps}: the pass runs steps {start} to {STEPS - 1} only")
    done = set()
    for f in glob.glob(os.path.join(args.out, "repro-*.parquet")):
        done.update(pd.read_parquet(f, columns=["tile_id"])["tile_id"])
    todo = t[~t["key"].isin(done)].reset_index(drop=True)
    print(f"{len(t)} readings, {len(done)} done, {len(todo)} to go; from step {start}", flush=True)
    if not len(todo):
        return
    t0 = time.time()
    if pipe is None:
        from diffusers import DiffusionPipeline
        pipe = DiffusionPipeline.from_pretrained(args.model, device_map="cuda")
        pipe.vae.to(pipe.transformer.dtype)                   # as production (bnb compute dtype)
        pipe.set_progress_bar_config(disable=True)
        print(f"pipeline loaded in {time.time() - t0:.0f} s; VRAM {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
    device = pipe._execution_device; gdev = "cuda" if device.type == "cuda" else "cpu"
    n_img = (SIZE // 16) ** 2; names = expand_blocks(pipe.transformer, args.blocks); keys = [(n, s) for n in names for s in steps]
    cap = ActivationCapture(pipe.transformer, names, steps, n_img, tokens=args.tokens, maps=not args.no_maps, rows=not args.no_rows)
    print(f"{len(names)} blocks x {len(steps)} steps = {len(keys)} block/steps"
          + (f"; every cell: {len(keys) * n_img * 18432 * 2 / 1e6:.0f} MB per reading" if args.all_cells else ""), flush=True)
    for d in ("end", "img"):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)
    shard = max([int(re.findall(r"\d+", os.path.basename(f))[0]) for f in glob.glob(os.path.join(args.out, "repro-*.parquet"))] + [-1]) + 1
    rows, rep, toks, points, ptoks = [], [], [], [], []
    for a in range(0, len(todo), args.bs):
        b = todo.iloc[a:a + args.bs]; imgs = [load_picture(p) for p in b["image"]]
        gens = [torch.Generator(device=gdev).manual_seed(int(s)) for s in b["seed"]]
        cap.reset(); cap.step = start - 1; ts = time.time()                # the first call of the pass is step `start`
        if args.all_cells:
            cap.begin_points(np.tile(np.arange(n_img), (len(b), 1)))
        with torch.inference_mode():
            ends, info = read_pictures(pipe, imgs, list(b["prompt"]), gens, start=start)
        if cap.step != STEPS - 1:
            raise RuntimeError(f"the pass ended at step {cap.step}, not {STEPS - 1}")
        dt = (time.time() - ts) / len(b)
        if a == 0:
            print(f"first batch ok: {dt:.1f} s a reading at bs={args.bs}, sigma at step {start} {info['sigma']:.6f}, timestep {info['timestep']:.3f}"
                  + (f", peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if torch.cuda.is_available() else ""), flush=True)
        rows += cap.flush(list(b["key"]))
        if args.all_cells:
            points += cap.flush_points(keys); ptoks += [np.arange(n_img)] * len(b)
        if args.tokens:
            toks += cap.flush_tokens(keys)
        for j, (k, img, end) in enumerate(zip(b["key"], imgs, ends)):
            end.save(os.path.join(args.out, "end", f"{k}.png"))            # the picture the pass ends on, at full size
            end.resize((SIZE // 2, SIZE // 2), Image.LANCZOS).save(os.path.join(args.out, "img", f"{k}.jpg"), quality=90)
            mad = float(np.abs(np.asarray(end, dtype=np.float32) - np.asarray(img, dtype=np.float32)).mean())
            r = b.iloc[j]
            rep.append(dict(tile_id=k, image=str(r["image"]), noise=str(r["noise"]), name=str(r["name"]), sample=int(r["sample"]),
                            seed=int(r["seed"]), prompt_chars=len(r["prompt"]), sigma=info["sigma"], timestep=info["timestep"], start=start,
                            end_mad=mad, seconds=round(dt, 2)))
        if len(rep) >= args.shard or a + args.bs >= len(todo):
            write_all(args.out, shard, rows, rep, toks, keys, points=points, point_tokens=ptoks)
            print(f"shard {shard}: {len(rep)} readings, {dt:.1f} s each, end MAD to the input median {pd.DataFrame(rep)['end_mad'].median():.2f} "
                  f"[{a + len(b)}/{len(todo)}, {(time.time() - t0) / 3600:.2f} h]", flush=True)
            rows, rep, toks, points, ptoks = [], [], [], [], []; shard += 1
    cap.close()


def selftest_image():
    """--image on a toy pipeline: FLUX.2's scheduler (its config), Flux2Pipeline's own code for the latent (_encode_vae_image,
    prepare_latents, packing, decoding), its image processor, a toy VAE (8 x 8 means; batch norm with a mean and a variance)
    and a toy transformer with FLUX.2's module names. Checks: the latent that enters the transformer at its first call equals
    (1 - sigma_7) * latent + sigma_7 * noise to the last bit, for own and fresh noise (seeds from derive_seed, noise drawn
    apart); the pass makes 7 calls with the timesteps 7 to 13 of the schedule and records them as steps 7 and 13; with sigma
    0 and a transformer that writes nothing the pass gives the picture back; with a transformer that knows the picture
    (v = noise - latent, the straight path of flow matching) the pass from step 7 ends on the picture; run_image writes the
    capture of every cell, the end pictures and resumes."""
    import tempfile, types
    import pandas as pd
    from PIL import Image
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.flux2.pipeline_flux2 import Flux2Pipeline, compute_empirical_mu
    from diffusers.pipelines.flux2.image_processor import Flux2ImageProcessor
    from diffusers.utils.torch_utils import randn_tensor
    SCHED = dict(base_image_seq_len=256, base_shift=0.5, invert_sigmas=False, max_image_seq_len=4096, max_shift=1.15, num_train_timesteps=1000,
                 shift=3.0, shift_terminal=None, stochastic_sampling=False, time_shift_type="exponential", use_beta_sigmas=False,
                 use_dynamic_shifting=True, use_exponential_sigmas=False, use_karras_sigmas=False)   # = the model's scheduler_config.json
    H, T_TXT, T_IMG = 24, 7, (SIZE // 16) ** 2

    class VAE(nn.Module):
        def __init__(self):
            super().__init__(); g = torch.Generator().manual_seed(5)
            self.bn = types.SimpleNamespace(running_mean=torch.randn(128, generator=g) * 0.1, running_var=torch.rand(128, generator=g) + 0.5)
            self.config = types.SimpleNamespace(batch_norm_eps=1e-4)
            self.dtype = torch.float32

        def encode(self, x):
            m = nn.functional.avg_pool2d(x, 8); z = torch.zeros(x.shape[0], 32, m.shape[2], m.shape[3], dtype=x.dtype); z[:, :3] = m
            return types.SimpleNamespace(latent_dist=types.SimpleNamespace(mode=lambda: z))

        def decode(self, z, return_dict=False):
            return (nn.functional.interpolate(z[:, :3], scale_factor=8, mode="nearest"),)

    class Act(nn.Module):
        def forward(self, x):
            return x

    class Blk(nn.Module):
        def __init__(self, single):
            super().__init__(); self.single = single
            if single:
                self.attn = nn.Module(); self.attn.mlp_act_fn = Act()
            else:
                self.ff = nn.Module(); self.ff.act_fn = Act()

        def forward(self, x, txt, k):
            a = x[..., :H] * (k + 1) + x[..., H:2 * H]
            if self.single:
                self.attn.mlp_act_fn(torch.cat([txt[..., :H], a], 1)); return a
            self.ff.act_fn(a); return txt, a

    class TR(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = nn.ModuleList(Blk(False) for _ in range(8)); self.single_transformer_blocks = nn.ModuleList(Blk(True) for _ in range(48))
            self.config = types.SimpleNamespace(in_channels=128); self.dtype = torch.float32; self.mode = "zero"; self.x0 = None; self.log = []

        def forward(self, hidden_states=None, timestep=None, guidance=None, encoder_hidden_states=None, txt_ids=None, img_ids=None,
                    joint_attention_kwargs=None, return_dict=False):
            self.log.append(dict(x=hidden_states.clone(), t=timestep.clone(), acts=[]))
            for k, b in enumerate(list(self.transformer_blocks) + list(self.single_transformer_blocks)):
                b(hidden_states, encoder_hidden_states, k)
            v = torch.zeros_like(hidden_states) if self.mode == "zero" else (hidden_states - self.x0) / timestep[:, None, None]
            return (v,)

    class Pipe:
        _encode_vae_image = Flux2Pipeline._encode_vae_image; prepare_latents = Flux2Pipeline.prepare_latents
        _patchify_latents = staticmethod(Flux2Pipeline._patchify_latents); _unpatchify_latents = staticmethod(Flux2Pipeline._unpatchify_latents)
        _pack_latents = staticmethod(Flux2Pipeline._pack_latents); _unpack_latents_with_ids = staticmethod(Flux2Pipeline._unpack_latents_with_ids)
        _prepare_latent_ids = staticmethod(Flux2Pipeline._prepare_latent_ids)

        def __init__(self):
            self.vae = VAE(); self.transformer = TR(); self.scheduler = FlowMatchEulerDiscreteScheduler(**SCHED)
            self.vae_scale_factor = 8; self.image_processor = Flux2ImageProcessor(vae_scale_factor=16); self._execution_device = torch.device("cpu")

        def encode_prompt(self, prompt, device=None, num_images_per_prompt=1, max_sequence_length=512, text_encoder_out_layers=(10, 20, 30)):
            g = torch.Generator().manual_seed(len(prompt[0])); e = torch.randn(len(prompt), T_TXT, 2 * H, generator=g)
            return e, Flux2Pipeline._prepare_text_ids(e)

    rng = np.random.RandomState(3); blocks = rng.randint(0, 256, (SIZE // 8, SIZE // 8, 3)).astype(np.uint8)
    pic = Image.fromarray(np.kron(blocks, np.ones((8, 8, 1), np.uint8)))      # constant in 8 x 8 cells: the toy VAE keeps it whole
    pipe = Pipe(); sch = FlowMatchEulerDiscreteScheduler(**SCHED)               # an independent schedule, set by hand
    sch.set_timesteps(sigmas=np.linspace(1.0, 1 / STEPS, STEPS), mu=compute_empirical_mu(T_IMG, STEPS)); s7 = float(sch.sigmas[IMAGE_STEP])
    assert 0 < s7 < 1 and len(sch.timesteps) == STEPS
    lat = pipe._encode_vae_image(pipe.image_processor.preprocess(pic, height=SIZE, width=SIZE), None)
    for noise_kind, seed in (("own", derive_seed("toy_prompt", 1)), ("fresh", derive_seed("image:toy_prompt", 1))):
        pipe.transformer.log = []; pipe.transformer.mode = "zero"
        cap = ActivationCapture(pipe.transformer, expand_blocks(pipe.transformer, "all"), [7, 13], T_IMG, tokens=True, maps=False, rows=False)
        cap.reset(); cap.step = IMAGE_STEP - 1
        with torch.inference_mode():
            ends, info = read_pictures(pipe, [pic], ["a prompt"], [torch.Generator().manual_seed(seed)])
        noise = randn_tensor(tuple(lat.shape), generator=[torch.Generator().manual_seed(seed)], dtype=torch.float32)
        want = Flux2Pipeline._pack_latents(((1.0 - s7) * lat.float() + s7 * noise.float()).to(torch.float32))
        L = pipe.transformer.log
        assert torch.equal(L[0]["x"], want), f"{noise_kind}: the first latent differs from the formula"
        assert len(L) == STEPS - IMAGE_STEP and cap.step == STEPS - 1 and info["sigma"] == s7
        assert torch.equal(torch.stack([c["t"][0] for c in L]), sch.timesteps[IMAGE_STEP:].to(torch.float32) / 1000), "the timesteps of the pass"
        toks = cap.flush_tokens([("single_transformer_blocks.2.attn.mlp_act_fn", 7), ("single_transformer_blocks.2.attn.mlp_act_fn", 13)])
        for ki, c in enumerate((L[0], L[-1])):                                    # recorded as 7 and 13: the first and the last call
            a = c["x"][0, :, :H] * 11 + c["x"][0, :, H:2 * H]
            assert np.array_equal(toks[0][0][ki], a.max(0).values.half().numpy()), "steps 7 and 13 are the first and the last call"
        cap.close()
    assert not torch.equal(want, Flux2Pipeline._pack_latents(lat)), "the noise did nothing"
    with torch.inference_mode():
        ends, info = read_pictures(pipe, [pic], ["a prompt"], [torch.Generator().manual_seed(1)], sigma=0.0)
    assert np.array_equal(np.asarray(ends[0]), np.asarray(pic)) and info["sigma"] == 0.0, "sigma 0: the picture does not come back"
    pipe.transformer.mode = "oracle"; pipe.transformer.x0 = Flux2Pipeline._pack_latents(lat.float())
    with torch.inference_mode():
        ends, info = read_pictures(pipe, [pic], ["a prompt"], [torch.Generator().manual_seed(2)])
    dif = np.abs(np.asarray(ends[0], dtype=int) - np.asarray(pic, dtype=int)).max()
    assert dif == 0, f"the straight path from step 7 ends {dif} levels off the picture"
    with tempfile.TemporaryDirectory() as d:                                      # run_image with the transformer that knows the picture
        f = os.path.join(d, "toy_picture.png"); pic.save(f)
        pd.DataFrame(dict(image=[f, f], prompt=["", "a prompt"], noise=["fresh", "own"], name=["toy", "toy_prompt"], sample=[0, 1])).to_csv(os.path.join(d, "t.csv"), index=False)
        a = types.SimpleNamespace(image=os.path.join(d, "t.csv"), image_prompt=None, image_noise="fresh", image_samples=1, image_name=None, image_step=IMAGE_STEP,
                                  blocks="single_transformer_blocks.2.attn.mlp_act_fn", steps="7,13", all_cells=True, tokens=True, no_maps=True, no_rows=True,
                                  out=os.path.join(d, "cap"), bs=1, shard=1, model=None)
        rt = image_rows(a)
        assert list(rt["key"]) == ["fresh-toy__0", "own-toy_prompt__1"] and list(rt["seed"]) == [derive_seed("image:toy", 0), derive_seed("toy_prompt", 1)]
        assert list(rt["prompt"]) == ["", "a prompt"]
        run_image(a, pipe)
        with np.load(os.path.join(d, "cap", "pts-00001.npz")) as z:
            assert z["act"].shape == (1, 2, T_IMG, H) and str(z["tile_id"][0]) == "own-toy_prompt__1" and list(z["keys"]) == [
                "single_transformer_blocks.2.attn.mlp_act_fn@7", "single_transformer_blocks.2.attn.mlp_act_fn@13"]
            assert (z["tokens"] == np.arange(T_IMG)).all()
        r = pd.concat([pd.read_parquet(x) for x in sorted(glob.glob(os.path.join(d, "cap", "repro-*.parquet")))])
        assert list(r["tile_id"]) == list(rt["key"]) and (r["start"] == IMAGE_STEP).all() and (r["end_mad"] == 0).all()
        assert os.path.exists(os.path.join(d, "cap", "end", "own-toy_prompt__1.png")) and os.path.exists(os.path.join(d, "cap", "tok-00000.npz"))
        n = len(pipe.transformer.log); run_image(a, pipe); assert len(pipe.transformer.log) == n, "a finished folder ran again"
        a2 = types.SimpleNamespace(**{**vars(a), "image_step": 6})
        try:
            run_image(a2, pipe); raise AssertionError("a folder of another reading was taken")
        except SystemExit:
            pass
        a3 = types.SimpleNamespace(**{**vars(a), "image": f, "image_noise": "own", "out": os.path.join(d, "cap3")})
        try:
            image_rows(a3); raise AssertionError("own noise for a picture not named <id>__<sample>")
        except SystemExit:
            pass
    print(f"selftest ok: --image: the first latent equals (1 - sigma_7) * latent + sigma_7 * noise to the last bit (own and fresh noise; "
          f"sigma_7 = {s7:.6f}); 7 calls, timesteps 7 to 13, recorded as steps 7 and 13; sigma 0 gives the picture back; the straight path "
          f"from step 7 ends on the picture; run_image writes every cell, the end pictures, and resumes")


def selftest():
    """the capture and the shard writer on a toy transformer with FLUX.2's module names: 8 double and 48 single
    blocks, 2,304 image tokens, 24 units; 2 tiles, 14 steps. Checks the order of `--blocks all`, the step
    count, max / min and their tokens against a direct computation, and the shard files with and without maps."""
    import tempfile
    import pandas as pd
    H, T_TXT, T_IMG = 24, 7, (SIZE // 16) ** 2

    class Act(nn.Module):
        def forward(self, x):
            return x

    class FF(nn.Module):
        def __init__(self):
            super().__init__(); self.act_fn = Act()

    class Attn(nn.Module):
        def __init__(self):
            super().__init__(); self.mlp_act_fn = Act()

    class Double(nn.Module):
        def __init__(self):
            super().__init__(); self.ff = FF()

        def forward(self, g, B, log, rlog):
            a = torch.randn(B, T_IMG, H, generator=g); log.append(a); self.ff.act_fn(a)
            h = torch.randn(B, T_IMG, 8, generator=g); rlog.append(h)
            return torch.randn(B, T_TXT, 8, generator=g), h

    class Single(nn.Module):
        def __init__(self):
            super().__init__(); self.attn = Attn()

        def forward(self, g, B, log, rlog):
            a = torch.randn(B, T_TXT + T_IMG, H, generator=g); log.append(a[:, -T_IMG:]); self.attn.mlp_act_fn(a)
            h = torch.randn(B, T_TXT + T_IMG, 8, generator=g); rlog.append(h[:, -T_IMG:])
            return h

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = nn.ModuleList(Double() for _ in range(8))
            self.single_transformer_blocks = nn.ModuleList(Single() for _ in range(48))
            self.log = []; self.rlog = []

        def forward(self, g, B):
            self.log.append([]); self.rlog.append([])
            for b in list(self.transformer_blocks) + list(self.single_transformer_blocks):
                b(g, B, self.log[-1], self.rlog[-1])

    tr = Toy(); names = expand_blocks(tr, "all")
    assert len(names) == 56 and names[0] == "transformer_blocks.0.ff.act_fn" and names[7] == "transformer_blocks.7.ff.act_fn" \
        and names[8] == "single_transformer_blocks.0.attn.mlp_act_fn" and names[-1] == "single_transformer_blocks.47.attn.mlp_act_fn", names
    assert expand_blocks(tr, BLOCKS) == BLOCKS.split(",")
    steps = [7, 13]; keys = [(n, s) for n in names for s in steps]; B = 2
    for maps in (False, True):
        cap = ActivationCapture(tr, names, steps, T_IMG, tokens=True, maps=maps, rows=maps)
        g = torch.Generator().manual_seed(1); tr.log = []; cap.reset()
        for _ in range(STEPS):
            tr(g, B)
        assert cap.step == STEPS - 1
        toks = cap.flush_tokens(keys); rows = cap.flush(["t0", "t1"])
        assert len(toks) == B and toks[0][0].shape == (len(keys), H) and toks[0][1].dtype == np.uint16
        assert (len(toks[0]) == 5 and toks[0][4].shape == (len(keys), H, 144)) if maps else len(toks[0]) == 4
        assert (len(rows) == len(keys) * B) if maps else rows == []
        for ki, (n, s) in enumerate(keys):                       # against the activations the toy logged
            a = tr.log[s][names.index(n)]
            for j in range(B):
                assert np.array_equal(toks[j][0][ki], a[j].max(0).values.half().numpy())
                assert np.array_equal(toks[j][1][ki], a[j].max(0).indices.numpy().astype(np.uint16))
                assert np.array_equal(toks[j][2][ki], a[j].min(0).values.half().numpy())
                assert np.array_equal(toks[j][3][ki], a[j].min(0).indices.numpy().astype(np.uint16))
        with tempfile.TemporaryDirectory() as d:
            write_all(d, 0, rows, [dict(tile_id="t0", residual_cos=1.0, image_mad=np.nan, seconds=1.0),
                                   dict(tile_id="t1", residual_cos=1.0, image_mad=np.nan, seconds=1.0)], toks, keys)
            with np.load(os.path.join(d, "tok-00000.npz")) as z:
                assert z["vmax"].shape == (B, len(keys), H) and z["amax"].dtype == np.uint16 and len(z["keys"]) == len(keys)
                assert str(z["keys"][0]) == "transformer_blocks.0.ff.act_fn@7" and str(z["keys"][-1]) == "single_transformer_blocks.47.attn.mlp_act_fn@13"
            assert os.path.exists(os.path.join(d, "maps-00000.npy")) == maps and os.path.exists(os.path.join(d, "rows-00000.parquet")) == maps
            assert len(pd.read_parquet(os.path.join(d, "repro-00000.parquet"))) == B
        cap.close()
    # per-token sizes (--norms)
    cap = ActivationCapture(tr, names, steps, T_IMG, tokens=True, maps=False, rows=False, norms=True)
    g = torch.Generator().manual_seed(2); tr.log = []; tr.rlog = []; cap.reset()
    for _ in range(STEPS):
        tr(g, B)
    toks = cap.flush_tokens(keys); nrm = cap.flush_norms(keys)
    assert len(nrm) == B and nrm[0][0].shape == (len(keys), T_IMG) and nrm[0][3].shape == (len(keys), T_IMG) and nrm[0][5].shape == (len(keys), H)
    for ki, (n, s) in enumerate(keys):
        a = tr.log[s][names.index(n)].float(); h = tr.rlog[s][names.index(n)]
        for j in range(B):
            nn_ = a[j].norm(dim=1)
            assert np.allclose(nrm[j][0][ki], nn_.numpy(), rtol=1e-5) and np.allclose(nrm[j][1][ki], a[j].mean(1).numpy(), atol=1e-6)
            assert np.allclose(nrm[j][2][ki], (a[j] > 0).float().mean(1).numpy()) and np.allclose(nrm[j][3][ki], h[j].norm(dim=1).numpy(), rtol=1e-5)
            vn, an = (a[j] / nn_[:, None]).max(0)
            assert np.array_equal(nrm[j][5][ki], an.numpy().astype(np.uint16)) and np.array_equal(nrm[j][4][ki], vn.half().numpy())
            assert np.array_equal(toks[j][1][ki], a[j].max(0).indices.numpy().astype(np.uint16))       # the plain capture is unchanged beside it
    with tempfile.TemporaryDirectory() as d:
        write_all(d, 0, [], [dict(tile_id="t0", residual_cos=1.0, image_mad=np.nan, seconds=1.0),
                             dict(tile_id="t1", residual_cos=1.0, image_mad=np.nan, seconds=1.0)], toks, keys, nrm)
        with np.load(os.path.join(d, "norm-00000.npz")) as z:
            assert z["anorm"].shape == (B, len(keys), T_IMG) and z["rnorm"].shape == (B, len(keys), T_IMG) and z["amax_n"].shape == (B, len(keys), H)
            assert z["amax_n"].dtype == np.uint16 and z["anorm"].dtype == np.float32 and len(z["tile_id"]) == B
    cap.close()
    # the whole activation at listed tokens (--points), beside the plain capture
    names3 = names[8:11]; keys3 = [(n, s_) for n in names3 for s_ in steps]; cap = ActivationCapture(tr, names3, steps, T_IMG, tokens=True, maps=False, rows=False)
    g = torch.Generator().manual_seed(4); tr.log = []; tr.rlog = []; cap.reset()
    ptok = np.array([[5, 2303, 100, 100, -1], [0, 47, 48, 1151, 2000]]); cap.begin_points(ptok)
    for _ in range(STEPS):
        tr(g, B)
    toks = cap.flush_tokens(keys3); pa = cap.flush_points(keys3)
    assert len(pa) == B and pa[0].shape == (len(keys3), 5, H) and pa[0].dtype == np.float16
    for ki, (n, s_) in enumerate(keys3):
        a = tr.log[s_][names.index(n)]
        for j in range(B):
            for p_, t_ in enumerate(ptok[j]):
                assert np.array_equal(pa[j][ki, p_], a[j, max(int(t_), 0)].half().numpy()), (n, s_, j, p_)
            assert np.array_equal(toks[j][0][ki], a[j].max(0).values.half().numpy())                  # the plain capture is unchanged beside it
            for u_ in range(H):                                                                        # a unit's strongest token, when listed, holds its maximum
                if int(toks[j][1][ki][u_]) in ptok[j]:
                    assert pa[j][ki, list(ptok[j]).index(int(toks[j][1][ki][u_])), u_] == toks[j][0][ki][u_]
    try:
        cap.begin_points(np.array([[T_IMG]])); raise AssertionError("a token beyond the image was taken")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as d:
        write_all(d, 0, [], [dict(tile_id="t0", residual_cos=1.0, image_mad=np.nan, seconds=1.0), dict(tile_id="t1", residual_cos=1.0, image_mad=np.nan, seconds=1.0)],
                  toks, keys3, points=pa, point_tokens=list(ptok))
        with np.load(os.path.join(d, "pts-00000.npz")) as z:
            assert z["act"].shape == (B, len(keys3), 5, H) and z["act"].dtype == np.float16 and np.array_equal(z["tokens"], ptok) and len(z["keys"]) == len(keys3)
    cap.reset(); assert cap.pts is None and cap.pt == {}
    cap.close()
    print(f"selftest ok: the whole activation at listed tokens (--points) equals the toy's, the plain capture is unchanged beside it; "
          f"real size {18432 * 2 / 1e3:.1f} kB per token and block/step")
    print(f"selftest ok: per-token sizes (--norms) equal a direct computation; real size "
          f"{len(keys) * (T_IMG * 16 + 18432 * 4) / 1e6:.1f} MB per tile for all blocks at two steps")
    print(f"selftest ok: {len(names)} blocks in pass order, {len(keys)} block/steps, max/min/tokens equal a direct computation, "
          f"shards with and without maps; real size {len(keys) * 18432 * 8 / 1e6:.1f} MB per tile without maps")


def selftest_prompts():
    """--prompts: the table is read as written, seeds are checked against derive_seed, --first cuts it."""
    import tempfile, types
    import pandas as pd
    d = tempfile.mkdtemp(); rows = [(f"reuse_v1-{i:04d}__0", f"prompt {i}", derive_seed(f"reuse_v1-{i:04d}", 0)) for i in range(5)]
    pd.DataFrame(rows, columns=["tile_id", "prompt", "seed"]).to_parquet(os.path.join(d, "p.parquet"))
    t = load_tiles(types.SimpleNamespace(prompts=os.path.join(d, "p.parquet"), first=0))
    assert list(t["tile_id"]) == [r[0] for r in rows] and list(t["prompt"]) == [r[1] for r in rows] and list(t["seed"]) == [r[2] for r in rows]
    assert len(load_tiles(types.SimpleNamespace(prompts=os.path.join(d, "p.parquet"), first=2))) == 2
    pd.DataFrame([(rows[0][0], "x", rows[0][2] + 1)], columns=["tile_id", "prompt", "seed"]).to_csv(os.path.join(d, "bad.csv"), index=False)
    try:
        load_tiles(types.SimpleNamespace(prompts=os.path.join(d, "bad.csv"), first=0)); raise AssertionError("a wrong seed was taken")
    except SystemExit:
        pass
    # --prompts with --points: only the tiles of the points file run; a tile of the file not in the table stops
    np.savez(os.path.join(d, "pt.npz"), tile_id=np.array([rows[1][0], rows[3][0]]), tokens=np.zeros((2, 3), np.int32))
    tp = load_tiles(types.SimpleNamespace(prompts=os.path.join(d, "p.parquet"), first=0, points=os.path.join(d, "pt.npz")))
    assert list(tp["tile_id"]) == [rows[1][0], rows[3][0]], list(tp["tile_id"])
    np.savez(os.path.join(d, "pt_bad.npz"), tile_id=np.array(["nowhere__0"]), tokens=np.zeros((1, 3), np.int32))
    try:
        load_tiles(types.SimpleNamespace(prompts=os.path.join(d, "p.parquet"), first=0, points=os.path.join(d, "pt_bad.npz"))); raise AssertionError("a tile not in the table was taken")
    except SystemExit:
        pass
    # the folder is bound to its table; --jpg768 writes img768/<tile>.jpg at 768 px and no png/
    from PIL import Image
    o = os.path.join(d, "cap"); os.makedirs(o)
    m = bind_prompts(o, os.path.join(d, "p.parquet"), 5); assert m["rows"] == 5 and m["file"] == "p.parquet"
    assert bind_prompts(o, os.path.join(d, "p.parquet"), 5) == m                      # the same table again: fine
    for call in (lambda: bind_prompts(o, os.path.join(d, "bad.csv"), 1), lambda: bind_prompts(o, None, 0)):
        try:
            call(); raise AssertionError("a folder bound to one table took another, or a run without --prompts")
        except SystemExit:
            pass
    o2 = os.path.join(d, "cap2"); os.makedirs(o2); open(os.path.join(o2, "repro-00000.parquet"), "w").close()
    try:
        bind_prompts(o2, os.path.join(d, "p.parquet"), 5); raise AssertionError("prompts went into a capture of the archive")
    except SystemExit:
        pass
    os.makedirs(os.path.join(o, "img768")); rgb = (np.arange(768 * 768 * 3) % 251).astype(np.uint8).reshape(768, 768, 3)
    save_full(Image.fromarray(rgb), o, rows[0][0], jpg768=True, png=False)
    with Image.open(os.path.join(o, "img768", f"{rows[0][0]}.jpg")) as im:
        assert im.size == (768, 768) and im.format == "JPEG"
    assert not os.path.exists(os.path.join(o, "png"))
    print("selftest ok: --prompts reads tile_id, prompt and seed as written, refuses a seed that is not derive_seed, --first cuts the table; "
          "the folder is bound to its table (prompts.json) and refuses another; --jpg768 writes 768 px jpgs and no png/")


def selftest_edit():
    """--edit on a toy pass whose single blocks are called as FLUX.2's are (keywords, text + image tokens in one
    tensor, one tensor back): `none` leaves the pass bit for bit, the chosen tokens are the K smallest after single
    block 2, `mean2` and `mlp0` equal a pass computed by hand, `random` never takes a small token, and a capture
    registered after the edit sees the edited activation."""
    import tempfile
    D, H, T_TXT, n, K, S = 16, 24, 5, 64, 6, 3
    torch.manual_seed(0)

    class Act(nn.Module):
        def forward(self, x):
            return x * torch.sigmoid(x)

    class Attn(nn.Module):
        def __init__(self):
            super().__init__(); self.mlp_act_fn = Act(); self.inp = nn.Linear(D, H, bias=False); self.out = nn.Linear(H, D, bias=False)

        def forward(self, x):
            return self.out(self.mlp_act_fn(self.inp(x)))

    class Single(nn.Module):
        def __init__(self, common=0.0):
            super().__init__(); self.attn = Attn(); self.common = common; self.c = nn.Parameter(torch.randn(D), requires_grad=False)

        def forward(self, hidden_states=None, encoder_hidden_states=None, temb_mod_params=None, image_rotary_emb=None,
                    joint_attention_kwargs=None):
            x = hidden_states
            y = x + self.attn(x / x.norm(dim=-1, keepdim=True))
            if self.common:                                   # a common vector, more of it on some tokens than on others
                y = y + self.common * (1.5 + torch.tanh(x[..., :1])) * self.c
            return y

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = nn.ModuleList(nn.Identity() for _ in range(8))
            self.single_transformer_blocks = nn.ModuleList(Single(4.0 if i == 2 else -3.0 if i == 10 else 0.0) for i in range(12))
            self.single_transformer_blocks[10].c.data = self.single_transformer_blocks[2].c.data.clone()     # block 10 takes back block 2's vector

        def forward(self, x):
            for b in self.single_transformer_blocks:
                x = b(hidden_states=x, encoder_hidden_states=None, temb_mod_params=None, image_rotary_emb=None, joint_attention_kwargs=None)
            return x

    def by_hand(tr, x, how, sel_of):
        """the same pass without hooks; sel_of(output of block 2) -> (B, K) tokens"""
        sel = None; rows = torch.arange(x.shape[0])[:, None]
        for i, b in enumerate(tr.single_transformer_blocks):
            a = b.attn.mlp_act_fn(b.attn.inp(x / x.norm(dim=-1, keepdim=True)))
            if how == "mlp0" and 3 <= i <= 9:
                a = a.clone(); a[rows, T_TXT + sel] = 0
            y = x + b.attn.out(a)
            if b.common:
                y = y + b.common * (1.5 + torch.tanh(x[..., :1])) * b.c
            if i == 2:
                sel = sel_of(y)
                if how == "mean2":
                    m = (y - x)[:, -n:].mean(1)
                    y = y.clone(); y[rows, T_TXT + sel] = x[:, -n:][rows, sel] + m[:, None]
            x = y
        return x

    tr = Toy().eval(); B = 2
    xs = [torch.randn(B, T_TXT + n, D) for _ in range(S)]
    smallest = lambda y: y[:, -n:].norm(dim=2).topk(K, dim=1, largest=False).indices
    with torch.inference_mode():
        plain = [tr(x) for x in xs]
        for how in ("none", "mean2", "mlp0"):
            ed = TokenEdit(tr, how, "small", K, n, S); ed.begin([11, 12])
            got = [tr(x) for x in xs]; fl = ed.flush(); ed.close()
            for s in range(S):
                want = by_hand(tr, xs[s], how, smallest)
                assert torch.equal(got[s], plain[s]) if how == "none" else torch.allclose(got[s], want, atol=1e-5), (how, s)
                assert how == "none" or not torch.allclose(got[s], plain[s], atol=1e-3), (how, s)
                y2 = by_hand(Toy_upto(tr, 3), xs[s], "none", smallest)
                for j in range(B):
                    assert np.array_equal(fl[j][0][s], smallest(y2)[j].numpy().astype(np.uint16)), (how, s, j)
                    assert np.isclose(fl[j][1][s][1], y2[j, -n:].norm(dim=1).median().item(), rtol=1e-5)
                    assert np.isclose(fl[j][1][s][0], xs_at(tr, xs[s], 2)[j, -n:].norm(dim=1).median().item(), rtol=1e-5)
            assert fl[0][0].shape == (S, K) and fl[0][1].shape == (S, len(EDIT_STATS)) and fl[0][0].dtype == np.uint16
            assert (fl[0][1][:, 5] > 0.5).all() and (fl[0][1][:, 8] < -0.5).all(), fl[0][1]      # block 2 writes one vector, block 10 takes it back
        # the control: K other tokens, the same for the same seed, others at the next step
        ed = TokenEdit(tr, "mean2", "random", K, n, S); ed.begin([11, 12]); [tr(x) for x in xs]; f1 = ed.flush()
        ed.begin([11, 12]); got = [tr(x) for x in xs]; f2 = ed.flush(); ed.close()
        for s in range(S):
            y2 = by_hand(Toy_upto(tr, 3), xs[s], "none", smallest)
            for j in range(B):
                assert len(set(f1[j][0][s])) == K and not set(f1[j][0][s]) & set(smallest(y2)[j].numpy()) and np.array_equal(f1[j][0][s], f2[j][0][s])
            fixed = torch.from_numpy(np.stack([f1[j][0][s] for j in range(B)]).astype(np.int64))
            assert torch.allclose(got[s], by_hand(tr, xs[s], "mean2", lambda y: fixed), atol=1e-5)
        assert not np.array_equal(f1[0][0][0], f1[0][0][1]) and not np.array_equal(f1[0][0][0], f1[1][0][0])
        # held: K tokens per tile, the same at every step and for the same seed; the pass equals one computed by hand
        ed = TokenEdit(tr, "mlp0", "held", K, n, S); ed.begin([11, 12]); got = [tr(x) for x in xs]; h1 = ed.flush()
        ed.begin([11, 12]); [tr(x) for x in xs]; h2 = ed.flush(); ed.close()
        for j in range(B):
            assert len(set(h1[j][0][0])) == K and all(np.array_equal(h1[j][0][s], h1[j][0][0]) for s in range(S)) and np.array_equal(h1[j][0], h2[j][0])
        assert not np.array_equal(h1[0][0][0], h1[1][0][0])
        for s in range(S):
            fixed = torch.from_numpy(np.stack([h1[j][0][s] for j in range(B)]).astype(np.int64))
            assert torch.allclose(got[s], by_hand(tr, xs[s], "mlp0", lambda y: fixed), atol=1e-5) and not torch.allclose(got[s], plain[s], atol=1e-3)
        # moved: the tokens the small arm chose, step by step, shifted on the 8 x 8 grid; nothing else changes
        ed = TokenEdit(tr, "none", "small", K, n, S); ed.begin([11, 12]); [tr(x) for x in xs]; src = ed.flush(); ed.close()
        sched = {"t0": src[0][0], "t1": src[1][0]}
        ed = TokenEdit(tr, "mlp0", "moved", K, n, S, sched); ed.begin([11, 12], ["t0", "t1"]); got = [tr(x) for x in xs]; m1 = ed.flush(); ed.close()
        for j, t in enumerate(("t0", "t1")):
            want, (dy, dx), ov = move_schedule(sched[t], [11, 12][j], n)
            assert np.array_equal(m1[j][0], want.astype(np.uint16)) and (dy, dx) != (0, 0)
            r0, c0 = np.divmod(sched[t].astype(int), 8); r1, c1 = np.divmod(m1[j][0].astype(int), 8)
            assert ((r1 - r0) % 8 == dy).all() and ((c1 - c0) % 8 == dx).all()                 # one shift for the whole pattern
            u0, u1 = set(np.unique(sched[t])), set(np.unique(m1[j][0])); assert len(u0) == len(u1) and len(u0 & u1) == ov
            brute = min(len(u0 & {((q // 8 + a) % 8) * 8 + (q % 8 + b) % 8 for q in u0}) for a in range(8) for b in range(8) if (a, b) != (0, 0))
            assert ov == brute, (ov, brute)                                                     # no shift meets the pattern less
        for s in range(S):
            fixed = torch.from_numpy(np.stack([m1[j][0][s] for j in range(B)]).astype(np.int64))
            assert torch.allclose(got[s], by_hand(tr, xs[s], "mlp0", lambda y: fixed), atol=1e-5)
        try:
            ed = TokenEdit(tr, "mlp0", "moved", K, n, S, sched); ed.begin([11], ["t9"]); raise AssertionError("a tile without tokens must stop the run")
        except RuntimeError:
            ed.close()
        # the two new statistics: the write of block 2 against the token's own state, all tokens and the chosen ones
        for j in range(B):
            for s in range(S):
                a = xs_at(tr, xs[s], 2)[j, -n:]; d = by_hand(Toy_upto(tr, 3), xs[s], "none", smallest)[j, -n:] - a
                c = torch.nn.functional.cosine_similarity(a, d, dim=1)
                assert np.isclose(src[j][1][s][10], c.median().item(), atol=1e-5) and np.isclose(src[j][1][s][11], c[src[j][0][s].astype(int)].median().item(), atol=1e-5)
        # a capture registered after the edit sees the edited activation
        names = [f"single_transformer_blocks.{i}.attn.mlp_act_fn" for i in (2, 3, 9, 10)]; keys = [(nm, 1) for nm in names]
        ed = TokenEdit(tr, "mlp0", "small", K, n, S)
        cap = ActivationCapture(tr, names, [1], n, tokens=True, maps=False, rows=False, norms=True)
        ed.begin([11, 12]); cap.reset(); [tr(x) for x in xs]
        fl = ed.flush(); toks = cap.flush_tokens(keys); nrm = cap.flush_norms(keys)
        for j in range(B):
            sel = fl[j][0][1].astype(int)
            assert (nrm[j][0][1][sel] == 0).all() and (nrm[j][0][2][sel] == 0).all() and (nrm[j][0][0][sel] > 0).all() and (nrm[j][0][3][sel] > 0).all()
        with tempfile.TemporaryDirectory() as d:
            write_all(d, 0, [], [dict(tile_id="t0"), dict(tile_id="t1")], toks, keys, nrm, fl, dict(how="mlp0", where="small", k=K))
            with np.load(os.path.join(d, "edit-00000.npz")) as z:
                assert z["tokens"].shape == (B, S, K) and z["stats"].shape == (B, S, len(EDIT_STATS)) and str(z["how"]) == "mlp0" and int(z["k"]) == K
        cap.close(); ed.close()
    print("selftest ok: --edit none leaves the pass bit for bit; mean2 and mlp0 equal a pass computed by hand; the tokens are the "
          "K smallest after single block 2, or K others for the control; held tokens stay over the steps; moved tokens are another "
          "arm's pattern under one shift that meets it least; the capture sees the edited pass")


def selftest_ablate():
    """--ablate on a toy pass whose single blocks are called as FLUX.2's are (text + image tokens in one tensor, text first):
    each of the three edits equals a pass computed by hand, picture by picture and step by step; an empty list, and `dir`
    and `rdir` with u = 0, leave the pass bit for bit (float32 and bfloat16); the edit touches no text token and no block
    but single 2 (blocks 0 and 1 and the text tokens of block 2 bit for bit; the later blocks as by hand); the dose, the
    coefficient and the mean are what they say; a capture registered after it sees the edited pass (a listed unit has one
    value at every image token, the part along u one value); the arms, the keys and the folder's binding."""
    import copy, tempfile
    D, H, T_TXT, n, S, B = 16, 24, 5, 64, 3, 2
    torch.manual_seed(1); silu = lambda t: t * torch.sigmoid(t)
    MOD = "single_transformer_blocks.2.attn.mlp_act_fn"

    class Act(nn.Module):
        def forward(self, x):
            return silu(x)

    class Attn(nn.Module):
        def __init__(self):
            super().__init__(); self.mlp_act_fn = Act(); self.inp = nn.Linear(D, H, bias=False); self.out = nn.Linear(H, D, bias=False)

        def forward(self, x):
            return self.out(self.mlp_act_fn(self.inp(x)))

    class Single(nn.Module):
        def __init__(self):
            super().__init__(); self.attn = Attn()

        def forward(self, hidden_states=None, encoder_hidden_states=None, temb_mod_params=None, image_rotary_emb=None, joint_attention_kwargs=None):
            x = hidden_states
            return x + self.attn(x / x.norm(dim=-1, keepdim=True))

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = nn.ModuleList(nn.Identity() for _ in range(8))
            self.single_transformer_blocks = nn.ModuleList(Single() for _ in range(6))

        def forward(self, x):
            for b in self.single_transformer_blocks:
                x = b(hidden_states=x, encoder_hidden_states=None)
            return x

    def edit_by_hand(a, how, units=None, u=None, r=None):
        X = a[:, -n:].float(); m = X.mean(1, keepdim=True); Y = X.clone()
        if how == "units":
            idx = torch.as_tensor(units, dtype=torch.long); Y[:, :, idx] = m[:, :, idx]
        elif how in ("dir", "rdir"):
            c = (X - m) @ torch.as_tensor(u); Y = X - c[..., None] * torch.as_tensor(u if how == "dir" else r)
        o = a.clone(); o[:, -n:] = Y.to(a.dtype); return o

    def by_hand(tr, x, fn=None):
        """the pass without hooks, fn applied to block 2's SwiGLU output; and every block's SwiGLU output"""
        acts = []
        for i, b in enumerate(tr.single_transformer_blocks):
            a = silu(b.attn.inp(x / x.norm(dim=-1, keepdim=True)))
            if i == 2 and fn is not None:
                a = fn(a)
            acts.append(a); x = x + b.attn.out(a)
        return x, acts

    def recorder(tr):
        rec = []; hs = [b.attn.mlp_act_fn.register_forward_hook(lambda m_, i_, o_: rec.append(o_.detach().clone())) for b in tr.single_transformer_blocks]
        return rec, hs

    tr = Toy().eval(); nb = len(tr.single_transformer_blocks)
    xs = [torch.randn(B, T_TXT + n, D) * (1 + s) for s in range(S)]
    units = [3, 7, 11, 20]; g = torch.Generator().manual_seed(5)
    u = torch.randn(H, generator=g); u = (u / u.norm()).numpy(); r = torch.randn(H, generator=g); r = (r / r.norm()).numpy()
    with torch.inference_mode():
        plain = [by_hand(tr, x) for x in xs]
        assert all(torch.equal(tr(x), p[0]) for x, p in zip(xs, plain))
        for how, kw in (("units", dict(units=units)), ("dir", dict(u=u)), ("rdir", dict(u=u, r=r))):
            ab = Ablate(tr, how, n, S, module=MOD, **kw); assert len(ab.handles) == 2         # the transformer's step counter and one module
            rec, hs = recorder(tr)
            cap = ActivationCapture(tr, [MOD], [1], n, tokens=True, maps=False, rows=False); cap.reset(); cap.begin_points(np.tile(np.arange(n), (B, 1)))
            ab.begin(); got = [tr(x) for x in xs]; fl = ab.flush(); pa = cap.flush_points([(MOD, 1)]); cap.close(); ab.close(); [h.remove() for h in hs]
            assert len(rec) == S * nb and len(fl) == B and fl[0][0].shape == (S, n) and fl[0][0].dtype == np.float16 and fl[0][3].shape == (S, H)
            for s in range(S):
                want, wacts = by_hand(tr, xs[s], lambda a: edit_by_hand(a, how, **kw)); pacts = plain[s][1]; racts = rec[s * nb:(s + 1) * nb]
                assert torch.allclose(got[s], want, atol=1e-5) and not torch.allclose(got[s], plain[s][0], atol=1e-3), (how, s)
                assert torch.equal(racts[0], pacts[0]) and torch.equal(racts[1], pacts[1]), (how, s, "a block before single 2 changed")
                assert torch.equal(racts[2][:, :T_TXT], pacts[2][:, :T_TXT]), (how, s, "a text token of single 2 changed")
                assert not torch.allclose(racts[2][:, -n:], pacts[2][:, -n:], atol=1e-4), (how, s, "the image tokens of single 2 did not change")
                assert all(torch.allclose(racts[i], wacts[i], atol=1e-5) for i in range(2, nb)), (how, s)
                X = pacts[2][:, -n:].float(); m = X.mean(1)
                for j in range(B):
                    d_want = (wacts[2][j, -n:] - pacts[2][j, -n:]).norm(dim=1).numpy()
                    assert np.allclose(fl[j][0][s], d_want, rtol=2e-3, atol=1e-4) and np.allclose(fl[j][1][s], d_want, rtol=2e-3, atol=1e-4), (how, s, j)
                    assert np.allclose(fl[j][3][s], m[j].numpy(), atol=1e-6), (how, s, j)
                    if how == "units":
                        assert fl[j][2] is None and np.allclose(fl[j][0][s], (X[j] - m[j])[:, units].norm(dim=1).numpy(), rtol=2e-3, atol=1e-4)
                    else:
                        c = ((X[j] - m[j]) @ torch.as_tensor(u)).numpy()
                        assert np.allclose(fl[j][2][s], c, atol=1e-5) and np.allclose(fl[j][0][s], np.abs(c).astype(np.float16), rtol=1e-3, atol=1e-4), (how, s, j)
            for j in range(B):                                    # the capture registered after the edit sees it (step 1)
                ys = pa[j][0].astype(np.float32); xp = plain[1][1][2][j, -n:].numpy(); sd0 = (xp @ u).std()   # (n, H) at every image token
                assert sd0 > 0
                if how == "units":
                    assert (ys[:, units] == ys[:1, units]).all() and np.allclose(ys[0, units], fl[j][3][1][units], atol=1e-3)
                    assert ys[:, [k for k in range(H) if k not in units]].std(0).min() > 1e-3
                elif how == "dir":
                    assert (ys @ u).std() < 0.01 * sd0, ((ys @ u).std(), sd0)
                else:                                             # rdir: each token moved by -c along r, nothing else
                    dlt = ys - xp; along = dlt @ r
                    assert np.allclose(along, -fl[j][2][1], atol=2e-3) and np.abs(dlt - along[:, None] * r[None]).max() < 2e-3
                    assert (ys @ u).std() > 0.3 * sd0
        # an empty list, and u = 0, leave the pass bit for bit, in float32 and in bfloat16; 'none' too; a real edit keeps the dtype
        for dt in (torch.float32, torch.bfloat16):
            trd = copy.deepcopy(tr).to(dt); xd = [x.to(dt) for x in xs]; pd_ = [trd(x) for x in xd]
            for how, kw in (("none", {}), ("units", dict(units=[])), ("dir", dict(u=np.zeros(H, np.float32))), ("rdir", dict(u=np.zeros(H, np.float32), r=r))):
                ab = Ablate(trd, how, n, S, module=MOD, **kw); ab.begin(); got = [trd(x) for x in xd]; fl = ab.flush(); ab.close()
                assert all(torch.equal(a_, b_) for a_, b_ in zip(got, pd_)), (str(dt), how, "not bit for bit")
                assert all((f[0] == 0).all() and (f[1] == 0).all() for f in fl), (str(dt), how)
            ab = Ablate(trd, "units", n, S, module=MOD, units=units); rec, hs = recorder(trd); ab.begin(); got = [trd(x) for x in xd]; fl = ab.flush(); ab.close(); [h.remove() for h in hs]
            assert got[0].dtype == dt and rec[2].dtype == dt and not torch.equal(got[0], pd_[0])
            if dt == torch.bfloat16:                              # the cast: dose_cast is the dose up to bfloat16's rounding of m[S]
                assert np.allclose(fl[0][1].astype(np.float32), fl[0][0].astype(np.float32), rtol=0.05, atol=0.02)
        # refusals
        for call in (lambda: Ablate(tr, "units", n, S, units=[1, 1], module=MOD), lambda: Ablate(tr, "dir", n, S, u=u, module="single_transformer_blocks.9.attn.mlp_act_fn")):
            try:
                call(); raise AssertionError("a list with an index twice, or a module that is not there, was taken")
            except ValueError:
                pass
        ab = Ablate(tr, "dir", n, S, u=np.ones(H + 1, np.float32) / np.sqrt(H + 1), module=MOD); ab.begin()
        try:
            tr(xs[0]); raise AssertionError("a vector of the wrong size was taken")
        except RuntimeError:
            ab.close()
        ab = Ablate(tr, "units", n, S, units=units, module=MOD); ab.begin(); tr(xs[0])
        try:
            ab.flush(); raise AssertionError("a pass of 1 step was flushed as 3")
        except RuntimeError:
            ab.close()
    # the shard file, the keys, the arms and the binding of a folder
    with tempfile.TemporaryDirectory() as d:
        ab = Ablate(tr, "rdir", n, S, u=u, r=r, module=MOD); ab.begin()
        with torch.inference_mode():
            [tr(x) for x in xs]
        fl = ab.flush(); ab.close()
        write_all(d, 0, [], [dict(tile_id="t0"), dict(tile_id="t1")], [], [], ablates=fl, ablate_meta=dict(arm="rdir_0", how="rdir", module=MOD, key="direction", rkey="rdir[0]", u_md5="x"))
        with np.load(os.path.join(d, "abl-00000.npz")) as z:
            assert z["dose"].shape == (B, S, n) and z["dose"].dtype == np.float16 and z["coef"].shape == (B, S, n) and z["coef"].dtype == np.float32
            assert z["mean"].shape == (B, S, H) and str(z["arm"]) == "rdir_0" and str(z["rkey"]) == "rdir[0]" and "u_md5" not in z.files and list(z["tile_id"]) == ["t0", "t1"]
        f = os.path.join(d, "u.npz"); np.savez(f, n38=np.array([1, 2, 3]), r38=np.array([[4, 5, 6], [7, 8, 9]]), direction=u, rdir=np.stack([r, -r]),
                                                bad=np.array([1, 1]), half=u * 0.5)
        sp, mt = ablate_spec("units", f, "r38[1]", arm="r38_1"); assert list(sp["units"]) == [7, 8, 9] and mt["units"] == [7, 8, 9] and mt["arm"] == "r38_1"
        sp, mt = ablate_spec("rdir", f, "direction", "rdir[1]"); assert np.array_equal(sp["r"], -r) and np.array_equal(sp["u"], u) and mt["rkey"] == "rdir[1]"
        assert ablate_spec("dir", f, "direction")[0]["u"].dtype == np.float32 and ablate_spec("none", None)[0] == dict(how="none")
        for bad in (("units", f, "bad"), ("dir", f, "half"), ("units", f, "nothere"), ("rdir", f, "direction", None), ("dir", f, "direction", "rdir[0]"),
                    ("none", None, "n38"), ("units", f, "r38[5]")):
            try:
                ablate_spec(*bad); raise AssertionError(f"ablate_spec took {bad}")
            except SystemExit:
                pass
        arms = parse_arms("none=none,n38=units:n38,r38_1=units:r38[1],dir=dir:direction,rdir_0=rdir:direction:rdir[0]")
        assert arms[2] == ("r38_1", "units", "r38[1]", None) and arms[4] == ("rdir_0", "rdir", "direction", "rdir[0]") and arms[0] == ("none", "none", None, None)
        for bad in ("x=foo", "a=none,a=none", "x=units:a:b:c"):
            try:
                parse_arms(bad); raise AssertionError(f"parse_arms took {bad}")
            except SystemExit:
                pass
        o = os.path.join(d, "arm"); os.makedirs(o); bind_ablate(o, mt); bind_ablate(o, mt)
        for call in (lambda: bind_ablate(o, dict(mt, rkey="rdir[0]")), lambda: bind_ablate(o, None)):
            try:
                call(); raise AssertionError("a folder of one arm took another arm, or a run without --ablate")
            except SystemExit:
                pass
        o2 = os.path.join(d, "plain"); os.makedirs(o2); open(os.path.join(o2, "repro-00000.parquet"), "w").close(); bind_ablate(o2, None)
        try:
            bind_ablate(o2, mt); raise AssertionError("an arm went into a plain capture")
        except SystemExit:
            pass
    print("selftest ok: --ablate units, dir and rdir equal a pass computed by hand (two pictures, three steps); an empty list, u = 0 and 'none' "
          "leave the pass bit for bit in float32 and bfloat16; no text token and no block but single 2 is touched; the dose, the coefficient "
          "and the mean are what they say (rdir's dose = |coefficient|); the capture sees the edited pass; --arms, the keys and ablate.json")


class Toy_upto(nn.Module):
    """the first `upto` single blocks of a toy, for the self-test"""
    def __init__(self, tr, upto):
        super().__init__(); self.single_transformer_blocks = tr.single_transformer_blocks[:upto]


def xs_at(tr, x, i):
    """the hidden state that enters single block i of a toy"""
    for b in tr.single_transformer_blocks[:i]:
        x = b(hidden_states=x)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="print activation modules of the transformer (no weights loaded)")
    ap.add_argument("--run", action="store_true", help="regenerate tiles and capture")
    ap.add_argument("--model", default="diffusers/FLUX.2-dev-bnb-4bit", help="hub id or local dir")
    ap.add_argument("--tiles", help="dir of tile parquet (tile_id, place_id, sample_idx), e.g. $DATA_ROOT/lite/data/tiles")
    ap.add_argument("--archive", help="pipeline archive data root (manifest.parquet, <WS>/prompts, <WS>/gen2)")
    ap.add_argument("--emb", help="release embeddings root (flux_residual/) for the reproduction check")
    ap.add_argument("--blocks", default=BLOCKS, help='comma list of modules, or "all" = every block of the pass (56)')
    ap.add_argument("--steps", default="7,13", help="0-based denoising steps of 14 to record")
    ap.add_argument("--places", type=int, default=0, help="random subset of N places (all their tiles); 0 = all")
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--shard", type=int, default=100, help="tiles per output shard")
    ap.add_argument("--check", type=int, default=20, help="save and compare the first N regenerated images")
    ap.add_argument("--out", default="./flux_hook/lite")
    ap.add_argument("--tokens", action="store_true",
                    help="also per unit max / min over the image tokens and their positions, a 12x12 positive map "
                         "(tok-*.npz, maps-*.npy: ~21 MB per tile for 8 block/steps) and the image at 384 px (img/)")
    ap.add_argument("--no-maps", action="store_true", help="with --tokens: leave out the 12x12 maps (2.65 MB per tile and block/step)")
    ap.add_argument("--norms", action="store_true",
                    help="with --tokens: also norm-*.npz, per token the size of the activation and of the block's output, "
                         "per unit its strongest token after dividing every token by its size")
    ap.add_argument("--no-rows", action="store_true", help="leave out the mean-pooled rows-*.parquet (le_generator_sae.py needs them)")
    ap.add_argument("--edit", choices=["none", "mean2", "mlp0"],
                    help="change the pass at --edit-k image tokens chosen at every step (see the docstring); writes edit-*.npz")
    ap.add_argument("--edit-where", choices=["small", "random", "held", "moved"], default="small",
                    help="small = the tokens with the smallest hidden state after single block 2; random = as many others, new at "
                         "every step; held = as many random ones, the same at every step; moved = the tokens of --edit-from, shifted")
    ap.add_argument("--edit-from", help="with --edit-where moved: the folder of the arm whose tokens are moved (its edit-*.npz)")
    ap.add_argument("--edit-k", type=int, default=64)
    ap.add_argument("--png", action="store_true", help="keep every image at full size (png/<tile>.png)")
    ap.add_argument("--per-place", type=int, default=0, help="only the first N tiles of every place; 0 = all")
    ap.add_argument("--points", help="npz (tile_id, tokens): record the whole activation of every unit at these image tokens (pts-*.npz); "
                                     "only these tiles are run")
    ap.add_argument("--prompts", help="table (parquet/csv: tile_id, prompt, seed) of new pictures instead of the archive; production settings, no check against the release, every picture kept at 768 px in png/ (or img768/ with --jpg768); the folder is bound to the table (prompts.json)")
    ap.add_argument("--jpg768", action="store_true", help="every picture at 768 px as img768/<tile>.jpg (quality 95), and no png/ for --prompts")
    ap.add_argument("--first", type=int, default=0, help="with --points: only the first N of its tiles (in the order of places); 0 = all")
    ap.add_argument("--image", help="read finished pictures with the model instead of drawing them: a 768 px picture, or a table (csv/parquet: "
                                    "image, prompt, noise, name, sample). The picture is encoded by the VAE, noised to the sigma of --image-step "
                                    "and the pass runs from there to the last step; the steps keep their numbers. The folder is bound to it (image.json)")
    ap.add_argument("--image-prompt", help="with --image <picture>: a text file with the prompt (no file: the empty prompt)")
    ap.add_argument("--image-noise", choices=["own", "fresh"], default="fresh",
                    help="own = the noise the study's pass of this picture started from (the file named <id>__<sample>); fresh = derive_seed('image:' + name, sample)")
    ap.add_argument("--image-samples", type=int, default=1, help="with --image <picture> and fresh noise: samples 0 to N-1")
    ap.add_argument("--image-name", help="with --image <picture>: the name for seeds and keys (default: the file name)")
    ap.add_argument("--image-step", type=int, default=IMAGE_STEP, help="the step the reading starts at (0-based, of 14)")
    ap.add_argument("--all-cells", action="store_true", help="with --image: every unit at every image token (pts-*.npz, as --points with all 2,304)")
    ap.add_argument("--ablate", choices=["none", "units", "dir", "rdir"],
                    help="change one SwiGLU's output at the image tokens at every step (see the docstring): units = the listed neurons set to "
                         "their mean over the picture; dir = the part along u set to its mean; rdir = every token moved as under dir, along r; "
                         "writes abl-*.npz (the dose) and ablate.json")
    ap.add_argument("--ablate-file", help="npz holding the lists and vectors (e.g. ablate_units.npz)")
    ap.add_argument("--ablate-key", help="units: the list; dir, rdir: u. An array of --ablate-file, 'name' or 'name[i]'")
    ap.add_argument("--ablate-r", help="rdir: r, an array of --ablate-file ('name' or 'name[i]')")
    ap.add_argument("--ablate-module", default=ABLATE_MOD, help="the SwiGLU that is changed")
    ap.add_argument("--arms", help="several ablation arms with the model loaded once: 'name=how[:key[:rkey]],...', each into <out>/<name>")
    ap.add_argument("--selftest", action="store_true", help="run the capture and the shard writer on a toy transformer")
    args = ap.parse_args()
    if args.selftest:
        selftest_prompts()
        selftest_edit()
        selftest_ablate()
        selftest_image()
        return selftest()
    if (args.ablate or args.arms) and (args.edit or args.image):
        ap.error("--ablate and --arms do not combine with --edit or --image")
    if args.ablate and args.arms:
        ap.error("--ablate is one arm; --arms names its own")
    if args.run and args.arms:
        if not args.prompts and not (args.tiles and args.archive):
            ap.error("--run needs --tiles and --archive (or --prompts)")
        arms = parse_arms(args.arms); parent = args.out; pipe = None
        for i, (name, how, key, rkey) in enumerate(arms):         # each arm checked before the model loads
            ablate_spec(how, args.ablate_file, key, rkey, args.ablate_module, name)
        t0 = time.time()
        for i, (name, how, key, rkey) in enumerate(arms):
            a = argparse.Namespace(**vars(args)); a.out = os.path.join(parent, name); a.arm = name
            a.ablate, a.ablate_key, a.ablate_r = how, key, rkey
            print(f"=== arm {i + 1} of {len(arms)}: {name} ({how}{':' + key if key else ''}{':' + rkey if rkey else ''}) "
                  f"[{(time.time() - t0) / 3600:.2f} h]", flush=True)
            pipe = run(a, pipe) or pipe
        print(f"all {len(arms)} arms done [{(time.time() - t0) / 3600:.2f} h]", flush=True)
        return
    if args.image:
        if args.prompts or args.points or args.edit or args.norms:
            ap.error("--image combines with the plain capture (--tokens) and --all-cells only")
        return run_image(args)
    if args.run:
        if not args.prompts and not (args.tiles and args.archive):
            ap.error("--run needs --tiles and --archive (or --prompts)")
        if args.norms and not args.tokens:
            ap.error("--norms needs --tokens")
        return run(args)
    if not args.list:
        ap.print_help(); return
    from accelerate import init_empty_weights
    from diffusers import Flux2Transformer2DModel
    cfg = {k: v for k, v in Flux2Transformer2DModel.load_config(args.model, subfolder="transformer").items()
           if k != "quantization_config"}
    with init_empty_weights():
        tr = Flux2Transformer2DModel.from_config(cfg)
    print(f"Flux2Transformer2DModel: {sum(p.numel() for p in tr.parameters()) / 1e9:.1f}B params (meta)")
    list_activation_modules(tr)


if __name__ == "__main__":
    main()
