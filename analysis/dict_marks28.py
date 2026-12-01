"""the workstation's dictionaries on single block 2 (step 7) read at the readers' marks of the 307 pictures (paper; 27 Nov 2026).

The dictionaries (flux_hook/dict_s2/run2, eight TopK autoencoders, k 32) never saw the 307 pictures nor other pictures of their places.

    python dict_marks28.py encode     one pass over the outside capture: per picture and dictionary the 32 latents of every cell
                                      (dict_read/enc/<tile>.npz), the laptop's listed neurons and the chimney direction at every cell,
                                      and for the two 18,432 dictionaries the error of the reconstruction per cell. Resumes.
    python dict_marks28.py neurons    every neuron on the 40 test pictures: what it finds of their chimney cells (dict_read/neurons_test.npz)
    python dict_marks28.py read       the count (dict_read/dict_marks28.json, .log)
"""
import csv, json, os, sys, time
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from marks28 import G, ELEMENTS, index_capture, read_picture, load_marks, instances, near  # noqa: E402

NAS = "//DATA"; CAP = NAS + "/flux_hook/outside"; DIC = NAS + "/flux_hook/dict_s2/run2"
MARKS = os.path.join(HERE, "..", "marking", "readers", "out", "marks_readers_all.json"); KEY = os.path.join(HERE, "..", "marking", "key.csv")
ABL = os.path.join(HERE, "..", "handoff", "ablate"); OUT = os.path.join(HERE, "dict_read"); ENC = os.path.join(OUT, "enc")
MOD = "single_transformer_blocks.2.attn.mlp_act_fn@7"; K = 32
DICTS = ["F9216_s0", "F9216_s1", "F18432_s0", "F18432_s1", "F36864_s0", "F36864_s1", "F18432_s0_half", "F18432_s1_half"]; RECON = ["F18432_s0", "F18432_s1"]


def setup():
    M, off, who = load_marks(MARKS, KEY); idx = index_capture(CAP); tiles = sorted(t for t in M if t in idx); assert len(tiles) == 307, len(tiles)
    u = np.load(os.path.join(ABL, "ablate_units.npz")); sel = np.array(sorted(set(u["n1"].tolist()) | set(u["n38"].tolist()) | set(u["n100"].tolist())))
    return M, idx, tiles, u, sel


def cmd_encode():
    t0 = time.time(); os.makedirs(ENC, exist_ok=True); dev = "cuda"; M, idx, tiles, u, sel = setup()
    todo = [t for t in tiles if not os.path.exists(os.path.join(ENC, t + ".npz"))]; print(f"{len(todo)} of {len(tiles)} pictures to encode", flush=True)
    if not todo:
        return
    D = {}
    for n in DICTS:
        d = f"{DIC}/{n}"; z = np.load(d + "/norm.npz"); W = np.load(d + "/enc_w.npy"); assert W.dtype == np.float16 and W.shape[1] == 18432, (n, W.dtype, W.shape)
        D[n] = dict(W=torch.from_numpy(W).to(dev), b=torch.from_numpy(np.load(d + "/enc_b.npy")).to(dev), bpre=torch.from_numpy(np.load(d + "/b_pre.npy")).to(dev),
                    mean=torch.from_numpy(z["mean"]).to(dev), scalar=float(z["scalar"]))
        if n in RECON:
            D[n]["dec"] = torch.from_numpy(np.load(d + "/dec.npy")).to(dev)
        print(f"  {n}: {tuple(W.shape)}, scalar {D[n]['scalar']:.4f} ({time.time() - t0:.0f} s)", flush=True); del W
    direction = torch.from_numpy(u["direction"]).to(dev); sel_t = torch.from_numpy(sel).to(dev)
    with torch.no_grad():
        for p, t in enumerate(todo):
            X = torch.from_numpy(read_picture(idx[t], MOD).astype(np.float32)).to(dev); out = dict(sel=sel, sel_val=X[:, sel_t].half().cpu().numpy(), proj=(X @ direction).cpu().numpy())
            for n, d in D.items():
                xn = (X - d["mean"]) / d["scalar"]; xi = xn - d["bpre"]
                pre = torch.cat([xi @ d["W"][i:i + 8192].float().T for i in range(0, d["W"].shape[0], 8192)], 1) + d["b"]
                v, i = torch.topk(pre, K, dim=1); v = torch.relu(v); out[n + "_idx"] = i.cpu().numpy().astype(np.uint16); out[n + "_val"] = v.half().cpu().numpy()
                if n in RECON:
                    xh = torch.cat([(d["dec"][i[a:a + 256]].float() * v[a:a + 256, :, None]).sum(1) for a in range(0, len(i), 256)]) + d["bpre"]
                    out[n + "_se"] = ((xh - xn) ** 2).sum(1).cpu().numpy(); out[n + "_sq"] = (xn ** 2).sum(1).cpu().numpy()
                del pre
            tmp = os.path.join(ENC, t + ".tmp.npz"); np.savez(tmp, **out); os.replace(tmp, os.path.join(ENC, t + ".npz"))
            if p % 20 == 0:
                print(f"  picture {p + 1} of {len(todo)} ({time.time() - t0:.0f} s)", flush=True)
    print(f"encoded, {time.time() - t0:.0f} s", flush=True)


def found(p, e, rate):
    return float((p > np.quantile(e, 1 - rate)).mean())


def cmd_neurons():
    """every neuron on the 40 test pictures, all their chimney cells against all their unmarked cells"""
    t0 = time.time(); dev = "cuda"; M, idx, tiles, u, sel = setup(); test = [str(t) for t in u["test_tiles"]]; ch, un, ins = [], [], []; n_inst = 0
    for t in test:
        X = read_picture(idx[t], MOD); c = M[t]["chimney"]; lab = {}
        for comp in instances(c):
            lab.update({cell: n_inst for cell in comp}); n_inst += 1
        ins.append(np.array([lab[cell] for cell in c])); e = np.setdiff1d(np.arange(G * G), near(sorted(set().union(*[M[t][k] for k in ELEMENTS])))); ch.append(X[c].copy()); un.append(X[e].copy())
    P = torch.from_numpy(np.concatenate(ch)); E = torch.from_numpy(np.concatenate(un)); print(f"{len(P)} chimney cells, {len(E)} unmarked cells ({time.time() - t0:.0f} s)", flush=True)
    res = {}; inst_t = torch.from_numpy(np.concatenate(ins)).to(dev)
    for rate, name in ((0.001, "f1000"), (0.01, "f100")):
        k = len(E) - int(np.floor(rate * len(E))); out, outi = [], []                       # the value that a share `rate` of the unmarked cells exceeds
        for a in range(0, P.shape[1], 512):
            e = E[:, a:a + 512].to(dev).float(); cut = torch.kthvalue(e, k, dim=0).values; ab = (P[:, a:a + 512].to(dev).float() > cut).float(); out.append(ab.mean(0).cpu().numpy())
            outi.append(torch.zeros(n_inst, ab.shape[1], device=dev).index_reduce_(0, inst_t, ab, "amax").mean(0).cpu().numpy())    # chimneys with a cell found
        res[name] = np.concatenate(out); res[name + "_chimneys"] = np.concatenate(outi)
    np.savez(os.path.join(OUT, "neurons_test.npz"), **res, chimney_cells=len(P), unmarked_cells=len(E)); b = int(res["f1000"].argmax())
    n1 = int(u["n1"][0]); bc = int(res["f1000_chimneys"].argmax())
    print(f"best neuron on the test pictures themselves: {b}, finds {res['f1000'][b]:.3f} at 1 in 1,000, {res['f100'][b]:.3f} at 1 in 100, a cell of {res['f1000_chimneys'][b]:.3f} of the {n_inst} chimneys; n1 {n1}: {res['f1000'][n1]:.3f}, {res['f100'][n1]:.3f}, {res['f1000_chimneys'][n1]:.3f}; "
          f"the neuron with a cell found in most chimneys: {bc}, {res['f1000_chimneys'][bc]:.3f}; neurons with a cell found in half of the chimneys: {int((res['f1000_chimneys'] >= 0.5).sum())}, in a quarter: {int((res['f1000_chimneys'] >= 0.25).sum())}")


if __name__ == "__main__":
    dict(encode=cmd_encode, neurons=cmd_neurons)[sys.argv[1]]() if sys.argv[1] != "read" else __import__("dict_marks28_read").main()
