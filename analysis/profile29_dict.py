"""On how many neurons half of a dictionary feature lies (the measure of profile29.py, for the workstation's decoder directions): the latents
active on held-out tokens of the 18,432 dictionaries (two seeds) and the 9,216 ones, and the chimney's best latent of each
(dict_read/dict_marks28.json).    python profile29_dict.py"""
import json, os
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); DIC = "//DATA/flux_hook/dict_s2/run2"
M = json.load(open(os.path.join(HERE, "dict_read", "dict_marks28.json")))["dictionaries"]; R = {}
for n in ("F9216_s0", "F9216_s1", "F18432_s0", "F18432_s1"):
    D = torch.from_numpy(np.load(f"{DIC}/{n}/dec.npy")).cuda(); fired = np.load(f"{DIC}/{n}/heldout_fired.npy") > 0; half, pr = [], []
    for a in range(0, len(D), 1024):
        c = D[a:a + 1024].float() ** 2; c = c / c.sum(1, keepdim=True); s = torch.sort(c, dim=1, descending=True).values.cumsum(1)
        half.append(((s < 0.5).sum(1) + 1).cpu().numpy()); pr.append((1 / (c ** 2).sum(1)).cpu().numpy())
    half, pr = np.concatenate(half), np.concatenate(pr); b = M[n]["best_latent_chosen_on_train"]["latent"]
    R[n] = dict(latents_active_on_held_out=int(fired.sum()), half_on_median=float(np.median(half[fired])), half_on_quartiles=[float(np.percentile(half[fired], q)) for q in (25, 75)],
                participation_ratio_median=float(np.median(pr[fired])), share_with_half_on_one_neuron=float((half[fired] == 1).mean()), share_with_half_on_ten_or_fewer=float((half[fired] <= 10).mean()),
                chimney_best_latent=int(b), its_half_on=int(half[b]), its_participation_ratio=float(pr[b]))
    print(n, json.dumps(R[n]), flush=True); del D
json.dump(R, open(os.path.join(HERE, "profile29", "profile29_dict.json"), "w"), indent=1)
