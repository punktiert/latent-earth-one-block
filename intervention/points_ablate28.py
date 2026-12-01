"""The 256 listed tokens per test picture for the ablation arms (after pick_ablate28.py; seed 20261129):
a picture's marked chimney cells (at most 128, drawn at random if more), then unmarked cells (not within one cell of
any marked element) to fill 256. Writes ablate/ablate_points.npz (tile_id, tokens) in the format of points_old.npz and
ablate/ablate_points_class.npz (tile_id, is_chimney).    python points_ablate28.py"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); A = os.path.join(HERE, "ablate"); P = 256
z = np.load(os.path.join(A, "ablate_cells.npz")); rng = np.random.default_rng(20261129); tok, cls = [], []
for i in range(len(z["tile_id"])):
    ch = np.nonzero(z["chimney"][i])[0]; un = np.nonzero(~z["near_any_mark"][i])[0]; assert len(ch) > 0 and len(un) >= P, (str(z["tile_id"][i]), len(ch), len(un))
    c = np.sort(ch if len(ch) <= P // 2 else rng.choice(ch, P // 2, replace=False)); u = np.sort(rng.choice(un, P - len(c), replace=False))
    tok.append(np.r_[c, u]); cls.append(np.r_[np.ones(len(c), bool), np.zeros(len(u), bool)])
tok = np.array(tok, np.int32); cls = np.array(cls)
assert tok.shape == (len(z["tile_id"]), P) and all(len(set(r.tolist())) == P for r in tok) and tok.min() >= 0 and tok.max() < 2304
np.savez(os.path.join(A, "ablate_points.npz"), tile_id=z["tile_id"], tokens=tok); np.savez(os.path.join(A, "ablate_points_class.npz"), tile_id=z["tile_id"], is_chimney=cls)
print(f"{len(tok)} pictures, {P} tokens each; chimney cells listed per picture: min {cls.sum(1).min()}, median {int(np.median(cls.sum(1)))}, max {cls.sum(1).max()}; "
      f"pictures with more than {P // 2} chimney cells (a draw of them listed): {int((z['chimney'].sum(1) > P // 2).sum())}")
