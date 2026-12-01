"""The figures of paper v6 that are drawn from numbers (29 Nov 2026).
  fig1_rope.jpg        the other session's drawing (le_induce.py rope), its title and caption cut off; the caption is the paper's
  fig3_bar.pdf/.png    the count of neurons at a share of the chimneys, for four bars (analysis/profile29)
  fig4_shape.pdf/.png  the shape of the shift: the 200 largest shares by sign, and the cumulative share against the number of neurons
  fig5_blind.pdf/.png  the intervention read blind (analysis/ablate_read)
    python make_figs_v6.py"""
import csv, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

H = os.path.dirname(os.path.abspath(__file__)); AN = os.path.join(H, "..", "..", "analysis"); Image.MAX_IMAGE_PIXELS = None
BLUE, RED, GREY, OCHRE, INK = "#1f5fa8", "#b4412f", "#8a8a8a", "#b8860b", "#222222"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def save(fig, name):
    fig.savefig(os.path.join(H, name + ".pdf")); fig.savefig(os.path.join(H, name + ".png"), dpi=300); plt.close(fig); print("written", name)


# ---- figure 1: the rope, cropped
src = os.path.join(H, "..", "..", "..", "Review", "2026-11-27-architecture-composed", "bundle", "induce_rope_chimney.png")
im = Image.open(src).convert("RGB"); W, Hh = im.size; assert (W, Hh) == (5760, 3600), im.size
im.crop((40, 228, W - 40, 3318)).resize((3600, int(3600 * (3318 - 228) / (W - 80))), Image.LANCZOS).save(os.path.join(H, "fig1_rope.jpg"), quality=90); print("written fig1_rope.jpg")

# ---- figure 3: the bar
R = json.load(open(os.path.join(AN, "profile29", "profile29.json"))); B = R["the_bar"]; sh = np.array(B["shares"]) * 100; C = B["elements"]["chimney"]["bars"]
fig, ax = plt.subplots(figsize=(6.6, 3.5)); cols = {"1 in 10": "#9db7d6", "1 in 100": "#5f8fc4", "1 in 1,000": BLUE, "the study's threshold": INK}
lab = {"1 in 10": "bar: 1 unmarked cell in 10 above it", "1 in 100": "1 in 100", "1 in 1,000": "1 in 1,000", "the study's threshold": "the usual threshold (1 in 8,500)"}
for k in ("1 in 10", "1 in 100", "1 in 1,000", "the study's threshold"):
    y = np.array(C[k]["neurons_at_this_share_of_the_marked"], float); w = np.array(C[k]["of_windows_on_unmarked_cells"], float); y[y == 0] = np.nan; w[w == 0] = np.nan
    ax.step(sh, y, where="mid", color=cols[k], lw=1.8 if k != "the study's threshold" else 2.2, label=lab[k]); ax.step(sh, w, where="mid", color=cols[k], lw=0.9, ls=(0, (2, 2)))
ax.plot([], [], color="#666666", lw=0.9, ls=(0, (2, 2)), label="dashed: the same count at windows of the\nchimneys' shapes laid on unmarked cells")
ax.axvline(50, color="#cccccc", lw=0.6, zorder=0); ax.set_yscale("log"); ax.set_ylim(0.8, 30000); ax.set_xlim(2, 196); ax.set_xticks([5, 25, 50, 75, 100]); ax.set_xticklabels(["5%", "25%", "50%", "75%", "100%"])
ax.set_yticks([1, 10, 100, 1000, 10000, 18432]); ax.set_yticklabels(["1", "10", "100", "1,000", "10,000", "18,432"]); ax.set_xlabel("share of the 503 marked chimneys at which a neuron is above the bar, or more", x=0.27)
ax.set_ylabel("number of neurons"); ax.text(50, 24000, "half of the chimneys", color="#999999", fontsize=7, va="center", ha="center", backgroundcolor="white")
ax.legend(loc="center right", frameon=False, fontsize=7.2, handlelength=2.2, labelspacing=0.7, borderaxespad=0.0); ax.spines["bottom"].set_bounds(2, 102)
fig.subplots_adjust(left=0.1, right=0.99, top=0.97, bottom=0.14); save(fig, "fig3_bar")

# ---- figure 4: the shape of the shift
Z = np.load(os.path.join(AN, "profile29", "shifts.npz")); d = Z["shift_chimney"].astype(np.float64); sd = Z["sd_unmarked"].astype(np.float64); c = d ** 2 / (d ** 2).sum(); o = np.argsort(-c); rng = np.random.default_rng(4)
DJ = json.load(open(os.path.join(AN, "profile29", "profile29_dict.json"))); dict_half = [DJ[n]["half_on_median"] for n in DJ]
fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 3.75), gridspec_kw=dict(width_ratios=[1.05, 1], wspace=0.28)); n = 200; x = np.arange(1, n + 1); s = c[o[:n]] * 100; up = d[o[:n]] > 0
a.bar(x[up], s[up], width=1.0, color=BLUE, lw=0); a.bar(x[~up], -s[~up], width=1.0, color=RED, lw=0); a.axhline(0, color=INK, lw=0.6); h = R["elements"]["chimney"]["half_on"]; a.axvline(h + 0.5, color="#999999", lw=0.6, ls=(0, (2, 2)))
a.text(h + 4, 6.0, f"half of the shift:\nthe first {h} neurons", fontsize=7, color="#555555", va="top"); a.set_xlim(0, n + 1); a.set_ylim(-8, 6.3); a.set_yticks([-6, -4, -2, 0, 2, 4, 6]); a.set_yticklabels(["6%", "4%", "2%", "0", "2%", "4%", "6%"])
a.set_xlabel("neurons in the order of their share (the first 200 of 18,432)"); a.set_ylabel("share of the chimney's shift"); a.text(120, 1.6, "neurons that rise\nat a chimney", color=BLUE, fontsize=7.5); a.text(120, -5.2, "neurons that fall", color=RED, fontsize=7.5)
a.text(-0.16, 1.02, "a", transform=a.transAxes, fontweight="bold", fontsize=10); b.text(-0.16, 1.02, "b", transform=b.transAxes, fontweight="bold", fontsize=10)
X = np.arange(1, len(c) + 1)
def cum(v):
    v = np.sort(v)[::-1]; return v.cumsum() / v.sum()
E = R["elements"]["chimney"]; BS = R["baselines_half_on"]
b.plot(X, cum(d ** 2), color=BLUE, lw=2.0, label=f"the chimney: half on {E['half_on']}", zorder=5)
for i, e in enumerate(("pole", "dormer", "downpipe", "lamp")):
    b.plot(X, cum(Z["shift_" + e].astype(np.float64) ** 2), color="#b9cbe0", lw=0.8, label="pole, dormer, downpipe, lamp" if i == 0 else None)
b.plot([min(dict_half), max(dict_half)], [0.5, 0.5], color=OCHRE, lw=5, solid_capstyle="butt", label=f"a dictionary feature: {min(dict_half):.0f} to {max(dict_half):.0f}", zorder=6)
b.plot(X, cum((sd * rng.standard_normal(len(c))) ** 2), color=GREY, lw=1.2, ls=(0, (4, 2)), label=f"random, with the neurons'\nspreads: {BS['random_with_the_neurons_spreads']}")
b.plot(X, cum((d / sd) ** 2), color=BLUE, lw=1.2, ls=(0, (4, 2)), label=f"the chimney, each neuron in\nunits of its spread: {E['half_on_in_units_of_spread']:,}")
b.plot(X, cum(rng.standard_normal(len(c)) ** 2), color=GREY, lw=1.2, ls=(0, (1, 1.5)), label=f"random: {BS['random_direction']:,}"); b.axhline(0.5, color="#cccccc", lw=0.6, zorder=0)
fig.legend(*b.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=7, handlelength=2.2, labelspacing=0.5, columnspacing=1.6, bbox_to_anchor=(0.53, 0.0))   # below the axes: inside, it covered the chimney's curve
b.set_xscale("log"); b.set_xlim(1, 18432); b.set_ylim(0, 1); b.set_xticks([1, 10, 100, 1000, 18432]); b.set_xticklabels(["1", "10", "100", "1,000", "18,432"]); b.set_yticks([0, 0.25, 0.5, 0.75, 1]); b.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
b.set_xlabel("number of neurons, largest shares first"); b.set_ylabel("share of the shift they hold")
b.text(1.25, 0.52, "half", color="#999999", fontsize=6.5, va="bottom")
fig.subplots_adjust(left=0.09, right=0.965, top=0.94, bottom=0.27); save(fig, "fig4_shape")

# ---- figure 5: the intervention read blind
S = json.load(open(os.path.join(AN, "ablate_read", "ablate_read28.json")))["arms"]; dose = {}
for r in csv.DictReader(open("//DATA/flux_hook/ablate_out/ablate_images.csv", encoding="utf-8")):
    dose.setdefault(r["arm"], []).append(float(r["dose_median"]))
dose = {k: float(np.median(v)) for k, v in dose.items()}
ROWS = [("none", "nothing taken out (read again)", GREY), None, ("n1", "the best single neuron", BLUE), ("n38", "the 38 neurons", BLUE), ("n100", "100 chimney neurons", BLUE),
        ("r38_0", "38 other neurons, draw 1", "#9db7d6"), ("r38_1", "38 other neurons, draw 2", "#9db7d6"), ("r38_2", "38 other neurons, draw 3", "#9db7d6"), None,
        ("dir", "the chimney direction", RED), ("rdir_0", "a random direction, same size, draw 1", "#dba99c"), ("rdir_1", "a random direction, same size, draw 2", "#dba99c"), ("rdir_2", "a random direction, same size, draw 3", "#dba99c")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.9, 3.3), gridspec_kw=dict(width_ratios=[3, 1.2], wspace=0.07)); y = 0; ticks, labels = [], []
for row in ROWS:
    if row is None:
        y += 0.55; continue
    k, lb, col = row; s = S[k]; a1.plot(s["share_95"], [y, y], color=col, lw=1.6, solid_capstyle="round"); a1.plot([s["share"]], [y], "o", color=col, ms=5.5, mec="white", mew=0.9)
    a1.text(1.03, y, f"{s['met']} of {s['chimneys']}", va="center", fontsize=7, color=INK); a2.barh(y, dose[k], height=0.6, color=col); a2.text(dose[k] + 0.05, y, f"{dose[k]:.2f}", va="center", fontsize=7, color=INK); ticks.append(y); labels.append(lb); y += 1
for ax in (a1, a2):
    ax.set_ylim(y - 0.4, -0.6); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0); ax.grid(axis="x", color="#e9e9e9", lw=0.6); ax.set_axisbelow(True)
a1.set_yticks(ticks); a1.set_yticklabels(labels, fontsize=7.5); a1.set_xlim(0, 1.2); a1.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); a1.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
a1.set_xlabel("chimneys marked again by a blind reader"); a2.set_yticks([]); a2.set_xlim(0, 2.5); a2.set_xlabel("size of the edit")
fig.subplots_adjust(left=0.335, right=0.99, top=0.985, bottom=0.14); save(fig, "fig5_blind")
