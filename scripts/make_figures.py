"""Regenerate the README figures in assets/.

Run from the repository root after executing v3_leopard_landmarks/replay_submission.ipynb:
    python scripts/make_figures.py
"""
import io
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, QUIET = "#257de0", "#f47230", "#bdbdbd"

if any("Inter" in f.name for f in font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = "Inter"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "font.size": 10.5, "axes.titlesize": 13, "axes.titleweight": "semibold",
    "axes.titlelocation": "left", "axes.titlepad": 14, "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    fig.savefig(ASSETS / name, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", ASSETS / name)


def leaderboard():
    # Public-leaderboard MAP@5 of each submitted model, in submission order.
    steps = [("Global-descriptor\nretrieval", 0.84148, False),
             ("+ RootSIFT verification\n& support adjustment", 0.85292, False),
             ("v1 · match graph", 0.88331, True),
             ("Consensus model\n(not kept)", 0.87923, False),
             ("v2 · rank fusion", 0.88401, True),
             ("v3 · leopard\nlandmark votes", 0.88734, True)]
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    x = np.arange(len(steps))
    y = np.array([s[1] for s in steps])
    kept = np.array([s[2] for s in steps])
    ax.plot(x, y, color=GRID, lw=2, zorder=1)
    ax.scatter(x[~kept], y[~kept], s=70, color=QUIET, zorder=2, edgecolor="white", linewidth=2)
    ax.scatter(x[kept], y[kept], s=110, color=BLUE, zorder=3, edgecolor="white", linewidth=2)
    for xi, yi, k in zip(x, y, kept):
        ax.annotate(f"{yi:.5f}", (xi, yi), xytext=(0, 12), textcoords="offset points", ha="center",
                    fontsize=10, color=INK if k else MUTED, fontweight="semibold" if k else "normal")
    ax.set_xticks(x, [s[0] for s in steps], fontsize=9)
    for lbl, k in zip(ax.get_xticklabels(), kept):
        lbl.set_color(INK if k else MUTED)
    ax.set_ylim(0.835, 0.895)
    ax.set_ylabel("Public MAP@5")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title("Public leaderboard MAP@5 across submissions  ·  blue = versions in this repo")
    save(fig, "leaderboard.png")


def catalogue():
    # Gallery photographs per identity, from the feature audit of train.csv.
    bins = ["1", "2–4", "5–10", "11–30", "31–100", "101+"]
    hyena = [3, 66, 90, 36, 10, 0]
    leopard = [99, 127, 46, 42, 17, 14]
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    x = np.arange(len(bins)); w = 0.38
    for off, vals, colour, name in [(-w / 2 - 0.01, hyena, BLUE, "Spotted hyena (205 IDs)"),
                                    (w / 2 + 0.01, leopard, ORANGE, "Leopard (345 IDs)")]:
        bars = ax.bar(x + off, vals, w, color=colour, label=name, zorder=2)
        for b, v in zip(bars, vals):
            ax.annotate(str(v), (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, bins)
    ax.set_xlabel("Gallery photographs per identity")
    ax.set_ylabel("Identities")
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Catalogue support is very uneven — 99 leopards have a single reference photo")
    save(fig, "catalogue_support.png")


def paired_gains():
    t = pd.read_csv(ROOT / "v3_leopard_landmarks" / "paired_panels.csv")
    names = {"historical": "Historical pool (dedup.)", "confirm": "Confirmation", "large": "Larger gallery",
             "fresh": "Fresh mixed gallery", "finalcheck": "Mixed gallery check", "robust": "Robustness panels",
             "descriptorcheck": "Final descriptor check"}
    t = t.set_index("panel").loc[list(names)].reset_index()
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    y = np.arange(len(t))[::-1]
    ax.axvline(0, color=MUTED, lw=1, zorder=1)
    ax.hlines(y, t.lo, t.hi, color=BLUE, lw=2, zorder=2)
    ax.scatter(t.gain, y, s=70, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
    for yi, r in zip(y, t.itertuples()):
        ax.annotate(f"{r.gain:+.4f}   ({r.wins} better / {r.losses} worse, n={r.n})", (max(r.hi, r.gain), yi),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=MUTED)
    ax.set_yticks(y, [names[p] for p in t.panel])
    ax.set_xlim(-0.004, 0.045)
    ax.set_xlabel("Change in MAP@5, v3 − v2  (95% CI, animals resampled within species)")
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title("v3 versus v2 on held-out validation galleries")
    save(fig, "v3_paired_gains.png")


def landmark_vote():
    r = np.linspace(0.001, 1, 400)
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    ax.plot(r, 1 - np.sqrt(r), color=BLUE, lw=2, zorder=2)
    for t, txt in [(0.18, "strong vote  > 0.18"), (0.12, "cell-support gate  > 0.12")]:
        ax.axhline(t, color=QUIET, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.annotate(txt, (0.0, t), xytext=(6, 4), textcoords="offset points", ha="left", fontsize=9, color=MUTED)
    for (db, dr), off in [((0.04, 0.16), (12, 10)), ((0.12, 0.13), (-30, 75))]:
        v = 1 - np.sqrt(db / dr)
        ax.scatter([db / dr], [v], s=70, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(f"d_best={db}, d_rival={dr}\nvote = {v:.2f}", (db / dr, v), xytext=off,
                    textcoords="offset points", fontsize=9, color=INK, ha="left" if off[0] > 0 else "center",
                    arrowprops=None if off[0] > 0 else dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkB=6))
    ax.set_xlabel("d_best / d_rival   (closest descriptor of the winning animal vs. the best rival animal)")
    ax.set_ylabel("Vote strength")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.set_title("Landmark vote:  1 − √(d_best / d_rival)")
    save(fig, "landmark_vote.png")


def experiment_search():
    with zipfile.ZipFile(ROOT / "v3_leopard_landmarks" / "frozen" / "measurements.zip") as z:
        grids = {k: pd.read_csv(io.BytesIO(z.read(f"grids/{k}.csv")))
                 for k in ["calibration", "reconstruction", "encounters", "landmarks"]}
    labels = {"calibration": "Within-list calibration", "reconstruction": "Alternative gallery retrieval",
              "encounters": "Encounter frequency", "landmarks": "Class-level SIFT votes"}
    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    rng = np.random.default_rng(0)
    for i, (k, g) in enumerate(grids.items()):
        yv = len(grids) - 1 - i
        d = g.overall.to_numpy()
        best = g.sort_values("quality", ascending=False, kind="stable").iloc[0]
        jitter = rng.uniform(-0.16, 0.16, len(d))
        ax.scatter(d, yv + jitter, s=26, color=QUIET, edgecolor="white", linewidth=1, zorder=2)
        ax.scatter([best.overall], [yv], s=90, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
        text = "best: keep v2 unchanged" if best.overall == 0 else f"best: {best.overall:+.5f}"
        ax.annotate(text, (best.overall, yv), xytext=(10, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=9, color=INK)
    ax.axvline(0, color=MUTED, lw=1, zorder=1)
    ax.set_xlim(right=0.0095)
    ax.set_yticks(range(len(grids))[::-1], [f"{labels[k]}  ({len(g)})" for k, g in grids.items()])
    ax.set_xlabel("Development MAP@5 change vs. v2  (grey = every setting tried, blue = chosen by the objective)")
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title("Four experiment families searched before choosing v3")
    save(fig, "experiment_search.png")


def test_changes():
    a = pd.read_csv(ROOT / "submissions" / "v2_submission.csv").set_index("id").predictions.str.split()
    b = pd.read_csv(ROOT / "submissions" / "v3_submission.csv").set_index("id").predictions.str.split()
    a, b = np.stack(a.loc[b.index]), np.stack(b)
    changed = (a != b).any(1)
    first = a[:, 0] != b[:, 0]
    new_named = first & (a[:, 0] == "new_individual") & (b[:, 0] != "new_individual")
    named_named = first & (a[:, 0] != "new_individual") & (b[:, 0] != "new_individual")
    lower = changed & ~first
    rows = [("Unknown → named animal at rank 1", new_named.sum()),
            ("Named animal replaced at rank 1", named_named.sum()),
            ("Reordered below rank 1 only", lower.sum())]
    fig, ax = plt.subplots(figsize=(7.6, 2.4))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], 0.55, color=BLUE, zorder=2)
    for yi, (_, v) in zip(y, rows):
        ax.annotate(str(v), (v, yi), xytext=(5, 0), textcoords="offset points", va="center", fontsize=10)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(length=0); ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])
    ax.set_title(f"v3 changed {changed.sum()} of {len(a):,} test rankings (all leopards)")
    save(fig, "v3_test_changes.png")


if __name__ == "__main__":
    leaderboard(); catalogue(); paired_gains(); landmark_vote(); experiment_search(); test_changes()
