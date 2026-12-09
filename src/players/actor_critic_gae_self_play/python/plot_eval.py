"""Plots the head-to-head evals written by local/eval_vs.sh (or slurm/eval_vs.sbatch).

    python plot_eval.py                                   # every dir under runs/actor_critic_gae_self_play/eval
    python plot_eval.py runs/actor_critic_gae_self_play/eval/sweep_osla_vs_MCTS [more eval dirs ...]

For each eval dir <sweep>_vs_<opp>/ this writes:
  heatmaps.png   win rate and score margin over the (entropy beta x GAE lambda x lr) grid, one panel per beta
  ranked.png     models ranked by win rate (Wilson 95% CI), with mean final scores for both players
  per_level.png  AC-GAE wins per model per level seed (parsed from the per-model logs/<model>.out game logs)
and, in the parent dir, overview.png: win rate / score margin of every model across all evals side by side.

Model names are expected to look like b<beta>_lam<lambda>_lr<lr>; anything else still shows up in
ranked.png / per_level.png / overview.png but is left out of the heatmap grid.
"""
import csv
import math
import os
import re
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
DEFAULT_ROOT = os.path.join(REPO, "runs", "actor_critic_gae_self_play", "eval")

# sequential = one hue light->dark; diverging = blue (AC-GAE ahead) / gray / red (opponent ahead)
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_br", ["#a51d1e", "#ec4647", "#efefef", "#338ced", "#1757ac"])
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e4e4e4"
AGENT = "AC-GAE"   # set per eval root in main(): AC-GAE+MCTS for actor_critic_gae_mcts evals
NAME_RE = re.compile(r"^b([^_]+)_lam([^_]+)_lr(.+)$")

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
})


# ---------------------------------------------------------------- data
def read_summary(eval_dir):
    path = os.path.join(eval_dir, "summary.tsv")
    if not os.path.isfile(path):
        return []
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if not r.get("games") or r["games"] == "FAILED":
                continue
            n, w = int(r["games"]), int(r["acgae_wins"])
            a, o = float(r["acgae_score"]), float(r["opp_score"])
            rows.append({"model": r["model"], "n": n, "wins": w, "win": 100.0 * w / n,
                         "a_score": a, "o_score": o, "margin": (a - o) / (a + o) if a + o > 0 else 0.0})
    return rows


def parse_name(model):
    m = NAME_RE.match(model)
    return (float(m.group(1)), float(m.group(2)), float(m.group(3))) if m else None


def wilson(w, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


GAME_RE = re.compile(r"Tribe \S+ \((\w+)\): (WIN|LOSS|INCOMPLETE)")


def read_games(out_path):
    """[(level_seed, acgae_won)] for each finished game in an eval_vs .out log."""
    games, seed = [], None
    if not os.path.isfile(out_path):
        return games
    with open(out_path, errors="replace") as f:
        for line in f:
            if line.startswith("Level seed:"):
                seed = line.split(":", 1)[1].strip()
            else:
                m = GAME_RE.search(line)
                if m and m.group(1).startswith("ActorCriticGAE") and seed is not None:
                    games.append((seed, m.group(2) == "WIN"))
    return games


def fmt(v):
    return f"{v:g}"


def title_of(eval_dir):
    name = os.path.basename(os.path.normpath(eval_dir))
    return name.replace("_vs_", "  vs  ")


def opponent(eval_dir):
    name = os.path.basename(os.path.normpath(eval_dir))
    return name.split("_vs_")[-1] if "_vs_" in name else "opponent"


def annotate(ax, mat, labels, cmap_vals, thresh):
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if labels[i][j] is None:
                continue
            dark = abs(cmap_vals[i, j]) > thresh
            ax.text(j, i, labels[i][j], ha="center", va="center", fontsize=8,
                    color="white" if dark else INK)


# ---------------------------------------------------------------- per-eval figures
def plot_heatmaps(eval_dir, rows):
    grid = [(parse_name(r["model"]), r) for r in rows]
    grid = [(k, r) for k, r in grid if k]
    if not grid:
        return None
    betas = sorted({k[0] for k, _ in grid})
    lams = sorted({k[1] for k, _ in grid})
    lrs = sorted({k[2] for k, _ in grid})
    by = {k: r for k, r in grid}

    fig, axes = plt.subplots(2, len(betas), figsize=(3.6 * len(betas) + 1.2, 7.6), squeeze=False,
                             gridspec_kw={"hspace": 0.38})
    for col, b in enumerate(betas):
        win = np.full((len(lams), len(lrs)), np.nan)
        mar = np.full_like(win, np.nan)
        wl, ml = [[None] * len(lrs) for _ in lams], [[None] * len(lrs) for _ in lams]
        for i, lam in enumerate(lams):
            for j, lr in enumerate(lrs):
                r = by.get((b, lam, lr))
                if r:
                    win[i, j], mar[i, j] = r["win"], r["margin"]
                    wl[i][j] = f"{r['wins']}/{r['n']}"
                    ml[i][j] = f"{r['margin']:+.2f}"
        for row, (mat, lab, cmap, vmin, vmax, thr, name) in enumerate([
                (win, wl, SEQ, 0, 100, 55, "win rate"),
                (mar, ml, DIV, -1, 1, 0.55, "score margin")]):
            ax = axes[row, col]
            im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
            annotate(ax, mat, lab, np.nan_to_num(mat), thr)
            ax.set_xticks(range(len(lrs)), [fmt(x) for x in lrs])
            ax.set_yticks(range(len(lams)), [fmt(x) for x in lams])
            ax.set_xlabel("learning rate")
            if col == 0:
                ax.set_ylabel("GAE lambda")
            ax.set_title(f"{name}, entropy beta = {fmt(b)}", color=INK)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            if col == len(betas) - 1:
                cb = fig.colorbar(im, ax=axes[row, :].tolist(), fraction=0.025, pad=0.02)
                cb.outline.set_visible(False)
                cb.set_label(f"{AGENT} win %" if row == 0 else
                             f"({AGENT} - {opponent(eval_dir)}) / total score", color=MUTED)
    fig.suptitle(f"{title_of(eval_dir)}   (cell = {AGENT} wins/games; margin > 0 means {AGENT} outscored)",
                 color=INK, fontsize=11)
    out = os.path.join(eval_dir, "heatmaps.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_ranked(eval_dir, rows):
    rows = sorted(rows, key=lambda r: (r["win"], r["margin"]))
    y = np.arange(len(rows))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 0.24 * len(rows) + 1.6), sharey=True)

    lo_hi = [wilson(r["wins"], r["n"]) for r in rows]
    a1.barh(y, [r["win"] for r in rows], height=0.6, color=BLUE)
    a1.errorbar([r["win"] for r in rows], y, xerr=[[r["win"] - lo for r, (lo, _) in zip(rows, lo_hi)],
                                                   [hi - r["win"] for r, (_, hi) in zip(rows, lo_hi)]],
                fmt="none", ecolor=MUTED, elinewidth=1, capsize=2)
    a1.axvline(50, color=MUTED, lw=0.8, ls="--")
    a1.set_xlim(0, 100)
    a1.set_xlabel(f"{AGENT} win % (bars: Wilson 95% CI)")
    a1.set_yticks(y, [r["model"] for r in rows], fontsize=7.5)
    a1.set_title("Win rate", color=INK, pad=22)
    a1.grid(axis="x", color=GRID)

    opp = opponent(eval_dir)
    for r_i, r in enumerate(rows):
        a2.plot([r["a_score"], r["o_score"]], [r_i, r_i], color=GRID, lw=2, zorder=1)
    a2.scatter([r["a_score"] for r in rows], y, s=30, color=BLUE, label=AGENT, zorder=2,
               edgecolors="white", linewidths=1)
    a2.scatter([r["o_score"] for r in rows], y, s=30, color=ORANGE, label=opp, zorder=2,
               edgecolors="white", linewidths=1)
    a2.set_xlabel("mean final score")
    a2.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
               title="Mean final score", title_fontsize=10)
    a2.grid(axis="x", color=GRID)
    for ax in (a1, a2):
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.7, len(rows) - 0.3)
    fig.suptitle(title_of(eval_dir), color=INK, fontsize=11)
    fig.tight_layout()
    out = os.path.join(eval_dir, "ranked.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_per_level(eval_dir, rows):
    def log_path(model):  # eval_vs.sh writes logs/<model>.out; older evals have it next to summary.tsv
        p = os.path.join(eval_dir, "logs", model + ".out")
        return p if os.path.exists(p) else os.path.join(eval_dir, model + ".out")
    per = {r["model"]: read_games(log_path(r["model"])) for r in rows}
    seeds = sorted({s for g in per.values() for s, _ in g})
    if not seeds:
        return None
    models = [r["model"] for r in sorted(rows, key=lambda r: (-r["win"], -r["margin"]))]
    mat = np.full((len(models), len(seeds)), np.nan)
    lab = [[None] * len(seeds) for _ in models]
    for i, m in enumerate(models):
        cnt = defaultdict(lambda: [0, 0])
        for s, won in per[m]:
            cnt[s][0] += won
            cnt[s][1] += 1
        for j, s in enumerate(seeds):
            if cnt[s][1]:
                mat[i, j] = 100 * cnt[s][0] / cnt[s][1]
                lab[i][j] = f"{cnt[s][0]}/{cnt[s][1]}"
    fig, ax = plt.subplots(figsize=(1.3 * len(seeds) + 3.5, 0.24 * len(models) + 1.8))
    im = ax.imshow(np.ma.masked_invalid(mat), cmap=SEQ, vmin=0, vmax=100, aspect="auto")
    annotate(ax, mat, lab, np.nan_to_num(mat), 55)
    ax.set_xticks(range(len(seeds)), seeds, rotation=30, ha="right")
    ax.set_yticks(range(len(models)), models, fontsize=7.5)
    ax.set_xlabel("level seed")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label(f"{AGENT} win %", color=MUTED)
    ax.set_title(f"{title_of(eval_dir)}: {AGENT} wins per level (both tribe assignments)", color=INK)
    fig.tight_layout()
    out = os.path.join(eval_dir, "per_level.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- cross-eval overview
def plot_overview(root, evals):
    names = [os.path.basename(os.path.normpath(d)) for d, _ in evals]
    data = {n: {r["model"]: r for r in rows} for n, (_, rows) in zip(names, evals)}
    models = sorted({m for d in data.values() for m in d},
                    key=lambda m: -np.nanmean([data[n][m]["win"] if m in data[n] else np.nan for n in names]))
    fig, axes = plt.subplots(1, 2, figsize=(2.0 * len(names) * 2 + 4, 0.24 * len(models) + 2.2), sharey=True)
    for ax, (key, cmap, vmin, vmax, thr, title) in zip(axes, [
            ("win", SEQ, 0, 100, 55, f"{AGENT} win % (cell = wins/games)"),
            ("margin", DIV, -1, 1, 0.55, f"score margin ({AGENT} - opp) / total")]):
        mat = np.full((len(models), len(names)), np.nan)
        lab = [[None] * len(names) for _ in models]
        for i, m in enumerate(models):
            for j, n in enumerate(names):
                r = data[n].get(m)
                if r:
                    mat[i, j] = r[key]
                    lab[i][j] = f"{r['wins']}/{r['n']}" if key == "win" else f"{r['margin']:+.2f}"
        im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        annotate(ax, mat, lab, np.nan_to_num(mat), thr)
        ax.set_xticks(range(len(names)), [n.replace("_vs_", "\nvs ") for n in names])
        ax.set_yticks(range(len(models)), models, fontsize=7.5)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, color=INK, pad=28)
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, shrink=0.6)
        cb.outline.set_visible(False)
    fig.tight_layout()
    out = os.path.join(root, "overview.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main(dirs):
    global AGENT
    if not dirs:
        dirs = sorted(os.path.join(DEFAULT_ROOT, d) for d in os.listdir(DEFAULT_ROOT)
                      if os.path.isfile(os.path.join(DEFAULT_ROOT, d, "summary.tsv")))
    evals = []
    for d in dirs:
        rows = read_summary(d)
        if not rows:
            print(f"skip {d}: no usable summary.tsv")
            continue
        if "actor_critic_gae_mcts" in os.path.abspath(d):
            AGENT = "AC-GAE+MCTS"
        evals.append((d, rows))
        for fn in (plot_heatmaps, plot_ranked, plot_per_level):
            out = fn(d, rows)
            if out:
                print(out)
    if len(evals) > 1:
        root = os.path.commonpath([os.path.abspath(d) for d, _ in evals])
        print(plot_overview(root, evals))


if __name__ == "__main__":
    main(sys.argv[1:])
