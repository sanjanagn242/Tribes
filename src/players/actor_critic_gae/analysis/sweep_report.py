"""Figures, sweep table and summary for any GAE actor-critic sweep trained with the per-iteration logging of
python/train.py (metrics.csv every iteration, eval.csv with an iteration-0 row and sampled-policy columns,
eval_actions.csv, run_info.json). Works for any grid: the swept keys come from grid.tsv (e.g. gamma x beta x seed).

    python sweep_report.py <sweep_dir>      (run_sweep.sh --finish calls it)

Reads registry.py's table (built here), every run's CSVs, eval/vs_<opponent>/summary.tsv (head-to-head, including the
untrained_s<seed> baselines), analysis/behaviour/*.json and analysis/repro.json when present. Writes to
<sweep>/analysis/:  sweep_report.md, sweep_table.md, sweep_table.csv, registry.csv (+ crashes.csv), figs/*.png

Means are over a setting's valid seeds (registry.py says which); bands and intervals are 95% percentile bootstraps
over those seeds (B = 2000; with 1 seed there is none). "Final" = mean of the last 5 evals (iterations > 0).
Figures (numbered as in the plan; 5 needs a curriculum, which these sweeps don't have):
  01 eval win rate vs iteration      02 eval score margin vs iteration      03 final win rate vs test opponents
  04 heat maps of final win rate and seed SD      06 training diagnostics      07 greedy vs sampled gap
  08 per-seed curves of every setting      10 seed spread vs binomial noise      11 cost
  12 behaviour, trained vs untrained      13 interaction plots of every swept pair      14 crashes
"""
import csv
import itertools
import json
import math
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)     # nan-means over the moving average's edges
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from registry import build as build_registry, read_csv, num, write_csv  # noqa: E402

SW = os.path.abspath(sys.argv[1])
A = os.path.join(SW, "analysis")
FIG = os.path.join(A, "figs")
os.makedirs(FIG, exist_ok=True)
LABEL = {"gamma": "γ", "beta": "β", "lam": "λ", "alpha": "lr", "alpha_phi": "lr_critic", "episodes_per_iter": "games/iter"}
PALETTE = ["#257de0", "#f47230", "#00b894", "#8e5cd9", "#f2a600", "#e0457b", "#5c6b7a"]
INK, MUTED, GRIDC = "#191919", "#666666", "#e4e4e4"
B = 2000
RNG = np.random.default_rng(0)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.edgecolor": GRIDC, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.6,
                     "lines.linewidth": 1.8})

# ---------------------------------------------------------------- data
KEYS, REG, CRASHES = build_registry(SW)
write_csv(os.path.join(A, "registry.csv"), REG)
write_csv(os.path.join(A, "crashes.csv"), CRASHES)
P = [k for k in KEYS if k != "seed"]                       # swept hyperparameters
lab = lambda k: LABEL.get(k, k)
setting_of = lambda r: tuple(r[k] for k in P)
sname = lambda s: ", ".join(f"{lab(k)}={v}" for k, v in zip(P, s)) or "all runs"
SETTINGS = list(dict.fromkeys(setting_of(r) for r in REG))
FACETS = list(dict.fromkeys(s[:-1] for s in SETTINGS)) if len(P) > 1 else [()]
COLORS = list(dict.fromkeys(s[-1] for s in SETTINGS)) if P else [None]
CCOL = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(COLORS)}
fname = lambda f: ", ".join(f"{lab(k)}={v}" for k, v in zip(P[:-1], f)) or "all"
cname = lambda c: f"{lab(P[-1])}={c}" if P else "all"

DATA = {}
for r in REG:
    d = r["run_dir"]
    DATA[r["run"]] = {"m": read_csv(os.path.join(d, "metrics.csv")) or {}, "e": read_csv(os.path.join(d, "eval.csv")) or {},
                      "a": read_csv(os.path.join(d, "eval_actions.csv")) or {}}
VALID = {r["run"] for r in REG if r["valid"]}
runs_of = lambda s, valid=True: [r for r in REG if setting_of(r) == s and (r["run"] in VALID or not valid)]


def col(run, src, key):
    d = DATA[run][src]
    if key not in d or "iter" not in d:
        return None, None
    return num(d["iter"]), num(d[key])


def boot(xs):
    xs = np.asarray([x for x in xs if np.isfinite(x)], float)
    if len(xs) == 0:
        return math.nan, math.nan, math.nan
    if len(xs) == 1:
        return float(xs[0]), math.nan, math.nan
    means = xs[RNG.integers(len(xs), size=(B, len(xs)))].mean(1)
    return float(xs.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def boot_curves(Y):
    """Y [seeds, T] -> mean, lo, hi over seeds (bootstrap)."""
    Y = np.asarray(Y, float)
    if len(Y) < 2:
        return Y.mean(0) if len(Y) else None, None, None
    idx = RNG.integers(len(Y), size=(B, len(Y)))
    means = np.nanmean(Y[idx], axis=1)
    return np.nanmean(Y, 0), np.nanpercentile(means, 2.5, 0), np.nanpercentile(means, 97.5, 0)


def stack(runs, src, key, smooth=1):
    """Common-iteration matrix of one column over runs."""
    series = [col(r, src, key) for r in runs]
    series = [(x, y) for x, y in series if x is not None and len(x)]
    if not series:
        return None, None
    its = sorted(set.intersection(*[set(x.tolist()) for x, _ in series]))
    if not its:
        return None, None
    Y = []
    for x, y in series:
        m = dict(zip(x.tolist(), y))
        v = np.array([m[i] for i in its], float)
        if smooth > 1 and len(v) >= smooth:
            v = np.convolve(v, np.ones(smooth) / smooth, mode="same")
            h = smooth // 2
            v[:h], v[-h:] = np.nan, np.nan
        Y.append(v)
    return np.array(its), np.array(Y)


def facet_axes(nrows, title, h=3.0):
    n = len(FACETS)
    fig, ax = plt.subplots(nrows, n, figsize=(4.6 * n + 0.6, h * nrows + 0.6), squeeze=False, sharex=True)
    fig.suptitle(title, fontsize=11, x=0.01, ha="left")
    return fig, ax


def savefig(fig, name):
    lines = 1
    if fig._suptitle is not None:     # wrap the title to the figure's width, and leave room for it
        import textwrap
        t = textwrap.fill(fig._suptitle.get_text(), width=max(40, int(fig.get_figwidth() * 12)))
        fig._suptitle.set_text(t)
        lines = t.count("\n") + 1
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.2 + 0.2 * lines) / fig.get_figheight()))
    fig.savefig(os.path.join(FIG, name), dpi=110)
    plt.close(fig)
    return name


FIGS, NOTES = [], []


# ---------------------------------------------------------------- 01 / 02 learning curves
def curves(key, ylabel, name, title, hline=None):
    fig, ax = facet_axes(1, title)
    any_data = False
    for j, f in enumerate(FACETS):
        a = ax[0][j]
        for c in COLORS:
            s = f + (c,) if P else ()
            runs = [r["run"] for r in runs_of(s)]
            its, Y = stack(runs, "e", key)
            if its is None:
                continue
            any_data = True
            for y in Y:
                a.plot(its, y, color=CCOL[c], lw=0.6, alpha=0.45)
            m, lo, hi = boot_curves(Y)
            a.plot(its, m, color=CCOL[c], lw=2.2, label=f"{cname(c)} (n={len(Y)})")
            if lo is not None:
                a.fill_between(its, lo, hi, color=CCOL[c], alpha=0.15, lw=0)
        if hline is not None:
            a.axhline(hline, color=MUTED, lw=0.8, ls="--")
        a.set_title(fname(f))
        a.set_xlabel("iteration")
        a.legend(fontsize=7, frameon=False)
    ax[0][0].set_ylabel(ylabel)
    if any_data:
        FIGS.append((savefig(fig, name), title))
    else:
        plt.close(fig)


curves("win_rate", "greedy eval win rate", "01_winrate_curves.png",
       "01  Eval win rate vs the training opponent (mean ± bootstrap 95% over valid seeds; thin = seeds)", 0.5)
curves("margin", "mean final score margin (own − opp)", "02_margin_curves.png",
       "02  Eval score margin vs the training opponent (mean ± bootstrap 95%; thin = seeds)", 0)


# ---------------------------------------------------------------- final values per run / setting
def final(run, key="win_rate"):
    x, y = col(run, "e", key)
    if x is None:
        return math.nan
    y = y[x > 0][-5:]
    return float(np.mean(y)) if len(y) else math.nan


def last_eval(run, key="win_rate"):
    x, y = col(run, "e", key)
    return float(y[-1]) if x is not None and len(y) and x[-1] > 0 else math.nan


SUM = {}
for s in SETTINGS:
    v = [r["run"] for r in runs_of(s)]
    allr = runs_of(s, valid=False)
    fw = [final(r) for r in v]
    SUM[s] = {"runs": v, "n": len(allr), "n_valid": len(v), "n_learned": sum(r["learned"] for r in allr if r["valid"]),
              "win": boot(fw), "win_sd": float(np.std(fw, ddof=1)) if len(fw) > 1 else math.nan,
              "margin": boot([final(r, "margin") for r in v]),
              "s_win": boot([final(r, "s_win_rate") for r in v]),
              "gap": boot([final(r) - final(r, "s_win_rate") for r in v]),
              "ev": boot([r["explained_var_last100"] for r in allr if r["valid"]]),
              "hn": boot([r["entropy_norm_last100"] for r in allr if r["valid"]]),
              "spr": boot([r["steps_per_round_mean"] for r in allr if r["valid"]]),
              "why": [f"{r['run']}: {r['why_not_valid']}" for r in allr if not r["valid"]]}
RANKED = sorted(SETTINGS, key=lambda s: -SUM[s]["win"][0] if np.isfinite(SUM[s]["win"][0]) else 9)


# ---------------------------------------------------------------- 03 final performance vs test opponents
def head_to_head():
    """{opponent: {model: (win rate, margin, games)}} from eval/vs_*/summary.tsv."""
    E = os.path.join(SW, "eval")
    out = {}
    if not os.path.isdir(E):
        return out
    for d in sorted(os.listdir(E)):
        p = os.path.join(E, d, "summary.tsv")
        if d.startswith("vs_") and os.path.isfile(p):
            for r in csv.DictReader(open(p), delimiter="\t"):
                if r["games"] and r["games"] != "FAILED":
                    n = int(r["games"])
                    out.setdefault(d[3:], {})[r["model"]] = (int(r["acgae_wins"]) / n,
                                                             float(r["acgae_score"]) - float(r["opp_score"]), n)
    return out


H2H = head_to_head()
BEH = {}
bdir = os.path.join(A, "behaviour")
if os.path.isdir(bdir):
    for f in os.listdir(bdir):
        if f.endswith(".json"):
            try:
                j = json.load(open(os.path.join(bdir, f)))
                BEH[j["run"]] = j
            except (OSError, ValueError, KeyError):
                pass


def fig_final():
    top = RANKED[:min(5, len(RANKED))]
    src, opps = "Tournament eval (eval/vs_*/summary.tsv, 100 games on fixed levels)", sorted(H2H)

    def values(opp, s):
        if s == "untrained":
            return [v[0] for m, v in H2H.get(opp, {}).items() if m.startswith("untrained_s")]
        return [H2H[opp][r][0] for r in SUM[s]["runs"] if r in H2H.get(opp, {})]

    if not opps and BEH:
        src = "behaviour.py (fresh random levels, greedy)"
        opps = sorted({o for j in BEH.values() for c in j["by_ckpt"].values() for o in c})

        def values(opp, s):  # noqa: F811
            if s == "untrained":
                return [j["by_ckpt"]["0"][opp]["win_rate"] for j in BEH.values()
                        if "0" in j["by_ckpt"] and opp in j["by_ckpt"]["0"]]
            out = []
            for r in SUM[s]["runs"]:
                j = BEH.get(r)
                if j:
                    last = str(max(int(k) for k in j["by_ckpt"]))
                    if last != "0" and opp in j["by_ckpt"][last]:
                        out.append(j["by_ckpt"][last][opp]["win_rate"])
            return out
    if not opps:
        NOTES.append("Figure 03 skipped: no head-to-head results (eval/vs_*/summary.tsv) or behaviour.py results yet.")
        return
    xs = top + ["untrained"]
    fig, ax = plt.subplots(1, len(opps), figsize=(max(4.5, 1.1 * len(xs)) * len(opps), 4.4), squeeze=False, sharey=True)
    fig.suptitle(f"03  Final win rate vs test opponents: top {len(top)} settings by final training-eval win rate, "
                 f"and the untrained network. Dots = seeds, bar = mean, line = bootstrap 95%. Source: {src}",
                 fontsize=10, x=0.01, ha="left")
    for a, opp in zip(ax[0], opps):
        for i, s in enumerate(xs):
            v = values(opp, s)
            c = "#999999" if s == "untrained" else CCOL[s[-1]] if P else PALETTE[0]
            if v:
                a.scatter([i + RNG.uniform(-0.08, 0.08) for _ in v], v, s=22, color=c, zorder=3, edgecolor="white", lw=0.8)
                m, lo, hi = boot(v)
                a.plot([i - 0.28, i + 0.28], [m, m], color=c, lw=2.5)
                if np.isfinite(lo):
                    a.plot([i, i], [lo, hi], color=c, lw=1.2)
        a.set_xticks(range(len(xs)))
        a.set_xticklabels([s if s == "untrained" else "\n".join(f"{lab(k)}={v}" for k, v in zip(P, s)) for s in xs], fontsize=7)
        a.set_title(f"vs {opp}")
        a.set_ylim(-0.03, 1.03)
    ax[0][0].set_ylabel("win rate")
    FIGS.append((savefig(fig, "03_final_vs_opponents.png"), "03  Final win rate vs test opponents"))


fig_final()


# ---------------------------------------------------------------- 04 heat maps
def fig_heat():
    if not P:
        return
    rk, ck = (P[0], P[1]) if len(P) >= 2 else (None, P[0])
    rows = list(dict.fromkeys(r[rk] for r in REG)) if rk else [""]
    cols = list(dict.fromkeys(r[ck] for r in REG))
    fig, ax = plt.subplots(1, 2, figsize=(2 + 1.6 * len(cols) * 2, 1.4 + 1.0 * len(rows)), squeeze=False)
    extra = f" (pooled over {', '.join(lab(k) for k in P[2:])})" if len(P) > 2 else ""
    fig.suptitle(f"04  Final greedy eval win rate (mean of last 5 evals) by {lab(rk) + ' × ' if rk else ''}{lab(ck)}"
                 f"{extra}; cell text: value, valid/trained seeds", fontsize=10, x=0.01, ha="left")
    for a, (what, cmap) in zip(ax[0], (("mean", "viridis"), ("seed SD", "magma"))):
        M = np.full((len(rows), len(cols)), np.nan)
        T = [["" for _ in cols] for _ in rows]
        for i, rv in enumerate(rows):
            for j, cv in enumerate(cols):
                sel = [r for r in REG if (not rk or r[rk] == rv) and r[ck] == cv]
                v = [final(r["run"]) for r in sel if r["valid"]]
                v = [x for x in v if np.isfinite(x)]
                if what == "mean":
                    M[i, j] = np.mean(v) if v else np.nan
                else:
                    M[i, j] = np.std(v, ddof=1) if len(v) > 1 else np.nan
                T[i][j] = (f"{M[i, j]:.2f}" if np.isfinite(M[i, j]) else "–") + f"\n{len(v)}/{len(sel)}"
        im = a.imshow(M, cmap=cmap, aspect="auto", vmin=0 if what == "mean" else None, vmax=1 if what == "mean" else None)
        for i in range(len(rows)):
            for j in range(len(cols)):
                a.text(j, i, T[i][j], ha="center", va="center", fontsize=8,
                       color=INK if not np.isfinite(M[i, j]) or M[i, j] >= np.nanmean(M) else "white")
        a.set_xticks(range(len(cols)))
        a.set_xticklabels(cols)
        a.set_yticks(range(len(rows)))
        a.set_yticklabels(rows)
        a.set_xlabel(lab(ck))
        if rk:
            a.set_ylabel(lab(rk))
        a.set_title(f"win rate, {what} over valid seeds")
        a.grid(False)
        fig.colorbar(im, ax=a, shrink=0.8)
    FIGS.append((savefig(fig, "04_heatmaps.png"), "04  Heat maps: final win rate and seed spread"))


fig_heat()
NOTES.append("Figure 05 (curriculum) is not produced: this sweep trains against one fixed opponent, with no stages.")


# ---------------------------------------------------------------- 06 diagnostics
DIAG = [("explained_var", "explained variance", False), ("critic_loss", "critic loss", True),
        ("approx_kl", "approx. KL per update", True), ("entropy_norm", "entropy / log #legal", False),
        ("p_max_mean", "mean max action prob.", False), ("end_turn_mass", "prob. mass on END_TURN", False),
        ("grad_norm_actor", "actor grad norm (pre-clip)", True), ("grad_norm_critic", "critic grad norm (pre-clip)", True),
        ("grad_clipped", "clip fraction", False)]


def fig_diag():
    have = [d for d in DIAG if any(d[0] in DATA[r]["m"] for r in DATA)]
    if not have:
        return
    fig, ax = facet_axes(len(have), "06  Training diagnostics (mean over valid seeds of a 25-iteration moving average; "
                                    "facets by " + (", ".join(lab(k) for k in P[:-1]) or "—") + ", colour by "
                                    + (lab(P[-1]) if P else "—") + ")", h=2.2)
    for i, (key, title, logy) in enumerate(have):
        for j, f in enumerate(FACETS):
            a = ax[i][j]
            for c in COLORS:
                s = f + (c,) if P else ()
                its, Y = stack([r["run"] for r in runs_of(s)], "m", key, smooth=25)
                if its is None:
                    continue
                m, lo, hi = boot_curves(Y)
                a.plot(its, m, color=CCOL[c], lw=1.5, label=cname(c))
                if lo is not None:
                    a.fill_between(its, lo, hi, color=CCOL[c], alpha=0.12, lw=0)
            if logy:
                a.set_yscale("log")
            if i == 0:
                a.set_title(fname(f))
            if j == 0:
                a.set_ylabel(title, fontsize=8)
            if i == 0 and j == len(FACETS) - 1:
                a.legend(fontsize=7, frameon=False)
    for a in ax[-1]:
        a.set_xlabel("iteration")
    FIGS.append((savefig(fig, "06_diagnostics.png"), "06  Training diagnostics"))
    NOTES.append("Gradient clipping: agent.py applies none, so the clip fraction is 0 throughout (logged for completeness).")


fig_diag()


# ---------------------------------------------------------------- 07 greedy vs sampled
def fig_gap():
    if not any("s_win_rate" in DATA[r]["e"] for r in DATA):
        NOTES.append("Figure 07 skipped: no sampled-policy evals (train.py --eval_sampled_games).")
        return
    fig, ax = facet_axes(2, "07  Greedy vs sampled policy on the same eval games. Top: greedy − sampled win rate "
                            "(mean ± bootstrap 95%). Bottom: greedy (solid) and sampled (dashed) win rate", h=2.8)
    for j, f in enumerate(FACETS):
        for c in COLORS:
            s = f + (c,) if P else ()
            runs = [r["run"] for r in runs_of(s)]
            its, G = stack(runs, "e", "win_rate")
            its2, S = stack(runs, "e", "s_win_rate")
            if its is None or its2 is None or G.shape != S.shape:
                continue
            m, lo, hi = boot_curves(G - S)
            ax[0][j].plot(its, m, color=CCOL[c], label=cname(c))
            if lo is not None:
                ax[0][j].fill_between(its, lo, hi, color=CCOL[c], alpha=0.15, lw=0)
            ax[1][j].plot(its, G.mean(0), color=CCOL[c])
            ax[1][j].plot(its, S.mean(0), color=CCOL[c], ls="--")
        ax[0][j].axhline(0, color=MUTED, lw=0.8, ls="--")
        ax[0][j].set_title(fname(f))
        ax[1][j].set_xlabel("iteration")
        ax[0][j].legend(fontsize=7, frameon=False)
    ax[0][0].set_ylabel("greedy − sampled win rate")
    ax[1][0].set_ylabel("win rate")
    FIGS.append((savefig(fig, "07_greedy_vs_sampled.png"), "07  Argmax vs sampled gap over training"))


fig_gap()


# ---------------------------------------------------------------- 08 per-seed small multiples
def fig_seeds():
    n = len(SETTINGS)
    nc = min(n, 3 if len(COLORS) <= 3 else len(COLORS))
    nr = math.ceil(n / nc)
    fig, ax = plt.subplots(nr, nc, figsize=(4.2 * nc, 2.6 * nr + 0.6), squeeze=False, sharex=True, sharey=True)
    fig.suptitle("08  Eval win rate of every seed of every setting (dashed grey = not valid; × = crash / divergence)",
                 fontsize=10, x=0.01, ha="left")
    for k, s in enumerate(SETTINGS):
        a = ax[k // nc][k % nc]
        for i, r in enumerate(runs_of(s, valid=False)):
            x, y = col(r["run"], "e", "win_rate")
            st = r["status"]
            if x is not None and len(x):
                a.plot(x, y, color=PALETTE[i % len(PALETTE)] if r["valid"] else "#999999",
                       ls="-" if r["valid"] else "--", lw=1.3, label=f"s{r.get('seed', i)}" + ("" if r["valid"] else f" ({st})"))
            stop = r["crash_iteration"] or r["diverged_at"]
            if stop:
                a.scatter([stop], [0.02], marker="x", color="#d62728", zorder=4)
            elif x is None or not len(x):
                a.text(0.02, 0.9 - 0.1 * i, f"s{r.get('seed', i)}: {st}", transform=a.transAxes, fontsize=7, color="#d62728")
        a.set_title(sname(s), fontsize=8)
        a.set_ylim(-0.03, 1.03)
        a.legend(fontsize=6, frameon=False, loc="upper left")
    for k in range(n, nr * nc):
        ax[k // nc][k % nc].axis("off")
    FIGS.append((savefig(fig, "08_per_seed_curves.png"), "08  Per-seed learning curves, every setting"))


fig_seeds()


# ---------------------------------------------------------------- 10 seed variance vs binomial noise
def fig_seedvar():
    pts = []
    for s in SETTINGS:
        v = [last_eval(r) for r in SUM[s]["runs"]]
        v = [x for x in v if np.isfinite(x)]
        if len(v) < 2:
            continue
        rr = runs_of(s)[0]
        try:
            import yaml
            n_games = int(yaml.safe_load(open(os.path.join(rr["run_dir"], "config.yaml")))["train"]["eval_games"])
        except Exception:
            n_games = 200
        p = float(np.mean(v))
        pts.append((s, math.sqrt(max(p * (1 - p), 1e-9) / n_games), float(np.std(v, ddof=1)), len(v), n_games))
    if not pts:
        NOTES.append("Figure 10 skipped: no setting has 2 valid seeds.")
        return None
    fig, a = plt.subplots(figsize=(5.8, 5))
    for s, bx, sy, n, ng in pts:
        a.scatter(bx, sy, color=CCOL[s[-1]] if P else PALETTE[0], s=30, zorder=3)
        a.annotate(sname(s), (bx, sy), fontsize=6, xytext=(3, 3), textcoords="offset points")
    lim = max(max(p[1] for p in pts), max(p[2] for p in pts)) * 1.15
    a.plot([0, lim], [0, lim], color=MUTED, ls="--", lw=1)
    a.set_xlim(0, lim)
    a.set_ylim(0, lim)
    a.set_xlabel(f"binomial SD of one eval: sqrt(p(1-p)/n), n = {pts[0][4]} games")
    a.set_ylabel("between-seed SD of the final eval win rate")
    a.set_title("10  Seed spread vs evaluation noise (above the line:\nseeds differ by more than eval noise)", fontsize=10)
    FIGS.append((savefig(fig, "10_seed_variance.png"), "10  Seed-variance vs binomial evaluation noise"))
    return pts


SEEDVAR = fig_seedvar()


# ---------------------------------------------------------------- 11 cost
def fig_cost():
    labels = [sname(s) for s in SETTINGS]
    def mean_of(key, s, scale=1.0):
        v = [r[key] for r in runs_of(s, valid=False) if r["status"] == "completed"]
        v = [float(x) for x in v if x not in (None, "") and np.isfinite(float(x))]
        return np.mean(v) * scale if v else np.nan
    fig, ax = plt.subplots(1, 3, figsize=(max(12, 0.9 * len(SETTINGS) * 3), 4.4))
    fig.suptitle("11  Cost per run (mean over completed seeds)", fontsize=10, x=0.01, ha="left")
    x = np.arange(len(SETTINGS))
    ax[0].bar(x, [mean_of("cum_games", s, 1e-3) for s in SETTINGS], color=PALETTE[0])
    ax[0].set_ylabel("training games (thousands)")
    ax[1].bar(x, [mean_of("cum_steps", s, 1e-6) for s in SETTINGS], color=PALETTE[1])
    ax[1].set_ylabel("agent decisions (millions)")
    bottom = np.zeros(len(SETTINGS))
    for key, c, l in (("time_rollout_s", PALETTE[2], "rollout"), ("time_update_s", PALETTE[3], "update"),
                      ("time_eval_s", PALETTE[4], "eval")):
        v = np.nan_to_num([mean_of(key, s, 1 / 3600) for s in SETTINGS])
        ax[2].bar(x, v, bottom=bottom, color=c, label=l)
        bottom += v
    ax[2].scatter(x, [mean_of("duration_h", s) for s in SETTINGS], color=INK, marker="_", s=200, label="wall clock", zorder=4)
    ax[2].set_ylabel("hours")
    ax[2].legend(fontsize=7, frameon=False)
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    FIGS.append((savefig(fig, "11_cost.png"), "11  Cost: games, steps and wall-clock per setting"))


fig_cost()


# ---------------------------------------------------------------- 12 behaviour
def actions_at(run, which):
    d = DATA[run]["a"]
    if not d or "iter" not in d:
        return None
    it = num(d["iter"])
    sel = [i for i, m in enumerate(d["mode"]) if m == "greedy"]
    if not sel:
        return None
    target = 0 if which == "first" else max(it[sel])
    rows = [i for i in sel if it[i] == target and (which == "first" or target > 0)]
    if not rows:
        return None
    i = rows[0]
    return {k: d[k][i] for k in d}


def fig_behaviour():
    types = None
    rows, names = [], []
    first = [actions_at(r, "first") for r in VALID]
    first = [f for f in first if f]
    if not first:
        NOTES.append("Figure 12 skipped: no eval_actions.csv with an iteration-0 row.")
        return
    types = [k for k in first[0] if k.startswith("act_")]
    rows.append([np.mean([f[t] for f in first]) for t in types])
    names.append("untrained")
    stats = [("untrained", np.mean([f["steps_mean"] for f in first]), np.mean([f["steps_per_round"] for f in first]))]
    for s in SETTINGS:
        fin = [actions_at(r, "last") for r in SUM[s]["runs"]]
        fin = [f for f in fin if f]
        if fin:
            rows.append([np.mean([f[t] for f in fin]) for t in types])
            names.append(sname(s))
            stats.append((sname(s), np.mean([f["steps_mean"] for f in fin]), np.mean([f["steps_per_round"] for f in fin])))
    M = np.array(rows).T                       # action types x (untrained, settings)
    keep = M.max(1) >= 0.005
    M, types = M[keep], [t[4:] for t, k in zip(types, keep) if k]
    fig = plt.figure(figsize=(max(7.0, 3.2 + 0.85 * len(names)), 2.2 + 0.28 * len(types) + 3.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.28 * len(types) + 0.8, 3.0])
    a0 = fig.add_subplot(gs[0, :])
    fig.suptitle("12  Behaviour of the greedy policy on the eval games vs the training opponent: untrained vs final "
                 "(mean over valid seeds)", fontsize=10, x=0.01, ha="left")
    im = a0.imshow(M, cmap="Blues", aspect="auto", vmin=0)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] >= 0.01:
                a0.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > M.max() * 0.6 else INK)
    a0.set_yticks(range(len(types)))
    a0.set_yticklabels(types, fontsize=7)
    a0.set_xticks(range(len(names)))
    a0.set_xticklabels([n.replace(", ", "\n") for n in names], fontsize=7)
    a0.set_title("action-type frequency (fraction of the agent's decisions)")
    a0.grid(False)
    fig.colorbar(im, ax=a0, shrink=0.8)
    x = np.arange(len(stats))
    colors = ["#999999"] + [PALETTE[0]] * (len(stats) - 1)
    for k, (j, ylabel) in enumerate(((1, "agent decisions per game"), (2, "agent decisions per round"))):
        a = fig.add_subplot(gs[1, k])
        a.bar(x, [st[j] for st in stats], color=colors)
        a.set_xticks(x)
        a.set_xticklabels([st[0].replace(", ", "\n") for st in stats], fontsize=6)
        a.set_ylabel(ylabel)
    FIGS.append((savefig(fig, "12_behaviour.png"), "12  Behaviour: action-type frequencies and game length, trained vs untrained"))


fig_behaviour()


# ---------------------------------------------------------------- 13 interaction plots
def fig_interaction():
    pairs = list(itertools.combinations(P, 2))
    if not pairs:
        NOTES.append("Figure 13 skipped: fewer than two swept hyperparameters.")
        return
    fig, ax = plt.subplots(2, len(pairs), figsize=(5.2 * len(pairs), 7.5), squeeze=False)
    fig.suptitle("13  Interaction plots: final eval win rate and margin (mean ± bootstrap 95% over valid seeds, pooled "
                 "over any other swept keys)", fontsize=10, x=0.01, ha="left")
    for j, (ka, kb) in enumerate(pairs):
        av = list(dict.fromkeys(r[ka] for r in REG))
        bv = list(dict.fromkeys(r[kb] for r in REG))
        for row, key in enumerate(("win_rate", "margin")):
            a = ax[row][j]
            for i, x in enumerate(av):
                m, lo, hi = zip(*[boot([final(r["run"], key) for r in REG if r["valid"] and r[ka] == x and r[kb] == y])
                                  for y in bv])
                pos = np.arange(len(bv)) + (i - (len(av) - 1) / 2) * 0.06
                c = PALETTE[i % len(PALETTE)]
                a.plot(pos, m, marker="o", color=c, label=f"{lab(ka)}={x}")
                a.vlines(pos, lo, hi, color=c, lw=1)
            a.set_xticks(range(len(bv)))
            a.set_xticklabels(bv)
            a.set_xlabel(lab(kb))
            a.set_ylabel("final win rate" if key == "win_rate" else "final score margin")
            a.legend(fontsize=7, frameon=False)
    FIGS.append((savefig(fig, "13_interaction.png"), "13  Hyperparameter interaction plots"))


fig_interaction()


# ---------------------------------------------------------------- 14 crashes
def fig_crashes():
    fig, ax = plt.subplots(1, 2, figsize=(12, 1.6 + 0.3 * len(SETTINGS)), squeeze=False)
    fig.suptitle("14  Crashes, divergences and kills over every attempt (crashes.csv)", fontsize=10, x=0.01, ha="left")
    y = {s: i for i, s in enumerate(SETTINGS)}
    kinds = ["crashed", "diverged", "killed", "lost"]
    kc = dict(zip(kinds, ["#d62728", "#8e5cd9", "#f2a600", "#5c6b7a"]))
    left = np.zeros(len(SETTINGS))
    for k in kinds:
        cnt = np.array([sum(1 for c in CRASHES if c["status"] == k and tuple(c[p] for p in P) == s) for s in SETTINGS], float)
        ax[0][0].barh(range(len(SETTINGS)), cnt, left=left, color=kc[k], label=k)
        left += cnt
    for c in CRASHES:
        s = tuple(c[p] for p in P)
        if c["iteration"] is not None and s in y:
            ax[0][1].scatter(float(c["iteration"]), y[s] + RNG.uniform(-0.15, 0.15), color=kc.get(c["status"], INK), s=25)
    for a in ax[0]:
        a.set_yticks(range(len(SETTINGS)))
        a.set_yticklabels([sname(s) for s in SETTINGS], fontsize=7)
        a.invert_yaxis()
    ax[0][0].set_xlabel("count")
    ax[0][0].legend(fontsize=7, frameon=False)
    ax[0][1].set_xlabel("iteration at which it happened")
    if not CRASHES:
        ax[0][1].text(0.5, 0.5, "no crashes", transform=ax[0][1].transAxes, ha="center")
    FIGS.append((savefig(fig, "14_crashes.png"), "14  Crash summary"))


fig_crashes()


# ---------------------------------------------------------------- tables and report
def f(x, d=2, sign=False):
    return "–" if x is None or not np.isfinite(x) else (f"{x:+.{d}f}" if sign else f"{x:.{d}f}")


def ci(t, d=2, sign=False):
    m, lo, hi = t
    if not np.isfinite(m):
        return "–"
    return f"{f(m, d, sign)} [{f(lo, d, sign)}, {f(hi, d, sign)}]" if np.isfinite(lo) else f"{f(m, d, sign)} (n=1)"


opps = sorted(H2H)
tab_rows = []
for s in RANKED:
    S = SUM[s]
    h2h = {}
    for o in opps:
        v = [H2H[o][r][0] for r in S["runs"] if r in H2H[o]]
        h2h[f"vs_{o}"] = float(np.mean(v)) if v else math.nan
    tab_rows.append({**dict(zip(P, s)), "seeds_trained": S["n"], "seeds_valid": S["n_valid"], "seeds_learned": S["n_learned"],
                     "final_win_mean": S["win"][0], "final_win_sd": S["win_sd"], "final_win_lo": S["win"][1],
                     "final_win_hi": S["win"][2], "final_margin_mean": S["margin"][0],
                     "final_sampled_win_mean": S["s_win"][0], "greedy_minus_sampled": S["gap"][0],
                     "explained_var_last100": S["ev"][0], "entropy_norm_last100": S["hn"][0],
                     "steps_per_round": S["spr"][0], **h2h, "not_valid": " | ".join(S["why"])})
write_csv(os.path.join(A, "sweep_table.csv"), tab_rows)

hdr = [lab(k) for k in P] + ["seeds valid/trained (learned)", "final win rate [95% boot]", "seed SD", "final margin",
                             "sampled win", "greedy − sampled", "EV", "H/log|A|", "steps/round"] + [f"vs {o}" for o in opps] + ["not valid"]
T = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
for s in RANKED:
    S = SUM[s]
    T.append("| " + " | ".join(list(s) + [f"{S['n_valid']}/{S['n']} ({S['n_learned']})", ci(S["win"]), f(S["win_sd"]),
                                         ci(S["margin"], 0, True), ci(S["s_win"]), ci(S["gap"], 2, True), f(S["ev"][0]),
                                         f(S["hn"][0]), f(S["spr"][0])]
                             + [f(np.mean([H2H[o][r][0] for r in S["runs"] if r in H2H[o]]) if any(r in H2H[o] for r in S["runs"]) else math.nan) for o in opps]
                             + ["<br>".join(S["why"]) or "–"]) + " |")
open(os.path.join(A, "sweep_table.md"), "w").write("\n".join(T) + "\n")

# learner steps per round, to check the expected range
spr_iter, spr_game = [], []
for r in VALID:
    x, y = col(r, "m", "steps_per_round")
    if x is not None:
        spr_iter += list(y[np.isfinite(y)])
    g = read_csv(os.path.join(SW, r, "eval_games.csv"))
    if g and "learner_steps" in g:
        st, ro = num(g["learner_steps"]), np.maximum(num(g["rounds"]), 1)
        spr_game += list(st / ro)

repro = None
rp = os.path.join(A, "repro.json")
if os.path.isfile(rp):
    repro = json.load(open(rp))

by = {}
for r in REG:
    by[r["status"]] = by.get(r["status"], 0) + 1
L = [f"# {os.path.basename(SW)}: sweep report\n",
     f"{len(REG)} runs over {' × '.join(f'{lab(k)} {list(dict.fromkeys(r[k] for r in REG))}' for k in KEYS)}. "
     f"Status: {', '.join(f'{v} {k}' for k, v in by.items())}. **{len(VALID)} valid** (completed, every eval present, "
     "no NaN/Inf; see `registry.csv`). Means and intervals below use valid seeds only; intervals are percentile "
     "bootstraps over seeds. Final = mean of the last 5 greedy evals vs the training opponent.\n",
     "## Sweep table (ranked by final win rate)\n", *T, "",
     "`sweep_table.csv` has the same numbers; `registry.csv` has one row per run (status, validity, final metrics, "
     "host, times, cost, crash details, paths).\n"]
if CRASHES:
    L += ["## Crashes, divergences and kills\n", "| run | attempt | status | iteration | phase | error | Java error | game seed |",
          "|---|---|---|---|---|---|---|---|"]
    L += [f"| {c['run']} | {c['attempt']} | {c['status']} | {c['iteration']} | {c['phase'] or '–'} | {c['error'] or c['reason'] or '–'} | "
          f"{c['java_error'] or '–'} | {c['game_seed'] or '–'} |" for c in CRASHES]
    L.append("\nReplay a crash, and test whether it depends on the policy: "
             "`python src/players/actor_critic_gae/analysis/replay_crash.py <run_dir>` (needs the run's crash.json, "
             "crash_params.pkl and classes/, which a failed run keeps).\n")
else:
    L.append("## Crashes\n\nNo run crashed, diverged or was killed.\n")
L.append("## Reproducibility\n")
if repro:
    m_, e_ = repro.get("metrics.csv", {}), repro.get("eval.csv", {})
    L.append(f"`{os.path.basename(repro['original'])}` was trained again with the same config and seed "
             f"(`repro/`, hosts {repro.get('hosts')}). metrics.csv: "
             + ("identical" if m_.get("identical") else f"first differs at iteration {m_.get('first_differing_iter')}")
             + f" over {m_.get('iterations_compared', 0)} iterations; eval.csv: "
             + ("identical" if e_.get("identical") else f"first differs at iteration {e_.get('first_differing_iter')}")
             + ". Details: `repro.json`.\n")
else:
    L.append("No rerun was compared (`analysis/repro.json` missing; run_sweep.sh makes one unless REPRO=0).\n")
L.append("## Learner steps per round\n")
if spr_iter:
    L.append(f"Training batches (mean per iteration, valid runs): {min(spr_iter):.2f} – {max(spr_iter):.2f}, "
             f"median {np.median(spr_iter):.2f}. Single eval games: {np.percentile(spr_game, 5):.2f} – "
             f"{np.percentile(spr_game, 95):.2f} (5th–95th percentile), extremes {min(spr_game):.2f} – {max(spr_game):.2f}.\n"
             if spr_game else f"Training batches: {min(spr_iter):.2f} – {max(spr_iter):.2f}.\n")
if BEH:
    L.append("## Behaviour vs test opponents (behaviour.py: greedy, fresh random levels)\n")
    L.append("| run | opponent | untrained win | final win | untrained margin | final margin | steps/round untrained → final |")
    L.append("|---|---|---|---|---|---|---|")
    for run, j in sorted(BEH.items()):
        if run not in VALID:
            continue
        last = str(max(int(k) for k in j["by_ckpt"]))
        for o in j.get("opponents", []):
            a0, a1 = j["by_ckpt"].get("0", {}).get(o), j["by_ckpt"].get(last, {}).get(o) if last != "0" else None
            if a0 and a1:
                L.append(f"| {run} | {o} | {a0['win_rate']:.2f} | {a1['win_rate']:.2f} | {a0['margin_mean']:+.0f} | "
                         f"{a1['margin_mean']:+.0f} | {a0['steps_per_round_mean']:.2f} → {a1['steps_per_round_mean']:.2f} |")
    L.append("\nReplays (action sequences and seeds): `analysis/behaviour/replays/<run>.jsonl`; replays vs the training "
             "opponent at iterations 0 and final: `<run>/replays/`.\n")
if SEEDVAR:
    above = sum(sy > bx for _, bx, sy, _, _ in SEEDVAR)
    L.append(f"## Seed variance\n\nIn {above} of {len(SEEDVAR)} settings the between-seed SD of the final eval win rate "
             "is larger than the binomial SD of one eval (figure 10).\n")
L.append("## Figures (`analysis/figs/`)\n")
L += [f"- `{n}`: {t}" for n, t in FIGS]
if NOTES:
    L += ["", "Notes:"] + [f"- {n}" for n in NOTES]
open(os.path.join(A, "sweep_report.md"), "w").write("\n".join(L) + "\n")
print(f"wrote {A}/sweep_report.md, sweep_table.md/.csv, registry.csv, crashes.csv and {len(FIGS)} figures in {FIG}")
