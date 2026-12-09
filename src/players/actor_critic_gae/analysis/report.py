"""Diagnostics tables and figures for a GAE actor-critic sweep, from metrics.csv / eval.csv of every run,
<sweep>/analysis/posthoc/*.json (posthoc.py) and, if present, <sweep>/analysis/repro/*.

    python report.py <sweep_dir>     (writes <sweep>/analysis/tables.md, summary.json, figs/*.png)

The sweep's grid must be lam x alpha x seed (grid.tsv columns lam, alpha, seed; runs named lam<l>_lr<a>_s<s>), trained
for 2000 iterations: the late-training checks look at iterations 1500-2000. LEARN_MIN (env, default 0.65) is the
last-5 eval win rate a run must reach to count as having learned. REPORT_OUT (env) writes the output elsewhere.
"""
import csv
import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import sys  # noqa: E402
SW = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(SW, "analysis")
OUT = os.environ.get("REPORT_OUT", A)
FIG = os.path.join(OUT, "figs")
os.makedirs(FIG, exist_ok=True)
import yaml  # noqa: E402
OPPONENT = yaml.safe_load(open(os.path.join(SW, "sweep.yaml")))["config"]["opponent"]

_grid = list(csv.DictReader(open(os.path.join(SW, "grid.tsv")), delimiter="\t"))
LAMS = list(dict.fromkeys(g["lam"] for g in _grid))       # in grid order
LRS = list(dict.fromkeys(g["alpha"] for g in _grid))
SEEDS = list(dict.fromkeys(g["seed"] for g in _grid))
LAST5 = [1600, 1700, 1800, 1900, 2000]
_PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e5cd9", "#e0457b", "#5c6b7a"]
LAM_COLOR = {lam: _PALETTE[i % len(_PALETTE)] for i, lam in enumerate(LAMS)}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}   # two-sided 95% t quantiles by degrees of freedom

# ---- thresholds (stated in the report) ----
LEARN_MIN = float(os.environ.get("LEARN_MIN", 0.65))   # last-5 greedy eval win rate must reach this ...
LEARN_ABOVE_BASE = 0.15     # ... and beat the iteration-0 (untrained) greedy baseline by this much
CLIMB = 0.03                # training win rate rising more than this over iters 1500-2000 = still climbing
COLLAPSE_H = 0.1            # entropy below this (nats) within the first 500 iterations = premature collapse
NEAR_UNIFORM = 0.95         # sampled-policy entropy / log(#legal) above this at every late checkpoint = near-uniform
EV_MIN = 0.05               # explained variance at the 1500/1900 checkpoints must exceed this
KL_HIGH = 0.05              # mean per-100-update KL drift above this: policy moving a lot (see text)
GAP_LARGE = 0.30            # eval - train win rate above this = large gap (policy still high-entropy)
GAP_NEG = -0.05             # eval below train by more than this = suspicious
IMMEDIATE_END = 0.5         # fraction of turns ended with the first decision, while other actions were legal

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "lines.linewidth": 2})


def read_csv(path):
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    out = {}
    for k in rows[0]:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[k]))
            except (TypeError, ValueError):
                vals.append(float("nan"))
        out[k] = np.array(vals)
    return out


def mean_ci(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    if not xs:
        return float("nan"), float("nan"), 0
    m = float(np.mean(xs))
    if len(xs) < 2:
        return m, float("nan"), len(xs)
    h = T95[len(xs) - 1] * float(np.std(xs, ddof=1)) / math.sqrt(len(xs))
    return m, h, len(xs)


def slope_delta(x, y):
    """Change predicted by a least-squares line over the span of x."""
    if len(x) < 3:
        return float("nan")
    b = np.polyfit(x, y, 1)[0]
    return float(b * (x[-1] - x[0]))


# ---------------------------------------------------------------- per-run analysis
grid = list(csv.DictReader(open(os.path.join(SW, "grid.tsv")), delimiter="\t"))
runs = {}
for g in grid:
    name = g["run_name"]
    d = os.path.join(SW, name)
    r = {"name": name, "lam": g["lam"], "lr": g["alpha"], "seed": g["seed"], "flags": [], "notes": []}
    m, e = read_csv(os.path.join(d, "metrics.csv")), read_csv(os.path.join(d, "eval.csv"))
    r["m"], r["e"] = m, e
    r["done"] = os.path.isfile(os.path.join(d, "DONE"))
    last_it = int(m["iter"][-1]) if m and len(m.get("iter", [])) else 0
    r["last_iter"] = last_it
    r["complete"] = r["done"] and last_it == 2000 and e is not None and 2000 in set(e["iter"].astype(int))
    r["nan"] = any(not np.all(np.isfinite(v)) for v in (m or {}).values()) or \
        any(not np.all(np.isfinite(v)) for v in (e or {}).values())
    pj = os.path.join(A, "posthoc", name + ".json")
    r["post"] = json.load(open(pj)) if os.path.isfile(pj) else None
    p = r["post"]

    # ---- validity
    if not r["complete"]:
        r["flags"].append(("V", f"incomplete: stopped at iter {last_it} (Java crash in Board.copy during Game.init)"
                           if not r["done"] else "incomplete"))
    if r["nan"]:
        r["flags"].append(("V", "NaN/inf in metrics"))
    r["determinism"] = None
    if p:
        checks = [(int(it), g_["win_rate"], g_.get("eval_csv_win_rate")) for it, g_ in p["greedy"].items()
                  if g_.get("eval_csv_win_rate") is not None]
        r["determinism"] = all(abs(a - b) < 1e-9 for _, a, b in checks) if checks else None
        r["det_detail"] = checks
        r["replay_absdiff"] = float(np.mean([abs(a - b) for _, a, b in checks])) if checks else float("nan")
        if r["determinism"] is False:
            # opponent search runs on GameState copies seeded with new Random(): games are not reproducible, so this
            # is a sweep-wide property of the environment, recorded but not used to drop runs (see REPORT.md)
            r["notes"].append(f"replay differs from eval.csv (mean |diff| {r['replay_absdiff']:.3f})")

    # ---- learning
    ew = dict(zip(e["iter"].astype(int), e["win_rate"])) if e is not None else {}
    last5 = [ew[i] for i in LAST5 if i in ew]
    r["last5_win"] = float(np.mean(last5)) if len(last5) == 5 else float("nan")
    r["base_greedy"] = p["greedy"]["0"]["win_rate"] if p else float("nan")
    r["base_sampled"] = p["sampled"]["0"]["win_rate"] if p and "0" in p["sampled"] else float("nan")
    r["base_margin"] = p["greedy"]["0"]["margin_mean"] if p else float("nan")
    if p:
        late = [p["greedy"][str(i)] for i in LAST5 if str(i) in p["greedy"]]
        r["last5_margin"] = float(np.mean([x["margin_mean"] for x in late])) if len(late) == 5 else float("nan")
        r["last5_norm_margin"] = float(np.mean([x["norm_margin_mean"] for x in late])) if len(late) == 5 else float("nan")
    else:
        r["last5_margin"] = r["last5_norm_margin"] = float("nan")
    if r["complete"] and np.isfinite(r["last5_win"]):
        if r["last5_win"] < LEARN_MIN or (np.isfinite(r["base_greedy"]) and r["last5_win"] - r["base_greedy"] < LEARN_ABOVE_BASE):
            r["flags"].append(("L", f"did not learn: last-5 eval {r['last5_win']:.2f} vs iter-0 {r['base_greedy']:.2f}"))
    if m and last_it >= 2000:
        sel = (m["iter"] > 1500) & (m["iter"] <= 2000)
        r["train_climb"] = slope_delta(m["iter"][sel], m["win_rate"][sel])
        es = [(i, ew[i]) for i in (1500, 1600, 1700, 1800, 1900, 2000) if i in ew]
        r["eval_climb"] = slope_delta(np.array([a for a, _ in es], float), np.array([b for _, b in es])) if len(es) == 6 else float("nan")
        if r["train_climb"] > CLIMB:
            r["notes"].append(f"still climbing (train win +{r['train_climb']:.2f} over 1500-2000)")
    else:
        r["train_climb"] = r["eval_climb"] = float("nan")

    # ---- diagnostics
    if m:
        h = m["entropy"]
        r["H_first"], r["H_min"], r["H_last"] = float(h[0]), float(np.nanmin(h)), float(np.mean(h[-10:]))
        early = m["iter"] <= 500
        if np.nanmin(h[early]) < COLLAPSE_H:
            r["flags"].append(("D", f"entropy collapse (min {np.nanmin(h[early]):.3f} by iter 500)"))
        c = m["critic_loss"]
        r["closs_first"], r["closs_last"] = float(np.mean(c[:10])), float(np.mean(c[-10:]))
        sel = (m["iter"] > 1600) & (m["iter"] <= 2000)
        r["train_last"] = float(np.mean(m["win_rate"][sel])) if sel.any() else float("nan")
        r["moves_train_first"], r["moves_train_last"] = float(np.mean(m["moves_per_game"][:10])), float(np.mean(m["moves_per_game"][-10:]))
    if p:
        s = p["sampled"]
        r["nH"] = {int(k): v["entropy"] / max(v["log_legal"], 1e-9) for k, v in s.items()}
        r["ev"] = {int(k): v["explained_var"] for k, v in s.items()}
        r["kl100"] = {int(k): v["kl_next100"] for k, v in s.items() if "kl_next100" in v}
        late_ev = [r["ev"][k] for k in (1500, 1900) if k in r["ev"]]
        if r["complete"] and late_ev and max(late_ev) <= EV_MIN:
            r["flags"].append(("D", f"critic uninformative (EV {', '.join(f'{x:+.2f}' for x in late_ev)} at iters 1500/1900)"))
        late_nh = [r["nH"][k] for k in (1000, 1500, 1900) if k in r["nH"]]
        if late_nh and min(late_nh) > NEAR_UNIFORM:
            r["notes"].append(f"sampled policy near-uniform (H/log|A| >= {min(late_nh):.2f})")
        kls = list(r["kl100"].values())
        r["kl100_mean"] = float(np.mean(kls)) if kls else float("nan")
        if kls and r["kl100_mean"] > KL_HIGH:
            r["flags"].append(("D", f"large policy drift (mean KL per 100 updates {r['kl100_mean']:.3f})"))
        if r["complete"] and np.isfinite(r.get("train_last", np.nan)):
            r["gap"] = r["last5_win"] - r["train_last"]
            if r["gap"] < GAP_NEG:
                r["flags"].append(("D", f"eval below training ({r['last5_win']:.2f} vs {r['train_last']:.2f})"))
            elif r["gap"] > GAP_LARGE:
                r["notes"].append(f"large eval-train gap (+{r['gap']:.2f})")
        else:
            r["gap"] = float("nan")
        fin = p["greedy"][str(max(int(k) for k in p["greedy"]))]
        g0 = p["greedy"]["0"]
        r["beh"] = {"len0": g0["length_mean"], "len": fin["length_mean"], "imm0": g0["immediate_end_frac"],
                    "imm": fin["immediate_end_frac"], "end0": g0["action_freq"].get("END_TURN", 0),
                    "end": fin["action_freq"].get("END_TURN", 0), "rep": fin["max_repeat_mean"],
                    "rep_max": fin["max_repeat_max"], "freq": fin["action_freq"], "freq0": g0["action_freq"],
                    "turns": fin["turns_mean"], "own": fin["own_mean"], "opp": fin["opp_mean"],
                    "own0": g0["own_mean"], "opp0": g0["opp_mean"], "sat": fin["saturated_frac"]}
        if fin["immediate_end_frac"] > IMMEDIATE_END:
            r["notes"].append(f"ends {100 * fin['immediate_end_frac']:.0f}% of turns immediately")
    runs[name] = r

# ---------------------------------------------------------------- reproducibility reruns
COMPARE = ["actor_loss", "critic_loss", "entropy", "value_mean", "return_mean", "td_error_abs", "win_rate",
           "moves_per_game"]
repro = {}
for d in sorted(os.listdir(os.path.join(A, "repro"))) if os.path.isdir(os.path.join(A, "repro")) else []:
    rm, re_ = read_csv(os.path.join(A, "repro", d, "metrics.csv")), read_csv(os.path.join(A, "repro", d, "eval.csv"))
    if not rm or len(rm.get("iter", [])) == 0:
        continue
    orig_name = d.replace("_again", "")
    om, oe = runs[orig_name]["m"], runs[orig_name]["e"]
    n = min(len(rm["iter"]), int(np.sum(om["iter"] <= 200)))
    diff = max(float(np.max(np.abs(rm[k][:n] - om[k][:n]))) for k in COMPARE)
    ev_match = None
    if re_ is not None and len(re_.get("iter", [])):
        oev = dict(zip(oe["iter"].astype(int), oe["win_rate"]))
        ev_match = all(abs(w - oev.get(int(i), -1)) < 1e-9 for i, w in zip(re_["iter"], re_["win_rate"]))
    repro[d] = {"orig": orig_name, "rows": n, "max_abs_diff": diff, "eval_match": ev_match, "m": rm,
                "kl_mean": float(np.mean(rm["approx_kl"])), "kl_max": float(np.max(rm["approx_kl"])),
                "kl_median": float(np.median(rm["approx_kl"])),
                "gn_mean": float(np.mean(rm["grad_norm_actor"])), "gn_max": float(np.max(rm["grad_norm_actor"])),
                "gnc_mean": float(np.mean(rm["grad_norm_critic"])),
                "ev_first": float(np.mean(rm["explained_var"][:3])), "ev_last": float(np.mean(rm["explained_var"][-3:]))}
if "lam0_lr1e-3_s0_again" in repro and "lam0_lr1e-3_s0" in repro:
    a, b = repro["lam0_lr1e-3_s0"]["m"], repro["lam0_lr1e-3_s0_again"]["m"]
    n = min(len(a["iter"]), len(b["iter"]))
    repro_twice = max(float(np.max(np.abs(a[k][:n] - b[k][:n]))) for k in COMPARE + ["approx_kl", "explained_var"])
else:
    repro_twice = None

# ---------------------------------------------------------------- selection
HARD = {"V", "L", "D"}
valid = {n: r for n, r in runs.items() if not any(c in HARD for c, _ in r["flags"])}
settings = []
for lam in LAMS:
    for lr in LRS:
        rs = [runs[f"lam{lam}_lr{lr}_s{s}"] for s in SEEDS]
        ok = [r for r in rs if r["name"] in valid]
        w, wh, n = mean_ci([r["last5_win"] for r in ok])
        mg, mh, _ = mean_ci([r["last5_margin"] for r in ok])
        nm, nmh, _ = mean_ci([r["last5_norm_margin"] for r in ok])
        settings.append({"lam": lam, "lr": lr, "n_valid": n, "win": w, "win_h": wh, "margin": mg, "margin_h": mh,
                         "nmargin": nm, "nmargin_h": nmh,
                         "dropped": [(r["seed"], "; ".join(t for _, t in r["flags"])) for r in rs if r["name"] not in valid]})
ranked = sorted([s for s in settings if s["n_valid"] > 0], key=lambda s: (-s["win"], -s["margin"]))
unranked = [s for s in settings if s["n_valid"] == 0]


# ---------------------------------------------------------------- figures
def fmt_lr(lr):
    return lr


def fig_eval_curves():
    fig, axes = plt.subplots(len(LAMS), len(LRS), figsize=(4 * len(LRS), 2.75 * len(LAMS)), sharex=True, sharey=True, squeeze=False)
    for i, lam in enumerate(LAMS):
        for j, lr in enumerate(LRS):
            ax = axes[i, j]
            ax.axhline(0.5, color=MUTED, lw=1, ls="--")
            for k, s in enumerate(SEEDS):
                r = runs[f"lam{lam}_lr{lr}_s{s}"]
                if r["e"] is None:
                    continue
                x = np.concatenate([[0], r["e"]["iter"]])
                y = np.concatenate([[r["base_greedy"]], r["e"]["win_rate"]])
                ls = "-" if r["name"] in valid else ":"
                ax.plot(x, y, ls, color=LAM_COLOR[lam], alpha=max(0.3, 1 - 0.27 * k), lw=1.6,
                        label=f"seed {s}" + ("" if r["name"] in valid else " (dropped)"))
            ax.set_title(f"λ={lam}, lr={fmt_lr(lr)}")
            ax.set_ylim(-0.02, 1.02)
            if i == 3:
                ax.set_xlabel("iteration")
            if j == 0:
                ax.set_ylabel("greedy eval win rate")
            ax.legend(fontsize=7, loc="lower right", frameon=False)
    fig.suptitle(f"Greedy eval win rate vs {OPPONENT} (200 fixed games; point at 0 = untrained network, dashed = 50%)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "eval_curves.png"), dpi=110)
    plt.close(fig)


def by_lambda_panel(ax, getter, title, ylabel, hline=None):
    for lam in LAMS:
        xs_all = []
        for lr in LRS:
            for s in SEEDS:
                r = runs[f"lam{lam}_lr{lr}_s{s}"]
                xy = getter(r)
                if xy is None:
                    continue
                x, y = xy
                ax.plot(x, y, color=LAM_COLOR[lam], alpha=0.18, lw=1)
                xs_all.append((x, y))
        if xs_all:
            common = xs_all[0][0]
            ys = [np.interp(common, x, y) for x, y in xs_all]
            ax.plot(common, np.mean(ys, 0), color=LAM_COLOR[lam], lw=2.2, label=f"λ={lam}")
    if hline is not None:
        ax.axhline(hline, color=MUTED, lw=1, ls="--")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("iteration")
    ax.legend(fontsize=8, frameon=False)


def smooth(y, k=5):
    if len(y) < k:
        return y
    return np.convolve(y, np.ones(k) / k, mode="valid")


def fig_diagnostics():
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))

    def ev(r):
        if not r.get("ev"):
            return None
        k = sorted(r["ev"])
        return np.array(k, float), np.array([r["ev"][i] for i in k])

    def closs(r):
        if not r["m"]:
            return None
        return smooth(r["m"]["iter"]), smooth(r["m"]["critic_loss"])

    def nh(r):
        if not r.get("nH"):
            return None
        k = sorted(r["nH"])
        return np.array(k, float), np.array([r["nH"][i] for i in k])

    def ent(r):
        if not r["m"]:
            return None
        return smooth(r["m"]["iter"]), smooth(r["m"]["entropy"])

    def kl(r):
        if not r.get("kl100"):
            return None
        k = sorted(r["kl100"])
        return np.array(k, float), np.array([r["kl100"][i] for i in k])

    def gap(r):
        if not r["m"] or r["e"] is None or len(r["e"]["iter"]) == 0:
            return None
        it = r["e"]["iter"]
        tr = np.array([np.mean(r["m"]["win_rate"][(r["m"]["iter"] > i - 100) & (r["m"]["iter"] <= i)]) for i in it])
        return it, r["e"]["win_rate"] - tr

    by_lambda_panel(axes[0, 0], ev, "Critic explained variance (sampled games, per checkpoint)", "1 − Var(G−V)/Var(G)", 0)
    by_lambda_panel(axes[0, 1], closs, "Critic loss (training, smoothed)", "0.5·MSE")
    by_lambda_panel(axes[0, 2], kl, "Policy drift: KL(π_k ‖ π_k+100) on sampled states", "nats per 100 updates")
    by_lambda_panel(axes[1, 0], ent, "Policy entropy (training batches, smoothed)", "nats")
    by_lambda_panel(axes[1, 1], nh, "Entropy / log(#legal actions) (1 = uniform)", "normalised entropy", 1)
    by_lambda_panel(axes[1, 2], gap, "Greedy eval − sampled training win rate", "win-rate gap", 0)
    fig.suptitle("Training diagnostics by GAE λ (thin = individual runs, thick = mean over lr × seed)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "diagnostics_by_lambda.png"), dpi=110)
    plt.close(fig)


def fig_repro():
    if not repro:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for d, rp in repro.items():
        if d.endswith("_again"):
            continue
        lam = runs[rp["orig"]]["lam"]
        lr = runs[rp["orig"]]["lr"]
        ls = ["-", "--", ":", "-."][LRS.index(lr) % 4] if lr in LRS else "-"
        for ax, key in zip(axes, ["approx_kl", "grad_norm_actor", "explained_var"]):
            ax.plot(rp["m"]["iter"], rp["m"][key], ls, color=LAM_COLOR[lam], lw=1.6, label=f"λ={lam} lr={lr}")
    axes[0].set_title("Per-update KL(π_old ‖ π_new), iters 1-200, seed 0")
    axes[0].set_yscale("log")
    axes[1].set_title("Actor gradient L2 norm (no clipping in code)")
    axes[2].set_title("Explained variance on the training batch")
    axes[2].axhline(0, color=MUTED, lw=1, ls="--")
    for ax in axes:
        ax.set_xlabel("iteration")
    axes[2].legend(fontsize=7, ncol=2, frameon=False)
    fig.suptitle("Instrumented reruns (same seed, same code path; mean of every 10 updates)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "per_update_diagnostics.png"), dpi=110)
    plt.close(fig)


def fig_behaviour():
    names = [n for n in runs if runs[n].get("beh")]
    if not names:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for n in names:
        r = runs[n]
        b = r["beh"]
        c = LAM_COLOR[r["lam"]]
        axes[0].plot([0, 1], [b["len0"], b["len"]], "-o", color=c, alpha=0.5, ms=4, lw=1)
        axes[1].plot([0, 1], [b["imm0"], b["imm"]], "-o", color=c, alpha=0.5, ms=4, lw=1)
    for ax, t, yl in [(axes[0], "Agent decisions per game (greedy eval)", "decisions"),
                      (axes[1], "Turns ended with the first decision", "fraction of turns")]:
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["untrained", "final checkpoint"])
        ax.set_title(t)
        ax.set_ylabel(yl)
    for lam in LAMS:
        axes[0].plot([], [], "-o", color=LAM_COLOR[lam], label=f"λ={lam}")
    axes[0].legend(fontsize=8, frameon=False)
    # action-type mix: untrained vs final, pooled over all runs
    keys = ["END_TURN", "MOVE", "RESEARCH_TECH", "SPAWN", "BUILD", "RESOURCE_GATHERING", "ATTACK", "CAPTURE",
            "LEVEL_UP", "BUILD_ROAD"]
    f0 = np.array([np.mean([runs[n]["beh"]["freq0"].get(k, 0) for n in names]) for k in keys])
    f1 = np.array([np.mean([runs[n]["beh"]["freq"].get(k, 0) for n in names]) for k in keys])
    y = np.arange(len(keys))
    axes[2].barh(y - 0.2, f0, 0.38, color="#b6d5f8", label="untrained")
    axes[2].barh(y + 0.2, f1, 0.38, color="#257de0", label="final checkpoint")
    axes[2].set_yticks(y)
    axes[2].set_yticklabels(keys)
    axes[2].invert_yaxis()
    axes[2].set_title("Action-type share of greedy decisions (mean over runs)")
    axes[2].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "behaviour.png"), dpi=110)
    plt.close(fig)


fig_eval_curves()
fig_diagnostics()
fig_repro()
fig_behaviour()

# ---------------------------------------------------------------- summary.json for later use
json.dump({"runs": {n: {k: v for k, v in r.items() if k not in ("m", "e", "post")} for n, r in runs.items()},
           "settings": settings, "repro": {d: {k: v for k, v in rp.items() if k != "m"} for d, rp in repro.items()},
           "repro_twice_max_abs_diff": repro_twice},
          open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)
print("ok")


# ---------------------------------------------------------------- markdown tables
def f(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


L = []
L.append("### Ranking (valid runs only; mean over valid seeds ± 95% t-interval across seeds)\n")
L.append("| rank | λ | lr | valid seeds | last-5 eval win rate | last-5 score margin (pts) | normalised margin (own−opp)/(own+opp) | dropped seeds |")
L.append("|---|---|---|---|---|---|---|---|")
for i, s in enumerate(ranked, 1):
    ci = lambda m, h, d=3: f"{m:.{d}f} ± {h:.{d}f}" if np.isfinite(h) else f"{m:.{d}f} (n=1, no interval)"
    L.append(f"| {i} | {s['lam']} | {s['lr']} | {s['n_valid']}/{len(SEEDS)} | {ci(s['win'], s['win_h'])} | "
             f"{ci(s['margin'], s['margin_h'], 0)} | {ci(s['nmargin'], s['nmargin_h'])} | "
             f"{'; '.join(f's{a}: {b}' for a, b in s['dropped']) or '–'} |")
for s in unranked:
    L.append(f"| – | {s['lam']} | {s['lr']} | 0/{len(SEEDS)} | – | – | – | {'; '.join(f's{a}: {b}' for a, b in s['dropped'])} |")

L.append("\n### Every run\n")
L.append("| run | done | det. | iter-0 greedy / sampled win | last-5 win | last-5 margin | train win 1600-2000 | eval−train | "
         "Δtrain win 1500-2000 | H first→last (nats) | H/log|A| @1900 | EV @0/500/1000/1500/1900 | KL/100 upd (mean) | "
         "critic loss first→last | decisions/game untrained→final | immediate END_TURN | status |")
L.append("|" + "---|" * 17)
for n, r in runs.items():
    ev = r.get("ev", {})
    evs = "/".join(f(ev.get(k), 2, True) for k in (0, 500, 1000, 1500, 1900))
    b = r.get("beh", {})
    status = "; ".join(t for _, t in r["flags"]) or "valid"
    if r["notes"]:
        status += " — notes: " + "; ".join(r["notes"])
    L.append(f"| {n} | {r['last_iter']} | {'yes' if r['determinism'] else ('NO' if r['determinism'] is False else '–')} | "
             f"{f(r['base_greedy'])} / {f(r['base_sampled'])} | {f(r['last5_win'], 3)} | {f(r['last5_margin'], 0, True)} | "
             f"{f(r.get('train_last'))} | {f(r.get('gap'), 2, True)} | {f(r['train_climb'], 2, True)} | "
             f"{f(r.get('H_first'))}→{f(r.get('H_last'))} | {f(r.get('nH', {}).get(1900))} | {evs} | {f(r.get('kl100_mean'), 3)} | "
             f"{f(r.get('closs_first'), 3)}→{f(r.get('closs_last'), 3)} | {f(b.get('len0'), 0)}→{f(b.get('len'), 0)} | "
             f"{f(b.get('imm0'))}→{f(b.get('imm'))} | {status} |")

L.append("\n### Reproducibility reruns (current train.py, iterations 1-200, compared with the sweep's own first 200)\n")
L.append("| rerun | rows compared | max abs diff, 8 metrics | eval @100/200 identical | per-update KL median / mean / max | actor |g| mean / max | critic |g| mean | batch EV first→last |")
L.append("|---|---|---|---|---|---|---|---|")
for d, rp in repro.items():
    L.append(f"| {d} | {rp['rows']} | {rp['max_abs_diff']:.2e} | {rp['eval_match']} | {rp['kl_median']:.2e} / {rp['kl_mean']:.2e} / {rp['kl_max']:.2e} | "
             f"{rp['gn_mean']:.2e} / {rp['gn_max']:.2e} | {rp['gnc_mean']:.2f} | {rp['ev_first']:+.2f}→{rp['ev_last']:+.2f} |")
if repro_twice is not None:
    L.append(f"\nSame seed run twice with the current code (lam0_lr1e-3_s0 vs lam0_lr1e-3_s0_again): max abs diff {repro_twice:.2e}.")

L.append("\n### Behaviour of the final checkpoint (greedy, 200 eval games)\n")
L.append("| run | decisions/game | END_TURN share | immediate END_TURN | longest same-action streak (mean / max) | own score | opp score | top action types |")
L.append("|---|---|---|---|---|---|---|---|")
for n, r in runs.items():
    b = r.get("beh")
    if not b:
        continue
    top = ", ".join(f"{k} {100 * v:.0f}%" for k, v in sorted(b["freq"].items(), key=lambda kv: -kv[1])[:4])
    L.append(f"| {n} | {b['len']:.0f} (untrained {b['len0']:.0f}) | {b['end']:.2f} (untrained {b['end0']:.2f}) | {b['imm']:.2f} | "
             f"{b['rep']:.1f} / {b['rep_max']} | {b['own']:.0f} | {b['opp']:.0f} | {top} |")
open(os.path.join(OUT, "tables.md"), "w").write("\n".join(L) + "\n")
print("tables ok")
