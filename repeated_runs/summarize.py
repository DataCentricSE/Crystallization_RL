"""summary.csv and figures from the raw outputs of repeat_runs.py

  python repeated_runs/summarize.py OUT        # e.g. runs or repeated_runs/results
"""
import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
RUNS = [  # file stem, algorithm, configuration
    ("dqn_optuna", "DQN", "settings/dqn.json, 5000 episodes"), ("ddpg_optuna", "DDPG", "settings/ddpg.json, 5000 episodes"),
    ("ga_paper", "GA", "50 individuals x 10 generations")]
ORDER = ["best_training_episode", "best_individual", "greedy_episode_1600", "greedy_best_checkpoint", "greedy_final_policy"]
BLUE = "#257de0"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "pdf.fonttype": 42})


def read(name):
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)


def savefig(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight"); plt.close(fig)


def wilson(k, n, z=1.959964):
    """95% Wilson score interval of a proportion"""
    p = k / n; c = (p + z * z / 2 / n) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)


def bootstrap(S, B=10000):
    """pointwise 95% percentile interval of the mean over seeds; whole seeds (rows) are resampled"""
    n = len(S); W = np.random.default_rng(1).multinomial(n, np.ones(n) / n, size=B) / n
    q = [np.percentile(W @ S[:, i:i + 250], [2.5, 97.5], axis=0) for i in range(0, S.shape[1], 250)]
    return np.hstack(q)


sd = lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")

table = []
for stem, algo, config in RUNS:
    rows = read(stem + ".csv"); failed = len(read(stem + "_failed.csv"))
    for policy in sorted({r["policy"] for r in rows}, key=ORDER.index):
        q = [r for r in rows if r["policy"] == policy]
        v = lambda k: np.array([float(r[k]) for r in q])
        R, t = v("reward"), v("train_time_s"); met = int(v("all_targets").sum())
        # controlled phase = whole batch minus 30 min cooling and 2 h hold; DDPG only, DQN and GA have a fixed 150 min
        phase = np.array([float(r["time_s"].split()[-1]) - 9000 for r in q]); short = phase < 9000 - 1e-6
        lo, hi = wilson(met, len(q)); is_ddpg = algo == "DDPG"
        table.append(dict(algorithm=algo, config=config, policy=policy, seeds=len(q), crashed_seeds=failed,
                          reward_mean=round(R.mean(), 2), reward_sd=round(sd(R), 2), reward_median=round(float(np.median(R)), 2),
                          reward_min=round(R.min(), 2), reward_max=round(R.max(), 2),
                          **{f"{k}_{m}_um": round(f(v(k)), 2) for k in ("Dv10", "Dv50", "Dv90") for m, f in (("mean", np.mean), ("sd", sd))},
                          seeds_all_targets=met, share_all_targets=round(met / len(q), 3),
                          share_ci95_low=lo, share_ci95_high=hi,
                          seeds_shorter_batch=int(short.sum()) if is_ddpg else "fixed time",
                          seeds_shorter_and_all_targets=int((short & (v("all_targets") == 1)).sum()) if is_ddpg else "fixed time",
                          controlled_phase_mean_min=round(phase.mean() / 60, 1),
                          train_time_mean_s=round(t.mean(), 1), train_time_sd_s=round(sd(t), 1),
                          train_time_min_s=round(t.min(), 1), train_time_max_s=round(t.max(), 1)))
write("summary.csv", table)
for r in table:
    print({k: (float(v) if isinstance(v, np.floating) else v) for k, v in r.items()})

# all agents saved during training, by the episode block they come from
blocks = []
for stem, algo, config in RUNS:
    rows = read(stem + "_saved_models.csv")
    for kind in dict.fromkeys(r["policy"] for r in rows):
        q = [r for r in rows if r["policy"] == kind]; k = sum(int(r["all_targets"]) for r in q); lo, hi = wilson(k, len(q))
        blocks.append(dict(algorithm=algo, config=config, saved_agent=kind, seeds=len(q), reward_mean=round(np.mean([float(r["reward"]) for r in q]), 2),
                           moving_average_mean=round(np.mean([float(r["moving_average"]) for r in q]), 2), seeds_all_targets=k,
                           share_all_targets=round(k / len(q), 3), share_ci95_low=lo, share_ci95_high=hi))
    if rows:
        seeds = {r["seed"] for r in rows}; k = len({r["seed"] for r in rows if r["all_targets"] == "1"}); lo, hi = wilson(k, len(seeds))
        blocks.append(dict(algorithm=algo, config=config, saved_agent="at least one saved agent", seeds=len(seeds), reward_mean="", moving_average_mean="",
                           seeds_all_targets=k, share_all_targets=round(k / len(seeds), 3), share_ci95_low=lo, share_ci95_high=hi))
if blocks:
    write("saved_models_summary.csv", blocks)
    for b in blocks:
        print({k: (float(v) if isinstance(v, np.floating) else v) for k, v in b.items()})


def curves(stem):
    path = os.path.join(OUT, stem + "_curves.npz")
    if not os.path.exists(path):
        return None
    d = np.load(path)
    return np.array([d[k] for k in sorted(d.files, key=lambda k: int(k[4:]))])


def moving(Y, w):
    return np.array([np.convolve(y, np.ones(w) / w, mode="valid") for y in Y])


def learning(ax, Y, window, marker=None):
    """per-seed curves (moving average), mean over the seeds and its 95% bootstrap interval"""
    S = moving(Y, window) if window > 1 else Y
    x = np.arange(window, Y.shape[1] + 1)
    for y in S:
        ax.plot(x, y, color=BLUE, alpha=0.18, lw=0.6)
    m = S.mean(0); lo, hi = bootstrap(S)
    ax.fill_between(x, lo, hi, color=BLUE, alpha=0.2, lw=0)
    ax.plot(x, m, color=BLUE, lw=2, marker=marker, ms=5)
    ax.set_xlim(x[0] if window == 1 else 0, x[-1])
    return m


def handles():
    return [plt.Line2D([], [], color=BLUE, lw=2), plt.Rectangle((0, 0), 1, 1, fc=BLUE, alpha=0.2, lw=0), plt.Line2D([], [], color=BLUE, alpha=0.4, lw=0.8)]


AVERAGE = "Reward, 100-episode moving average (-)"
for stem, name, window, xlabel, ylabel in [
        ("dqn_optuna", "learning_curve_dqn", 100, "Training episode (-)", AVERAGE),
        ("ddpg_optuna", "learning_curve_ddpg", 100, "Training episode (-)", AVERAGE),
        ("ga_paper", "learning_curve_ga", 1, "Generation (-)", "Best fitness in the generation (-)")]:
    Y = curves(stem)
    if Y is None:
        continue
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    learning(ax, Y, window, "o" if window == 1 else None)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    if window == 1:
        ax.set_xticks(range(1, Y.shape[1] + 1)); ax.set_ylim(min(0, Y.min() - 1), 30)
        ax.axhline(28, color=INK2, lw=0.8, ls=(0, (4, 3))); ax.text(Y.shape[1], 28.4, "upper bound: 28", ha="right", va="bottom", color=INK2, fontsize=8)
    ax.legend(handles(), [f"Mean of {len(Y)} seeds", "95% bootstrap CI of the mean", "Individual seeds"], loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, fontsize=8)
    savefig(fig, name)
