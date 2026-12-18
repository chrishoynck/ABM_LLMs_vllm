"""Train/validation trajectories of the optimization loops, and the CS-thesis prompt comparisons.

Running the module writes all of the figures below (1-3 for the NHB SI, 4 for the CS thesis):

1. BERT regressor, train/val MAE per step (draw_bert, one figure per generator):
   (a) baseline on the teacher corpus, (b) fine-tuned on the minimal-prompt
   corpus, (c) fine-tuned on the human-optimized-prompt corpus. Train and
   validation are overlaid in each panel, mean +/- 1 SD across the seed runs.
   Panel (a) is the same run in both figures: every arm is fine-tuned from the
   teacher regressor (see utils.assessors.ARMS).

2. Post-generation prompt optimization, train/val score per step (draw_post_opt).
   Orange: TextGrad, mean ± SD across seed runs (steps 0-8), from the per-seed
   training_trajectory.csv written by utils.prompt_optimizer. A val point is the
   candidate proposed at that step, before the accept/revert test. A train point
   at step t is the prompt kept after step t (step 0 = initial prompt), scored
   on a fresh batch; train therefore ends at 7.

   Blue: the human-in-the-loop run, one run. Its two panels come from different
   graders, which the caption has to say:

     (a) the ratings the reviewer hand-wrote into each iter_<N>/feedback.md for
         that iteration's 7-agent working batch
     (b) the teacher, on the fixed 20-persona held-out set built by
         `prompt_optimizer --mode tweets-val-sweep` (jobs/humanopt_val20.job)

   iter_1 is left out (its prompt.txt was never saved) and iters 2-10 are
   plotted as steps 1-9.

3. PHQ-9 assessment prompt optimization on the human-optimized corpus, train/val
   MAE per step (draw_phq9_opt). TextGrad only, mean ± SD across the seed runs
   under data/test_post/optimized_phq9_human. Same step convention as (2): val =
   candidate before the accept/revert test, train shifted back one step.

4. CS-thesis figures in the earlier two-panel style (draw_across_seeds,
   draw_postgen_vs_minimal, draw_phq9_prompt_vs_minimal): mean ± SD across seeds for
   the teacher regressor and the PHQ-9 prompt optimizer (`train_val_bert`,
   `train_val_phq9`); teacher score per severity band of the best TextGrad and the
   human-optimized post prompt against the minimal prompt, plus the summary table
   (`Test_post_opt`); MAE and bias per band of the PHQ-9 assessment prompt, minimal vs
   TextGrad (`minimal_vs_opt`).

Run: see src/README.md (Hand-run CLIs).
"""
import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


# ---------------------------------------------------------------------------
# 1. BERT regressor training
# ---------------------------------------------------------------------------

BERT_ROOT = "data/assessors/bert"
BERT_OUT_DIR = f"{BERT_ROOT}/plots"
BASE_STEPS = (2, 20)                   # inclusive, exclusive
FINETUNE_STEPS = (2, 31)               # the fine-tuned arms get the full run
SPLITS = [("train", "Train", "#0072B2", "-"),
          ("val", "Validation", "#d96907", "--")]
BERT_BAND_ALPHA = 0.22

BERT_FIGURES = {
    "qwen": [("teacher", "Qwen3.5-27B", "(a) Baseline (teacher corpus)", BASE_STEPS),
             ("qwen27_minimal", "Qwen3.5-27B", "(b) FT, min. prompt", FINETUNE_STEPS),
             ("qwen27_optimized", "Qwen3.5-27B", "(c) FT, human-opt. prompt", FINETUNE_STEPS)],
    "gemma": [("teacher", "Qwen3.5-27B", "(a) Baseline (teacher corpus)", BASE_STEPS),
              ("gemma4_minimal", "gemma-4-31B-it", "(b) FT, min. prompt", FINETUNE_STEPS),
              ("gemma4_optimized", "gemma-4-31B-it", "(c) FT, human-opt. prompt", FINETUNE_STEPS)],
}


def load_arm(arm, model_short, steps):
    """Mean and SD of the per-step MAE across the arm's seed runs."""
    files = sorted(glob.glob(f"{BERT_ROOT}/{arm}/models/{model_short}_seed*/training_trajectory.csv"))
    if not files:
        raise FileNotFoundError(f"no seed runs under {BERT_ROOT}/{arm}/models/{model_short}_seed*")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[(df["step"] >= steps[0]) & (df["step"] < steps[1])]
    return df, len(files)


def draw_bert(name, panels):
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.1))
    n_seeds = None
    for ax, (arm, model_short, panel_title, steps) in zip(axes, panels):
        df, n_seeds = load_arm(arm, model_short, steps)
        for split, label, color, style in SPLITS:
            agg = (df[df["split"] == split]
                   .groupby("step")["mean_score"]
                   .agg(["mean", "std"]).reset_index().sort_values("step"))
            band = agg["std"].fillna(0.0)
            ax.plot(agg["step"], agg["mean"], color=color, linewidth=1.6,
                    linestyle=style, label=label)
            ax.fill_between(agg["step"], agg["mean"] - band, agg["mean"] + band,
                            color=color, alpha=BERT_BAND_ALPHA, linewidth=0)
        ax.set_xlabel("Step", fontsize=10, labelpad=5)
        ax.grid(True, alpha=0.25)
        ax.set_xlim(steps[0], steps[1] - 1)
        ax.tick_params(labelsize=9)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("MAE", fontsize=10)

    # (b) and (c) are the two fine-tuned arms, so put them on one scale; (a)
    # starts from a randomly initialised MLP and lives an order higher. Both
    # keep their tick labels, so the shared scale is visible rather than implied.
    lo = min(ax.get_ylim()[0] for ax in axes[1:])
    hi = max(ax.get_ylim()[1] for ax in axes[1:])
    for ax in axes[1:]:
        ax.set_ylim(lo, hi)

    axes[0].legend(loc="upper right", frameon=False, fontsize=8,
                   title=f"mean $\\pm$ 1 SD, {n_seeds} seeds", title_fontsize=7)
    fig.tight_layout()

    # Panel labels go under the finished axes rather than in a title with a
    # negative y: at this figure height a fixed offset lands on top of "Step".
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, panel in zip(axes, panels):
        bb = ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
        fig.text(bb.x0 + bb.width / 2, bb.y0 - 0.06, panel[2],
                 ha="center", va="top", fontsize=10)
    os.makedirs(BERT_OUT_DIR, exist_ok=True)
    out = os.path.join(BERT_OUT_DIR, f"train_val_bert_{name}.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"→ {out}")


# ---------------------------------------------------------------------------
# 2. Post-generation prompt optimization (TextGrad vs human)
# ---------------------------------------------------------------------------

TG_DIR    = "data/test_post/optimized_tweets"
HUMAN_DIR = "data/prompt_optimization_h/qwen27_baseline"
TG_MODEL  = "Qwen3.5-27B"
POST_OUT  = f"{TG_DIR}/train_val_post_opt.png"

TG_COLOR        = "#d96907"
HUMAN_COLOR     = "#2e7ebc"
POST_BAND_ALPHA = 0.2
XMAX            = 9


def textgrad_runs(split, run_dir=TG_DIR):
    """Per-seed scores as a step x seed table."""
    files = sorted(glob.glob(f"{run_dir}/{TG_MODEL}_seed*/training_trajectory.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[df["split"] == split].copy()
    if split == "train":
        # The optimizer logs a train row as step+1, but it scores the prompt in
        # use *before* that step's update, so logged step 1 is the initial prompt.
        df["step"] -= 1
    return df.pivot(index="step", columns="seed", values="mean_score").sort_index()


def human_series(split):
    """{step: mean score} for the human run, iter_1 dropped and later iters
    renumbered (iter_N -> step N-1)."""
    if split == "val":
        df = pd.read_csv(f"{HUMAN_DIR}/val20/trajectory.csv")
        by_iter = dict(zip(df["iter"], df["mean_score"]))
    else:
        by_iter = {}
        for i in range(11):
            # e.g. "scores: 7.2, 6.0, 7, ..." — one rating per batch agent.
            # iter_1/2 use the template's "test_score" label for the same list.
            for line in open(f"{HUMAN_DIR}/iter_{i}/feedback.md", encoding="utf-8"):
                key, _, rest = line.partition(":")
                if key.strip().lower() not in ("scores", "test_score"):
                    continue
                vals = [float(v) for v in re.findall(r"\d+(?:\.\d+)?", rest)]
                if vals:
                    by_iter[i] = sum(vals) / len(vals)
                break
    return {(i - 1 if i > 1 else i): v for i, v in by_iter.items() if i != 1}


def draw_post_opt():
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), sharey=True)
    for split, ax, title in [("train", axes[0], "(a) Training"),
                             ("val", axes[1], "(b) Validation")]:
        runs = textgrad_runs(split)
        mean, sd = runs.mean(axis=1), runs.std(axis=1)
        ax.fill_between(runs.index, mean - sd, mean + sd, color=TG_COLOR,
                        alpha=POST_BAND_ALPHA, linewidth=0)
        ax.plot(runs.index, mean, color=TG_COLOR, linewidth=2.0,
                label="TextGrad (mean ± SD)")

        human = human_series(split)
        steps = sorted(human)
        ax.plot(steps, [human[s] for s in steps], color=HUMAN_COLOR, linewidth=2.0,
                marker="o", markersize=4, label="Human" if split == "train" else None)
        print(f"[{split}] human " + ", ".join(f"{s}: {v:.2f}" for s, v in sorted(human.items())))

        ax.set_xlabel("Step")
        ax.set_title(title, y=-0.35)
        ax.set_xlim(-0.3, XMAX + 0.3)
        ax.grid(True, alpha=0.25)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Score")
    axes[0].legend(loc="lower right", fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(POST_OUT, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {POST_OUT}")


# ---------------------------------------------------------------------------
# 3. PHQ-9 assessment prompt optimization (TextGrad, human-optimized corpus)
# ---------------------------------------------------------------------------

PHQ9_DIR = "data/test_post/optimized_phq9_human"
PHQ9_OUT = f"{PHQ9_DIR}/train_val_phq9_opt.png"


def draw_phq9_opt():
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), sharey=True)
    for split, ax, title in [("train", axes[0], "(a) Training"),
                             ("val", axes[1], "(b) Validation")]:
        runs = textgrad_runs(split, PHQ9_DIR)
        mean, sd = runs.mean(axis=1), runs.std(axis=1)
        ax.fill_between(runs.index, mean - sd, mean + sd, color=TG_COLOR,
                        alpha=POST_BAND_ALPHA, linewidth=0)
        ax.plot(runs.index, mean, color=TG_COLOR, linewidth=2.0)
        print(f"[{split}] {runs.shape[1]} seeds, mean " +
              ", ".join(f"{s}: {v:.2f}" for s, v in mean.items()))

        ax.set_xlabel("Step")
        ax.set_title(title, y=-0.35)
        ax.set_xlim(runs.index.min(), runs.index.max())
        ax.grid(True, alpha=0.25)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("MAE")
    fig.tight_layout()
    fig.savefig(PHQ9_OUT, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {PHQ9_OUT}")


# ---------------------------------------------------------------------------
# 4. CS-thesis figures: mean ± SD across seeds, and optimized vs minimal per severity
# ---------------------------------------------------------------------------

ACROSS_SEEDS_COLOR = "#d96907"
# (folder with <model>_seed*/ runs, output folder, steps drawn [start, end)):
# CS thesis train_val_bert (regressor epochs, first epoch left out) and train_val_phq9 (all steps).
ACROSS_SEEDS_FIGURES = [("data/assessors/bert/teacher/models", "data/assessors/bert/teacher/plots", (2, 20)),
                        ("data/test_post/optimized_phq9", "data/test_post/optimized_phq9", (0, 20))]
SEVERITY_BANDS = [("(0–4)", range(0, 5)), ("(5–9)", range(5, 10)), ("(10–14)", range(10, 15)),
                  ("(15–19)", range(15, 20)), ("(20–27)", range(20, 28))]
MINIMAL_COLOR = "#1f77b4"
POSTGEN_VS_MINIMAL_OUT = "plots/textgrad_human_vs_minimal_score_per_phq9.png"
PHQ9_VS_MINIMAL_OUT = f"data/test_post/optimized_phq9/{TG_MODEL}_minimal_vs_textgrad_per_phq9.png"
PHQ9_VS_MINIMAL_BEST_SEED = 32         # the TextGrad seed drawn as "Best Prompt" dots


def draw_across_seeds(seed_root, out_dir, model_short=TG_MODEL, steps=(2, 20)):
    """Train (a) and validation (b) metric per step, mean ± 1 SD across the seed runs.

    Works for both the regressor runs (MAE per epoch) and the prompt-optimizer runs (MAE or
    teacher score per step); the metric is read off the runs' `test_scores_phq9.csv` columns.
    Seeds without both `training_trajectory.csv` and `test_scores_phq9.csv` are skipped.

    Args:
        seed_root (str): folder holding `<model_short>_seed*/`.
        out_dir (str): folder for `<model_short>_mean_sd_<metric>_across_seeds.png`.
        model_short (str): run-folder prefix.
        steps (tuple[int, int]): step range drawn, inclusive start, exclusive end.

    Returns:
        str: the figure path.
    """
    trajs, is_score = [], None
    for d in sorted(glob.glob(os.path.join(seed_root, f"{model_short}_seed*"))):
        traj, per = os.path.join(d, "training_trajectory.csv"), os.path.join(d, "test_scores_phq9.csv")
        if not (os.path.isfile(traj) and os.path.isfile(per)):
            print(f"[skip] {d}: missing training_trajectory.csv or test_scores_phq9.csv")
            continue
        if is_score is None:
            is_score = "avg_score" in pd.read_csv(per).columns
        trajs.append(pd.read_csv(traj))
    if not trajs:
        raise FileNotFoundError(f"no seed runs under {seed_root}/{model_short}_seed*")
    label = "Score" if is_score else "MAE"
    long = pd.concat(trajs, ignore_index=True)
    long = long[(long["step"] >= steps[0]) & (long["step"] < steps[1])]

    fig, axes = plt.subplots(1, 2, figsize=(7, 3), sharey=True)
    for split, ax, title in [("train", axes[0], "(a) Training"), ("val", axes[1], "(b) Validation")]:
        sub = long[long["split"] == split]
        if sub.empty:
            ax.set_xlabel("Step")
            ax.set_ylabel(label)
            continue
        agg = sub.groupby("step")["mean_score"].agg(["mean", "std"]).reset_index().sort_values("step")
        band = agg["std"].fillna(0.0)
        ax.plot(agg["step"], agg["mean"], color=ACROSS_SEEDS_COLOR, linewidth=2.0,
                label=f"Mean across {len(trajs)} seeds")
        ax.fill_between(agg["step"], agg["mean"] - band, agg["mean"] + band,
                        color=ACROSS_SEEDS_COLOR, alpha=BERT_BAND_ALPHA, linewidth=0,
                        label="±1 SD across seeds")
        ax.set_xlabel("Step")
        if split == "train":
            ax.set_ylabel(label)
        ax.set_title(title, y=-0.35)
        ax.grid(True, alpha=0.25)
        ax.set_xlim(max(steps[0], sub["step"].min()), min(steps[1], sub["step"].max()))
        ax.set_axisbelow(True)
    fig.tight_layout()
    out = os.path.join(out_dir, f"{model_short}_mean_sd_{label.lower()}_across_seeds.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return out


def _band_means(df, col):
    """Sample-weighted mean of `col` per severity band of a per-level scores table."""
    out = {}
    for label, rng in SEVERITY_BANDS:
        sub = df[df["phq9"].isin(list(rng))]
        if not sub.empty:
            out[label] = float(np.average(sub[col].to_numpy(float), weights=sub["n_samples"].to_numpy(float)))
    return out


def _band_sds(raw, labels, col="score"):
    """Per-band SD (ddof=1) of a per-block column; 0 for bands with fewer than 2 blocks."""
    sds = []
    for label in labels:
        vals = raw[raw["phq9"].isin(list(dict(SEVERITY_BANDS)[label]))][col]
        sds.append(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)
    return sds


def draw_postgen_vs_minimal(out=POSTGEN_VS_MINIMAL_OUT, seeds=(24, 25, 28, 29, 53)):
    """Teacher score per severity band: best TextGrad (a) and human-optimized (b), each beside the minimal prompt.

    All prompts are scored on the same held-out set (`test_raw_scores.csv` of each run).
    Also prints the CS-thesis summary table (overall score ± SD) as text and LaTeX: the
    TextGrad mean is ± SD across seeds, the other rows ± in-sample SD over posts.

    Args:
        out (str): figure path.
        seeds (tuple[int]): TextGrad post-generation runs.
    """
    def scores(d):
        return pd.read_csv(os.path.join(d, "test_scores_phq9.csv"))

    def raw(d):
        return pd.read_csv(os.path.join(d, "test_raw_scores.csv"))

    def overall(df):
        return float(np.average(df["avg_score"].to_numpy(float), weights=df["n_samples"].to_numpy(float)))

    tg = {}
    for s in seeds:
        d = os.path.join(TG_DIR, f"{TG_MODEL}_seed{s}")
        tg[s] = {"scores": scores(d), "raw": raw(d)}
        tg[s]["overall"] = overall(tg[s]["scores"])
    best = max(tg, key=lambda s: tg[s]["overall"])
    print(f"TextGrad best seed: {best}  (overall score = {tg[best]['overall']:.3f})")
    min_dir, hum_dir = f"{HUMAN_DIR}/iter_0", f"{HUMAN_DIR}/iter_10"
    min_sc, min_raw, hum_sc, hum_raw = scores(min_dir), raw(min_dir), scores(hum_dir), raw(hum_dir)

    best_pc = _band_means(tg[best]["scores"], "avg_score")
    labels = [lbl for lbl, _ in SEVERITY_BANDS if lbl in best_pc]
    x, width = np.arange(len(labels)), 0.40
    min_pc, hum_pc = _band_means(min_sc, "avg_score"), _band_means(hum_sc, "avg_score")
    min_vals, min_sd = [min_pc[l] for l in labels], _band_sds(min_raw, labels)

    fig, (ax_tg, ax_hu) = plt.subplots(1, 2, figsize=(7.6, 3.8), sharey=True)
    for ax, vals, sd, name in [(ax_tg, [best_pc[l] for l in labels], _band_sds(tg[best]["raw"], labels), "TextGrad (best)"),
                               (ax_hu, [hum_pc[l] for l in labels], _band_sds(hum_raw, labels), "Human")]:
        ax.bar(x - width / 2, vals, width, color=TG_COLOR, edgecolor="white",
               linewidth=0.8, alpha=0.85, label=name, zorder=2)
        ax.bar(x + width / 2, min_vals, width, color=MINIMAL_COLOR, edgecolor="white",
               linewidth=0.8, alpha=0.85, label="Minimal", zorder=2)
        ax.errorbar(x - width / 2, vals, yerr=sd, fmt="none", ecolor="black",
                    capsize=3.5, elinewidth=1.2, zorder=5)
        ax.errorbar(x + width / 2, min_vals, yerr=min_sd, fmt="none", ecolor="black",
                    capsize=3.5, elinewidth=1.2, zorder=5)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
        ax.set_xlabel("Depression severity", labelpad=8)
        ax.grid(True, axis="y", alpha=0.25); ax.set_axisbelow(True)
        ax.legend(handles=[Patch(facecolor=TG_COLOR, label=name), Patch(facecolor=MINIMAL_COLOR, label="Minimal")],
                  fontsize=8, frameon=False, ncol=2, loc="upper center",
                  columnspacing=1.2, handlelength=1.4)
    ax_tg.set_ylabel("Score")
    ax_tg.set_ylim(0, 10)
    ax_tg.set_title("(a) TextGrad", y=-0.42)
    ax_hu.set_title("(b) Human", y=-0.42)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")

    def sd_all(r):
        return float(r["score"].std(ddof=1))

    overalls = np.array([tg[s]["overall"] for s in seeds], float)
    rows = [("TextGrad (mean across seeds)", overalls.mean(), overalls.std(ddof=1)),
            (f"TextGrad (best, seed {best})", tg[best]["overall"], sd_all(tg[best]["raw"])),
            ("Minimal (iter_0)", overall(min_sc), sd_all(min_raw)),
            ("Human (iter_10)", overall(hum_sc), sd_all(hum_raw))]
    print("\n=== Overall score on the shared test set (SD: TextGrad mean = across seeds, others = in-sample) ===")
    for name, m, sd in rows:
        print(f"  {name:<30} {m:.2f} ± {sd:.2f}")
    lines = ["\\begin{tabular}{lc}", "\\toprule", "Prompt & Score \\\\", "\\midrule"]
    lines += [f"{name.replace('_', chr(92) + '_')} & ${m:.2f} \\pm {sd:.2f}$ \\\\" for name, m, sd in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    print("\n".join(lines))


def draw_phq9_prompt_vs_minimal(out=PHQ9_VS_MINIMAL_OUT, seeds=(23, 24, 25, 32, 33),
                                eval_subdir="eval_on_test_blocks_seed35",
                                minimal_subdir="eval_on_test_blocks_seed35_minimal", minimal_seed=23):
    """MAE (a) and bias (b) per severity band of the PHQ-9 assessment prompt: minimal vs TextGrad.

    Both scored on the same held-out MentalBERT test blocks (run_phq9_on_bert_testset.sh).
    Bars: minimal prompt and the TextGrad mean over seeds; dots: one seed
    (`PHQ9_VS_MINIMAL_BEST_SEED`). The minimal-prompt run sits under the seed-23 folder.

    Args:
        out (str): figure path.
        seeds (tuple[int]): TextGrad assessment-prompt runs.
        eval_subdir (str): per-seed folder with the optimized prompt's held-out scores.
        minimal_subdir (str): folder (under `minimal_seed`) with the minimal prompt's scores.
        minimal_seed (int): run folder holding the minimal-prompt scores.
    """
    base = "data/test_post/optimized_phq9"
    opt_mae, opt_bias = {}, {}
    for s in seeds:
        df = pd.read_csv(os.path.join(base, f"{TG_MODEL}_seed{s}", eval_subdir, "test_scores_phq9.csv"))
        opt_mae[s], opt_bias[s] = _band_means(df, "avg_mae"), _band_means(df, "avg_bias")
    mdf = pd.read_csv(os.path.join(base, f"{TG_MODEL}_seed{minimal_seed}", minimal_subdir, "test_scores_phq9.csv"))
    min_mae, min_bias = _band_means(mdf, "avg_mae"), _band_means(mdf, "avg_bias")

    labels = [lbl for lbl, _ in SEVERITY_BANDS if lbl in next(iter(opt_mae.values()))]
    x, w = np.arange(len(labels)), 0.38
    fig, (ax_mae, ax_bias) = plt.subplots(1, 2, figsize=(7, 3.0), sharex=False)
    for ax, opt, mn, ylabel, title in [(ax_mae, opt_mae, min_mae, "MAE", "(a) MAE by severity"),
                                       (ax_bias, opt_bias, min_bias, "Bias", "(b) Bias by severity")]:
        if ax is ax_bias:
            ax.axhline(0, color="black", lw=1.0, alpha=0.7)
        ax.bar(x - w / 2, [mn[l] for l in labels], w, color=MINIMAL_COLOR, alpha=1, label="Minimal Prompt")
        ax.bar(x + w / 2, [np.mean([opt[s][l] for s in opt if l in opt[s]]) for l in labels], w,
               color=TG_COLOR, alpha=1, label="TextGrad (mean)")
        ax.scatter(x + w / 2, [opt[PHQ9_VS_MINIMAL_BEST_SEED].get(l, np.nan) for l in labels],
                   color="#888888", s=50, alpha=0.9, edgecolor="black", linewidth=0.6, zorder=4,
                   label="Best Prompt")
        ax.set_ylabel(ylabel); ax.set_title(title, y=-0.42)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
        ax.set_xlabel("Depression severity", labelpad=8)
        ax.grid(True, axis="y", alpha=0.25); ax.set_axisbelow(True)
    ax_mae.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    for name, panels in BERT_FIGURES.items():
        draw_bert(name, panels)
    draw_post_opt()
    draw_phq9_opt()
    for seed_root, out_dir, steps in ACROSS_SEEDS_FIGURES:
        draw_across_seeds(seed_root, out_dir, steps=steps)
    draw_postgen_vs_minimal()
    draw_phq9_prompt_vs_minimal()
