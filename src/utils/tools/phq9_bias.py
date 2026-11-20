"""Per-level bias table for the BERT+MLP regressor, and the correction the simulation applies.

The fine-tuned regressor over-predicts low PHQ-9 and under-predicts high PHQ-9
(shrinkage to the mean). Inside the simulation loop that error would feed back into
the next round of posts. This module measures the mean signed error b(k) = mean(pred -
true) at each level k from held-out test pairs (missing levels interpolated), and the
network subtracts b(round(prev_phq9)) from each new prediction, indexed by the score
the posts were written at. Built by scripts/assessment/run_bias_calibration.sh.
"""

import csv
import os

import numpy as np

N_LEVELS = 28  # PHQ-9 sum-score range is 0..27 inclusive


def compute_bias_table(true, pred, n_levels=N_LEVELS, min_count=1):
    """Per-level signed bias b(k) = mean(pred - true | round(true)=k).

    Args:
        true: iterable of ground-truth PHQ-9 labels.
        pred: iterable of raw regressor predictions (same order/length).
        n_levels: number of PHQ-9 levels (28 → 0..27).
        min_count: minimum test points required for a level to be estimated
            directly; sparser levels are interpolated from the populated ones.

    Returns:
        (bias, counts) where bias is a float array of length n_levels (bias[k]
        is the offset to SUBTRACT from a prediction made at true level k) and
        counts[k] is the number of test points at level k.
    """
    true = np.asarray(true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if true.shape != pred.shape:
        raise ValueError(f"true/pred length mismatch: {true.shape} vs {pred.shape}")

    levels = np.arange(n_levels)
    bias = np.full(n_levels, np.nan, dtype=float)
    counts = np.zeros(n_levels, dtype=int)

    k = np.clip(np.round(true).astype(int), 0, n_levels - 1)
    for lvl in levels:
        m = k == lvl
        counts[lvl] = int(m.sum())
        if counts[lvl] >= min_count:
            bias[lvl] = float(np.mean(pred[m] - true[m]))

    populated = ~np.isnan(bias)
    if not populated.any():
        # No usable test data, fall back to a no-op (all-zero) correction.
        bias[:] = 0.0
    else:
        # Linear interpolation across gaps; np.interp flat-extends past the ends.
        bias = np.interp(levels, levels[populated], bias[populated])

    return bias, counts


def load_bias_table_from_csv(csv_path, true_col="true_phq9", pred_col=None,
                             n_levels=N_LEVELS, min_count=1):
    """Build a bias table from a per-sample scores CSV.

    Works for both `test_raw_scores.csv` (written by train_BERT_model; columns
    `true_phq9`, `pred_phq9`) and the per-sample output of `eval_bert_on_csv`
    (which adds a `raw_pred` column). When `pred_col` is None the un-rounded
    `raw_pred` column is used if present (better bias estimate, no rounding/clamp
    at the extremes), otherwise `pred_phq9`.

    Returns:
        (bias, counts), see compute_bias_table.
    """
    true, pred = [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        col = pred_col or ("raw_pred" if "raw_pred" in cols else "pred_phq9")
        if true_col not in cols or col not in cols:
            raise ValueError(
                f"{csv_path} missing columns {true_col!r}/{col!r}; found {cols}"
            )
        for row in reader:
            true.append(float(row[true_col]))
            pred.append(float(row[col]))
    if not true:
        raise ValueError(f"No rows read from {csv_path}")
    return compute_bias_table(true, pred, n_levels=n_levels, min_count=min_count)


def apply_bias_correction(pred, s_prev, bias_table):
    """De-bias a single prediction, indexed by the previous PHQ-9.

    Args:
        pred: raw regressor output for this agent.
        s_prev: the agent's previous PHQ-9 (the score its posts were generated at).
        bias_table: array from compute_bias_table / load_bias_table_from_csv,
            or None to disable correction.

    Returns:
        Bias-corrected prediction (float). Returns float(pred) unchanged when
        bias_table is None.
    """
    if bias_table is None or s_prev is None:
        return float(pred)
    k = int(round(float(s_prev)))
    k = max(0, min(len(bias_table) - 1, k))
    return float(pred) - float(bias_table[k])


def save_bias_table(scores_csv, out_path, n_levels=N_LEVELS, min_count=1):
    """Precompute the per-level bias table from a per-sample scores CSV and save it.

    Reads `scores_csv` (true_phq9 + raw_pred/pred_phq9, e.g. a bert-eval seedN.csv),
    aggregates to the per-level offset table, and writes one row per PHQ-9 level:
    `phq9,bias,count`. This is the file the simulation loads at runtime, so the
    aggregation happens once here rather than every run.

    Returns:
        (bias, counts), see compute_bias_table.
    """
    bias, counts = load_bias_table_from_csv(scores_csv, n_levels=n_levels,
                                            min_count=min_count)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["phq9", "bias", "count"])
        for k in range(n_levels):
            writer.writerow([k, round(float(bias[k]), 6), int(counts[k])])
    return bias, counts


def load_bias_table(path, n_levels=N_LEVELS):
    """Load a precomputed `phq9_bias_table.csv` (rows: phq9,bias,count) into an array.

    Returns a float array of length `n_levels` where entry k is the offset to
    SUBTRACT from a prediction made at previous PHQ-9 level k. Missing levels
    default to 0 (no correction).
    """
    bias = np.zeros(n_levels, dtype=float)
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "phq9" not in (reader.fieldnames or []) or "bias" not in (reader.fieldnames or []):
            raise ValueError(f"{path} missing 'phq9'/'bias' columns; found {reader.fieldnames}")
        for row in reader:
            k = int(round(float(row["phq9"])))
            if 0 <= k < n_levels:
                bias[k] = float(row["bias"])
    return bias


# Inputs of the linear-fit tables the simulations load (scripts/simulation/run_simulation_*.sh,
# BIAS_TABLE): the deployed regressor (qwen27_optimized, seed 35) scored on the calibration posts.
LINEAR_FIT_CALIBRATION = "data/assessors/bert/qwen27_optimized/eval/on_calibration/seed35.csv"
LINEAR_FIT_REG_DIR = "data/assessors/bert/qwen27_optimized/models/Qwen3.5-27B_seed35"
LINEAR_FIT_PLOT = "data/assessors/bert/qwen27_optimized/plots/Qwen3.5-27B_biasfit_and_forward.png"


def fit_linear_bias(calibration_csv=LINEAR_FIT_CALIBRATION, reg_dir=LINEAR_FIT_REG_DIR,
                    plot_out=LINEAR_FIT_PLOT, exclude_ends=3, n_levels=N_LEVELS):
    """Fit a straight line to the per-level bias and write it as two simulation bias tables.

    The per-level table from `save_bias_table` is noisy at the sparse ends of the scale, so
    the simulations use a weighted linear fit instead: `phq9_bias_table_fullfit.csv` (all
    levels; the one the run scripts load) and `phq9_bias_table_interiorfit.csv` (the
    `exclude_ends` lowest and highest levels left out of the fit). Also draws the GABM-thesis
    figure: (a) mean prediction against the grounding PHQ-9, (b) per-level bias and both fits.

    Args:
        calibration_csv (str): per-sample scores with `true_phq9` and `raw_pred`.
        reg_dir (str): folder the two tables are written to (next to the regressor).
        plot_out (str): figure path; None skips the figure.
        exclude_ends (int): levels left out at each end for the interior fit.
        n_levels (int): number of PHQ-9 levels.

    Returns:
        tuple[str, str]: paths of the full-fit and interior-fit tables.
    """
    import pandas as pd

    cal = pd.read_csv(calibration_csv)
    k = cal["true_phq9"].round().astype(int).clip(0, n_levels - 1)
    g = (cal["raw_pred"] - cal["true_phq9"]).groupby(k)
    levels = np.array(sorted(g.groups))
    b = g.mean().reindex(levels).to_numpy()
    n = g.size().reindex(levels).to_numpy(float)
    coef_all = np.polyfit(levels, b, 1, w=n)
    interior = (levels >= exclude_ends) & (levels <= n_levels - 1 - exclude_ends)
    coef_in = np.polyfit(levels[interior], b[interior], 1, w=n[interior])

    counts = pd.Series(n, index=levels).reindex(np.arange(n_levels)).fillna(0).astype(int).to_numpy()
    paths = []
    for coef, name in [(coef_all, "phq9_bias_table_fullfit.csv"),
                       (coef_in, "phq9_bias_table_interiorfit.csv")]:
        path = os.path.join(reg_dir, name)
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["phq9", "bias", "count"])
            for kk in range(n_levels):
                writer.writerow([kk, round(float(np.polyval(coef, kk)), 6), int(counts[kk])])
        paths.append(path)

    if plot_out:
        _plot_linear_bias(cal, levels, b, interior, coef_all, coef_in, plot_out, n_levels)
    return tuple(paths)


def _plot_linear_bias(cal, levels, b, interior, coef_all, coef_in, out, n_levels):
    """Draw the forward map (a) and the per-level bias with both linear fits (b)."""
    import matplotlib.pyplot as plt
    import pandas as pd

    blue, orange, grey = "#1f77b4", "#d96907", "#888888"
    true = cal["true_phq9"].to_numpy(float)
    pred = cal["raw_pred"].to_numpy(float)
    kt = np.clip(np.round(true).astype(int), 0, n_levels - 1)
    fwd = pd.DataFrame({"k": kt, "P": pred}).groupby("k")
    flv = np.array(sorted(fwd.groups))
    f_pred = fwd["P"].mean().reindex(flv).to_numpy()
    f_n = fwd.size().reindex(flv).to_numpy(float)
    f_coef = np.polyfit(flv, f_pred, 1, w=f_n)
    xx = np.array([0, n_levels - 1])
    xs = np.array([0.0, n_levels - 1])

    fig, ax = plt.subplots(1, 2, figsize=(8.4, 2.8))
    ax[0].plot(xx, xx, ls="--", c="0.5", lw=1.1, zorder=1, label="identity")
    ax[0].scatter(true, pred, s=5, c="0.7", alpha=0.15, zorder=0)
    ax[0].scatter(flv, f_pred, s=22, c=blue, ec="k", lw=.3, zorder=3, label="Mean Prediction")
    ax[0].plot(xx, np.polyval(f_coef, xx), c=blue, lw=2.2, alpha=0.6, zorder=2, label="fitted map")
    ax[0].set_xlabel("Grounding PHQ-9")
    ax[0].set_ylabel("predicted PHQ-9")
    ax[0].set_xlim(-1, n_levels); ax[0].set_ylim(-1, n_levels)
    ax[0].grid(alpha=.25); ax[0].set_axisbelow(True)
    ax[0].legend(fontsize=7, loc="upper left", framealpha=0.8,
                 handlelength=1.2, borderpad=0.3, labelspacing=0.25)

    ax[1].axhline(0, color="black", linewidth=1.0, alpha=0.7)
    ax[1].scatter(levels[~interior], b[~interior], facecolors="none", edgecolors=grey,
                  s=42, linewidth=1.1, zorder=3, label="excluded")
    ax[1].scatter(levels[interior], b[interior], color=blue, s=34, alpha=0.9,
                  edgecolor="black", linewidth=0.4, zorder=4, label="Model Bias")
    ax[1].plot(xs, np.polyval(coef_all, xs), color=blue, linewidth=1.6, linestyle="-",
               zorder=5, label="full fit")
    ax[1].plot(xs, np.polyval(coef_in, xs), color=orange, linewidth=2.4, alpha=0.6,
               zorder=6, label="non-full fit")
    ax[1].set_xlabel("Grounding PHQ-9")
    ax[1].set_ylabel("Bias")
    ax[1].set_xticks(np.arange(0, n_levels, 4))
    ax[1].grid(True, axis="y", alpha=0.25); ax[1].set_axisbelow(True)
    ax[1].legend(fontsize=7, loc="lower left", framealpha=0.85,
                 handlelength=1.4, borderpad=0.3, labelspacing=0.25)

    fig.tight_layout(rect=[0, 0.07, 1, 1])
    for a, lab in zip(ax, ["(a)", "(b)"]):
        pos = a.get_position()
        fig.text((pos.x0 + pos.x1) / 2, 0.015, lab, ha="center", va="bottom", fontsize=12)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


# Degree-0 (no network) runs that differ only in the bias correction; GABM thesis App. B.
DEBIAS_RUN_DIR = ("data/networks_post/basis/sda/undirected/non_debiased/2_1655_d0_dim5/"
                  "rounds300_N100/different_debias_settings")
DEBIAS_RUNS = [(15, "a", "No debiasing"),
               (14, "b", "Interior-fit debias"),
               (16, "c", "Full-fit debias"),
               (17, "d", "Full raw debias")]


def plot_debias_init_vs_end(run_dir=DEBIAS_RUN_DIR, runs=DEBIAS_RUNS,
                            out="plots/phq9_debias_init_vs_end.png"):
    """Initial (round 0) vs final PHQ-9 distribution of the agents, one panel per correction.

    Without a network, the bias correction alone decides how the population drifts: no
    correction keeps the initial spread, the corrected runs pile up at PHQ-9 = 0 (plus a
    small absorption at 27). The initial value is the first entry of each agent's `phq9`
    history in net.json; the stored `phq9_sumscore` is overwritten during the run.

    Args:
        run_dir (str): config folder holding `seed_<S>/net.json`.
        runs (list[tuple]): (seed, panel letter, label) per panel.
        out (str): figure path.
    """
    import json
    import matplotlib.pyplot as plt

    init_col, end_col = "#8d2c03", "#2e7ebc"
    edges = np.arange(-0.5, 28.5, 1.0)      # integer bins 0..27, width 1 => density == fraction
    centers = np.arange(0, 28)
    fig, axes = plt.subplots(1, len(runs), figsize=(4.6, 1.5), sharex=True, sharey=True)
    for ax, (seed, tag, label) in zip(axes, runs):
        with open(f"{run_dir}/seed_{seed}/net.json") as fh:
            agents = json.load(fh)["Agents"]
        init = np.array([a["phq9"][0] for a in agents], float)
        end = np.array([a["phq9"][-1] for a in agents], float)
        ax.hist(end, bins=edges, density=True, color=end_col, alpha=.78,
                label="End (r=300)", zorder=1)
        h_init, _ = np.histogram(init, bins=edges, density=True)
        ax.plot(centers, h_init, color=init_col, lw=1.6, label="Initial (r=0)", zorder=3)
        ax.set_xlabel("PHQ-9 sum-score", fontsize=6)
        ax.annotate(f"({tag}) {label}", xy=(.5, 0), xycoords="axes fraction",
                    xytext=(0, -24), textcoords="offset points",
                    ha="center", va="top", fontsize=6.5)
        ax.set_xlim(-0.5, 27.5); ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.25, lw=.5); ax.tick_params(labelsize=6)
    axes[0].legend(fontsize=5.5, frameon=False, loc="upper left")
    axes[0].set_ylabel("fraction of agents", fontsize=7)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.97, bottom=0.22, wspace=0.12)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    """CLI: compute the bias table from a scores CSV and save it.

    Two extra commands: `fit-linear` writes the linear-fit tables the simulations load
    (plus their figure), `debias-figure` draws the initial-vs-final PHQ-9 distributions.
    """
    import argparse
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "fit-linear":
        ap = argparse.ArgumentParser(prog="phq9_bias fit-linear", description=fit_linear_bias.__doc__.splitlines()[0])
        ap.add_argument("--calibration", default=LINEAR_FIT_CALIBRATION)
        ap.add_argument("--reg-dir", default=LINEAR_FIT_REG_DIR)
        ap.add_argument("--plot", default=LINEAR_FIT_PLOT)
        a = ap.parse_args(sys.argv[2:])
        for p in fit_linear_bias(a.calibration, a.reg_dir, a.plot):
            print(f"[phq9_bias] wrote {p}")
        print(f"[phq9_bias] wrote {a.plot}")
        return
    if len(sys.argv) > 1 and sys.argv[1] == "debias-figure":
        ap = argparse.ArgumentParser(prog="phq9_bias debias-figure", description=plot_debias_init_vs_end.__doc__.splitlines()[0])
        ap.add_argument("--run-dir", default=DEBIAS_RUN_DIR)
        ap.add_argument("--out", default="plots/phq9_debias_init_vs_end.png")
        a = ap.parse_args(sys.argv[2:])
        plot_debias_init_vs_end(a.run_dir, out=a.out)
        print(f"[phq9_bias] wrote {a.out}")
        return

    ap = argparse.ArgumentParser(description="Precompute the per-level PHQ-9 bias table.")
    ap.add_argument("--scores", required=True,
                    help="Per-sample scores CSV (true_phq9 + raw_pred/pred_phq9), "
                         "e.g. a bert-eval seedN.csv or a test_raw_scores.csv.")
    ap.add_argument("--out", required=True, help="Output phq9_bias_table.csv path.")
    args = ap.parse_args()
    bias, counts = save_bias_table(args.scores, args.out)
    print(f"[phq9_bias] wrote {args.out}  (n={int(counts.sum())})")
    print(f"[phq9_bias] per-level bias (pred-true): {np.round(bias, 2).tolist()}")
    if (counts == 0).any():
        print(f"[phq9_bias] interpolated levels (no support): "
              f"{[int(k) for k in np.where(counts == 0)[0]]}")


if __name__ == "__main__":
    main()
