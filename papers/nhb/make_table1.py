"""Rebuild the body of NHB Table 1 (`tab:perf_summary`) from the per-block evaluation files.

No pipeline script prints this table; it was assembled by hand from the two sources below,
and this script reproduces all 28 numbers. Conventions that the printed values depend on:
- MentalBERT+MLP: the fine-tuned regressor of each arm, scored on that arm's own 300
  held-out blocks, five seeds (34-38). Mean MAE and sigma-bar (the within-run SD of the
  absolute error) are averaged over seeds; sigma-runs is the SD of the five MAEs. Both SDs
  use ddof=1. (`aggregate.csv` next to the seed files has a STD row with ddof=0, which gives
  0.08 instead of 0.09 for Qwen/minimal.)
- LLM assessor, minimal prompt: the paper reports the run stored under the TextGrad seed-23
  folder. The minimal prompt was re-run under seeds 24/25/32/33 too, except on the Qwen
  human-optimized blocks; `--all-minimal-runs` reports the mean over all runs instead, which
  is what Supplementary Tables 8-9 use.
"""
import argparse
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
BERT_DIR = "data/assessors/bert/{arm}/eval/on_{arm}"
LLM_DIR = "data/test_post/optimized_phq9/Qwen3.5-27B_seed{seed}/minimal_{eval_set}300"
BERT_SEEDS = (34, 35, 36, 37, 38)
LLM_SEED_PAPER = 23
LLM_SEEDS_ALL = (23, 24, 25, 32, 33)

# (generator label, prompt label, regressor arm, LLM eval-set name), in table order.
ROWS = [
    ("Qwen", "Human-opt", "qwen27_optimized", "human"),
    ("", "Minimal", "qwen27_minimal", "qwen_minimal"),
    ("Gemma", "Human-opt", "gemma4_optimized", "gemma4"),
    ("", "Minimal", "gemma4_minimal", "gemma4_minimal"),
]


def bert_stats(arm):
    """Mean MAE, mean within-run SD and between-seed SD of one regressor arm.

    Args:
        arm (str): assessor arm, e.g. `qwen27_optimized`.

    Returns:
        tuple[float, float, float]: (mean MAE, sigma-bar, sigma-runs).
    """
    maes, sds = [], []
    for s in BERT_SEEDS:
        df = pd.read_csv(os.path.join(REPO, BERT_DIR.format(arm=arm), f"seed{s}.csv"))
        err = (df["pred_phq9"] - df["true_phq9"]).abs()
        maes.append(err.mean())
        sds.append(err.std(ddof=1))
    maes = pd.Series(maes)
    return maes.mean(), sum(sds) / len(sds), maes.std(ddof=1)


def llm_stats(eval_set, all_runs):
    """MAE and within-run SD of the minimal-prompt LLM assessor on one 300-block set.

    Args:
        eval_set (str): the `minimal_<eval_set>300` folder suffix.
        all_runs (bool): average over every repeat run instead of the seed-23 run.

    Returns:
        tuple[float, float, int]: (MAE, sigma-bar, number of runs used).
    """
    seeds = LLM_SEEDS_ALL if all_runs else (LLM_SEED_PAPER,)
    maes, sds = [], []
    for s in seeds:
        path = os.path.join(REPO, LLM_DIR.format(seed=s, eval_set=eval_set), "test_raw_scores.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        err = (df["pred_phq9"] - df["true_phq9"]).abs()
        maes.append(err.mean())
        sds.append(err.std(ddof=1))
    return sum(maes) / len(maes), sum(sds) / len(sds), len(maes)


def main():
    """Print the LaTeX rows of Table 1."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--all-minimal-runs", action="store_true",
                    help="LLM columns: mean over all repeat runs instead of the seed-23 run")
    args = ap.parse_args()

    notes = []
    for i, (gen, prompt, arm, eval_set) in enumerate(ROWS):
        b_mae, b_sd, b_runs = bert_stats(arm)
        l_mae, l_sd, n = llm_stats(eval_set, args.all_minimal_runs)
        notes.append(f"% {gen or ROWS[i - 1][0]}/{prompt}: LLM over {n} run(s)")
        print(f"{gen} & {prompt} & ${b_mae:.2f}$ & ${b_sd:.2f}$ & ${b_runs:.2f}$ "
              f"& ${l_mae:.2f}$ & ${l_sd:.2f}$ \\\\")
        if i == 1:
            print("\\midrule")
    print("\n".join(notes))


if __name__ == "__main__":
    main()
