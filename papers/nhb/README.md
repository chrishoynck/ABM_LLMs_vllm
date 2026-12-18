# papers/nhb/: the depression-severity paper (Nature Human Behaviour version)

Everything in the manuscript that comes out of this repo, and how to rebuild it. The
manuscript itself is in a separate, private, Overleaf-synced repository
(`pnas_personal_paper2`, folder `NHB/LLM_agent_Depression_NHB/`); its `Fig/` folder holds
the figure files under the names used below. This folder replaces `docs/PAPER_MAP_PNAS.md`,
which mapped an earlier draft. Repo overview: [../../README.md](../../README.md).

| File | What it is |
|---|---|
| `experiment_tails.ipynb` | the roadmap: per result, which generator, prompt and assessor go in, which job files produce it, and code that reads and draws it from the saved results (start here) |
| `figures.tsv` | manuscript file name → paper item → source file in this repo |
| `figures/` | copies of those 16 figures under their manuscript names (five of the sources are in gitignored folders, so this is the only place on GitHub that has all of them) |
| `collect_figures.py` | refreshes `figures/` from the sources; `--check <manuscript Fig/>` compares them pixel by pixel |
| `make_table1.py` | prints the body of Table 1 from the per-block evaluation files |

All commands run from the repo root:

```bash
PYTHONPATH=src ./.venv_vllm/bin/python papers/nhb/collect_figures.py --check <manuscript>/Fig
PYTHONPATH=src ./.venv_vllm/bin/python papers/nhb/make_table1.py
```

Last checked 2026-11-20: all 16 figures match the manuscript, and `make_table1.py`
reproduces Table 1 exactly.

## Figures

The source files are the outputs of the generators listed here. Rerunning a generator
overwrites its source file; then run `collect_figures.py` again.

| Paper item | Manuscript file | Source in this repo | Generator |
|---|---|---|---|
| Fig. 1 | `re-infer-loop.pdf` | — | hand-drawn diagram |
| Fig. 2 | `decoding_sa.png` | `data/sensitivity/seeded/qwen/plots_sbert/decoding_phq9_linearity.png` | `sbatch jobs/decoding_map_corpus.job` (redraws it; panel (a) from the 3,000-block training corpus). Full run: `jobs/sa_seeded.job`, then `jobs/sa_seeded_analyze.job` |
| Fig. 3 | `linearity_bias_qwen_with_empirical.png` | `data/empirical/260923all/figures/linearity_bias_qwen_with_empirical.png` | `empirical/figures.ipynb` section 8 (`empirical/multipanel.py`); the bottom of panel (a) needs the SOCIAL data |
| Fig. 4 | `synthetic_data_cds_minimal.png` | `plots/cds_validation_minimal.png` | `PYTHONPATH=src ./.venv_vllm/bin/python checks/check_cds_tracks_phq9.py --arm human minimal` |
| Extended Data Fig. 1 | `power_law_phq9.jpg` | `plots/phq9_distribution.png` (JPEG re-save) | `PYTHONPATH=src ./.venv_vllm/bin/python -m utils.plotting.visualization phq9-distribution`; needs the HELIUS data |
| Extended Data Figs 2–5 | `llm_inference.png`, `tweet_generation_loop.pdf`, `textgrad-loop.pdf`, `BERT-phq9.jpg` | — | hand-drawn diagrams |
| Supplementary Fig. 1 | `train_val_post_opt.png` | `data/test_post/optimized_tweets/train_val_post_opt.png` | `PYTHONPATH=src ./.venv_vllm/bin/python -m utils.plotting.plot_optimization_trajectories` (draws Supplementary Figs 1, 2, 3 and 5) |
| Supplementary Fig. 2 | `train_val_phq9_opt.png` | `data/test_post/optimized_phq9_human/train_val_phq9_opt.png` | same |
| Supplementary Fig. 3 | `train_val_bert.png` | `data/assessors/bert/plots/train_val_bert_qwen.png` | same |
| Supplementary Fig. 4 | `confusion_qwen.png` | `data/test_post/method_comparison/multimodel/confusion_row_humanopt_qwen.png` | `PYTHONPATH=src ./.venv_vllm/bin/python -m utils.plotting.plot_confusion_row humanopt` |
| Supplementary Fig. 5 | `train_val_bert_gemma.png` | `data/assessors/bert/plots/train_val_bert_gemma.png` | `utils.plotting.plot_optimization_trajectories` |
| Supplementary Fig. 6 | `decoding_sa_gemma.png` | `data/sensitivity/seeded/gemma4/plots_sbert/decoding_phq9_linearity.png` | as Fig. 2 (same job, Gemma root) |
| Supplementary Fig. 7 | `gemma_patterns.png` | `data/test_post/method_comparison/multimodel/linearity_bias_gemma.png` | `PYTHONPATH=src ./.venv_vllm/bin/python -m utils.plotting.visualization multimodel` |
| Supplementary Fig. 8 | `cosine-drop-anchors2.png` | `data/sensitivity/plots_sbert/axes_comparison.png` | `PYTHONPATH=src ./.venv_vllm/bin/python -m utils.sensitivity.sa_analyze --emb-name embeddings_sbert.npz` (unseeded root `data/sensitivity`) |
| Supplementary Fig. 9 | `phq9-cosine-drop.png` | `data/sensitivity/plots_phq9/axes_comparison.png` | `PYTHONPATH=src ./.venv_vllm/bin/python -m utils.sensitivity.sa_phq9` (unseeded root) |
| Supplementary Fig. 10 | `cosim_grids.png` | `data/sensitivity/seeded/plots_sbert/phq9_conditioning_panels.png` | `PYTHONPATH=src ./.venv_vllm/bin/python -m utils.sensitivity.plot_phq9_conditioning_panels` |
| Supplementary Fig. 11 | `synthetic_data_cds.png` | `plots/cds_validation.png` | as Fig. 4 |
| Supplementary Fig. 12 | `cds_empirical_14d.png` | `data/empirical/260923all/figures/cds_empirical_14d.png` | `empirical/figures.ipynb` section 6; needs the SOCIAL data |

**Seeded vs unseeded runs.** Figs 2–3 and Supplementary Figs 6, 7 and 10 use the per-agent-seeded
sensitivity runs (`data/sensitivity/seeded/{qwen,gemma4}/`). Supplementary Figs 8–9 use the
original unseeded runs (`data/sensitivity/`), which are the only ones with the persona,
neighbour and joint axes. The two trees write files with the **same names**; the unseeded
`data/sensitivity/plots_sbert/decoding_phq9_linearity.png` is *not* Fig. 2.

## Tables and numbers in the text

| Paper item | Source | How |
|---|---|---|
| Table 1 | regressor: `data/assessors/bert/<arm>/eval/on_<arm>/seed{34..38}.csv`; LLM assessor: `data/test_post/optimized_phq9/Qwen3.5-27B_seed23/minimal_<set>300/test_raw_scores.csv` | `papers/nhb/make_table1.py`. The LLM columns are the seed-23 run; `--all-minimal-runs` averages the five repeat runs instead, as Supplementary Tables 8–9 do |
| Extended Data Table 1 | — | written by hand (study design) |
| Teacher grades in Results (minimal 5.44 ± 1.49, best TextGrad 6.84 ± 1.51, human-optimized 6.95 ± 1.73) and Supplementary Table 5 | `data/test_post/teacher_grades/genrobust/grades_{minimal,seed29,human}.csv` (Qwen) and `grades_gemma4_*.csv` (Gemma); column `score`, mean ± SD over the 300 blocks | `sbatch jobs/grade_genrobust.job`, `sbatch jobs/grade_genrobust_gemma.job`. Protocol: 300 held-out personas, first 3 posts per block. Best TextGrad run = seed 29. The other grade files in `teacher_grades/` (`*_first3.csv`, `grades_100x3_*`) are earlier protocols with slightly different values |
| Supplementary Tables 8–9 (distribution shift) | `data/test_post/method_comparison/multimodel/table_shift.tex`, `shift.csv` | `PYTHONPATH=src ./.venv_vllm/bin/python -m utils.plotting.visualization multimodel` |
| Supplementary Tables 11–12 and the adjacent-band numbers in Results (drops 0.022–0.029 and 0.002–0.014; p = 0.79 human-optimized, p = 0.66 minimal) | seeded PHQ-9 axis, `data/sensitivity/seeded/qwen/` | `PYTHONPATH=src ./.venv_vllm/bin/python checks/phq9_band_significance.py --roots qwen=data/sensitivity/seeded/qwen gemma4=data/sensitivity/seeded/gemma4 [--subdir phq9_minimal_prompt]` (prints the table; `--tex <file>` writes LaTeX) |
| CDS rates (Fig. 4 and its text, Supplementary Section 5.4) | `data/finetune/cds_by_phq9{,_minimal}.csv` and `cds_by_phq9{,_minimal}_by_category.csv` | written by `checks/check_cds_tracks_phq9.py` (see Fig. 4) |
| Empirical sample (734 users, 648,428 tweets), matched ladder, Supplementary Section 5.5 | `data/empirical/260923all/figures/*.csv` (aggregates only) | `empirical/figures.ipynb`; see [../../empirical/README.md](../../empirical/README.md) |

## Restricted data

Two inputs cannot be shared, so the items built from them cannot be rebuilt from the public
repo. The code is here; only aggregate outputs are committed.

- **HELIUS** PHQ-9 survey data (`data/confidential/`, never committed): Extended Data Fig. 1 only.
- **SOCIAL** study (tweets of participants with a PHQ-9 score; IRB-restricted, kept outside
  the repo): the bottom of Fig. 3a, Supplementary Fig. 12, and the empirical numbers. The
  pipeline is in [../../empirical/](../../empirical/README.md).
