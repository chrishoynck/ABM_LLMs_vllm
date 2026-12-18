# Code roadmap

The pipeline stages of the project, tagged with the manuscripts that use them:
**[CS]** = CS thesis (`Computer_Science_Transformer/`), **[GABM]** = Computational
Science thesis (`Computational_Science_GABM/`), **[NHB]** = the depression-severity
paper (Nature Human Behaviour version, [../papers/nhb/](../papers/nhb/README.md)). The
published ICCS 2026 paper ran an earlier version of the stage-6 simulation; its frozen
runs are described in [../papers/iccs2026/](../papers/iccs2026/README.md). Paths relative
to the repo root. Exact chapter/figure → code tables: [THESIS_MAP_CS.md](THESIS_MAP_CS.md),
[THESIS_MAP_GABM.md](THESIS_MAP_GABM.md), [../papers/nhb/README.md](../papers/nhb/README.md).

## 1. Synthetic data generation — [CS] [NHB]

`src/utils/create_data/`: `build_personas.py eval` builds the shared
(persona, PHQ-9) eval file, `test_phq9_llms.py` (`TestLLMs`) is the network-free
generation harness, `generate_test_data.py` produces the labelled post blocks
(~12,000 blocks / ~120,000 posts, `data/test_post/`). Personas from PersonaHub via
`tools/load_personas.py`; PHQ-9 targets grounded in the heavy-tailed HELIUS
distribution (power-law fit γ=2.36, `python -m utils.plotting.visualization phq9-distribution` →
`plots/phq9_distribution.png`).
Driver: `scripts/data_generation/create_data_menu.sh`.
Other student generators (NHB multi-model arm, 2026-09): `--model gemma4-31b`
and `--model mistral-small-24b` (`loaders.MODEL_ALIASES`), each with its own
decoding pair in `loaders.STUDENT_DECODING` (vendor-anchored relative to Qwen's
0.7/0.9), both run in `.venv_vllm_g4`; the same Qwen human-optimized prompt is
used for all. A Kimi-Linear arm was run and dropped (see `data/README.md`
section 4a).

## 2. Prompt optimization — [CS] [NHB]

`src/utils/prompt_optimizer.py` optimizes both the post-generation and the
PHQ-9-assessment prompt with TextGrad in a student–teacher loop
(`jobs/run_prompt_optimizer{,_phq9}.job`); method + how-to in
[prompt_optimizer.md](prompt_optimizer.md). The human-in-the-loop variant
(`create_data/generate_posts_opt_h.py` + `data/prompt_optimization_h/`) is the
paper's second optimizer arm. On the shared 300-persona teacher-graded test set it is on
par with the best TextGrad prompt for Qwen (difference not significant) and significantly
better for Gemma; grades in `data/test_post/teacher_grades/genrobust/`
(`jobs/grade_genrobust{,_gemma}.job`).

## 3. PHQ-9 assessment pipelines — [CS] [NHB] [GABM]

Two architecturally unrelated assessors, compared on identical held-out data:
(a) LLM prompt inference (minimal vs TextGrad-optimized, stage 2); (b) the
supervised MentalBERT+MLP regressor — `train_BERT_model` in
`prompt_optimizer.py` (`jobs/run_bert_optimizer.job`), fine-tuning
`scripts/assessment/run_finetune.sh` [CS], offline scoring
`src/utils/eval_bert_on_csv.py`. Shared test set via `tools/build_bert_testset.py`
+ `scripts/assessment/run_phq9_on_bert_testset.sh`; distribution shift (base →
human-optimized dataset) via `run_minimal_shift.sh`; the estimator-comparison
figures/tables of the CS thesis via `run_eval_comparison.sh` → `utils.plotting.visualization`
(the NHB paper uses the generator × prompt version instead: `utils.plotting.visualization
multimodel` and `papers/nhb/make_table1.py`). The regressor also runs *inside* the GABM simulation,
with the per-level bias correction from `tools/phq9_bias.py`
(`jobs/run_bias_calibration.job`) [GABM].

## 4. Sensitivity analyses — [CS] [NHB]

`src/utils/sensitivity/`: encode runs with `sa_embed.py`, then `sa_analyze.py`
for the stochastic axes (agent persona / neighbour context / joint vs the
irreducible-noise baseline), the PHQ-9 severity-band separability (S-BERT
adjacent-band cosine — the paper's convergence result), and the
temperature/top-p decoding grid (NHB Fig. 2). The NHB paper takes the PHQ-9 axis and the
decoding grid from the per-agent-seeded rerun (`data/sensitivity/seeded/{qwen,gemma4}/`,
`jobs/sa_seeded{,_analyze}.job`) and the stochastic axes from the original unseeded runs
(`data/sensitivity/`). `sa_phq9.py` repeats the
axes in regressor space (PHQ-9-drop anchors figure). CS prompt robustness comes
from `sa_analyze --prompt-robustness` (`plot_prompt_sensitivity_pair`), not from
the prompt-variant SA. Drivers in `scripts/sensitivity/`.

## 5. Network construction & calibration — [GABM]

`src/classes/network.py` builds the SDA network (social-distance attachment over
latent dims + age + PHQ-9) and its scale-free SDC extension (power-law stub
matching). Calibration: `sensitivity/sa_network.py` (Saltelli/Sobol,
`scripts/sensitivity/run_sa_network.sh`), checked against empirical target bands
by `sensitivity/plot_network_targets{,_sdc}.py`.

## 6. Simulation — [GABM]

`src/llama_activate.py` is the entry point; the round loop lives in
`classes/network.py` + `classes/agent.py` (activation → post generation from
persona + own/neighbour history → PHQ-9 re-assessment every 10 rounds, stage 3).
Drivers: `scripts/simulation/run_simulation_{sda,sdc}.sh` +
`jobs/run_simulation_{sda,sdc}.job`; runs land in `data/networks_post/`
(`net.json` checkpoints). Happy-hub variants configure there too
(`data/happy_persona.csv`).

## 7. Simulation analysis & metrics — [GABM]

Per saved run: trajectories/phase plots (`utils/network_evolution.py` via
`plotting/plot_network_evolution.py`, `scripts/plotting/run_plot_evolution.sh`, and
its phase plot `phase_dw_phq9_assort_<net>.png`); lexical entrainment — global
MentalBERT drift (`analyses/lexical_entrainment/global/`,
`jobs/run_lexical_entrainment.job`) and local CDS entrainment vs a random
baseline (`local/cds_entrainment.py`); mobility (per-agent PHQ-9 RMSSD,
`plotting/plot_phq9_mobility.py`); velocity of contagion (`tools/velocity_table.py`
→ `plots/velocity_table.tex`).

## 8. Empirical validation & figures — [CS] [NHB]

`checks/check_cds_tracks_phq9.py` (detector in `tools/cds.py`) tests generated language against the Bathina et al.
cognitive-distortion n-gram lexicon, per category (the severity trend and the
per-category divergences; `--arm human minimal`) → `plots/cds_validation{,_minimal}.png`
(NHB Supplementary Fig. 11 and Fig. 4).
Appendix-level diagnostics: `plotting/plot_assessment_diagnostics.py` (assessment error vs embedding-space
overlap). The HELIUS power-law figure: `python -m utils.plotting.visualization phq9-distribution`;
the train/val curves: `python -m utils.plotting.plot_optimization_trajectories`.

## 9. Comparison with real users — [NHB]

`empirical/` repeats the synthetic-data analyses on tweets of SOCIAL-study participants
with a PHQ-9 score (734 users): S-BERT and MentalBERT embeddings (`embed.py`), the
severity ladder with each user matched to a same-gender, closest-age user in the next band
(`ladder.py`), both assessors on the real users (`score.py`, `bias.py`, `finetune_cv.py`) and
the CDS rates (`cds.py`). SLURM job `empirical/run_empirical.job` (Big Red 200, CPU), then
`empirical/figures.ipynb`. The data stay outside the repo (IRB); the notebook writes only
aggregate tables and figures to `data/empirical/<TAG>/figures/` (the paper uses TAG
`260923all`). Details: [../empirical/README.md](../empirical/README.md).
