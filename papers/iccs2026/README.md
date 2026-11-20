# papers/iccs2026/: the published language-entrainment paper

> **Frozen.** The results below belong to a published paper. Do not move, rename, clean,
> overwrite, re-run into, or delete anything under `data/methodology_paper/`, and keep its
> `.gitignore` entry.

Hoynck van Papendrecht, C., Bollen, J. and Roy, D. (2026). A generative multi-agent framework
for modeling depressive language entrainment. In *Computational Science – ICCS 2026
Workshops*, Lecture Notes in Computer Science 16787, pp. 401–409. Springer, Cham.
https://doi.org/10.1007/978-3-032-29909-3_29

Repo overview: [../../README.md](../../README.md). The paper uses the network simulation
(SDA network, LLM agents, PHQ-9 re-assessment); the code is the same pipeline as the GABM
thesis, mapped in [../../docs/THESIS_MAP_GABM.md](../../docs/THESIS_MAP_GABM.md).

## Where the results are

`data/methodology_paper/` (about 1.4 GB). It is kept only on the Snellius cluster and is not
on GitHub (gitignored because of its size).

| Path | Contents |
|---|---|
| `prompts.json` | the paper's own prompt file (2026-03-09); it is *not* `data/prompts_optimal.json` |
| `1_0_d6_dim2/rounds600_N200/seed_{78,79,88,89}/` | 4 runs, α = 1.0, mean degree 6 |
| `1_0_d9_dim2/rounds600_N200/seed_88/` | 1 run, α = 1.0, mean degree 9 |

The config names follow the convention in [../../data/networks_post/NOTES.md](../../data/networks_post/NOTES.md)
(`<α>_d<degree>_dim<latent dims>`, decimal points written as `_`). `rounds600_N200` = 200 agents, 600 rounds.

Files per run:

- `net.json`: the full saved network. It holds every agent's state and history, plus the run
  settings and RNG states. The stored settings for all runs: 200 agents, 600 iterations,
  directed, SDA network (`sdc = false`), state `basis`, α = 1.0, dimension 2.
- `tweet_histories_net.txt`: every post of every agent.
- `net.json_sbert_embs.npz`, `net.json_mentalbert_embs.npz`: post embeddings. These exist only
  for `1_0_d6_dim2/.../seed_78` and `1_0_d9_dim2/.../seed_88`.

## Code version

Neither the runs nor the repo record the exact commit, so this is reconstructed from file dates:

- The simulation runs (`net.json`) were written on 2026-02-27. The last commit before that is
  `92d3a6b` (2026-02-19). Commit `99c4b08` (2026-03-18) notes that changes had gone
  unpushed for a while, so the code that ran was somewhere between `92d3a6b` and `99c4b08`.
- The embeddings and post histories were written on 2026-04-07, the date of commit `8c1bfae`
  (cosine-similarity metrics).

The current code has changed since then (renamed drivers, a different prompt file), so
re-running it will not reproduce these files exactly. That is one more reason to keep them as they are.
