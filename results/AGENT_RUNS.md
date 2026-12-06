# Agent runs on rebuilt data (November and December 2026)

`tables/agent_runs.csv` lists the 24 agent runs: 15 with the `deepseek-chat` planner and 9 with `gpt-5.5`.

| Setting | Runs | Flags of `src/agent/agent_full.py` |
| --- | --- | --- |
| temperature 0 | `ds_t0_r1..3` | `--temperature 0` |
| temperature 0.7 | `ds_t07_r1..3` | `--temperature 0.7` |
| standard (GPT-5.5) | `gpt_r1..5` | endpoint default sampling |
| no hints | `ds_nohint_r1..3`, `gpt_nohint_r1..2` | `--no-hints` |
| held-out | `ds_held_r1..3` | `--split-file split_seed0.json` |
| held-out + checkpoint reporting | `ds_heldck_r1..3`, `gpt_heldck_r1..2` | `--split-file split_seed0.json --report-checkpoints` |

Columns:

* `best_NSC`, `best_NSCB`, `best_pipeline`: the best score the agent observed during the run and the pipeline that produced it. For held-out runs the agent only sees the selection half (22 compounds), so these are selection-half scores.
* `weak_labels_trained`, `epochs_trained`: labels and epoch counts of the training calls that succeeded.
* `SU_spent`: service units charged to the run (0.0125 per epoch and channel). Training calls that matched a finished training run with the same label, channel, epochs and seed were served from its checkpoints and charged the same.
* `heldout_*`: final pipeline of a held-out run, scored once on the test half (16 compounds); `final_all_*` is the same pipeline on all 103 treatments.

In 16 of the 24 runs the best pipeline used encoders trained with the MoA weak label. This label is the one that NSC evaluates, so these scores (0.990 to 1.000) reflect label leakage and are not comparable with the other configurations.

`tables/site_a_rebuilt_checkpoint_scores.csv` gives NSC and NSCB of every saved checkpoint of the trainings on the GH200 cluster with rebuilt data: the compound label at 100 epochs (seed 0) and 400 epochs (seeds 0, 3, 4 and 5), the MoA label at 100 epochs, and the untrained ViT. Seed 0 at 400 epochs was resumed once from the epoch-391 checkpoint. The job scripts used on that cluster are in `cluster/vista/`.
