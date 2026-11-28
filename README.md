# Contextual Log Anomaly Detection and Alert Triage

LLM- and transformer-driven anomaly detection in system logs, with ranked and explained security alerts. This is a graduate research project (OTU MITS, Group 6) that responds to **OWASP A09:2025: Security Logging and Alerting Failures**. Logs only help when they lead to action.

**Authors:** Aditya Varma Dantuluri, Chinonso Hillary Ugwuanyi, Philip Owusu-Afriyie

**Live results dashboard:** [log-anomaly-detection-alert-triage.vercel.app](https://log-anomaly-detection-alert-triage.vercel.app) · **Full write-up:** [report/final_report.md](report/final_report.md) · **Evaluation rules:** [docs/evaluation_protocol.md](docs/evaluation_protocol.md) · **Results tables:** [results/](results/README.md)

---

## Overview

The project builds one pipeline from raw logs to analyst-ready alerts and evaluates every stage under the same protocol:

1. **Parse** raw log lines into event templates, using classic Drain or a local LLM.
2. **Detect** anomalous sessions with three detectors: DeepLog (LSTM, semi-supervised), LogRobust (attention Bi-LSTM over semantic template vectors) and a parser-free BERT-based transformer.
3. **Triage** security events: rank Windows Sysmon process starts so an analyst reviews fewer items, and have an LLM explain each one.

### Research questions

| | Question | Data |
| --- | --- | --- |
| **RQ1** | Does a transformer detector beat DeepLog and LogRobust when trained and tested chronologically? | Loghub HDFS, BGL |
| **RQ2** | Does LLM-assisted parsing match or beat Drain, and does it hold up better when log lines change? | Loghub HDFS, BGL |
| **RQ3** | Can LLM triage cut analyst workload while keeping at least 95% of attacks, with explanations grounded in the logs? | ATLASv2 Sysmon |

### Key results

| | Finding |
| --- | --- |
| **RQ1** | The parser-free transformer is the best detector on both datasets, with a deduplicated test F1 of **0.895 on HDFS** and **0.954 on BGL**. It leads clearly on F1, AUPRC and false alarms. |
| **RQ2** | The LLM parser groups log lines almost perfectly (0.999 on 11.2M HDFS lines, against 0.846 for Drain). However, a digit-masking control already reaches 0.960, and better parsing **does not improve detection**. |
| **RQ3** | **No ranking met the goal.** Cutoffs chosen on validation did not transfer to new attacks. The detector rankings caught about 55% of test attacks while reviewing about 1% of items. LLM answers were well formed (0.74% parse failures) and grounded (1.35% hallucinated evidence). |
| **Robustness** | With 5 to 20% of test lines altered, DeepLog's HDFS F1 falls by 0.20 to 0.32. LogRobust on Drain loses at most 0.04 and is the most robust detector. The transformer keeps its HDFS lead. |

Every claim that one model beats another rests on a paired 95% bootstrap interval that excludes zero ([protocol §5](docs/evaluation_protocol.md)). All numbers are in [`results/tables/`](results/tables/), and the [report](report/final_report.md) gives the full tables, figures, deviations and threats to validity.

## Evaluation protocol in brief

The rules were fixed in [`docs/evaluation_protocol.md`](docs/evaluation_protocol.md) before the main experiments ran. Every departure from them is logged in its deviations table (D0 to D10).

- **Chronological splits.** The earliest 70% of the data trains, the next 10% validates and the latest 20% tests. Data is never split at random.
- **Deduplicated test set.** Test sessions whose event sequence already appears in train or validation are removed for the primary `dedup` results. The `full` results are reported alongside.
- **Settings chosen on validation only.** Each detector starts from its published default, and validation may only make it stricter.
- **Three seeds** for every model, with 95% stratified bootstrap intervals (1,000 resamples) and paired comparisons.
- **Local LLM.** `Qwen/Qwen3-4B-Instruct-2507` runs inside the Colab session with greedy decoding and cached answers.

## Repository structure

```
├── src/logtriage/        Python package used by every notebook
│   ├── data/             dataset download and loading (HDFS, BGL, ATLASv2 Sysmon)
│   ├── parsing/          Drain and the LLM parser, plus parsing accuracy
│   ├── models/           DeepLog, LogRobust and the parser-free transformer (PyTorch)
│   ├── splits.py         chronological train/val/test split and duplicate flags
│   ├── sequences.py      sessions to event sequences
│   ├── semantic.py       FastText + TF-IDF template vectors for LogRobust
│   ├── messages.py       raw messages and their BERT vectors for the transformer
│   ├── metrics.py        precision, recall, F1, AUPRC, false alarms per 1,000
│   ├── bootstrap.py      bootstrap confidence intervals and paired comparisons
│   ├── robustness.py     altered test logs and F1 drops (robustness test)
│   ├── llm.py            the local LLM with its on-disk answer cache
│   ├── triage.py         triage prompt, answer checks, baselines, workload metrics, ratings
│   ├── experiments.py    shared DeepLog and LogRobust runs
│   ├── results.py        the shared results table and its summaries
│   ├── ingest.py         pulling Sysmon events from a SIEM (dashboard live mode)
│   └── dashboard.py      data helpers for the dashboard
├── notebooks/            numbered Colab notebooks, one per pipeline step (01 to 18)
├── tests/                unit tests (pytest), run in CI on every push
├── results/
│   ├── tables/           summary CSVs behind every table in the report
│   └── figures/          report figures, drawn from the tables
├── report/               final report
├── docs/                 evaluation protocol and deviations log
├── dashboard/            Streamlit demo dashboard
└── scripts/              ATLASv2 label extraction and report figure generation
```

## Getting started

Requires Python 3.10 or later. CI uses 3.12, the same as Google Colab.

```bash
pip install -e ".[dev,models,bert,triage]"   # package, PyTorch, transformers, scikit-learn, pytest
pytest -q                                      # unit tests on small synthetic data
python scripts/make_report_figures.py          # redraw the report figures from results/tables/
```

Optional extras: `llm` (Qwen3 support in `transformers`) and `live` (SIEM ingestion for the dashboard).

## Reproducing the experiments

The experiments run as numbered notebooks in **Google Colab**. Datasets, trained models and full per-seed outputs are kept in a Google Drive folder (`G6-log-anomaly`), not in git, because they are too large. Each notebook mounts Drive, installs this package from the repository and writes its outputs back to Drive. The summary tables that matter for the report are committed to [`results/tables/`](results/tables/).

1. Create a GitHub personal access token with `repo` scope and add it in Colab as a secret named `GH_TOKEN`. The notebooks use it to install the package from this private repository.
2. Make the `G6-log-anomaly` folder available at `MyDrive/G6-log-anomaly`, for example as a shortcut.
3. Open a notebook from this repository in Colab (*File → Open notebook → GitHub*, include private repos) and *Run all*. Run the notebooks in numerical order. Each one checks that the outputs it depends on exist.

Notebooks 13 to 16 and 18 need a GPU, and a free Colab T4 is enough. Long runs are resumable: every LLM answer and every finished training seed is cached in Drive, so re-running after a disconnect carries on where it stopped.

### Notebooks

| Notebook | What it does | Output in Drive |
| --- | --- | --- |
| [01_hdfs_load_and_split](notebooks/01_hdfs_load_and_split.ipynb) | Downloads HDFS_v1, groups lines into labelled block sessions, splits 70/10/20 by time, flags val/test duplicates using Loghub's ground-truth events | `data/processed/hdfs_lines.parquet`, `data/processed/hdfs_sessions.parquet` |
| [02_hdfs_drain_deeplog](notebooks/02_hdfs_drain_deeplog.ipynb) | Parses HDFS with Drain (templates learned from training lines only), trains the DeepLog baseline (PyTorch, GPU) with three seeds, chooses *g* on validation and scores it on the test split | `data/processed/hdfs_events_drain.parquet`, `data/processed/hdfs_templates_drain.csv`, `models/deeplog_hdfs_drain_seed*.pt`, rows in `results/results.csv` |
| [03_hdfs_logrobust](notebooks/03_hdfs_logrobust.ipynb) | Builds FastText + TF-IDF template vectors and trains LogRobust (attention Bi-LSTM, GPU) with three seeds | `data/processed/hdfs_template_vectors_drain.npy`, `models/logrobust_hdfs_drain_seed*.pt`, rows in `results/results.csv` |
| [04_hdfs_confidence_intervals](notebooks/04_hdfs_confidence_intervals.ipynb) | Loads the saved DeepLog and LogRobust models (no training), checks they reproduce the logged results, then gives every metric a 95% bootstrap interval and compares the two models on paired resamples (protocol §5) | `results/ci_hdfs_drain.csv`, `results/paired_hdfs_drain.csv`, `results/predictions/hdfs_drain_*.npz` |
| [05_bgl_load_and_split](notebooks/05_bgl_load_and_split.ipynb) | Downloads BGL, groups lines in time order into windows of 100 lines, splits 70/10/20 by time, parses with Drain fitted on training lines only, flags val/test duplicates on that parse (protocol §2) | `data/processed/bgl_lines.parquet`, `data/processed/bgl_windows.parquet`, `data/processed/bgl_events_drain.parquet`, `data/processed/bgl_templates_drain.csv` |
| [06_bgl_deeplog](notebooks/06_bgl_deeplog.ipynb) | Trains DeepLog on normal BGL training windows (the Drain events from notebook 05) with three seeds, chooses *g* on validation by Rule D and scores it on the test split; also logs the unconstrained *g* as the sensitivity analysis | `models/deeplog_bgl_drain_seed*.pt`, rows in `results/results.csv` |
| [07_bgl_logrobust](notebooks/07_bgl_logrobust.ipynb) | Builds FastText + TF-IDF vectors for the BGL Drain templates and trains LogRobust with three seeds, threshold by Rule D on validation; compares it with DeepLog on windows whose templates are unseen in training (protocol §8) | `data/processed/bgl_template_vectors_drain.npy`, `models/logrobust_bgl_drain_seed*.pt`, rows in `results/results.csv` |
| [08_bgl_confidence_intervals](notebooks/08_bgl_confidence_intervals.ipynb) | Notebook 04 for BGL: loads the saved DeepLog and LogRobust models (no training), checks they reproduce the logged results, then gives every metric a 95% bootstrap interval and compares the two models on paired resamples | `results/ci_bgl_drain.csv`, `results/paired_bgl_drain.csv`, `results/predictions/bgl_drain_*.npz` |
| [09_drain_parsing_accuracy](notebooks/09_drain_parsing_accuracy.ipynb) | Scores Drain (the detection notebooks' settings) on Loghub's labelled 2,000-line HDFS and BGL samples: grouping accuracy, parsing accuracy and time per 1,000 lines, plus the templates it gets wrong; the RQ2 baseline for the LLM parser. No GPU | `results/parsing_accuracy.csv`, `results/parsing_errors_drain.csv` |
| [10_hdfs_transformer](notebooks/10_hdfs_transformer.ipynb) | The parser-free transformer (protocol §6): raw messages with digit tokens dropped, frozen BERT vectors per distinct message, a compact transformer encoder trained with three seeds, threshold by Rule D; bootstrap intervals and paired comparisons with DeepLog and LogRobust on notebook 04's predictions. A rerun reuses the saved predictions instead of training and scoring the test split again (protocol §6) | `data/processed/hdfs_events_raw.parquet`, `data/processed/hdfs_messages_raw.csv`, `data/processed/hdfs_message_vectors_bert.npz`, `models/transformer_hdfs_none_seed*.pt`, rows in `results/results.csv`, `results/ci_hdfs_transformer.csv`, `results/paired_hdfs_transformer.csv`, `results/predictions/hdfs_none_transformer.npz` |
| [11_bgl_transformer](notebooks/11_bgl_transformer.ipynb) | Notebook 10 on BGL's 100-line windows, plus how the transformer does on windows with a message unseen in training (protocol §8); paired with notebook 08's predictions | the same files with `bgl` in place of `hdfs` |
| [12_atlasv2_load_and_split](notebooks/12_atlasv2_load_and_split.ipynb) | ATLASv2 Sysmon process starts as triage items: de-duplicated, labelled from the ground truth and split by time (RQ3, protocol §6) | `data/processed/atlasv2_items.parquet`, `results/atlasv2_dataset_summary.csv` |
| [13_llm_parsing](notebooks/13_llm_parsing.ipynb) | The LLM parser (local Qwen3-4B-Instruct, GPU): accuracy on the 2,000-line samples next to Drain's, full HDFS and BGL parses with training lines first, grouping accuracy on the full HDFS log (RQ2) | `data/processed/{hdfs,bgl}_events_llm.parquet` and `_templates_llm.csv`, `results/parsing_accuracy_llm.csv`, `results/parsing_accuracy_full_hdfs.csv`, `results/llm_cache/parser_answers.jsonl` |
| [14_downstream_parsers](notebooks/14_downstream_parsers.ipynb) | DeepLog and LogRobust on LLM-parser events (HDFS, BGL) and ground-truth events (HDFS), as notebooks 02/03/06/07; intervals and paired differences against the Drain models (RQ2) | rows in `results/results.csv`, `results/ci_downstream_parsers.csv`, `results/paired_downstream_parsers.csv`, `results/predictions/*_{llm,groundtruth}_*.npz` |
| [15_atlasv2_triage](notebooks/15_atlasv2_triage.ipynb) | LLM triage of ATLASv2 items (local model, GPU) against the detector, severity-rule, time-order and random baselines: workload at the 95%-of-val-attacks cutoff, intervals, hallucination rate, blind rating sheet and Cohen's kappa (RQ3) | `results/atlasv2_triage_answers.parquet`, `results/atlasv2_triage_{results,ci,paired}.csv`, `results/ratings/`, `results/llm_cache/triage_answers.jsonl` |
| [16_hdfs_stabilised_training](notebooks/16_hdfs_stabilised_training.ipynb) | Sensitivity analysis (protocol §6, D7): LogRobust and the transformer retrained on HDFS with gradient clipping (norm 1.0) as the only change, three seeds, Rule D; intervals and paired comparisons with the primary models on notebook 04's resamples. Not a primary result | rows `LogRobust+clip` and `Transformer+clip` in `results/results.csv`, `results/ci_hdfs_stabilised.csv`, `results/paired_hdfs_stabilised.csv`, `results/predictions/hdfs_*_clip.npz`, `models/*_clip_hdfs_*_seed*.pt` |
| [17_dashboard](notebooks/17_dashboard.ipynb) | Starts the demo dashboard (Streamlit) on the saved results: the review queue with the LLM's explanations, RQ3 workload and recall, answer quality and the flagged sessions. No GPU, no LLM calls; see [dashboard/README.md](dashboard/README.md) | nothing (reads only) |
| [18_robustness](notebooks/18_robustness.ipynb) | The robustness test (protocol §6, RQ1 and RQ2): 5%, 10% and 20% of the `dedup` test lines altered (word insertions, deletions, replacements, line swaps; one fixed draw), re-parsed by Drain, the mask-only control and the LLM parser, and scored by the saved DeepLog, LogRobust and transformer models with their clean-validation settings; F1 drops with paired intervals and which model or parser is more robust. Nothing is trained (GPU; resumable on free Colab) | `results/robustness/` (`alterations.csv`, `robustness_runs.csv`, `robustness_ci.csv`, `robustness_drop.csv`, `robustness_paired.csv`, the parses of the altered lines and the predictions) |

## Datasets

- **[Loghub](https://github.com/logpai/loghub) HDFS_v1 and BGL**, downloaded from [Zenodo record 8196385](https://zenodo.org/records/8196385). Please cite Loghub (Zhu et al., ISSRE 2023) and, for HDFS, Xu et al. (SOSP 2009).
- **[ATLASv2](https://bitbucket.org/sts-lab/atlasv2)** Windows Sysmon logs and ground truth (Riddle, Westfall and Bates, 2023), used for RQ3. It replaces the proposal's Kaggle Sysmon dataset, which could not be identified ([protocol §9, D5](docs/evaluation_protocol.md)). Labels are extracted with `scripts/extract_atlas_labels.py`.

| Dataset | Unit | Train / val / test | Test after deduplication |
| --- | --- | --- | --- |
| HDFS_v1 | block session | 402,542 / 57,506 / 115,013 | 1,011 sessions, 198 anomalies |
| BGL | window of 100 lines | 33,236 / 4,748 / 9,496 | 5,705 windows, 683 anomalies |
| ATLASv2 Sysmon | process start | 60,986 / 2,342 / 2,160 | 38 attacks (hand-checked labels) |

## Results dashboard

**Live at [log-anomaly-detection-alert-triage.vercel.app](https://log-anomaly-detection-alert-triage.vercel.app).** [`web/`](web/) is a static results site (no build step, no dependencies) that presents every research question with interactive charts and tables. It reads only `web/data.json`, which `scripts/build_dashboard_data.py` builds from `results/tables/`; rerun that script whenever a table changes. To preview it locally, run `python -m http.server -d web 8000`. It deploys to Vercel as is: `vercel.json` serves the `web/` folder, and every push to `main` redeploys the live site.

## Demo dashboard

[`dashboard/`](dashboard/README.md) contains a Streamlit app built on the committed results. It shows the analyst review queue with the LLM's explanations, the RQ3 workload and recall, answer quality and flagged sessions. It can also triage live Sysmon events from Elastic, Wazuh or Splunk. Run it locally with `streamlit run dashboard/app.py`, or see [`dashboard/DEPLOY.md`](dashboard/DEPLOY.md) to host it.

## Limitations

The main limitations are stated in full in [report §6](report/final_report.md).

- The validation splits are small and not representative of the test periods.
- The ATLASv2 test set has 38 attacks, so each attack is worth about 2.6 points of recall.
- The robustness test uses synthetic alterations, not real software updates.
- All triage and parsing results come from a single 4B-parameter local LLM.
- The explanation ratings were produced by an LLM judge rather than human raters (D10).

## Team

Aditya Varma Dantuluri, Chinonso Hillary Ugwuanyi and Philip Owusu-Afriyie worked across all three workstreams:

| Workstream | Covers | Members |
| --- | --- | --- |
| Data and parsing | Loaders, splits, Drain vs LLM parsing (RQ2) | Chinonso Hillary Ugwuanyi, Aditya Varma Dantuluri, Philip Owusu-Afriyie |
| Detection models | DeepLog, LogRobust, transformer, robustness test (RQ1) | Aditya Varma Dantuluri, Chinonso Hillary Ugwuanyi, Philip Owusu-Afriyie |
| Security and triage | ATLASv2 data, LLM triage and explanations (RQ3) | Philip Owusu-Afriyie, Aditya Varma Dantuluri, Chinonso Hillary Ugwuanyi |

## References

The full reference list is in the [report](report/final_report.md#references). The core methods are DeepLog (Du et al., CCS 2017), LogRobust (Zhang et al., ESEC/FSE 2019), NeuralLog (Le and Zhang, ASE 2021), Drain (He et al., ICWS 2017) and LILAC (Jiang et al., FSE 2024).
