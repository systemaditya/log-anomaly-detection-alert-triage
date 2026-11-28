# Demo dashboard

A Streamlit app that replays the pipeline's saved results: the anomalies each detector flagged, the LLM's triage ranking with its explanations, and the analyst's review queue. It reads the files the notebooks wrote to the Drive folder `G6-log-anomaly`. **It calls no LLM and needs no GPU**: the LLM's answers come from `results/atlasv2_triage_answers.parquet`. The only model it fits is the triage detector baseline (TF-IDF + logistic regression on the ATLASv2 training split, a few seconds on CPU), refitted exactly as notebook 15 fits it so its scores match.

## Pages

| Page | What it shows | Reads (in the Drive folder) |
| --- | --- | --- |
| Overview | The four pipeline steps, the best detector per dataset (RQ1) and the RQ3 verdict | `results/results.csv`, `results/atlasv2_triage_results.csv` |
| Review queue | ATLASv2 test items in review order under any ranking (`llm`, `detector`, `llm+detector`, `severity_rule`, `time_order`), the val cutoff, and how many attacks the queue keeps. Pick a row to see what the LLM saw and its severity, explanation, quoted evidence, ATT&CK technique and hallucination flag | `data/processed/atlasv2_items.parquet`, `results/atlasv2_attack_label_check.csv`, `results/atlasv2_triage_answers.parquet` |
| Workload (RQ3) | Each ranking at its val cutoff on test, checked against `atlasv2_triage_results.csv`; bootstrap intervals and paired differences; the recall vs share-reviewed curve; why the `llm` cutoff is 0; the original-label sensitivity analysis | the files above, plus `results/atlasv2_triage_{ci,paired}.csv`, `atlasv2_val_attack_scores.csv`, `atlasv2_triage_results_original_labels.csv` |
| Answer quality | Retries, parse failures, hallucination rate, severity by label, ATT&CK techniques named, and rater agreement once the filled rating sheet is back | `results/atlasv2_triage_answers.parquet`, `results/atlasv2_ratings_kappa.csv` |
| Detected anomalies | Seed means of every detection run (RQ1, RQ2), then per model and seed: true alarms, false alarms and missed anomalies, the score histogram, and the raw log lines of any session or window you pick | `results/results.csv`, `results/predictions/*.npz`, `data/processed/{hdfs,bgl}_{sessions,windows,lines}.parquet` |

| Final results | The tables and figures committed in `results/` (aggregate numbers only) with the RQ3 verdict. Always available, also with no data folder | `results/tables/*.csv`, `results/figures/*.png` in this repository |
| Live triage | Sysmon process starts from an uploaded file or a SIEM (Elastic, Wazuh, Splunk), ranked by the severity rule, the detector and optionally an LLM endpoint | your own logs; see [DEPLOY.md](DEPLOY.md) |

A page whose files are missing says which ones and which notebook writes them; the other pages still work.

**Live URL and live logs:** to host the dashboard on Streamlit Community Cloud and connect it to a SIEM, follow [DEPLOY.md](DEPLOY.md).

### How it reports RQ3

The dashboard does not claim the 95% target was met. The verdict is computed from `atlasv2_triage_results.csv`: a ranking meets the goal only if it finds at least 95% of the test attacks **and** reviews fewer items than reviewing in arrival order. On the current results none does. The best ranking that cuts the workload (`llm+detector`) reviews 1.3% of test items but finds 21 of the 38 attacks (recall 0.553), and `llm` and `severity_rule` keep every attack only because their val cutoff is 0, so every item is reviewed. The banner, the review queue and the workload page all say this in those words.

## Run it in Colab (recommended)

Open [notebooks/17_dashboard.ipynb](../notebooks/17_dashboard.ipynb) in Colab and *Run all*. A CPU runtime is enough. It mounts Drive, pulls this repository, installs Streamlit, starts the app and prints an **Open the dashboard** link that opens it in a new tab. The link works while the Colab session is running.

It uses the same `GH_TOKEN` secret and `G6-log-anomaly` Drive shortcut as the other notebooks (see the main [README](../README.md#one-time-setup-each-team-member)).

## Run it on your own computer

You need a copy of the Drive folder (or at least its `results/` and `data/processed/` files listed above), for example through Google Drive for desktop.

```bash
pip install -e ".[triage]" streamlit
streamlit run dashboard/app.py -- --data-dir "/path/to/G6-log-anomaly"
```

The browser opens at <http://localhost:8501>. You can also set `LOGTRIAGE_DATA_DIR` instead of `--data-dir`, or type the folder into the sidebar.

### Try it without the data

```bash
python dashboard/make_demo_data.py demo_data
streamlit run dashboard/app.py -- --data-dir demo_data
```

This writes a small folder of **made-up** data with the same layout. Every page then shows a *Synthetic demo data* banner: none of those numbers is a project result, so do not screenshot them for the report. The unit tests use the same generator (`tests/test_dashboard.py`).

## Where the code is

- `dashboard/app.py`: the Streamlit pages.
- `src/logtriage/dashboard.py`: loading and computing everything the pages show (no Streamlit inside, so it is unit tested and can be used from a notebook).
- `dashboard/make_demo_data.py`: the synthetic data folder.

ATLASv2 items and the LLM's answers stay in Drive and are never committed (ATLASv2's data-use terms); the app reads them where they are.
