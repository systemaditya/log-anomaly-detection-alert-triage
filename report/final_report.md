---
title: "LLM and Transformer-Driven Contextual Log Anomaly Detection and Alert Triage"
subtitle: "Final report, OTU-MITS-G6"
author: "Aditya Varma Dantuluri, Chinonso Hillary Ugwuanyi, Philip Owusu-Afriyie"
date: "November 2026"
---

# Abstract

OWASP A09:2025 (Security Logging and Alerting Failures) says logs only help when they lead to action. We built one shared pipeline that detects anomalies in system logs and then ranks and explains security alerts, and evaluated every stage under a protocol fixed before the experiments ran (chronological 70/10/20 splits, duplicates removed from test, thresholds chosen on validation only, three seeds, 95% bootstrap intervals and paired comparisons).

**RQ1.** A NeuralLog-style transformer (frozen BERT message vectors and a small trained encoder, no log parser) is the best detector on both benchmarks: deduplicated F1 0.895 on HDFS and 0.954 on BGL, clearly ahead of LogRobust and DeepLog on F1, AUPRC and false alarms. **RQ2.** An LLM parser (local Qwen3-4B) groups log lines almost perfectly (0.999 on all 11.2M HDFS lines against 0.846 for Drain), but a mask-only control shows most of that gain comes from simple digit masking (0.960), and better parsing does not translate into better detection: with stable training every parser gives LogRobust an HDFS F1 between 0.86 and 0.91, and ground-truth templates do not beat Drain. **RQ3.** On ATLASv2 Windows Sysmon data, no triage ranking met the goal of keeping at least 95% of attacks while cutting analyst workload. The cutoffs chosen on validation did not transfer to the test period: the detector-based rankings reviewed only 1.1 to 1.3% of test items but caught 20 and 21 of 38 attacks (about 55%), and the LLM alone kept every attack only by reviewing everything. The LLM's answers were well formed and grounded (0.74% parse failures, 1.35% hallucinated evidence). **Robustness.** When 5 to 20% of test lines are altered, DeepLog's HDFS F1 falls by 0.20 to 0.32, while LogRobust on Drain events loses at most 0.04 and the transformer at most 0.11; the LLM parser holds up better than a mask-only parser but not clearly better than Drain. The planned human ratings of the explanations were replaced by two blind LLM-judge passes (not human raters, D10): they score the explanations high on correctness (mean 4.05 and 4.07 of 5, quadratic kappa 0.91) and grounding (3.78 and 4.05) but only middling on actionability (3.13 and 2.97), where the two passes also agree least.

# 1. Introduction

Analysts in security operations centres report that most alerts they handle are false positives and that their tools rarely explain why an alert fired (Alahmadi et al., USENIX Security 2022). Research on log anomaly detection has moved from template-based sequence models (DeepLog) to semantic models (LogRobust), parser-free transformers (NeuralLog, BERT-Log) and, most recently, LLMs for parsing and interpretation. These lines of work rarely meet the analyst's question of which alert matters and why. This project joins them in one pipeline and asks three questions (proposal §2):

- **RQ1.** Does a transformer detector outperform DeepLog and LogRobust on HDFS and BGL when trained and tested chronologically?
- **RQ2.** Does LLM-assisted parsing match or beat Drain, and does it hold up better when log templates change?
- **RQ3.** Can LLM triage reduce the number of alerts an analyst must review while retaining at least 95% of true attacks, with explanations that are grounded in the logs?

# 2. Data

| Dataset | Unit | Train / val / test | Test after removing duplicates | Use |
| --- | --- | --- | --- | --- |
| Loghub HDFS_v1 | block session | 402,542 / 57,506 / 115,013 sessions | 1,011 sessions, 198 anomalies | RQ1, RQ2 |
| Loghub BGL | 100 consecutive lines | 33,236 / 4,748 / 9,496 windows | 5,705 windows, 683 anomalies | RQ1, RQ2 |
| Loghub 2,000-line samples | line | (scored whole) | – | RQ2 parsing accuracy |
| ATLASv2 Sysmon | process start (EventID 1) | 60,986 / 2,342 / 2,160 items | 38 attacks under hand-checked labels | RQ3 |

ATLASv2 (Riddle, Westfall and Bates, 2023) replaces the proposal's Kaggle Sysmon dataset, which could not be identified (deviation D5). 36 of its 112 labelled attack items were judged by hand to be ordinary system programs that touched attack files rather than attack steps; the hand-checked labels are primary and the original labels a sensitivity analysis (Table 7). Full split statistics are in `results/tables/rq3_dataset.csv`.

# 3. Method and evaluation protocol

All rules are in `docs/evaluation_protocol.md`, adopted on 2026-10-25 before the BGL, transformer, LLM and triage runs. The main points:

- **Splits by time, never at random.** The earliest 70% trains, the next 10% validates and the latest 20% tests. Test sessions whose ground-truth event sequence already occurs in train or val are removed for the primary `dedup` test set; `full` is reported alongside.
- **Decision settings on validation only (Rule D).** Each detector starts at its published default (DeepLog *g* = 9, P(anomaly) ≥ 0.5) and validation may only make it stricter.
- **Seeds 0, 1 and 2** for every model; no seed is dropped.
- **Uncertainty.** 95% stratified bootstrap intervals of the seed mean (1,000 resamples). A model is said to beat another only when the paired bootstrap interval of the difference excludes 0; otherwise "no clear difference".
- **Models.** DeepLog (semi-supervised, Drain events), LogRobust (supervised, FastText + TF-IDF template vectors, attention Bi-LSTM) and a NeuralLog-style transformer (supervised, frozen `bert-base-uncased` vectors per raw message, two encoder layers). The proposal said "fine-tuned BERT"; the protocol fixed a frozen-BERT design before the runs, so the detector is called NeuralLog-style here.
- **LLM.** `Qwen/Qwen3-4B-Instruct-2507`, run locally on a Colab T4, greedy decoding, answers cached. No log line is sent to an external service.
- **Deviations** are logged in protocol §9 (D0 to D9) and those that touch reported numbers are named next to them below.

# 4. Results

All tables are exported to `results/tables/` and all figures are drawn from those tables by `scripts/make_report_figures.py`. Every row names the notebook it comes from.

## 4.1 RQ1: detectors

**Table 1. Detection on the deduplicated test sets** (seed mean, 95% bootstrap interval; `rq1_detection_dedup.csv`)

| Dataset | Model (parser) | Supervision | F1 | AUPRC | False alarms / 1,000 |
| --- | --- | --- | --- | --- | --- |
| HDFS | DeepLog (Drain) | semi-supervised | 0.675 [0.646, 0.704] | 0.648 [0.602, 0.705] | 177.5 [157.0, 198.4] |
| HDFS | LogRobust (Drain) | supervised | 0.497 [0.450, 0.542] | 0.714 [0.678, 0.752] | 150.9 [134.5, 168.9] |
| HDFS | **Transformer (none)** | supervised | **0.895 [0.873, 0.917]** | **0.918 [0.901, 0.935]** | **2.9 [0.8, 5.7]** |
| BGL | DeepLog (Drain) | semi-supervised | 0.249 [0.247, 0.252] | 0.147 [0.140, 0.156] | 816.6 [805.7, 827.6] |
| BGL | LogRobust (Drain) | supervised | 0.930 [0.919, 0.943] | 0.964 [0.955, 0.973] | 8.3 [5.9, 10.8] |
| BGL | **Transformer (none)** | supervised | **0.954 [0.943, 0.964]** | **0.981 [0.974, 0.987]** | **5.8 [4.1, 7.7]** |

![F1 on the deduplicated test sets. Hollow markers are the gradient-clipping sensitivity analysis.](../results/figures/fig1_rq1_f1.png)

![False alarms per 1,000 normal sessions or windows (log scale).](../results/figures/fig2_rq1_false_alarms.png)

**Answer to RQ1: yes.** On both datasets the transformer is clearly better than LogRobust on F1, AUPRC and false alarms (BGL: F1 +0.024 [0.013, 0.035]; HDFS: F1 +0.398 [0.359, 0.439]), and better than DeepLog on precision, F1, AUPRC and false alarms. DeepLog has higher recall on BGL and there is no clear recall difference on HDFS. DeepLog is semi-supervised and the other two are supervised, so the comparison with DeepLog is not like for like.

Three caveats belong with this answer:

1. **HDFS seed spread.** The transformer's HDFS seeds score F1 0.964, 0.969 and 0.752. Seed 2 sits at the 0.5 threshold floor; validation F1 is above 0.98 for every seed, so the HDFS validation split (1 h 42 min, 99.4% repeated sequences) cannot tell them apart. Notebook 10 was run twice (D4); the reported run is the second, less favourable one (first run: F1 0.909 [0.887, 0.929]).
2. **LogRobust's HDFS training is unstable.** Its loss jumps between epochs and its weak seeds end on a jump. A gradient-clipping sensitivity analysis (notebook 16, declared after the primary results were seen, D7) gives LogRobust+clip F1 0.914 [0.884, 0.937] and Transformer+clip F1 0.978 [0.963, 0.990]. With both models trained stably the transformer still leads (F1 +0.064 [0.041, 0.092]), but by far less than the primary +0.398. The unclipped transformer versus clipped LogRobust shows no clear F1 difference. **The clipped 0.978 is a sensitivity result, not the headline.**
3. **DeepLog on BGL is an unseen-template rule.** 83.8% of BGL dedup test windows contain an event never seen in a normal training window, so DeepLog flags them at every *g*; its BGL row measures template drift more than sequence modelling (protocol §8).

## 4.2 RQ2: parsing

**Table 2. Parsing accuracy on Loghub's 2,000-line samples** (`rq2_parsing_accuracy_sample.csv`)

| Dataset | Parser | GA | PA | Seconds / 1,000 lines | LLM calls / 1,000 lines |
| --- | --- | --- | --- | --- | --- |
| HDFS | Drain | 0.9975 | 0.9990 | 0.018 | 0 |
| HDFS | Mask-only control | 1.0000 | 1.0000 | 0.020 | 0 |
| HDFS | LLM (Qwen3-4B) | 1.0000 | 1.0000 | 11.4 | 7.0 |
| BGL | Drain | 0.9640 | 0.8055 | 0.005 | 0 |
| BGL | Mask-only control | 0.9575 | 0.9340 | 0.009 | 0 |
| BGL | LLM (Qwen3-4B) | 0.9880 | 0.8650 | 92.1 | 56.0 |

**Table 3. Grouping accuracy on the full HDFS log**, 11,175,629 lines, 29 true events (`rq2_grouping_accuracy_full_hdfs.csv`)

| Parser | Events found | GA |
| --- | --- | --- |
| Drain | 48 | 0.8457 |
| Mask-only control | 46 | 0.9601 |
| LLM (Qwen3-4B) | 48 | 0.9990 |

![Grouping accuracy by parser (axis starts at 0.80).](../results/figures/fig3_rq2_grouping_accuracy.png)

The mask-only control runs the LLM parser's pipeline (digit mask, template matching, training lines first) with the model removed, so Mask − Drain is what the masking buys and LLM − Mask is what the LLM itself adds. On full HDFS, masking takes GA from 0.846 to 0.960 and the LLM adds the rest, to 0.999. On the BGL sample the LLM groups best (0.988) but the mask-only control writes the most correct templates (PA 0.934 against 0.865). With its template cache the LLM was asked only 48 times for all of HDFS and 427 times for all of BGL. Drain's GA matches published Loghub benchmark numbers (0.998 HDFS, 0.963 BGL), which supports our implementation.

A bug found during the runs (D9) made a BGL message of only digit tokens become the catch-all template `<*>`. It was fixed and notebooks 13 and 14 were rerun; the figures above are the rerun's. Before the fix, BGL GA was 0.6245 (LLM) and 0.6015 (Mask).

**Table 4. Detection with each parser** (dedup F1, mean ± SD over 3 seeds; `rq2_downstream_detection.csv`)

| Dataset | Parser | DeepLog F1 | LogRobust F1 | LogRobust+clip F1 (sensitivity) |
| --- | --- | --- | --- | --- |
| BGL | Drain | 0.249 ± 0.000 | 0.930 ± 0.008 | – |
| BGL | Mask | 0.251 ± 0.000 | 0.920 ± 0.022 | – |
| BGL | LLM | 0.251 ± 0.001 | 0.915 ± 0.013 | – |
| HDFS | Drain | 0.675 ± 0.090 | 0.497 ± 0.130 | 0.914 ± 0.009 |
| HDFS | Mask | 0.716 ± 0.039 | 0.664 ± 0.024 | 0.885 ± 0.018 |
| HDFS | LLM | 0.661 ± 0.069 | 0.140 ± 0.113 | 0.873 ± 0.049 |
| HDFS | Ground truth | 0.736 ± 0.029 | 0.170 ± 0.294 | 0.858 ± 0.092 |

![Downstream F1 by parser. Error bars are ± one standard deviation over seeds.](../results/figures/fig4_rq2_downstream_f1.png)

- **DeepLog barely depends on the parser.** On BGL it stays at about 0.25 for every parser because it reduces to an unseen-template rule; on HDFS the parsers lie between 0.66 and 0.74 with overlapping seed spreads.
- **LogRobust on BGL** is about 0.92 for every parser (0.930 Drain, 0.920 Mask, 0.915 LLM).
- **LogRobust on HDFS (primary rows) is too seed-unstable to rank parsers.** Its seeds swing by more than the differences between parsers. With gradient clipping (notebook 14 §4, a sensitivity analysis declared after the primary rows were seen, D9) every parser gives an F1 between 0.86 and 0.91. Drain+clip is slightly but clearly ahead (Mask −0.029 [−0.051, −0.007], LLM −0.041 [−0.062, −0.018], ground truth −0.055 [−0.075, −0.034]); LLM+clip against Mask+clip shows no clear F1 difference (−0.012 [−0.032, 0.009]).
- **Ground-truth templates do not beat Drain**, with or without clipping, and raise more false alarms under clipping (+42.6 per 1,000 [32.8, 52.9]). One possible reason is that Drain splits some ground-truth events (48 against 29) and LogRobust can use the finer split; this is a hypothesis we have not tested.

**Answer to RQ2.** On parsing accuracy, *yes*: the LLM parser matches Drain on the HDFS sample and beats it on grouping on the BGL sample and on the full HDFS log, at a cost of about 11 to 92 seconds per 1,000 lines on a free GPU, though most of the full-HDFS gain comes from digit masking rather than the LLM. On detection, *no measurable benefit*: better templates did not give better detectors on either dataset. The second half of RQ2, whether LLM parsing **holds up better when templates change**, is answered by the robustness test (§4.4): *better than digit masking alone, but not clearly better than Drain*.

## 4.3 RQ3: triage

Each item is one Sysmon process start. Each ranking gives every item a score; the cutoff is the score of the ⌈0.95 n⌉-th highest-scored validation attack (19 of 20 under hand-checked labels) and is then applied, unchanged, to test.

**Table 5. Triage on the test period, hand-checked labels (primary)** (`rq3_triage_results.csv`)

| Ranking | Val cutoff | Attacks found (of 38) | Test recall | Items reviewed (of 2,160) | Share reviewed | Precision top 10 | Precision top 50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `llm` | 0 | 38 | 1.000 | 2,160 | 100% | 0.50 | 0.32 |
| `detector` | 0.9648 | 20 | 0.526 | 24 | 1.1% | 1.00 | 0.46 |
| `llm+detector` | 0.4839 | 21 | 0.553 | 29 | 1.3% | 1.00 | 0.46 |
| `severity_rule` | 0 | 38 | 1.000 | 2,160 | 100% | 0.90 | 0.46 |
| `time_order` | 0.0487 | 29 | 0.763 | 2,055 | 95.1% | 0.00 | 0.00 |
| `random` (mean of 100) | – | 34.96 | 0.920 | 1,961 | 90.8% | 0.02 | 0.02 |

![Test recall against workload at each ranking's validation cutoff.](../results/figures/fig5_rq3_recall_vs_workload.png)

**Answer to RQ3: no, not under our pre-registered protocol.** No ranking kept 95% of the test attacks while reducing the share of items an analyst reviews.

- **The cutoff did not transfer from validation to test.** The detector-based rankings were set on validation to keep 19 of 20 attacks, and on test they kept 20 and 21 of 38 (52.6% and 55.3%) while reviewing only 24 and 29 items. Recall of about 55% against a 95% target is a clear miss. Validation and test hold different attack scenarios (m1 to m3 against m4 to m6 and s4), so the validation attacks were not a good guide to how high the test attacks would score. With 20 validation attacks the cutoff rests on the one or two lowest-scored of them, which makes it fragile.
- **The LLM alone did not reduce workload.** Its severities are coarse integers. Two validation attacks (`consent.exe` with no parent image) got severity 0 and three more (`plugin-container.exe` under Firefox) got 5, so the cutoff that keeps 19 of 20 falls to 0 and every item is reviewed. Its 100% recall is therefore not evidence of good triage. Paired with every other ranking, `llm` has clearly higher recall but also clearly higher workload (e.g. against `detector`: recall +0.474 [0.316, 0.632], share reviewed +0.989 [0.986, 0.992]); it never reviews fewer items than a baseline.
- **The fixed severity rule behaves the same way** (cutoff 0, everything reviewed), though it puts more attacks in its top 10 than the LLM (9 against 5).

What the data does show, stated as description rather than as a result: the detector's *ranking* of test items is good. Read from the test curve (which is chosen on test and is therefore never a cutoff), the detector would reach 95% and 100% recall after reviewing 8.0% of test items, against 90.8% for `llm+detector`, 96.8% for time order and 100% for the LLM alone. So the failure is in transferring the cutoff, not in the detector's ordering. Under the original ATLASv2 labels (sensitivity analysis), the validation cutoff happens to transfer: the detector finds all 58 test attacks while reviewing 25.2% of items, a 73.5% saving against time order. We report this next to the primary result, not in its place, because the hand-checked labels were declared primary before any RQ3 run.

![Detector ranking on the test curve compared with the share reviewed at the validation cutoff.](../results/figures/fig6_rq3_test_curve_vs_val_cutoff.png)

**Table 6. LLM answer quality on the 2,160 test items** (`rq3_answer_quality.csv`)

| Measure | Value |
| --- | --- |
| Retried once (first answer could not be parsed) | 0.97% (21) |
| Parse failures after the retry (target under 1%) | 0.74% |
| Hallucination rate (wrong item ID or evidence not in the item) | 1.35% |
| Valid answers with no evidence | 0.00% |

On the grounding half of RQ3 the results are positive: the LLM nearly always returns a usable, structured answer, and only 1.35% of valid answers cite an item or evidence string that is not in the input. Whether the explanations are *correct and useful* to an analyst was planned as a blind rating by two people. No human ratings were collected. Instead, on 2026-11-28 the same 60-item blind sheet (30 attacks, 30 benign, shuffled, no label, score or model name) was scored by two independent passes of an LLM judge (two hosted large language models of different sizes with differently worded instructions, each reading only the sheet and a scoring guide; deviation D10). **These are model ratings, not human ratings.** They show how a second, larger LLM reads the explanations, not how an analyst would.

**Table 6b. LLM-judge ratings of the triage explanations** (60 items, scores 1 to 5; `rq3_explanation_ratings.csv`)

| Criterion | Mean, pass A | Mean, pass B | Cohen's kappa | Quadratic-weighted kappa | Exact agreement |
| --- | --- | --- | --- | --- | --- |
| Grounded | 3.78 | 4.05 | 0.37 | 0.76 | 67% |
| Correct | 4.05 | 4.07 | 0.68 | 0.91 | 78% |
| Actionable | 3.13 | 2.97 | 0.17 | 0.58 | 43% |

Both passes judge most explanations correct (a 4 or 5 on 46 and 51 of the 60 items) and mostly grounded, but put actionability near the middle of the scale: the explanations say whether a process looks malicious and why, but seldom what an analyst should check or do next. The passes agree well on correctness and poorly on actionability, so the actionability means are the least reliable. Agreement between two model passes is not agreement between two people, and both passes may share the biases of one model family.

**Table 7. Sensitivity: original ATLASv2 labels** (58 test attacks; cutoff reset on val with 25 of 26 attacks)

| Ranking | Attacks found | Test recall | Share reviewed |
| --- | --- | --- | --- |
| `llm` | 58 | 1.000 | 100% |
| `detector` | 58 | 1.000 | 25.2% |
| `llm+detector` | 56 | 0.966 | 95.2% |
| `severity_rule` | 58 | 1.000 | 100% |
| `time_order` | 46 | 0.793 | 95.1% |

## 4.4 Robustness to altered log lines (RQ1, RQ2)

One fixed draw (seed 0) altered 5%, 10% and 20% of the `dedup` test lines (19,080 HDFS lines, 570,463 BGL lines), in about equal shares of word insertions, deletions, replacements and swaps with the neighbouring line. Every saved model scored the altered test sets with the threshold or *g* it chose on clean validation data, and its clean scores reproduced the saved predictions (the notebook's 0.005 check passed). Each parser read the altered lines after the clean log without changing any template: on BGL at 20%, the 62,792 distinct altered lines became 6,021 new events under Drain, 8,269 under the mask-only control and 3,530 under the LLM parser. The table gives the F1 drop (altered minus clean) with its paired 95% interval; clean F1 is the mean of the three seeds. All rows, metrics and parsers are in `results/tables/robustness_f1_drop.csv` and `robustness_paired_f1.csv` (F1), and in Drive `results/robustness/` (every metric).

| Dataset | Detector (parser) | Clean F1 | F1 drop at 5% | at 10% | at 20% |
| --- | --- | --- | --- | --- | --- |
| HDFS | DeepLog (Drain) | 0.675 | −0.204 [−0.231, −0.177] | −0.273 [−0.301, −0.245] | −0.325 [−0.354, −0.295] |
| HDFS | LogRobust (Drain) | 0.497 | −0.009 [−0.015, −0.005] | −0.016 [−0.023, −0.010] | −0.021 [−0.030, −0.012] |
| HDFS | Transformer (none) | 0.895 | −0.017 [−0.025, −0.010] | −0.030 [−0.042, −0.021] | −0.053 [−0.067, −0.040] |
| BGL | DeepLog (Drain) | 0.249 | −0.034 [−0.037, −0.032] | −0.035 [−0.038, −0.033] | −0.035 [−0.038, −0.033] |
| BGL | LogRobust (Drain) | 0.930 | −0.006 [−0.011, −0.002] | −0.017 [−0.023, −0.011] | −0.043 [−0.052, −0.034] |
| BGL | Transformer (none) | 0.954 | −0.035 [−0.042, −0.028] | −0.062 [−0.072, −0.053] | −0.107 [−0.119, −0.096] |

![F1 drop as more test lines are altered, for the three detectors on their primary inputs. Bands are paired 95% intervals.](../results/figures/fig7_robustness_f1_drop.png)

Which detector holds up (RQ1):

- **DeepLog breaks on HDFS.** An altered line that becomes a new event turns its session into an alert, so recall rises (+0.08 to +0.13) and false alarms grow by 326, 522 and 715 per 1,000 normal sessions at 5%, 10% and 20%. On BGL it already flags most normal windows (clean F1 0.25), so it has little left to lose (−0.035 at every rate).
- **LogRobust (Drain) loses the least.** Its drop is smaller than DeepLog's on HDFS at every rate and on BGL at 5% and 10% (no clear difference at 20%), and smaller than the transformer's on HDFS at 10% and 20% and on BGL at every rate (BGL 20%: −0.065 [−0.079, −0.050] for the transformer's drop minus LogRobust's).
- **The transformer is less robust than LogRobust but keeps its HDFS lead.** Changed words move its BERT message vectors, and its false alarms grow (BGL +35.5 per 1,000 at 20%). Its drop is smaller than DeepLog's on HDFS at every rate. In levels (seed means, not a tested comparison) it is still the best HDFS detector at 20% (F1 about 0.84 against 0.48 for LogRobust), while on BGL at 20% LogRobust (Drain) ends at about 0.89 and the transformer at about 0.85.

Which parser holds up (RQ2; paired differences of drops, positive means the first parser loses less):

- **LLM against mask-only (what the LLM itself adds):** with LogRobust, the LLM parse loses less F1 than the mask-only parse on BGL at every rate (+0.018, +0.031 and +0.054, all intervals above 0) and on HDFS at 5% and 20%. With DeepLog it loses less on HDFS at every rate (+0.046 to +0.053) and there is no clear difference on BGL.
- **LLM against Drain:** mostly no clear difference. LogRobust shows none on HDFS, and on BGL only at 20% (+0.010 [0.000, 0.021]). DeepLog on HDFS shows one only at 20% (+0.018 [0.000, 0.034]), and on BGL Drain is ahead by about 0.001 at every rate.
- **Mask-only against Drain:** wherever there is a clear difference, the mask-only control is less robust than Drain (LogRobust on BGL at every rate, −0.018 to −0.043; DeepLog on both datasets).
- **Caveat:** LogRobust on HDFS LLM events has a clean F1 of only 0.14 (one seed flags a single session), so its near-zero drop says little.

**Answer.** For RQ1, the transformer's accuracy lead survives altered lines on HDFS, but it is not the most robust detector: LogRobust loses less F1 on both datasets, and DeepLog collapses on HDFS. For RQ2, the LLM parser makes detectors hold up better than digit masking alone, but not clearly better than Drain. Limits: one draw of the alterations, synthetic changes after LogRobust's (not real software updates), and the `dedup` test set only (protocol §6).

# 5. Not done as planned

These were planned in the proposal and protocol but were not carried out as planned (`results/tables/status_of_planned_measures.csv`).

| Measure | RQ | Status |
| --- | --- | --- |
| Blind 1 to 5 ratings of the LLM's explanations (grounded, correct, actionable) by two raters, with unweighted and quadratic-weighted Cohen's kappa | RQ3 | **Replaced** (D10): no human ratings were collected. Two blind LLM-judge passes scored the 60-item sheet instead (§4.3, Table 6b). Human ratings remain future work. |
| ATT&CK technique match | RQ3 | **Dropped** (D5): ATLASv2 labels are binary. The LLM's named techniques are recorded but not scored (most common: T1059.001, 504 answers). |

# 6. Threats to validity

- **Small, unrepresentative validation splits.** HDFS validation covers under two hours and its anomaly rate is 3.55% against 1.46% in test; ATLASv2 validation holds 20 attacks. Both cause the cutoff and seed problems above.
- **Small test sets.** HDFS dedup has 198 anomalies and ATLASv2 test 38 attacks (each attack is about 2.6 points of recall), hence the wide intervals.
- **Synthetic alterations.** The robustness test uses one random draw of word-level changes, not real software updates; its intervals cover the resampling of test units, not other draws.
- **Sensitivity analyses declared after results were seen.** The gradient-clipping runs (D7, D9) and Rule D's floors on the first two HDFS models (D1) were added after some test results were known. They are reported next to, never in place of, the primary rows.
- **Bugs fixed and rerun.** D9 (the catch-all template) changed the BGL Mask and LLM rows; HDFS rows were unaffected.
- **Non-repeatable GPU training.** Notebook 10's seed 2 differed between two runs (D4); the less favourable run is reported.
- **ATLASv2 is a small lab dataset** (two Windows 7 hosts, ten attacks sharing steps, process events only), and its shipped labels both miss some attack activity and include some non-attack system processes.
- **One LLM.** All LLM triage and parsing results use one 4-billion-parameter open model run locally; larger or API models may behave differently but were excluded so that no ATLASv2 data left the Colab session. The one exception is the explanation ratings (D10): the 60 rated items, from the public ATLASv2 release, were sent to a hosted model for judging.
- **Model ratings instead of human ratings.** The explanation ratings come from two passes of an LLM judge, not from two people (D10). They are blind to the labels, but a model judge can share the triage model's blind spots, and agreement between two passes of related models can overstate how much two analysts would agree.

# 7. Conclusion

A parser-free transformer is the strongest detector we tested on both HDFS and BGL, although on HDFS much of its primary lead over LogRobust comes from LogRobust's unstable training. An LLM parser groups log lines better than Drain, but most of the gain comes from simple digit masking and none of it shows up as better detection. On the security side, the pipeline did not meet its central RQ3 goal: thresholds chosen on validation did not carry over to new attack scenarios, so either about half the attacks were missed or nothing was filtered. The LLM produced well-formed and almost always grounded explanations, and an LLM judge rated them mostly correct but only moderately actionable; whether analysts find them useful still needs a human study. When log lines change, LogRobust holds up best, the transformer keeps its HDFS lead, and an LLM parser helps over digit masking but not clearly over Drain. For OWASP A09 the practical lesson is that an alert ranking can look strong on the data it was tuned on and still fail to induce the right action on the next attack, so cutoffs need to be validated on attack scenarios the tuning never saw.

# References

- Alahmadi, Axon and Martinovic. 99% False Positives: A Qualitative Study of SOC Analysts' Perspectives on Security Alarms. USENIX Security, 2022.
- Chen and Liao. BERT-Log: Anomaly Detection for System Logs Based on Pre-trained Language Model. Applied Artificial Intelligence 36(1), 2022.
- Du, Li, Zheng and Srikumar. DeepLog: Anomaly Detection and Diagnosis from System Logs through Deep Learning. ACM CCS, 2017.
- He, Zhu, Zheng and Lyu. Drain: An Online Log Parsing Approach with Fixed Depth Tree. IEEE ICWS, 2017.
- Jiang et al. LILAC: Log Parsing using LLMs with Adaptive Parsing Cache. FSE, 2024.
- Le and Zhang. Log-based Anomaly Detection Without Log Parsing (NeuralLog). IEEE/ACM ASE, 2021.
- Le and Zhang. Log-based Anomaly Detection with Deep Learning: How Far Are We? IEEE/ACM ICSE, 2022.
- Liu et al. Interpretable Online Log Analysis Using Large Language Models with Prompt Strategies (LogPrompt). IEEE/ACM ICPC, 2024.
- OWASP Foundation. A09:2025 Security Logging and Alerting Failures. OWASP Top 10, 2025.
- Riddle, Westfall and Bates. ATLASv2: ATLAS Attack Engagements, Version 2. arXiv:2401.01341, 2023; and Alsaheel et al., ATLAS, USENIX Security 2021.
- Xu et al. Detecting Large-Scale System Problems by Mining Console Logs. SOSP, 2009.
- Zhang et al. Robust Log-Based Anomaly Detection on Unstable Log Data (LogRobust). ESEC/FSE, 2019.
- Zhou et al. Leveraging Large Language Models and BERT for Log Parsing and Anomaly Detection. Mathematics 12(17), 2024.
- Zhu et al. Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics. IEEE ISSRE, 2023.
- Zhu et al. Tools and Benchmarks for Automated Log Parsing. ICSE-SEIP, 2019.
