# Results

Final metric tables (CSV) and figures for the report go here. Intermediate data stays in the shared Drive folder.

- [`tables/`](tables/): the summary tables behind the [final report](../report/final_report.md), one CSV per table, each row naming the notebook it comes from. They are copied from the executed notebooks and the sections below; the full per-seed `results.csv`, bootstrap and prediction files stay in Drive. `status_of_planned_measures.csv` lists what is done, dropped and replaced (the blind ratings, scored by an LLM judge instead of people, D10).
- [`figures/`](figures/): the report's figures, drawn only from `tables/` by `python scripts/make_report_figures.py`.

## RQ1 progress (updated 2026-10-30)

Numbers below are copied from the executed notebooks in this repository; the CSVs they come from are in the Drive folder (`results/`). All rows follow the [evaluation protocol](../docs/evaluation_protocol.md): chronological 70/10/20 split, Rule D thresholds (`val_full_floor`), seeds 0 to 2, and the same `dedup` test set for every model. Intervals are 95% stratified bootstrap intervals of the seed mean (1,000 resamples, seed 0). DeepLog is semi-supervised; LogRobust and the transformer are supervised.

### BGL, `dedup` (5,705 windows, 683 anomalies)

| Model (parser) | Precision | Recall | F1 [95% CI] | AUPRC [95% CI] | False alarms / 1,000 [95% CI] | Source |
| --- | --- | --- | --- | --- | --- | --- |
| DeepLog (Drain) | 0.142 | 0.997 | 0.249 [0.247, 0.252] | 0.147 [0.140, 0.156] | 816.6 [805.7, 827.6] | notebook 08 |
| LogRobust (Drain) | 0.938 | 0.923 | 0.930 [0.919, 0.943] | 0.964 [0.955, 0.973] | 8.3 [5.9, 10.8] | notebook 08 |
| Transformer (none) | 0.957 | 0.951 | 0.954 [0.943, 0.964] | 0.981 [0.974, 0.987] | 5.8 [4.1, 7.7] | notebook 11 |

Paired comparisons (notebook 11, Transformer minus the other model, same resamples):

- **Transformer vs LogRobust:** the transformer is better on every `dedup` metric. F1 +0.024 [0.013, 0.035], AUPRC +0.017 [0.008, 0.026], false alarms −2.5 per 1,000 [−4.7, −0.2]. On `full`, AUPRC shows no clear difference (+0.008 [−0.001, 0.016]); the other metrics favour the transformer.
- **Transformer vs DeepLog:** the transformer is better on precision, F1 (+0.705 [0.694, 0.715]), AUPRC and false alarms; DeepLog has the higher recall (−0.046 [−0.063, −0.032]), because it flags almost every window with an unseen template (protocol §8).
- **Drift (notebook 11, step 5):** 4,759 of the 5,705 `dedup` windows contain a message never seen in training. On those the transformer keeps precision 0.955 and recall 0.954 (7.1 false alarms per 1,000); on the other 946 windows precision is 1.000 and recall 0.893 (28 anomalies).

### HDFS, `dedup` (1,011 sessions, 198 anomalies)

| Model (parser) | Precision [95% CI] | Recall [95% CI] | F1 [95% CI] | AUPRC [95% CI] | False alarms / 1,000 [95% CI] | Source |
| --- | --- | --- | --- | --- | --- | --- |
| DeepLog (Drain) | 0.568 [0.536, 0.601] | 0.859 [0.815, 0.896] | 0.675 [0.646, 0.704] | 0.648 [0.602, 0.705] | 177.5 [157.0, 198.4] | notebook 04 |
| LogRobust (Drain) | 0.539 [0.503, 0.574] | 0.507 [0.446, 0.569] | 0.497 [0.450, 0.542] | 0.714 [0.678, 0.752] | 150.9 [134.5, 168.9] | notebook 04 |
| Transformer (none) | 0.987 [0.973, 0.997] | 0.835 [0.803, 0.865] | 0.895 [0.873, 0.917] | 0.918 [0.901, 0.935] | 2.9 [0.8, 5.7] | notebook 10 (second run, see protocol §9 D4) |

Paired comparisons (notebook 10, Transformer minus the other model, same resamples as notebook 04):

- **Transformer vs LogRobust:** the transformer is better on every metric, on `dedup` and `full`. On `dedup`: F1 +0.398 [0.359, 0.439], AUPRC +0.203 [0.172, 0.236], false alarms −148 per 1,000 [−166, −131].
- **Transformer vs DeepLog:** on `dedup` the transformer is better on precision, F1 (+0.220 [0.181, 0.259]), AUPRC (+0.270 [0.210, 0.321]) and false alarms; recall shows no clear difference (−0.024 [−0.074, 0.035]). On `full` the transformer is better on every metric.
- The transformer's seeds differ a lot on `dedup`: F1 0.964, 0.969 and 0.752. Seed 2's validation threshold is the 0.5 floor, and its recall is 0.606; validation F1 is above 0.98 for every seed, so the validation split cannot tell them apart (protocol §8).
- **Two runs of notebook 10.** It was run twice; seeds 0 and 1 gave identical results, seed 2 did not (GPU training is not bit-for-bit repeatable). The numbers above are the second run's, because its models and predictions are the ones saved in Drive and used for the paired comparison. The first run's seed 2 had `dedup` F1 0.793, and the seed mean was 0.909 [0.887, 0.929]. Both are in `results.csv` and are disclosed in protocol §9, D4.

## RQ2 progress (updated 2026-11-18)

**Done:** Drain's side of the parsing comparison (notebook 09); the LLM parser and the mask-only control on the 2,000-line samples and on the full HDFS log (notebook 13). the downstream detection runs (notebook 14, rerun after the D9 fix). the robustness test (notebook 18, run 2026-11-18; see [below](#robustness-to-altered-log-lines-notebook-18-protocol-6)).

> **D9 fix (protocol §9).** Before 2026-11-15 the LLM parser and the mask-only control had a catch-all template: a BGL message made only of digit tokens became `<*>`, which matched every later message. Notebooks 13 and 14 were rerun with the fix; the numbers below are the rerun's. Before the fix, BGL GA was 0.6245 (LLM) and 0.6015 (Mask), the full BGL parses had 33 and 24 templates, and BGL LogRobust `dedup` F1 was 0.25 (LLM) and 0.18 (Mask). HDFS parses were unchanged.

### Parsing accuracy on Loghub's 2,000-line samples

Grouping accuracy (GA) asks whether lines are grouped correctly; parsing accuracy (PA) also asks whether each template marks the right tokens as variables. PA compares templates after `normalise_template` (protocol §6); `PA_strict` compares them as written. Drain uses the detection notebooks' settings and is fitted on the whole sample, as in the Loghub benchmark.

| Dataset | Parser | True templates | Parser templates | GA | PA | PA strict | Seconds / 1,000 lines | LLM calls / 1,000 lines | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HDFS | Drain | 14 | 16 | 0.9975 | 0.9990 | 0.000 | 0.018 | 0 | notebook 09 |
| BGL | Drain | 120 | 109 | 0.9640 | 0.8055 | 0.341 | 0.005 | 0 | notebook 09 |
| HDFS | Mask (control) | 14 | – | 1.0000 | 1.0000 | 0.000 | 0.020 | 0 | notebook 13 |
| HDFS | LLM (Qwen3-4B) | 14 | – | 1.0000 | 1.0000 | 0.720 | 11.4 | 7.0 | notebook 13 |
| BGL | Mask (control) | 120 | – | 0.9575 | 0.9340 | 0.375 | 0.009 | 0 | notebook 13 |
| BGL | LLM (Qwen3-4B) | 120 | – | 0.9880 | 0.8650 | 0.383 | 92.1 | 56.0 | notebook 13 |

`Mask` is the mask-only control (protocol §6): the LLM parser's digit mask, template matching and training-lines-first order, with the model removed. Mask − Drain is what the masking buys; LLM − Mask is what the LLM itself adds. Notebook 13 does not print the number of parser templates on the samples (–); it is in `parsing_accuracy_llm.csv` in Drive. The LLM's seconds are from the first, uncached run on a Colab T4 (batch 16).

- Drain's GA matches the published reference numbers (Zhu et al., ICSE-SEIP 2019: 0.998 on HDFS, 0.963 on BGL), so our implementation behaves like LogPAI's.
- **HDFS:** one ground-truth template is wrong (E12, 2 lines): Drain keeps the constant block size `67108864` where the ground truth has a variable. `PA_strict` is 0 only because Loghub writes `blk_<*>` where Drain's mask gives `<*>`.
- **BGL:** 389 lines in 81 ground-truth templates are wrong. The largest errors keep numbers that are variables in the ground truth (E12 `total interrupts`, 71 lines; E7 `rbs signal handler`, 51 lines), because BGL's only mask is `core\.\d+`. The same unmasked numbers and hex values cause the over-split templates of protocol §8.
- **LLM parser, HDFS sample:** every line is grouped and templated correctly (GA and PA 1.000), but so is every line under the mask-only control, so on this sample the LLM adds nothing over the masking. Only `PA_strict` differs (0.720 vs 0.000 for Mask and Drain), so the LLM writes its templates closer to Loghub's own notation.
- **LLM parser, BGL sample:** after the D9 fix the LLM parser groups best of the three (GA 0.9880 against 0.9640 for Drain and 0.9575 for Mask). Mask writes the most correct templates (PA 0.9340, against 0.8650 for the LLM and 0.8055 for Drain), so on BGL the LLM improves grouping over the mask alone but not template accuracy.
- **Cost:** with the template cache the LLM is asked once per new message shape: 7 and 24 calls per 1,000 sample lines, and 48 calls for all 11.2M HDFS lines (0.0043 per 1,000) and 427 for all 4.7M BGL lines (0.0899 per 1,000). 6 HDFS and 32 BGL answers did not match their message and fell back to the masked form.

### Grouping accuracy on the full HDFS log (notebook 13)

All 11,175,629 lines, against the ground-truth events of notebook 01 (29 true events). Training lines are parsed first; val and test lines can only add templates. PA is not computed here (protocol D6).

| Parser | Parser events | GA | Source |
| --- | --- | --- | --- |
| Drain | 48 | 0.8457 | notebook 13 |
| Mask (control) | 46 | 0.9601 | notebook 13 |
| LLM (Qwen3-4B) | 48 | 0.9990 | notebook 13 |

- On the full log the LLM parser groups almost every line correctly, against 0.846 for Drain. Most of that gain (0.846 to 0.960) already comes from the masking; the LLM adds the rest (0.960 to 0.999).
- Full BGL parses (after the D9 fix): 423 LLM templates (130 first seen after training) and 512 Mask templates (147). BGL has no line-level ground truth for the full log, so only the effect on detection is measured there.

### Detection with each parser (notebook 14)

Seed means (± standard deviation over seeds 0 to 2), `dedup` test set, Rule D (`val_full_floor`). Drain rows are from notebooks 02 to 08. Bootstrap intervals and paired differences are in `ci_downstream_parsers.csv` and `paired_downstream_parsers.csv` in Drive.

| Dataset | Parser | DeepLog F1 | LogRobust F1 | LogRobust AUPRC | LogRobust false alarms / 1,000 |
| --- | --- | --- | --- | --- | --- |
| BGL | Drain | 0.249 ± 0.000 | 0.930 ± 0.008 | 0.964 | 8.3 |
| BGL | Mask | 0.251 ± 0.000 | 0.920 ± 0.022 | 0.969 | 6.0 |
| BGL | LLM | 0.251 ± 0.001 | 0.915 ± 0.013 | 0.952 | 5.0 |
| HDFS | Drain | 0.675 ± 0.090 | 0.497 ± 0.130 | 0.714 | 150.9 |
| HDFS | Mask | 0.716 ± 0.039 | 0.664 ± 0.024 | 0.871 | 5.3 |
| HDFS | LLM | 0.661 ± 0.069 | 0.140 ± 0.113 | 0.402 | 2.5 |
| HDFS | Ground truth | 0.736 ± 0.029 | 0.170 ± 0.294 | 0.501 | 27.9 |

- **BGL:** with the fix, LogRobust on Mask and LLM events is close to LogRobust on Drain (F1 0.92 and 0.915 against 0.930). DeepLog stays at about 0.25 for every parser: it still flags only windows with an event unseen in normal training (§8), whichever parser names the events.
- **HDFS, primary rows:** unclipped LogRobust is too unstable here to rank parsers. Ground truth and LLM get the lowest `dedup` F1 but very few false alarms, because their seeds miss most new anomalies, while Drain's seeds raise 151 false alarms per 1,000. Read these rows with the sensitivity analysis below.

### Sensitivity analysis: LogRobust with gradient clipping on HDFS (notebook 14 §4, D9)

Not a primary result: declared after the primary rows above were seen (protocol §6, §9 D9). Only change: `grad_clip=1.0`, as in notebook 16. `dedup`, `val_full_floor`, seed means ± SD; paired differences against notebook 16's Drain+clip run, with 95% paired bootstrap intervals (`paired_downstream_parsers_clip.csv`).

| Parser | F1 | AUPRC | False alarms / 1,000 | F1 minus Drain+clip |
| --- | --- | --- | --- | --- |
| Drain (notebook 16) | 0.914 ± 0.009 | 0.961 | 7.0 | – |
| Mask | 0.885 ± 0.018 | 0.958 | 13.5 | −0.029 [−0.051, −0.007] |
| LLM | 0.873 ± 0.049 | 0.907 | 14.8 | −0.041 [−0.062, −0.018] |
| Ground truth | 0.858 ± 0.092 | 0.931 | 49.6 | −0.055 [−0.075, −0.034] |

- Once training is stable, every parser gives LogRobust an F1 between 0.86 and 0.91 on HDFS, and the 0.3 to 0.35 gaps of the primary rows disappear. Clipping raises `dedup` F1 by 0.22 (Mask), 0.73 (LLM) and 0.69 (ground truth) over the unclipped runs, all with intervals excluding 0.
- Drain+clip is slightly but clearly ahead of the others on F1. LLM+clip minus Mask+clip shows no clear difference on F1 (−0.012 [−0.032, 0.009]); AUPRC favours Mask (−0.051 [−0.074, −0.025]).
- Ground truth being no better than Drain is real under stable training too, with more false alarms (+42.6 per 1,000 [32.8, 52.9]). One possible reason is that Drain splits some ground-truth events (48 events against 29), and LogRobust can use the finer split. This is a hypothesis; it has not been tested.

## Robustness to altered log lines (notebook 18, protocol §6)

One fixed draw (seed 0) altered 5%, 10% and 20% of the `dedup` test lines (19,080 HDFS lines, 570,463 BGL lines), in about equal shares of word insertions, deletions, replacements and swaps with the neighbouring line. Every saved model scored the altered test sets with the threshold or *g* it chose on clean validation data, and its clean scores reproduced the saved predictions (the notebook's 0.005 check passed). Each parser read the altered lines after the clean log without changing any template: on BGL at 20%, the 62,792 distinct altered lines became 6,021 new events under Drain, 8,269 under the mask-only control and 3,530 under the LLM parser. The table gives the F1 drop (altered minus clean) with its paired 95% interval; clean F1 is the mean of the three seeds. All rows, metrics and parsers are in `results/tables/robustness_f1_drop.csv` and `robustness_paired_f1.csv` (F1), and in Drive `results/robustness/` (every metric).

| Dataset | Detector (parser) | Clean F1 | F1 drop at 5% | at 10% | at 20% |
| --- | --- | --- | --- | --- | --- |
| HDFS | DeepLog (Drain) | 0.675 | −0.204 [−0.231, −0.177] | −0.273 [−0.301, −0.245] | −0.325 [−0.354, −0.295] |
| HDFS | LogRobust (Drain) | 0.497 | −0.009 [−0.015, −0.005] | −0.016 [−0.023, −0.010] | −0.021 [−0.030, −0.012] |
| HDFS | Transformer (none) | 0.895 | −0.017 [−0.025, −0.010] | −0.030 [−0.042, −0.021] | −0.053 [−0.067, −0.040] |
| BGL | DeepLog (Drain) | 0.249 | −0.034 [−0.037, −0.032] | −0.035 [−0.038, −0.033] | −0.035 [−0.038, −0.033] |
| BGL | LogRobust (Drain) | 0.930 | −0.006 [−0.011, −0.002] | −0.017 [−0.023, −0.011] | −0.043 [−0.052, −0.034] |
| BGL | Transformer (none) | 0.954 | −0.035 [−0.042, −0.028] | −0.062 [−0.072, −0.053] | −0.107 [−0.119, −0.096] |

RQ1, which detector holds up:

- **DeepLog breaks on HDFS.** An altered line that becomes a new event turns its session into an alert, so recall rises (+0.08 to +0.13) and false alarms grow by 326, 522 and 715 per 1,000 normal sessions at 5%, 10% and 20%. On BGL it already flags most normal windows (clean F1 0.25), so it has little left to lose (−0.035 at every rate).
- **LogRobust (Drain) loses the least.** Its drop is smaller than DeepLog's on HDFS at every rate and on BGL at 5% and 10% (no clear difference at 20%), and smaller than the transformer's on HDFS at 10% and 20% and on BGL at every rate (BGL 20%: −0.065 [−0.079, −0.050] for the transformer's drop minus LogRobust's).
- **The transformer is less robust than LogRobust but keeps its HDFS lead.** Changed words move its BERT message vectors, and its false alarms grow (BGL +35.5 per 1,000 at 20%). Its drop is smaller than DeepLog's on HDFS at every rate. In levels (seed means, not a tested comparison) it is still the best HDFS detector at 20% (F1 about 0.84 against 0.48 for LogRobust), while on BGL at 20% LogRobust (Drain) ends at about 0.89 and the transformer at about 0.85.

RQ2, which parser holds up (paired differences of drops; positive means the first parser loses less):

- **LLM against mask-only (what the LLM itself adds):** with LogRobust, the LLM parse loses less F1 than the mask-only parse on BGL at every rate (+0.018, +0.031 and +0.054, all intervals above 0) and on HDFS at 5% and 20%. With DeepLog it loses less on HDFS at every rate (+0.046 to +0.053) and there is no clear difference on BGL.
- **LLM against Drain:** mostly no clear difference. LogRobust shows none on HDFS, and on BGL only at 20% (+0.010 [0.000, 0.021]). DeepLog on HDFS shows one only at 20% (+0.018 [0.000, 0.034]), and on BGL Drain is ahead by about 0.001 at every rate.
- **Mask-only against Drain:** wherever there is a clear difference, the mask-only control is less robust than Drain (LogRobust on BGL at every rate, −0.018 to −0.043; DeepLog on both datasets).
- **Caveat:** LogRobust on HDFS LLM events has a clean F1 of only 0.14 (one seed flags a single session), so its near-zero drop says little.

Limits: one draw of the alterations, synthetic changes after LogRobust's (not real software updates), and the `dedup` test set only (protocol §6).

## RQ3 progress (updated 2026-11-15)

**Done:** the triage dataset (notebook 12); the LLM triage, its baselines, workload, hallucination and parse-failure rates (notebook 15). **Replaced (D10):** the blind ratings were scored by two LLM-judge passes, not by people.

### ATLASv2 triage items (notebook 12)

Each item is one Sysmon process start (EventID 1). The 26 Sysmon exports hold 329,316 events; 198,464 repeats across the cumulative exports were removed, leaving 130,852 unique events, of which 65,488 are process starts. 112 of them (0.17%) are labelled attacks from 4,081 ground-truth Security events. Every attack run has at least one labelled item.

| Split | Items | Attacks | Attack rate | Attack runs | Period (UTC) |
| --- | --- | --- | --- | --- | --- |
| train | 60,986 | 28 | 0.05% | s1, s2, s3 | 2022-07-15 13:07 to 2022-07-19 15:29 |
| val | 2,342 | 26 | 1.11% | m1, m2, m3 | 2022-07-19 15:30 to 20:41 |
| test | 2,160 | 58 | 2.69% | m4, m5, m6, s4 | 2022-07-19 22:30 to 2022-07-20 01:05 |

- **Small test set.** 58 test attacks under the original labels means each one is worth about 1.7 points of recall. Report recall as a count as well as a share, with its interval.
- **Hand-checked labels are primary.** The most common labelled programs are `payload.exe` (32), `dllhost.exe` (18), `SearchProtocolHost.exe` (14) and `cmd.exe` (11), and some are system processes that touched attack files (4663 events) rather than attack steps. A hand check of all 112 attack items (Drive: `results/atlasv2_attack_label_check.csv`) marked 36 as no clear attack step. Those count as benign in the primary RQ3 results; the original labels are the sensitivity analysis (protocol §6). The split counts above are the original ones; notebook 15 prints the checked counts.

### Triage results (notebook 15)

Hand-checked labels (primary): train 60,986 items with 18 attacks, val 2,342 with 20, test 2,160 with 38. Each ranking's cutoff is set on val to keep ⌈0.95 n⌉ of the val attacks, then applied to test.

| Ranking | Val cutoff | Test recall at the val cutoff | Attacks found (of 38) | Share of test items reviewed | Items reviewed | Precision in top 10 | Precision in top 50 | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `llm` | 0 | 1.000 | 38 | 1.000 | 2,160 | 0.500 | 0.320 | notebook 15 |
| `detector` | 0.9648 | 0.526 | 20 | 0.0111 | 24 | 1.000 | 0.460 | notebook 15 |
| `llm+detector` | 0.4839 | 0.553 | 21 | 0.0134 | 29 | 1.000 | 0.460 | notebook 15 |
| `severity_rule` | 0 | 1.000 | 38 | 1.000 | 2,160 | 0.900 | 0.460 | notebook 15 |
| `time_order` | 0.0487 | 0.763 | 29 | 0.951 | 2,055 | 0.000 | 0.000 | notebook 15 |
| `random` (mean of 100) | – | 0.920 | 34.96 | 0.908 | 1,961.22 | 0.015 | 0.016 | notebook 15 |

- **No ranking meets the goal on test.** None keeps 95% of test attacks while cutting the share reviewed. `detector` and `llm+detector` review only 1.1% and 1.3% of test items but catch 20 and 21 of the 38 attacks (recall 0.526 and 0.553). `llm` and `severity_rule` keep every attack only because their val cutoff is 0, so every item is reviewed.
- **The `llm` cutoff is on a knife edge.** Two val attacks (`consent.exe`, with no parent image) got severity 0 from the LLM, and three more (`plugin-container.exe` under Firefox) got 5, so the cutoff that keeps 95% of the 20 val attacks falls to 0 (`atlasv2_val_attack_scores.csv`).
- **Paired differences, `llm` minus each other ranking** (95% bootstrap intervals, 1,000 resamples): against `detector`, recall +0.474 [0.316, 0.632] and share reviewed +0.989 [0.986, 0.992]; against `llm+detector`, recall +0.447 [0.290, 0.605] and share reviewed +0.987 [0.982, 0.990]; against `time_order`, recall +0.237 [0.105, 0.395] and share reviewed +0.049 [0.040, 0.058]. All are clear; `llm` and `severity_rule` do not differ. So at the val cutoffs the LLM never reviews fewer items than a baseline.
- **Trade-off on the test curve** (descriptive only, never a cutoff): the smallest share of test items that reaches 90%, 95% and 100% recall is 0.071, 0.080 and 0.080 for `detector`; 0.901, 0.908 and 0.908 for `llm+detector`; 1.000 for `llm` and `severity_rule`; 0.961, 0.968 and 0.968 for `time_order`; and 0.898, 0.948 and 0.974 for `random`.
- **Original labels (sensitivity):** 26 val and 58 test attacks. `detector` finds all 58 while reviewing 25.2% of test items (545), a 73.5% saving against `time_order`; `llm+detector` finds 56 (recall 0.966) but reviews 95.2%; `llm` and `severity_rule` again review everything; `time_order` finds 46 (0.793). Saved as `atlasv2_triage_results_original_labels.csv`.

### Answer quality (notebook 15, test answers)

| Measure | Value |
| --- | --- |
| Answers | 2,160 |
| Retried once (answer could not be parsed) | 0.97% (21) |
| Parse failures after the retry (target under 1%) | 0.74% |
| Hallucination rate (valid answers citing another item or evidence not in the item) | 1.35% |
| Valid answers with no evidence | 0.00% |

- On val, 17 answers were retried and 0.43% still failed after the retry.
- Most named ATT&CK techniques (recorded, not scored, D5): T1059.001 (504), T1068 (57), T1566.002 (12), T1056.001 (10), T1046 (9).
- 3 batches were split after running out of GPU memory (protocol D8).
- **Explanation ratings (LLM judge, not human; D10):** two independent blind model passes over the 60-item sheet. Means (pass A / pass B): grounded 3.78 / 4.05, correct 4.05 / 4.07, actionable 3.13 / 2.97. Cohen's kappa (quadratic-weighted): grounded 0.37 (0.76), correct 0.68 (0.91), actionable 0.17 (0.58). Tables: `rq3_explanation_ratings.csv`, per-item scores `rq3_explanation_rating_scores.csv`.
