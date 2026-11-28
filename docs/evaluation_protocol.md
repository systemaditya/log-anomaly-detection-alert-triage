# Evaluation protocol

Adopted 2026-10-25. Every result that goes into the report follows these rules. They are
fixed **before** the remaining experiments run (BGL, the transformer, the LLM parser,
robustness and triage), so that no model's settings are chosen, or its rules changed,
after looking at its test results. To change a rule, open a pull request that edits this
file *before* the affected runs, and add an entry to the [deviations log](#9-deviations-log).

The rules put the proposal's §5.2 and §6 and Le & Zhang (ICSE 2022) into concrete steps.

## 1. What each split may be used for

| Split | May be used for | Must not be used for |
| --- | --- | --- |
| **train** (earliest 70%) | Fitting anything: model weights, Drain templates (fitted on training lines, then frozen), TF-IDF weights, vocabularies, embeddings | — |
| **val** (next 10%) | Choosing settings, by the rule in §3 only | Fitting weights; changing a rule after the fact |
| **test** (latest 20%) | One evaluation per final configuration and seed | Choosing any setting, epoch, threshold, prompt or rule; deciding to rerun with different settings |

- A **final configuration** is fixed in code and committed before its test run. Its
  `params` (in `results.csv`) record every setting, including the decision setting.
- If a test result reveals a bug, fix the bug, rerun, and record it in §9. Changing a
  *setting* or *rule* because the test result was disappointing is not allowed.

## 2. Splits and duplicates

- **Split by time, never at random.** Sessions are ordered by start time and split
  70/10/20 (`splits.chronological_split`). On HDFS the test split is exactly the one of the
  earlier 80/20 split: 115,013 sessions, 1,679 anomalies (asserted in notebook 01).
  BGL uses the same fractions, ordered by window start time.
- **BGL windows** (declared 2026-10-27, before any BGL run). BGL has no session
  identifier, so its lines are ordered by time and grouped into non-overlapping windows
  of **100 consecutive lines** (`data.bgl.fixed_windows`); the last window may be shorter.
  A window is anomalous if any of its lines is an alert. This is the "100 logs (chron.)"
  setting of Le & Zhang (ICSE 2022, Tables 1 and 3), so BGL results can be set against
  theirs. They also show that results change with the window size, so the size is fixed
  here and never tuned.
- **Duplicates.** A val session is a duplicate if its event sequence also occurs in train;
  a test session if it occurs in train or val (`splits.mark_duplicates`). Repeats inside
  one split are kept. Duplicates are a separate evaluation category, **not anomalies and
  not data errors**: a model can score them by memory rather than by generalising.
- **Which sequence decides duplicates.** It must not depend on the parser being
  evaluated, so every parser and model is scored on the same test set:
  - HDFS: Loghub's ground-truth events (`gt_events`, from `Event_traces.csv`).
  - BGL: ground-truth templates for the whole log if available (for example Loghub-2.0);
    otherwise the event sequences of the train-only, frozen Drain parse, computed once
    and reused unchanged for every parser and model.

## 3. Choosing the decision setting (thresholds, *g*)

**Rule D, used for every detector:**

1. Start from the method's published or default operating point:
   DeepLog *g* = 9 (Du et al., 2017); P(anomaly) ≥ 0.5 for every classifier
   (LogRobust, the transformer).
2. Validation may only make the model **stricter**: among settings at least as strict as
   the default, take the one with the best F1 on the **full** val split; ties go to the
   stricter setting (fewer alerts). Code: `MIN_G` in notebook 02,
   `best_f1_threshold(..., min_threshold=0.5)` in notebook 03.
3. Log these runs as `tuned_on = val_full_floor`. They are the **primary** results.
4. Also log the unconstrained choice (best val F1 over all settings) as
   `tuned_on = val_full`. It is a **sensitivity analysis**, reported but never used to
   pick a winner.

Why the full val split and why a floor: see §8 (validation is not representative of the
test period) and §9, entry D1.

- **Training budget** (epochs, steps, learning rate) is fixed in the notebook before the
  test run. There is no early stopping on test, and none on val unless it is declared
  here first.
- **Triage (RQ3)** uses its own rule, fixed in §6.

## 4. Seeds

- Every model is trained with seeds **0, 1 and 2**. More seeds are allowed if declared in
  the notebook before the run, and then apply to every run of that model.
- Report every seed in `results.csv`; never drop a seed after seeing its result.

## 5. Metrics and how they are reported

- **Primary test set:** `dedup` (duplicates removed). `full` is always reported next to it,
  for comparison with published numbers.
- **Detection metrics** (`metrics.detection_metrics`), anomaly = positive class:
  precision, recall, F1, AUPRC (average precision) and false alarms per 1,000 normal
  sessions. **F1 and AUPRC are co-primary**: AUPRC does not depend on the decision setting,
  F1 does.
- **Uncertainty:**
  - Mean ± standard deviation over seeds (`results.summarise`).
  - A 95% bootstrap confidence interval for each metric's seed mean: resample test
    sessions with replacement, stratified by label, 1,000 times with a fixed seed (0);
    in each resample, compute the metric for every seed's predictions and average over
    seeds; report the 2.5th and 97.5th percentiles. All models use the same resamples.
- **Claiming that model A beats model B** requires the paired bootstrap 95% interval of
  (A − B), on the same resamples, to exclude 0, for that metric and test set. Otherwise
  report "no clear difference". A model better on one metric and worse on another is
  reported as such.
- **Implementation:** `logtriage.bootstrap` (`bootstrap_metrics`, `confidence_intervals`,
  `paired_difference`). Notebook 04 applies it to the saved HDFS models after checking
  they reproduce the logged results, and saves each model's test predictions so later
  models are compared on the same resamples. Notebook 08 does the same for BGL.
- **Context for every comparison:** DeepLog is semi-supervised (trained on normal
  sessions only); LogRobust and the transformer are supervised. State this wherever they
  are compared.

## 6. Research-question rules

**RQ1 (detectors).** DeepLog, LogRobust and the transformer are compared on the same
splits, the same dedup test set and Rule D, with Drain events (the transformer reads raw
messages, as the parser-free option).

**The transformer** (declared 2026-10-30, before any transformer run). It follows
NeuralLog (Le & Zhang, ASE 2021) and is fixed as follows for HDFS and BGL alike:

- **Input:** each line's raw message after one fixed rule, `messages.message_text`:
  tokens containing a digit are dropped and the rest is lowercased. Nothing is learned
  from the logs, so the rule cannot be fitted to any split. In `results.csv` its
  `parser` is `none`.
- **Message vectors:** `bert-base-uncased`, frozen (never trained on our logs), mean of
  the last hidden states over at most 64 word pieces. Every distinct message is encoded
  once; messages first seen after the training period get vectors the same way. The hub
  commit of the weights is logged in `params`.
- **Classifier:** `models.transformer.LogTransformer`: a linear projection to 128
  numbers, sinusoidal positions, 2 pre-norm encoder layers (4 heads, feed-forward 256,
  dropout 0.1), attention pooling and a 2-class output. Supervised, like LogRobust.
- **Training budget:** LogRobust's, 10 epochs × 300 steps of 256 sessions or windows,
  Adam with learning rate 5 × 10⁻⁴, class weight 1, no early stopping. Whole sessions
  (HDFS) and 100-line windows (BGL) are read; nothing is cut.
- **Decision setting and seeds:** Rule D with the 0.5 floor on the full val split
  (§3), seeds 0, 1 and 2 (§4); the unconstrained threshold is logged as the
  sensitivity analysis.
- **Duplicates and test sets:** the dedup flags of §2, unchanged, so the transformer is
  scored on exactly the test sessions and windows DeepLog and LogRobust were.
- **Comparisons:** notebooks 10 (HDFS) and 11 (BGL) give its bootstrap intervals and
  its paired differences with LogRobust and DeepLog (§5), on the predictions notebooks
  04 and 08 saved.
- **One test evaluation.** Once notebook 10 or 11 has saved its test predictions
  (`results/predictions/<dataset>_none_transformer.npz`), a rerun skips training and
  reuses them (`RETRAIN = False`), e.g. to add the paired comparison after notebook 04
  or 08 has run. `RETRAIN = True` is only for a rerun after a bug fix, recorded in §9.
- **Departure from the proposal's wording.** Proposal §5.2 says "a fine-tuned compact
  BERT-family encoder [P4, P6]". The design above, fixed before the runs, follows
  NeuralLog (P6): BERT is frozen and only the compact transformer on top of it is trained.
  BERT-Log's (P4) fine-tuning of BERT itself was not run. In the report, call the
  detector "NeuralLog-style" and state this; a fine-tuned variant would be a new model,
  declared here before its run.

**Stabilised training, a sensitivity analysis** (declared 2026-11-06, after the primary HDFS
results of notebooks 03 and 10 were seen; D7). LogRobust's HDFS training loss jumps between
epochs (seed 0: 0.014 at epoch 8, 0.058 at epoch 9), and the seeds that end on a jump are the
weak ones (§8). To measure how much of the HDFS gap between the transformer and LogRobust
comes from that instability:

- **The one change:** the gradient norm is clipped to **1.0** before every optimiser step
  (`grad_clip=1.0`, `torch.nn.utils.clip_grad_norm_`). Everything else is the primary
  setting of §6 and notebooks 03 and 10: vectors, network, 10 epochs × 300 steps,
  learning rate, seeds 0 to 2, Rule D on the full val split (floor 0.5, with the unconstrained
  threshold logged too), the same dedup and full test sets. No other setting is tried.
- **Both supervised models,** so the comparison stays like for like: in `results.csv` the
  models are `LogRobust+clip` (parser `Drain`) and `Transformer+clip` (parser `none`).
- **HDFS only.** On BGL the training loss of both models falls steadily (notebooks 07 and 11),
  so there is no instability to remove.
- **Reported as a sensitivity analysis,** next to the primary rows and never in their place:
  the primary HDFS conclusion stays the one from notebooks 04 and 10. Notebook 16 gives
  intervals and paired differences on the resamples of notebook 04: `Transformer+clip` −
  `LogRobust+clip` (does the transformer's lead hold when both train stably?),
  `Transformer` − `LogRobust+clip`, and each clipped model minus its primary version.
- **One test evaluation** per seed, with the rerun guard of notebooks 10 and 11.

**RQ2 (parsing).**

- **Parsing accuracy:** grouping accuracy and parsing accuracy against ground-truth
  templates, on Loghub's 2,000-line samples (HDFS and BGL) and on the full HDFS log. Also
  report LLM calls and seconds per 1,000 lines.
  Code: `parsing.drain.grouping_accuracy` and `parsing_accuracy`. Parsing accuracy
  compares templates after `normalise_template`, where every token containing `<*>`
  becomes `<*>` and runs of `<*>` count as one. This rule is the same for every parser,
  and the unnormalised score is reported next to it. Drain's scores come from
  notebook 09, which uses the detection notebooks' settings and fits on the whole
  sample, as in the Loghub benchmark. An LLM parser's few-shot examples must not come
  from the 2,000 lines it is scored on.
- **Downstream detection:** every parser (Drain, LLM, ground truth as the upper bound)
  learns its templates from training lines only (for the LLM parser: its few-shot
  examples and template cache), and is scored with the same detectors, rules and test set.
- **Robustness:** alter 5%, 10% and 20% of **test** events (word insertions, deletions,
  replacements and event-order shuffles, as in LogRobust), with fixed seeds. Train and val
  are not altered, and decision settings stay as chosen on the clean val split. Report
  the F1 drop from the clean test set.

**The robustness test in detail** (declared 2026-11-16, before any robustness run;
`logtriage.robustness`, notebook 18):

- **What is altered:** the lines of the `dedup` test sessions (HDFS) and windows (BGL), the
  primary test set of §5. The `full` set is not scored: altering it would cost an LLM call
  for most altered lines of 115,013 HDFS sessions.
- **How:** each altered line gets one of four alterations with equal probability: a word
  inserted at a random position, a random word deleted, a random word replaced by another,
  or the line swapped with the next line of its unit (the last line with the one before). A
  *word* is a token with no digit, so identifiers and numbers are never the token deleted
  or replaced; inserted and replacing words are drawn from the words of the templates
  Drain learned from training lines (`word_vocabulary`). An alteration that cannot change
  its line (a deletion from a line with fewer than two tokens or no word, a replacement on a
  line with no word or by the same word, a swap in a one-line unit) becomes an insertion,
  so exactly the stated share of lines is altered.
- **One draw, nested rates:** the lines are put in one random order with **seed 0**, and
  rate *r* alters the first `round(r × lines)` of them, each with an alteration drawn once.
  The 5% lines are among the 10% lines, which are among the 20%, altered the same way.
  Every parser and detector reads the same altered logs, so their drops are paired. Other
  draws of the alterations are not run.
- **Parsing the altered lines:** each parser's state is rebuilt by parsing the full clean
  log exactly as notebooks 02, 05 and 13 did (checked against the saved events). The altered
  lines are parsed after it: Drain frozen, so they can join any existing event but change
  no template; the LLM parser and the mask-only control with `fitting=False`, so they can
  only add templates. A line that matches nothing becomes a new event. The transformer
  reads an altered line's text after the digit rule (§6), with a BERT vector if the text is
  new. LogRobust's new templates get vectors from the same TF-IDF fitted on training
  templates. Every clean event keeps the vector saved in its model file.
- **What is scored:** the saved models of three seeds each, unchanged, at their saved
  decision setting: DeepLog and LogRobust on Drain, Mask and LLM events, and the
  transformer. Not scored: ground truth (it has no events for altered lines) and the
  clipped sensitivity models (§6, D7 and D9). Before any altered score, each model's clean
  score must reproduce its saved predictions (F1 and AUPRC within 0.005).
- **Reported:** every metric clean and at each rate, and the **drop** (altered minus clean)
  with a paired 95% bootstrap interval on the resamples of §5 (1,000, seed 0, stratified;
  the units and labels do not change). One model is called **more robust** than another
  only where the paired interval of their drops excludes 0. The comparisons are fixed
  now: for RQ1, the transformer against LogRobust and against DeepLog, and LogRobust
  against DeepLog (all on Drain); for RQ2, for each of DeepLog and LogRobust, LLM against
  Mask (what the LLM itself adds), Mask against Drain, and LLM against Drain.

**The LLM** (declared 2026-11-03, before any LLM run), the same for RQ2 and RQ3:
`Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0, 4.0 billion parameters, no thinking mode) at hub
commit `cdbee75f17c01a7cc42f958dc650907174af0554`, run with `transformers` inside the Colab
session. No log line is sent to an external service: that is required for ATLASv2 (RQ3,
below), and using one model keeps RQ2 and RQ3 comparable. Greedy decoding
(`do_sample=False`, the protocol's "temperature 0"), float16 (bfloat16 where the GPU
supports it), batches of up to 16 prompts with left padding, asked longest first; a batch
that runs out of GPU memory is split in half and asked again, and a prompt longer than 1,024 tokens
is read in chunks of 1,024 with its key/value cache carried forward (D8). Every answer is cached on disk,
keyed by the model commit and the exact prompt (`llm.ChatModel`), so a rerun repeats the
same answers without calling the model.

**The LLM parser** (declared 2026-11-03; `parsing.llm.LLMParser`):

- **Prompt:** a fixed instruction and three hand-written examples from systems other than
  HDFS and BGL (in `parsing/llm.py`). No HDFS or BGL line is ever an example, so the
  2,000-line samples it is scored on cannot reach the prompt. The model returns one
  template with each variable written `<*>`.
- **Template cache,** as in LILAC (Jiang et al., FSE 2024): every message is first matched
  against the templates already found, after one fixed pre-processing step for all messages
  (each token containing a digit becomes `<*>`). Only a message that matches none goes to
  the model, and its answer becomes a new template. If an answer does not match its own
  message, that message's pre-processed form becomes the template instead; these
  fallbacks are counted.
- **Training lines first:** on the full logs, the lines of training sessions or windows
  are parsed first and fill the cache. Val and test lines are parsed after them; they may
  add templates but never change the event of a training line (the LLM counterpart of
  Drain's freeze, §2).
- **Logged:** LLM calls and seconds per 1,000 lines, and the number of fallbacks.

**The mask-only control** (declared 2026-11-06, before any LLM-parser run;
`parse_messages(..., model=None)`). The LLM parser above does two things that Drain does not: the
digit mask and the LLM. To tell them apart, a third parser runs the LLM parser's pipeline with
the model removed: the same pre-processing (each token containing a digit becomes `<*>`), the
same template matching and the same training-lines-first order, but a message that matches no
template becomes a template itself, in its pre-processed form. It never calls a model. In
`results.csv` its parser is `Mask`. It is scored exactly as the LLM parser is (2,000-line
samples, full-HDFS grouping accuracy, downstream runs), and the comparisons are read as:

- **Mask − Drain:** what the digit mask and template matching buy over Drain.
- **LLM − Mask:** what the LLM itself adds. This is the comparison RQ2 asks about; LLM − Drain
  is reported too, but credits the LLM with the mask's effect.

**Ground truth as the upper-bound parser** (HDFS only): the `gt_events` of notebook 01
(Loghub's `Event_traces.csv`, aligned line by line with each session's `line_ids`) are the
events, with `HDFS.log_templates.csv` as their templates; in `results.csv` the parser is
`GroundTruth`. BGL has no whole-log ground truth, so it has no upper-bound run.

**Downstream runs** (notebook 14): DeepLog and LogRobust exactly as in notebooks 02, 03, 06
and 07 (same settings, Rule D, seeds 0 to 2), on events from the LLM parser and the
mask-only control (HDFS and BGL) and from ground truth (HDFS), with intervals and paired
differences against the Drain models of the same dataset on the resamples of notebooks 04
and 08, and of each LLM-parser model against the mask-only model of the same dataset. The test sets do not
change with the parser: duplicates stay decided by ground truth (HDFS) or the frozen Drain
parse (BGL), as §2 says.

**Downstream runs with stabilised training, a sensitivity analysis** (declared 2026-11-15, after
the primary rows of notebook 14 were seen; D9). On HDFS, unclipped LogRobust's `dedup` scores
swing between seeds by more than the differences between parsers (Drain: F1 0.497 ± 0.130,
false alarms 151 ± 126 per 1,000; notebook 16), so the primary HDFS LogRobust parser comparison
cannot separate parsers from training luck. Notebook 14, section 4, therefore also trains
LogRobust on the `Mask`, `LLM` and `GroundTruth` HDFS events with notebook 16's one change
(`grad_clip=1.0`) and nothing else, logs it as `LogRobust+clip`, and pairs each parser with
notebook 16's `LogRobust+clip` on Drain (and LLM with Mask), on the resamples of notebook 04.
HDFS only, as in notebook 16. Reported next to the primary rows, never in their place.

**Full-HDFS parsing accuracy** (notebook 13): grouping accuracy of Drain, the mask-only control and the
LLM parser on all 11,175,629 lines, against each line's ground-truth event from `gt_events`. Parsing
accuracy is computed on the 2,000-line samples only (D6).

**RQ3 (triage).**

**The triage dataset** (declared 2026-11-01, before any RQ3 run). ATLASv2 (Riddle,
Westfall and Bates, 2023; https://bitbucket.org/sts-lab/atlasv2) replaces the
proposal's Kaggle dataset (D5):

- **Data:** the Sysmon logs of hosts h1 and h2: four benign days (15–18 July 2022) and
  ten attack scenarios on 19–20 July (16 host-runs), plus the authors' ground truth.
  Only `data/*/h*/sysmon/*.xml` and the ground-truth files are used.
- **Item to triage:** one Sysmon process-creation event (EventID 1):process, command
  line, parent process, user and time. Duplicates across the cumulative benign exports
  are removed on `(host, EventRecordID, time)`: every attack ran on a fresh snapshot of the virtual machine, which rewinds the event counter, so record IDs repeat across runs for different events.
- **Labels:** an item is an attack if its `(host, ProcessId, Image)` matches the process
  that a ground-truth Security event of the same attack run is about (the new process of
  a process creation, 4688; the acting process of a file access, 4663, or a network
  connection, 5156), within that run's labelled time span ± 5 minutes. Matching uses
  process ID **and** program, because Windows reuses process IDs. Every other item is
  benign. The ground truth is extracted once by `scripts/extract_atlas_labels.py`.
- **Split:** by time, but not 70/10/20 (§2), because every attack falls on the last day
  and a 70/10/20 cut would put all of them in test. Train = everything before
  2022-07-19 15:30 UTC (benign days, attacks s1–s3); val = 15:30–21:30 (m1–m3);
  test = after 21:30 (m4–m6, s4).
- **What the LLM sees:** process, command line, parent process, user, time and an item
  ID. Never the file name, run name (`m1`, `benign-3`), period or label.

**The triage model and prompt** (declared 2026-11-03, before any RQ3 run). The LLM declared
under RQ2, one prompt per item, zero-shot: no ATLASv2 item is ever an example
(`triage.PROMPT`). It answers in JSON with `item_id`; `severity`, an integer from 0 to 100
for how urgently an analyst should review the item; `explanation`, at most three
sentences; `evidence`, exact strings copied from the item's fields; and `technique`, an
ATT&CK technique ID or null, recorded but not scored (D5). An answer that is not valid JSON
or has no `severity` is retried **once** (added 2026-11-06, before any RQ3 run): the model gets
the original prompt, its first answer and a fixed reminder to answer in JSON
(`triage.retry_conversation`), and the retry's answer is used if it parses. An answer that
still does not parse is a parse failure: it gets severity 0 (reviewed last). The retry and
failure rates are both reported. Only val and test items are triaged; a zero-shot model does not need the
training split.

**Rankings compared** (each gives every item a score; higher scores are reviewed first, and
ties are reviewed in time order):

- `llm`: the severity.
- `detector`: P(attack) from logistic regression on TF-IDF character 3- to 5-grams of the
  program, parent program and command line (scikit-learn, `class_weight="balanced"`,
  `C=1`, `max_iter=1000`, otherwise defaults), trained on the training split.
- `llm+detector`, the proposal's "ranked by severity and detector score": the mean of
  severity / 100 and the detector's P(attack).
- `severity_rule`: a fixed points rule built from common Windows attack indicators
  (`triage.RULES`: script hosts and other living-off-the-land programs, an Office program as
  parent, encoded or download commands, user-writable folders). It was written before any
  RQ3 run and is never fitted to ATLASv2.
- `time_order`: arrival order. `random`: 100 seeded random orders, reported as their mean.

**Cutoff and workload.** For each ranking, the threshold is the score of the
⌈0.95 × n⌉-th highest-scored val attack, where n is the number of val attacks under the
hand-checked labels below (26 under the original labels, so 25 would be reviewed). On
test, report recall, the share of items reviewed (the workload; its reduction against
`time_order` answers RQ3) and precision in the top 10 and top 50, with 95% stratified
bootstrap intervals (1,000 resamples, seed 0) for recall and share reviewed, and paired
intervals of `llm` minus each other ranking.

Two additions, declared 2026-11-06 before any RQ3 run, because the cutoff rests on the two
lowest-scored val attacks and the LLM's severities are coarse integers:

- **The val attacks' scores are logged** for every ranking (`atlasv2_val_attack_scores.csv`),
  so the report can show which attacks set each cutoff and whether a low score or a parse
  failure pulled it down.
- **Secondary, descriptive: the whole trade-off on test.** For each ranking, the smallest
  share of test items that reaches 90%, 95% and 100% recall, read from its test curve
  (`triage.workload_at_recall`). It shows whether the primary result sits on a knife edge.
  It is chosen on test, so it is never reported as a cutoff or in place of the primary
  result above.
- **Labels: hand-checked primary, original as sensitivity** (declared 2026-11-06, before
  any RQ3 run). Some labelled attack items look like ordinary system programs that touched
  attack files (§8). A person checked every labelled attack item without seeing any LLM
  output, marking `clear_attack_step` yes, no or unsure in
  `results/atlasv2_attack_label_check.csv` (Drive, never git: it holds ATLASv2 command
  lines). 36 of the 112 were marked **no**. Because that is about a third of the attack
  labels, the hand-checked labels are the **primary** labels of every RQ3 result: items
  marked no count as benign; yes and unsure stay attacks (`triage.checked_labels`), in
  every split the check covers (the detector trains on them too). The original ATLASv2
  labels are the **sensitivity analysis**: each ranking's cutoff is set again on val with
  them (⌈0.95 × 26⌉ = 25 val attacks) and applied to test, with the same detector and LLM
  answers, and reported next to the primary result, never in its place. The check covers
  only items labelled as attacks, so attacks the original labels missed still count as
  benign; the report states this limit.

**Hallucination.** An answer hallucinates if its `item_id` is not the item's, or if any
`evidence` string is not found in the item's shown fields (ignoring case and spacing).
Reported over all triaged test items.

**Ratings.** 60 test items (30 attacks and 30 benign, chosen at random with seed 0) are
exported with the item's shown fields and the `llm` explanation only, shuffled, with no
label, score or model name. Two raters score grounded, correct and actionable from 1 to 5,
independently; report the mean per criterion and Cohen's kappa, unweighted and
quadratic-weighted, per criterion.

The paragraphs from "The triage model and prompt" to "Ratings" are the full RQ3 rules. They
replace the shorter bullets declared on 2026-11-01 (cutoff, same rule for baselines, LLM
settings, hallucination rate, explanation ratings) with the same intent, so each rule is
stated once. The cutoff still keeps at least 95% of the val attacks (proposal RQ3), every
ranking uses it, and the LLM settings are those of "The LLM" under RQ2.

**Data use.** ATLASv2 has no licence, only a request to cite Alsaheel et al. (USENIX
Security 2021) and Riddle et al. (arXiv:2401.01341). Its logs include real user
activity (user names, file paths, command lines), so no ATLASv2 data is sent to an
external LLM service: triage runs an open-weights model inside the Colab session.
An external API model may be added only with the authors' written permission, recorded in §9 before its run (proposal §7).

## 7. Logging results

Every run appends rows through `results.append_result` with at least: `dataset`,
`parser`, `model`, `seed`, `test_set` (`dedup` or `full`), `tuned_on`, `params` (all
settings, including the decision setting and its floor) and `val_f1`. Rows are never
edited or deleted; superseded runs stay in the table and are left out of summaries by
their `tuned_on` value.

## 8. Known limitations (to state in the report)

- **The HDFS validation split is not representative of the test period.** It covers
  1 h 42 min (2008-11-11 06:00:46 to 07:42:33); 99.4% of its sessions repeat a training
  sequence; its anomaly rate is 3.55% against 1.46% in test. Tuning on it rewards
  settings that are too lenient for the test period, which is why Rule D has a floor.
- **The deduplicated HDFS test set is small and anomaly-rich.** It has 1,011 sessions
  with 198 anomalies (19.6%). 1,481 of the 1,679 test anomalies (88%) repeat a sequence
  seen earlier, so `full` results mostly measure recognising known anomaly patterns.
  Seed-to-seed spread on `dedup` is large, hence the confidence intervals in §5.
- **Drain merges some ground-truth templates.** Its event E3,
  `PacketResponder <*> for block <*> <*>` (notebook 02 output, 1.7 million lines), has a
  wildcard in the last position, where the ground truth (`HDFS.log_templates.csv`) has two
  templates of that shape: E8 `PacketResponder [*] for block [*] Interrupted [*]` and E11
  `PacketResponder [*] for block [*] terminating [*]`. `tests/test_drain.py`
  (`test_drain_merges_interrupted_into_terminating`) reproduces the merge with the
  notebook's settings. A merge like this can hide anomalies from Drain-based detectors;
  how many E8 lines fall into E3, and what that costs, is measured by RQ2's
  parsing-accuracy and ground-truth parser runs.

- **BGL message formats drift after the training period, so DeepLog reduces to an
  unseen-template rule.** Of the 1,857 templates in the train-only Drain parse
  (notebook 05), 1,247 first appear after the training period. Normal training windows
  contain only 253 of them, and 83.8% of the deduplicated test windows (4,782 of 5,705)
  contain an event that never occurs in a normal training window. DeepLog flags such a
  window at every *g*. On validation, Rule D chose *g* = 255 for all three seeds, which is
  the vocabulary size (253 events plus padding and "unknown"), so DeepLog flags *only*
  those windows. The LSTM's predictions decide nothing, and all seeds give identical flags.
  Notebook 06 result on `dedup`: recall 0.997, precision 0.142, F1 0.249, 817 false
  alarms per 1,000 normal windows. AUPRC is 0.147, barely above the 12.0% anomaly rate,
  so the surprise score adds little either. Inspecting `bgl_templates_drain.csv` shows two causes:
  - **Real drift, which accounts for most of the lines.** Messages change wording or
    appear for the first time. For example, `<*> ddr error(s) detected and corrected` and
    the `torus receiver` errors gain `over <*> seconds`, and new messages appear such as
    `rbs signal handler` and `total interrupts` (135,092 lines each), `ciod: Received
    signal` (39,457), `MACHINE CHECK` (14,482) and `data cache <*> parity error detected`
    (14,006). This is the "unstable log data" LogRobust targets (Zhang et al., 2019).
  - **Drain over-splitting, which accounts for most of the templates but few lines.**
    944 of the 1,247 new templates occur exactly once (about 1,300 lines in templates
    with at most five occurrences). They are register dumps (`fpr1=0x85345237 3fd4fef8
    …`, `r24=0x… r25=0x…`) and `integer alignment exceptions` lines whose hex addresses
    are not masked.

  The only BGL mask is `core\.\d+`, the standard Loghub/LogPAI Drain setting for BGL,
  so this is a property of the standard parser, not a bug. Masks are **not** changed after
  seeing test results (§1). A better-masked or LLM parser is an RQ2 comparison and goes
  through §6, with its templates learned from training lines only. For the report, the
  DeepLog BGL row should be read as "a semi-supervised next-event model under template
  drift". Notebook 07 measures whether LogRobust's semantic vectors do better on the
  windows that contain unseen templates.

- **The transformer's HDFS seeds disagree on `dedup`, and validation cannot tell them
  apart.** Notebook 10 (the run reported, D4): `dedup` F1 0.964, 0.969 and 0.752 for
  seeds 0, 1 and 2, while every seed's validation F1 is above 0.98. Seed 2's threshold
  (the 0.5 floor) leaves its `dedup` recall at 0.606. This is the unrepresentative validation
  split described above; the seed mean and its interval are reported, and no seed is
  dropped (§4).
- **LogRobust's HDFS training is unstable, and its weak seeds are the unstable ones.**
  Notebook 03: the per-epoch training loss of seeds 0 and 2 jumps up and down (seed 0:
  0.026, 0.059, 0.046, 0.021, 0.014, 0.058, 0.037 over epochs 4 to 10) and ends on a jump
  (0.037 and 0.033), while seed 1 falls to 0.007. On `dedup`, seed 1 has F1 0.630 and 18 false
  alarms per 1,000 normal sessions; seeds 0 and 2 have F1 0.491 and 0.371 and 165 and 269
  false alarms. No gradient clipping is used and the learning rate is constant, and training
  stops after epoch 10 wherever the loss is. On BGL (notebook 07) its loss falls steadily.
  The primary LogRobust HDFS result therefore partly measures unstable training, and the
  transformer's HDFS lead over it may be overstated. The clipped sensitivity analysis of §6
  (notebook 16, D7) measures by how much; the transformer's seed 0 also has a jump (epochs 5
  to 7) and gets the same treatment.

- **ATLASv2 (RQ3) is a small lab dataset.** Windows 7 machines, two hosts and ten attacks
  that share common steps. Sysmon logged process start and end only, so network and file
  evidence is not available. Its labels are binary (attack or benign), so the proposal's
  ATT&CK technique-match metric is not computed.   
  The labels are the per-attack ground-truth files shipped with the dataset; its README
  recommends the REAPr labels instead as more comprehensive, so some attack-related
  events may be labelled benign. The labels also err the other way: some labelled attack
  items are ordinary system programs that touched attack files. A hand check marked 36 of
  the 112 as no clear attack step, so RQ3 uses the hand-checked labels as primary (§6).

## 9. Deviations log

| ID | Date | What happened | Effect on results | How it is reported |
| --- | --- | --- | --- | --- |
| D0 | 2026-10-20 | The first DeepLog run (F1 0.691) used an 80/20 split with no validation set and a Drain parse fitted on all lines | Superseded | Not reported as a result |
| D1 | 2026-10-25 | Rule D's floors (*g* ≥ 9, threshold ≥ 0.5) were added **after** test results of the unconstrained validation choice had been seen | The HDFS DeepLog and LogRobust `val_full_floor` results are not fully blind to the test set | Both `val_full_floor` (primary) and `val_full` rows are reported, and this entry is disclosed in the report. Every later model follows Rule D from the start, so only these two HDFS models are affected |
| D2 | 2026-10-30 | The transformer rows of notebooks 10 and 11 log `encoder=bert-base-uncased@unknown`: transformers 5 no longer keeps the hub commit in `config._commit_hash`, so `MessageEncoder` found none. `messages.hub_revision` now reads it from the local Hugging Face cache | None on the metrics: the weights were `bert-base-uncased` from the hub's main branch, downloaded on 2026-10-30, and stay frozen. Only the record of which commit is missing | Rows are not edited (§7). The commit, printed by notebook 10's rerun, is `86b5e0934494bd15c9632b12f734a8a67f723594` (D4); the report gives it with the download date |
| D3 | 2026-10-30 | Notebook 11 was rerun (to pick up notebook 08's predictions) before the rerun guard of §6 was on `main`, so it trained the three BGL seeds again and scored the test split a second time, appending a second set of 12 transformer rows to `results.csv` | None: the rerun gave the same thresholds (0.6766, 0.7861, 0.708) and the same test metrics as the first run, digit for digit | Both sets of rows stay (§7); being identical, either can be reported. Summaries keep one row per model, seed, test set and `tuned_on`: the latest, as notebooks 04 and 08 do. Notebooks 10 and 11 now skip training when their predictions are saved |
| D4 | 2026-10-30 | Notebook 10 was rerun (to add the paired comparison after notebook 04) from an older copy of the notebook without the rerun guard, so it trained the three HDFS seeds again and scored the test split a second time. Seeds 0 and 1 came out identical; seed 2 did not, because GPU training is not bit-for-bit repeatable (threshold 0.5 instead of 0.5083, `dedup` F1 0.752 instead of 0.793, AUPRC 0.774 instead of 0.970). The rerun's models and predictions replaced the first run's in Drive. That copy was also saved to GitHub, which removed the guard from notebook 10 on `main` until it was restored | The HDFS transformer's `dedup` seed mean moves from F1 0.909 [0.887, 0.929] to 0.895 [0.873, 0.917] and AUPRC from 0.983 to 0.918. No paired conclusion changes: the transformer is clearly better than LogRobust on every metric under either run | The **second** run is reported, because its models and predictions are the saved ones that the paired comparison and every later analysis use, and it is the less favourable of the two, so choosing it is not picking the better result. The first run's numbers are given in the report. The BERT commit printed by this run is `86b5e0934494bd15c9632b12f734a8a67f723594` (this also closes D2). Always open a notebook from GitHub `main` (*File → Open notebook → GitHub*), not an older copy in Colab or Drive |
| D5 | 2026-11-01 | The proposal's "Kaggle Windows Sysmon and Event Log Attack Dataset" could not be identified (no link was recorded). Windows-APT 2025 was assessed and rejected: its only attack tags are Wazuh rule mappings, it records no attack-run times, and it has almost no confirmed benign activity | RQ3 uses ATLASv2 instead (§6); the ATT&CK technique-match metric is dropped, because ATLASv2's labels are binary | Disclosed in the report. The dataset and its rules were fixed before any RQ3 run |
| D6 | 2026-11-03 | The ground-truth templates of the full HDFS log (`HDFS.log_templates.csv`) use Loghub-1 notation with wildcards glued to words (`[*]Adding an already existing block[*]`), so an exact template comparison against them would count correct templates wrong. Declared before any LLM run | Parsing accuracy (PA) is not computed on the full HDFS log | Full-HDFS results report grouping accuracy only; PA is reported on the 2,000-line samples, whose ground truth uses `<*>` (notebooks 09 and 13) |
| D7 | 2026-11-06 | After the HDFS test results of LogRobust (notebook 03) and the transformer (notebook 10) were seen, LogRobust's training loss was found to jump between epochs, and its two weak seeds are the two that end on a jump (§8). A gradient-clipped variant of both models was declared (§6) | None on the primary rows, which stay as logged | `LogRobust+clip` and `Transformer+clip` are reported as a sensitivity analysis next to the primary rows, never used to pick a winner, and the report says they were declared after the primary test results were seen. |
| D8 | 2026-11-08 | Notebook 15 ran out of GPU memory on a free Colab T4 (15 GB) at batches of 16 triage prompts, because a batch is padded to its longest prompt. Free Colab also ends sessions before the 4,502 triage answers or the 36 trainings of notebooks 14 and 16 are done. So: `ChatModel` asks uncached prompts longest first, splits a batch that runs out of memory in half, reads prompts longer than 1,024 tokens in chunks of 1,024 (chunked prefill: two ATLASv2 test prompts have over 5,000 tokens, and one alone needed 3.2 GiB of attention memory on the T4), and can stop at a time budget (`SESSION_MINUTES` in notebook 15), with every answer so far in the cache; notebooks 14 and 16 save each seed's test predictions once its rows are logged and skip that seed on a rerun | None on the method: the model, prompts, greedy decoding, `max_new_tokens`, answer rules, settings and seeds are unchanged, and nothing is truncated or quantised. A batch's size and make-up, and chunked prefill, can change float16 rounding, so in rare cases an answer may differ from the one an unsplit batch of 16 would give; the cache keeps the answer actually used | The notebooks print how many batches were split and the batch sizes used. A rerun after a lost session reuses the cache and the saved seeds, so no test split is scored twice and no `results.csv` row is logged twice (unlike D3 and D4) |
| D9 | 2026-11-15 | Notebook 14's LogRobust results with the LLM parser and the mask-only control collapsed on BGL (`dedup` F1 0.25 and 0.18, against 0.93 with Drain). Cause: a bug in the shared template matching of `parsing.llm`. A BGL message whose every token has a digit (`lr:00004ed0 cr:28244842 xer:20000002 ctr:00086000`) becomes the template `<*>`, which as a pattern matches **every** message, so every message shape seen after it fell into that one event instead of getting its own template. On the BGL 2,000-line sample the `<*>` event held 773 of 2,000 lines from dozens of true templates; on the full log only 24 (Mask) and 33 (LLM) templates were found. That event has no words, so its LogRobust vector is zero. Fix: a template with no constant word matches only messages with no constant word (`PARSER_VERSION` 2). The BGL `Mask` and `LLM` parses (notebook 13) and their DeepLog and LogRobust runs (notebook 14) are redone. No HDFS message is all digits, so the HDFS parses and runs are unchanged. At the same time, saved predictions now record a fingerprint of their inputs (`experiments.run_fingerprint`), so a rerun never reuses a file made from an older parse. Separately, the HDFS LogRobust parser comparison was found to be dominated by unstable training (§8, D7), and a clipped sensitivity analysis was declared for it (§6) | The BGL `Mask` and `LLM` rows of notebook 13 (parsing accuracy on the sample: Mask GA 0.6015 → 0.9575 and PA 0.611 → 0.934 with the fix, computed locally) and of notebook 14 are superseded. The HDFS rows stand | The rerun's rows are reported; summaries keep the latest row per run (`results.latest_runs`). The old rows stay in `results.csv` (§7) and the old numbers are given in the report as the bug's effect. `LogRobust+clip` HDFS rows are a sensitivity analysis, declared after the primary results were seen |
| D10 | 2026-11-28 | No human ratings of the triage explanations were returned. With a team member's approval (Aditya), the blind 60-item sheet of §6 "Ratings" was scored by two independent passes of an LLM judge (two hosted large language models, one larger and one smaller, with differently worded instructions) instead of two people. Each pass read only the sheet (shown fields and explanation; no label, score or model name) and a 1-to-5 scoring guide with anchors per criterion, written for this because §6 gives none; neither saw the rating key or any results. Sending these 60 items to a hosted model departs from the rule that no ATLASv2 line leaves the Colab session (the items come from the public ATLASv2 release) | The ratings are model-generated, not human: the means and Cohen's kappa describe how two model passes read the explanations, not analyst judgement or agreement between people | Reported in the report §4.3 (Table 6b), labelled as LLM-judge ratings, with this as a limitation in §6; `rq3_explanation_ratings.csv` and `rq3_explanation_rating_scores.csv` (pass A in the `rater_a` columns, pass B in `rater_b`). Human ratings stay future work |
