"""DeepLog and LogRobust runs for the downstream-parser comparison (RQ2, notebook 14).

Notebooks 02/03 (HDFS) and 06/07 (BGL) train the Drain models step by step in their cells.
Notebook 14 trains the same two models on events from other parsers (the LLM parser,
ground truth), so the steps live here once, written to match those notebooks exactly
(protocol §6, "Downstream runs"):

- the settings of notebooks 02/03 and 06/07 (``DEEPLOG``, ``LOGROBUST``);
- Rule D on the full validation split: the floored setting is logged as
  ``val_full_floor`` (primary) and the unconstrained one as ``val_full`` (§3);
- seeds 0 to 2; the test split scored once per seed, on ``dedup`` and ``full``;
- one ``results.csv`` row per seed, setting and test set, through ``append_result``.

Every saved prediction (per seed and per run) carries a ``fingerprint`` of the events,
labels, test rows and vectors it was made from (``run_fingerprint``). A rerun reuses a
saved prediction only if its fingerprint matches the current inputs, so a file trained on
an older parse is never mixed with a newer one (D9).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from logtriage.metrics import best_f1_threshold, detection_metrics
from logtriage.results import append_result
from logtriage.semantic import TemplateEmbedder

# The settings of notebooks 02 and 06 (DeepLog) and 03 and 07 (LogRobust)
DEEPLOG = {"h": 10, "min_g": 9, "epochs": 10, "steps": 500}
LOGROBUST = {"epochs": 10, "steps": 300, "min_threshold": 0.5}
SEEDS = (0, 1, 2)


@dataclass
class Split:
    """Event sequences and labels of one dataset under one parser. ``dedup`` marks the test
    sessions or windows kept after removing duplicates (§2); ``ids`` are the test block or
    window IDs, in order, so predictions can be paired with other models'."""

    train: Sequence[Sequence[int]]
    y_train: np.ndarray
    val: Sequence[Sequence[int]]
    y_val: np.ndarray
    test: Sequence[Sequence[int]]
    y_test: np.ndarray
    dedup: np.ndarray
    ids: np.ndarray

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, events: str, id_col: str) -> "Split":
        """From a sessions or windows table with ``split``, ``label``, ``duplicate``, an ID
        column and a column of event lists."""
        part = {name: frame[frame["split"] == name] for name in ("train", "val", "test")}
        seq = lambda f: [list(e) for e in f[events]]
        return cls(seq(part["train"]), part["train"]["label"].to_numpy(),
                   seq(part["val"]), part["val"]["label"].to_numpy(),
                   seq(part["test"]), part["test"]["label"].to_numpy(),
                   ~part["test"]["duplicate"].to_numpy(), part["test"][id_col].to_numpy())


def run_fingerprint(split: Split, vectors: Optional[np.ndarray] = None) -> str:
    """A short hash of everything a run is trained and tested on: the train, val and test
    event sequences, their labels, the test IDs and dedup flags and, for LogRobust, the
    vector table. Two runs with the same fingerprint read exactly the same inputs."""
    h = hashlib.sha256()
    for part in (split.train, split.val, split.test):
        h.update(str(len(part)).encode())
        for seq in part:
            h.update(np.asarray(seq, dtype=np.int64).tobytes())
            h.update(b"|")
    for arr in (split.y_train, split.y_val, split.y_test, split.dedup):
        h.update(np.asarray(arr, dtype=np.int64).tobytes())
    h.update("\n".join(np.asarray(split.ids).astype(str)).encode())
    if vectors is not None:
        h.update(np.round(np.asarray(vectors, dtype=np.float32), 5).tobytes())
    return h.hexdigest()[:16]


def saved_fingerprint(path) -> Optional[str]:
    """The fingerprint stored in a predictions or seed file, or None for a file saved before
    fingerprints existed."""
    z = np.load(path, allow_pickle=False)
    return str(z["fingerprint"]) if "fingerprint" in z.files else None


def is_current(path, fingerprint: Optional[str], reuse_legacy: bool = True) -> bool:
    """Whether a saved predictions or seed file was made from the current inputs.

    A file with a fingerprint is current only if it equals ``fingerprint``. A file saved
    before fingerprints existed is trusted only when ``reuse_legacy`` is True: pass False
    for runs whose inputs are known to have changed since (D9)."""
    saved = saved_fingerprint(path)
    if saved is None or fingerprint is None:
        return reuse_legacy
    return saved == fingerprint


def _seed_file(seed_dir, model: str, dataset: str, parser: str, seed: int) -> Path:
    return Path(seed_dir) / f"{dataset.lower()}_{parser.lower()}_{model}_seed{seed}.npz"


def _reuse_seed(seed_dir, model, dataset, parser, seed, preds, chosen,
                fingerprint: Optional[str] = None, reuse_legacy: bool = True) -> bool:
    """Per-seed resume (protocol §9, D8): a seed whose test predictions were saved has been
    trained, tested and logged already, so a rerun after a lost Colab session reuses them
    instead of training it again and logging its rows twice. A seed file made from other
    inputs (a different fingerprint, or an untrusted legacy file) is stale: it is trained
    again (D9)."""
    if seed_dir is None:
        return False
    f = _seed_file(seed_dir, model, dataset, parser, seed)
    if not f.exists():
        return False
    if not is_current(f, fingerprint, reuse_legacy):
        print(f"{model}, {dataset}, {parser}, seed {seed}: {f.name} was made from other inputs, training again")
        return False
    z = np.load(f, allow_pickle=False)
    preds[seed] = (z["flags"].astype(bool), z["scores"].astype(float))
    chosen.append(str(z["setting"]))
    print(f"{model}, {dataset}, {parser}, seed {seed}: reusing {f.name} (already trained, tested and logged)")
    return True


def _save_seed(seed_dir, model, dataset, parser, seed, pred, setting, fingerprint: Optional[str] = None) -> None:
    if seed_dir is None:
        return
    f = _seed_file(seed_dir, model, dataset, parser, seed)
    f.parent.mkdir(parents=True, exist_ok=True)
    extra = {"fingerprint": np.array(fingerprint)} if fingerprint else {}
    np.savez_compressed(f, flags=np.asarray(pred[0], dtype=bool), scores=np.asarray(pred[1], dtype=float),
                        setting=np.array(setting), **extra)


def _log(results_csv, dataset, parser, model, seed, tuned_on, params, val_f1, y, flags, scores, dedup):
    for test_set, keep in [("dedup", dedup), ("full", slice(None))]:
        metrics = detection_metrics(y[keep], flags[keep], scores[keep])
        print(model, seed, tuned_on, test_set, metrics)
        append_result(results_csv, {"dataset": dataset, "parser": parser, "model": model, "seed": seed,
                                    "test_set": test_set, "tuned_on": tuned_on, "params": params,
                                    "val_f1": round(float(val_f1), 4), **metrics})


def run_deeplog(split: Split, *, dataset: str, parser: str, results_csv, model_dir,
                seeds: Sequence[int] = SEEDS, params_prefix: str = "", settings: Mapping = DEEPLOG,
                batch_size: Optional[int] = None, device: Optional[str] = None,
                verbose: bool = True, seed_dir=None, reuse_legacy: bool = True) -> tuple[dict, list[str]]:
    """Train DeepLog on the normal training sequences for each seed, choose g by Rule D,
    test once and log the rows. Returns ({seed: (flags, scores)} at the primary g, and the
    settings as "g=<g>" per seed).

    With ``seed_dir``, each seed's test predictions are saved there once its rows are
    logged, and a rerun reuses them instead of training that seed again (per-seed resume
    for free Colab, D8): a lost session never logs a seed twice or retrains a finished one."""
    from logtriage.models.deeplog import DeepLog, DeepLogConfig, choose_g

    normal = [s for s, lab in zip(split.train, split.y_train) if lab == 0]
    fingerprint = run_fingerprint(split)
    preds, chosen = {}, []
    for seed in seeds:
        if _reuse_seed(seed_dir, "deeplog", dataset, parser, seed, preds, chosen, fingerprint, reuse_legacy):
            continue
        print(f"\n=== DeepLog, {dataset}, {parser}, seed {seed} ===")
        extra = {"batch_size": batch_size} if batch_size else {}
        config = DeepLogConfig(h=settings["h"], epochs=settings["epochs"], steps_per_epoch=settings["steps"],
                               seed=seed, **extra)
        deeplog = DeepLog(config, device=device).fit(normal, verbose=verbose)
        val_ranks, _ = deeplog.score(split.val)
        config.g, f1_by_g = choose_g(val_ranks, split.y_val, deeplog.vocab.size, min_g=settings["min_g"])
        g_any, _ = choose_g(val_ranks, split.y_val, deeplog.vocab.size)
        print(f"chosen g = {config.g}: val F1 {f1_by_g[config.g]:.4f} "
              f"(without the floor, g = {g_any} would give val F1 {f1_by_g[g_any]:.4f})")
        Path(model_dir).mkdir(parents=True, exist_ok=True)
        deeplog.save(str(Path(model_dir) / f"deeplog_{dataset.lower()}_{parser.lower()}_seed{seed}.pt"))

        test_ranks, scores = deeplog.score(split.test)
        for tuned_on, g, min_g in [("val_full_floor", config.g, settings["min_g"]), ("val_full", g_any, 1)]:
            params = (f"{params_prefix}h={settings['h']}, g={g}, min_g={min_g}, epochs={settings['epochs']}, "
                      f"steps={settings['steps']}, split=70/10/20")
            _log(results_csv, dataset, parser, "DeepLog", seed, tuned_on, params, f1_by_g[g],
                 split.y_test, test_ranks >= g, scores, split.dedup)
        preds[seed] = (test_ranks >= config.g, scores)
        chosen.append(f"g={config.g}")
        _save_seed(seed_dir, "deeplog", dataset, parser, seed, preds[seed], chosen[-1], fingerprint)
    return preds, chosen


def run_logrobust(split: Split, vectors: np.ndarray, *, dataset: str, parser: str, results_csv, model_dir,
                  seeds: Sequence[int] = SEEDS, params_prefix: str = "", settings: Mapping = LOGROBUST,
                  batch_size: Optional[int] = None, device: Optional[str] = None,
                  verbose: bool = True, seed_dir=None, reuse_legacy: bool = True,
                  model_name: str = "LogRobust") -> tuple[dict, list[str]]:
    """Train LogRobust on all training sequences for each seed, choose the threshold by
    Rule D, test once and log the rows. Returns ({seed: (flags, scores)} at the primary
    threshold, and the settings as "threshold=<t>" per seed). ``seed_dir`` and
    ``reuse_legacy`` as for ``run_deeplog``.

    ``settings`` may add ``grad_clip`` (the stabilised-training sensitivity analysis, D7 and
    D9); such runs must be logged under their own ``model_name``, e.g. "LogRobust+clip",
    never as the primary "LogRobust"."""
    from logtriage.models.logrobust import LogRobust, LogRobustConfig

    grad_clip = settings.get("grad_clip")
    if grad_clip and model_name == "LogRobust":
        raise ValueError("a clipped run is a sensitivity analysis: give it its own model_name, e.g. LogRobust+clip")
    stem = model_name.lower().replace("+", "_")
    fingerprint = run_fingerprint(split, vectors)
    preds, chosen = {}, []
    for seed in seeds:
        if _reuse_seed(seed_dir, stem, dataset, parser, seed, preds, chosen, fingerprint, reuse_legacy):
            continue
        print(f"\n=== {model_name}, {dataset}, {parser}, seed {seed} ===")
        extra = {"batch_size": batch_size} if batch_size else {}
        if grad_clip:
            extra["grad_clip"] = grad_clip
        config = LogRobustConfig(epochs=settings["epochs"], steps_per_epoch=settings["steps"], seed=seed, **extra)
        model = LogRobust(vectors, config, device=device).fit(split.train, list(split.y_train), verbose=verbose)
        _, val_scores = model.detect(split.val)
        config.threshold, val_f1 = best_f1_threshold(split.y_val, val_scores, min_threshold=settings["min_threshold"])
        free_t, free_f1 = best_f1_threshold(split.y_val, val_scores)
        print(f"chosen threshold = {config.threshold:.4g}: val F1 {val_f1:.4f} "
              f"(without the floor, {free_t:.4g} would give val F1 {free_f1:.4f})")
        Path(model_dir).mkdir(parents=True, exist_ok=True)
        model.save(str(Path(model_dir) / f"{stem}_{dataset.lower()}_{parser.lower()}_seed{seed}.pt"))

        _, scores = model.detect(split.test)
        clip_note = f", grad_clip={grad_clip}, sensitivity=D9" if grad_clip else ""
        for tuned_on, t, min_t, f1 in [("val_full_floor", config.threshold, settings["min_threshold"], val_f1),
                                       ("val_full", free_t, None, free_f1)]:
            params = (f"{params_prefix}hidden={config.hidden}, layers={config.layers}, epochs={settings['epochs']}, "
                      f"steps={settings['steps']}{clip_note}, threshold={t:.4g}, min_threshold={min_t}, split=70/10/20")
            _log(results_csv, dataset, parser, model_name, seed, tuned_on, params, f1,
                 split.y_test, scores >= t, scores, split.dedup)
        preds[seed] = (scores >= config.threshold, scores)
        chosen.append(f"threshold={config.threshold:.4g}" + (f", grad_clip={grad_clip}" if grad_clip else ""))
        _save_seed(seed_dir, stem, dataset, parser, seed, preds[seed], chosen[-1], fingerprint)
    return preds, chosen


def template_vectors(templates: pd.Series, train_events: Sequence[int], word_vectors: Mapping) -> np.ndarray:
    """LogRobust's vector table, as notebooks 03 and 07 build it: TF-IDF fitted on the
    templates of events seen in training, every template embedded; row e is event e and
    row 0 is padding. ``templates`` is indexed by event number."""
    templates = templates.fillna("").astype(str)
    embedder = TemplateEmbedder(word_vectors).fit(templates.loc[sorted(set(train_events))])
    table = np.zeros((int(templates.index.max()) + 1, embedder.dim), dtype=np.float32)
    table[templates.index.to_numpy()] = embedder.transform(templates)
    return table


def save_predictions(path, id_name: str, split: Split, preds: Mapping, settings: Sequence[str],
                     fingerprint: Optional[str] = None) -> None:
    """Test predictions in the layout notebooks 04 and 08 use, so notebook 14 and later ones
    pair them with any other model scored on the same test rows. ``fingerprint``
    (``run_fingerprint``) records which inputs they were made from."""
    seeds = sorted(preds)
    extra = {"fingerprint": np.array(fingerprint)} if fingerprint else {}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{id_name: split.ids.astype(str) if split.ids.dtype == object else split.ids},
                        label=split.y_test.astype(bool), duplicate=~split.dedup, seeds=np.array(seeds),
                        flags=np.stack([np.asarray(preds[s][0], dtype=bool) for s in seeds]),
                        scores=np.stack([np.asarray(preds[s][1], dtype=float) for s in seeds]),
                        settings=np.array(settings), **extra)


def load_predictions(path, id_name: str, ids: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Flags and scores per seed from a predictions file, reordered to ``ids`` (the test rows
    in the order of the model they are compared with). Raises if the rows differ."""
    z = np.load(path, allow_pickle=False)
    saved = z[id_name].astype(str)
    pos = pd.Index(saved).get_indexer(np.asarray(ids).astype(str))
    if len(saved) != len(ids) or (pos < 0).any():
        raise ValueError(f"{path} was scored on different test rows")
    return [f[pos] for f in z["flags"]], [s[pos] for s in z["scores"]]
