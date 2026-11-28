import numpy as np
import pandas as pd

from logtriage.experiments import Split, is_current, run_fingerprint, save_predictions, saved_fingerprint


def _split(events_shift=0):
    frame = pd.DataFrame({"block_id": [f"b{i}" for i in range(10)],
                          "events": [[1 + events_shift, 2, 3]] * 10, "label": [0, 1] * 5,
                          "split": ["train"] * 6 + ["val"] * 2 + ["test"] * 2, "duplicate": [False] * 10})
    return Split.from_frame(frame, "events", "block_id")


def test_fingerprint_changes_with_the_events_and_the_vectors():
    v = np.eye(4, dtype=np.float32)
    assert run_fingerprint(_split()) == run_fingerprint(_split())
    assert run_fingerprint(_split()) != run_fingerprint(_split(events_shift=1))  # another parse
    assert run_fingerprint(_split(), v) != run_fingerprint(_split(), 2 * v)       # other template vectors


def test_saved_predictions_are_reused_only_for_the_same_inputs(tmp_path):
    s = _split()
    preds = {0: (np.array([True, False]), np.array([0.9, 0.1]))}
    fp = run_fingerprint(s)
    save_predictions(tmp_path / "new.npz", "block_id", s, preds, ["t=0.5"], fingerprint=fp)
    assert saved_fingerprint(tmp_path / "new.npz") == fp
    assert is_current(tmp_path / "new.npz", fp)
    assert not is_current(tmp_path / "new.npz", run_fingerprint(_split(events_shift=1)))
    # a file saved before fingerprints existed is trusted only when the caller says so
    save_predictions(tmp_path / "old.npz", "block_id", s, preds, ["t=0.5"])
    assert saved_fingerprint(tmp_path / "old.npz") is None
    assert is_current(tmp_path / "old.npz", fp) and not is_current(tmp_path / "old.npz", fp, reuse_legacy=False)
