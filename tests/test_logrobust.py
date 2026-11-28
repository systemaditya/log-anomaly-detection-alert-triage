import numpy as np
import pytest

torch = pytest.importorskip("torch")

from logtriage.models.logrobust import LogRobust, LogRobustConfig  # noqa: E402

# Events 1-3 are routine, event 4 is an error. Event 5 is never seen in training but
# its vector is close to event 4's, like a reworded error message.
VECTORS = np.array([[0, 0, 0], [1, 0, 0], [0.9, 0.1, 0], [0.8, 0.2, 0], [0, 0, 1], [0.05, 0, 1]], dtype=np.float32)
NORMAL = [[1, 2, 3], [1, 2, 2, 3], [1, 3], [2, 2, 3, 1]]
ANOMALY = [[1, 2, 4], [1, 4, 3], [4, 2, 3, 1]]
CONFIG = LogRobustConfig(hidden=8, layers=1, epochs=3, steps_per_epoch=60, batch_size=16, seed=0)


@pytest.fixture(scope="module")
def model():
    seqs = NORMAL * 10 + ANOMALY * 10
    labels = [0] * 40 + [1] * 30
    return LogRobust(VECTORS, CONFIG, device="cpu").fit(seqs, labels, verbose=False)


def test_learns_and_generalises_to_similar_unseen_event(model):
    flags, scores = model.detect([[1, 2, 3], [1, 2, 4], [1, 2, 5]])
    assert flags.tolist() == [False, True, True]  # [1, 2, 5]: unseen event, similar to 4
    assert scores.shape == (3,)


def test_explain_returns_one_weight_per_event(model):
    p, alpha = model.explain([1, 2, 4, 3])
    assert p > 0.5 and alpha.shape == (4,) and np.isclose(alpha.sum(), 1, atol=1e-5)


def test_unknown_event_number_is_an_error(model):
    with pytest.raises(ValueError):
        model.detect([[1, 99]])


def test_save_and_load(model, tmp_path):
    path = tmp_path / "lr.pt"
    model.save(str(path))
    again = LogRobust.load(str(path), device="cpu")
    assert np.allclose(again.detect([[1, 2, 4]])[1], model.detect([[1, 2, 4]])[1])


def test_grad_clip_is_off_by_default_and_changes_nothing_when_off():
    assert LogRobustConfig().grad_clip is None
    seqs, labels = NORMAL * 5 + ANOMALY * 5, [0] * 20 + [1] * 15
    small = dict(hidden=8, layers=1, epochs=1, steps_per_epoch=20, batch_size=16, seed=0)
    a = LogRobust(VECTORS, LogRobustConfig(**small), device="cpu").fit(seqs, labels, verbose=False)
    b = LogRobust(VECTORS, LogRobustConfig(**small, grad_clip=None), device="cpu").fit(seqs, labels, verbose=False)
    assert np.allclose(a.detect([[1, 2, 4]])[1], b.detect([[1, 2, 4]])[1])


def test_grad_clip_bounds_every_update(monkeypatch):
    """With grad_clip set, the gradient norm reaching the optimiser never exceeds it."""
    norms = []
    real_step = torch.optim.Adam.step

    def step(self, *args, **kwargs):
        grads = [p.grad for g in self.param_groups for p in g["params"] if p.grad is not None]
        norms.append(float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(x) for x in grads]))))
        return real_step(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", step)
    config = LogRobustConfig(hidden=8, layers=1, epochs=1, steps_per_epoch=20, batch_size=16, seed=0, grad_clip=1e-3)
    LogRobust(VECTORS, config, device="cpu").fit(NORMAL * 5 + ANOMALY * 5, [0] * 20 + [1] * 15, verbose=False)
    assert len(norms) == 20 and max(norms) <= 1e-3 * (1 + 1e-4)


def test_grad_clip_is_saved_and_old_checkpoints_load(model, tmp_path):
    config = LogRobustConfig(hidden=8, layers=1, epochs=1, steps_per_epoch=5, batch_size=16, seed=0, grad_clip=1.0)
    m = LogRobust(VECTORS, config, device="cpu").fit(NORMAL * 5 + ANOMALY * 5, [0] * 20 + [1] * 15, verbose=False)
    m.save(str(tmp_path / "clip.pt"))
    assert LogRobust.load(str(tmp_path / "clip.pt"), device="cpu").config.grad_clip == 1.0
    # a checkpoint saved before grad_clip existed has no such key
    ckpt = torch.load(str(tmp_path / "clip.pt"), weights_only=False)
    del ckpt["config"]["grad_clip"]
    torch.save(ckpt, str(tmp_path / "old.pt"))
    assert LogRobust.load(str(tmp_path / "old.pt"), device="cpu").config.grad_clip is None
