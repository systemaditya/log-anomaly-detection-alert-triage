import numpy as np
import pytest

torch = pytest.importorskip("torch")

from logtriage.models.transformer import LogTransformer, TransformerConfig, sinusoidal_positions  # noqa: E402

# Messages 1-3 are routine, message 4 is an error. Message 5 is never seen in training but
# its vector is close to message 4's, like an error message reworded in a later release.
VECTORS = np.array([[0, 0, 0], [1, 0, 0], [0.9, 0.1, 0], [0.8, 0.2, 0], [0, 0, 1], [0.05, 0, 1]], dtype=np.float32)
NORMAL = [[1, 2, 3], [1, 2, 2, 3], [1, 3], [2, 2, 3, 1]]
ANOMALY = [[1, 2, 4], [1, 4, 3], [4, 2, 3, 1]]
CONFIG = TransformerConfig(d_model=16, heads=2, layers=1, ff_dim=32, dropout=0.0, epochs=3,
                           steps_per_epoch=60, batch_size=16, lr=1e-2, seed=0)


@pytest.fixture(scope="module")
def model():
    seqs = NORMAL * 10 + ANOMALY * 10
    labels = [0] * 40 + [1] * 30
    return LogTransformer(VECTORS, CONFIG, device="cpu").fit(seqs, labels, verbose=False)


def test_learns_and_generalises_to_similar_unseen_message(model):
    flags, scores = model.detect([[1, 2, 3], [1, 2, 4], [1, 2, 5]])
    assert flags.tolist() == [False, True, True]  # [1, 2, 5]: unseen message, similar to 4
    assert scores.shape == (3,)


def test_padding_does_not_change_the_score(model):
    # Scored alone, and in a batch where it is padded to the length of a longer session
    alone = model.detect([[1, 2, 4]])[1]
    padded = model.detect([[1, 2, 4], [1, 2, 2, 3, 1, 2, 3, 1]])[1][:1]
    assert np.allclose(alone, padded, atol=1e-5)


def test_explain_returns_one_weight_per_line(model):
    p, alpha = model.explain([1, 2, 4, 3])
    assert p > 0.5 and alpha.shape == (4,) and np.isclose(alpha.sum(), 1, atol=1e-5)


def test_unknown_message_number_is_an_error(model):
    with pytest.raises(ValueError):
        model.detect([[1, 99]])


def test_save_and_load(model, tmp_path):
    path = tmp_path / "tf.pt"
    model.save(str(path))
    again = LogTransformer.load(str(path), device="cpu")
    assert isinstance(again.config, TransformerConfig) and again.config.d_model == 16
    assert np.allclose(again.detect([[1, 2, 4]])[1], model.detect([[1, 2, 4]])[1])


def test_positions_are_distinct_and_bounded():
    pe = sinusoidal_positions(50, 16)
    assert pe.shape == (50, 16) and pe.abs().max() <= 1
    assert len({tuple(r) for r in pe.round(decimals=4).tolist()}) == 50


def test_grad_clip_trains_and_is_saved(tmp_path):
    seqs, labels = NORMAL * 5 + ANOMALY * 5, [0] * (5 * len(NORMAL)) + [1] * (5 * len(ANOMALY))
    config = TransformerConfig(d_model=16, heads=2, layers=1, ff_dim=32, dropout=0.0, epochs=1,
                               steps_per_epoch=10, batch_size=16, seed=0, grad_clip=1.0)
    m = LogTransformer(VECTORS, config, device="cpu").fit(seqs, labels, verbose=False)
    m.save(str(tmp_path / "t.pt"))
    assert LogTransformer.load(str(tmp_path / "t.pt"), device="cpu").config.grad_clip == 1.0
