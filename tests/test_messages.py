import numpy as np
import pandas as pd
import pytest

from logtriage.messages import message_ids, message_text


def test_message_text_drops_tokens_with_digits():
    content = pd.Series([
        "PacketResponder 1 for block blk_-3854 terminating",
        "Receiving block blk_77 src: /10.250.19.102:54106 dest: /10.250.19.102:50010",
        "fpr1=0x85345237 3fd4fef8",
        "CE sym 2, at 0x0b85eee0, mask 0x05",
        None,
    ])
    assert message_text(content).tolist() == [
        "packetresponder for block terminating",
        "receiving block src: dest:",
        "",
        "ce sym at mask",
        "",
    ]


def test_message_ids_number_distinct_texts_from_one():
    ids, texts = message_ids(pd.Series(["Deleting blk_1", "Verify blk_2", "Deleting blk_3", "fpr1=0x0"]))
    assert ids.tolist() == [1, 2, 1, 3]
    assert texts.to_dict() == {1: "deleting", 2: "verify", 3: ""}


@pytest.fixture(scope="module")
def encoder(tmp_path_factory):
    # A tiny, randomly initialised BERT with a hand-written vocabulary: no download needed.
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from logtriage.messages import MessageEncoder

    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "block", "deleting", "verify", "terminating", "error"]
    vocab = tmp_path_factory.mktemp("bert") / "vocab.txt"
    vocab.write_text("\n".join(words) + "\n")
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(vocab))
    config = transformers.BertConfig(vocab_size=len(words), hidden_size=16, num_hidden_layers=1,
                                     num_attention_heads=2, intermediate_size=32)
    import torch
    torch.manual_seed(0)
    return MessageEncoder(tokenizer, transformers.BertModel(config), max_tokens=8, device="cpu")


def test_encoder_vectors_ignore_padding_and_batching(encoder):
    texts = ["deleting block", "verify block terminating error error", ""]
    together = encoder.encode(texts, batch_size=3)
    alone = np.stack([encoder.encode([t])[0] for t in texts])
    assert together.shape == (3, 16)
    assert np.allclose(together, alone, atol=1e-5)  # padding in a batch changes nothing


def test_vector_table_row_zero_is_padding(encoder):
    _, texts = message_ids(pd.Series(["Deleting blk_1", "Verify blk_2"]))
    table = encoder.vector_table(texts)
    assert table.shape == (3, 16)
    assert not table[0].any() and table[1].any()
    assert np.allclose(table[2], encoder.encode(["verify"])[0], atol=1e-5)


def test_revision_from_cache_path():
    from logtriage.messages import revision_from_cache_path

    commit = "0123456789abcdef0123456789abcdef01234567"
    path = f"/root/.cache/huggingface/hub/models--bert-base-uncased/snapshots/{commit}/config.json"
    assert revision_from_cache_path(path) == commit
    assert revision_from_cache_path("/content/my_bert/config.json") == ""  # a local folder
    assert revision_from_cache_path(None) == ""  # not in the cache
    assert revision_from_cache_path(object()) == ""  # huggingface_hub's "known missing" marker
