import pytest

from logtriage.llm import AnswerCache, ChatModel


def _shout(conversations, max_new_tokens):
    return [c[-1]["content"].upper()[:max_new_tokens] for c in conversations]


def _conv(text):
    return [{"role": "user", "content": text}]


def test_chat_uses_the_cache_and_batches_only_new_conversations(tmp_path):
    sizes = []

    def gen(convs, n):
        sizes.append(len(convs))
        return _shout(convs, n)

    model = ChatModel(gen, "fake", "r1", AnswerCache(tmp_path / "answers.jsonl"), batch_size=2)
    convs = [_conv(x) for x in ["a", "b", "a", "c", "d"]]
    assert model.chat(convs, 10) == ["A", "B", "A", "C", "D"]
    assert model.calls == 4 and sizes == [2, 2]  # "a" is asked once
    assert model.chat(convs[:2], 10) == ["A", "B"] and model.calls == 4

    # A new process reading the same file answers without calling the model
    again = ChatModel(lambda c, n: pytest.fail("cached answers must not reach the model"),
                      "fake", "r1", AnswerCache(tmp_path / "answers.jsonl"))
    assert again.chat(convs, 10) == ["A", "B", "A", "C", "D"] and again.calls == 0


def test_cache_keys_depend_on_model_revision_and_answer_length():
    a = ChatModel(_shout, "m", "r1")
    assert a.key(_conv("x"), 10) == ChatModel(_shout, "m", "r1").key(_conv("x"), 10)
    assert a.key(_conv("x"), 10) not in {ChatModel(_shout, "m", "r2").key(_conv("x"), 10),
                                         ChatModel(_shout, "other", "r1").key(_conv("x"), 10),
                                         a.key(_conv("x"), 11), a.key(_conv("y"), 10)}


def test_wrong_number_of_answers_is_an_error():
    with pytest.raises(RuntimeError):
        ChatModel(lambda c, n: ["only one"], "m").chat([_conv("a"), _conv("b")], 5)
    with pytest.raises(ValueError):
        ChatModel(_shout, "m", batch_size=0)


def test_a_batch_that_runs_out_of_memory_is_split_and_every_answer_kept():
    sizes = []

    def gen(convs, n):
        sizes.append(len(convs))
        if len(convs) > 2:
            raise RuntimeError("CUDA out of memory. Tried to allocate 368.00 MiB")
        return _shout(convs, n)

    model = ChatModel(gen, "fake", batch_size=8)
    texts = [f"m{i}" for i in range(8)]
    assert model.chat([_conv(t) for t in texts], 10) == [t.upper() for t in texts]
    assert model.calls == 8 and model.splits == 3 and model.batch_sizes == {2: 4}
    assert sizes == [8, 4, 2, 2, 4, 2, 2]


def test_other_errors_and_single_conversations_are_not_retried():
    with pytest.raises(ValueError):
        ChatModel(lambda c, n: (_ for _ in ()).throw(ValueError("bad prompt")), "m").chat([_conv("a"), _conv("b")], 5)
    with pytest.raises(RuntimeError):  # one conversation that does not fit: nothing smaller to try
        ChatModel(lambda c, n: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")), "m").chat([_conv("a")], 5)


def test_longest_conversations_are_asked_first():
    asked = []
    model = ChatModel(lambda c, n: asked.extend(x[-1]["content"] for x in c) or _shout(c, n), "m", batch_size=2)
    assert model.chat([_conv("bb"), _conv("a"), _conv("dddd"), _conv("ccc")], 10) == ["BB", "A", "DDDD", "CCC"]
    assert asked == ["dddd", "ccc", "bb", "a"]


def test_time_budget_stops_new_batches_and_a_rerun_continues(tmp_path):
    clock = {"t": 0.0}

    def gen(convs, n):
        clock["t"] += 10.0
        return _shout(convs, n)

    import logtriage.llm as llm_mod
    real = llm_mod.time.perf_counter
    llm_mod.time.perf_counter = lambda: clock["t"]
    try:
        model = ChatModel(gen, "fake", "r", AnswerCache(tmp_path / "a.jsonl"), batch_size=1)
        convs = [_conv(x) for x in ["aaa", "bb", "c"]]
        assert model.chat(convs, 10, max_seconds=15) == ["AAA", "BB", None]
        again = ChatModel(gen, "fake", "r", AnswerCache(tmp_path / "a.jsonl"), batch_size=1)
        assert again.chat(convs, 10, max_seconds=15) == ["AAA", "BB", "C"] and again.calls == 1
    finally:
        llm_mod.time.perf_counter = real


# ---------- the transformers path, with a tiny random model (no download) ----------

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def _tiny_chat_model():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    words = ["<pad>", "<eos>", "system:", "user:", "assistant:"] + list("abcdefghij")
    vocab = {w: i for i, w in enumerate(words)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<pad>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>")
    tok.chat_template = ("{% for m in messages %}{{ m['role'] }}: {{ m['content'] }} {% endfor %}"
                         "{% if add_generation_prompt %}assistant: {% endif %}")
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=len(words), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                         pad_token_id=0, bos_token_id=1, eos_token_id=1)
    return tok, Qwen2ForCausalLM(config).eval()


def test_hf_generator_left_pads_so_a_batch_equals_one_prompt_at_a_time():
    from logtriage.llm import HFGenerator

    tok, model = _tiny_chat_model()
    gen = HFGenerator(tok, model)
    short = [{"role": "system", "content": "a b"}, {"role": "user", "content": "c"}]
    long = [{"role": "system", "content": "a b"}, {"role": "user", "content": "c d e f g h i j"}]
    batch = gen([short, long], 6)
    assert batch == [gen([short], 6)[0], gen([long], 6)[0]]  # padding does not change the answer
    assert batch == gen([short, long], 6)                      # greedy: the same answer every time
    assert all(isinstance(a, str) and "<pad>" not in a and "assistant:" not in a for a in batch)
    assert tok.padding_side == "left"


def test_long_prompts_are_read_in_chunks_with_the_same_answer():
    from logtriage.llm import HFGenerator

    tok, model = _tiny_chat_model()
    short = [{"role": "system", "content": "a b"}, {"role": "user", "content": "c"}]
    long = [{"role": "system", "content": "a b"}, {"role": "user", "content": "c d e f g h i j"}]
    whole = HFGenerator(tok, model, prefill_chunk_size=None)
    chunked = HFGenerator(tok, model, prefill_chunk_size=4)
    assert chunked([long], 6) == whole([long], 6) and chunked.chunked == 1
    assert chunked([short, long], 6) == whole([short, long], 6) and chunked.chunked == 2  # with left padding
    roomy = HFGenerator(tok, model, prefill_chunk_size=64)
    assert roomy([long], 6) == whole([long], 6) and roomy.chunked == 0  # short prompts: unchanged path


def test_chat_model_with_the_hf_generator(tmp_path):
    from logtriage.llm import HFGenerator

    tok, model = _tiny_chat_model()
    chat = ChatModel(HFGenerator(tok, model), "tiny", "r0", AnswerCache(tmp_path / "a.jsonl"), batch_size=3)
    convs = [_conv(x) for x in ["a", "b c", "d e f", "a", "g"]]
    first = chat.chat(convs, 4)
    assert len(first) == 5 and first[0] == first[3] and chat.calls == 4
    assert chat.chat(convs, 4) == first and chat.calls == 4
