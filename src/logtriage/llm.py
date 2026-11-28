"""The local LLM shared by the LLM parser (RQ2) and the triage layer (RQ3), protocol §6.

One open-weights model runs inside the Colab session, so no log line leaves it (required
for ATLASv2). Decoding is greedy (the protocol's "temperature 0"), and every answer is
cached on disk, keyed by the model, its hub commit and the exact conversation, so a rerun
repeats the same answers without calling the model, and the answers can be audited.

``ChatModel.from_pretrained()`` loads the declared model with ``transformers``; tests pass
their own ``generate`` function instead (see ``tests/test_llm.py``).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"

Conversation = list[dict]  # [{"role": "system" | "user" | "assistant", "content": str}, ...]


class SessionBudgetReached(Exception):
    """Raised by a notebook when ``ChatModel.chat`` stopped at its time budget before every
    answer was in: what was answered is cached, so rerunning the notebook continues."""


def _is_out_of_memory(error: BaseException) -> bool:
    # torch.cuda.OutOfMemoryError, or a RuntimeError saying so, without importing torch here
    return type(error).__name__ == "OutOfMemoryError" or "out of memory" in str(error).lower()


class AnswerCache:
    """Answers stored as JSON lines (``{"key": ..., "answer": ...}``), appended as they come,
    so a run that stops half-way keeps what it has. Without a path the cache lives in memory."""

    def __init__(self, path: Optional[str | Path] = None):
        self.path = Path(path) if path else None
        self._answers: dict[str, str] = {}
        if self.path and self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        self._answers[rec["key"]] = rec["answer"]

    def __len__(self) -> int:
        return len(self._answers)

    def get(self, key: str) -> Optional[str]:
        return self._answers.get(key)

    def put(self, key: str, answer: str) -> None:
        self._answers[key] = answer
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "answer": answer}, ensure_ascii=False) + "\n")


class ChatModel:
    """A chat model behind a cache. ``generate(conversations, max_new_tokens)`` must return
    one answer per conversation; it is only called for conversations not yet cached.

    ``calls`` counts conversations the model actually answered and ``seconds`` the time it
    took, which the RQ2 parsing table reports per 1,000 lines.
    """

    def __init__(self, generate: Callable[[Sequence[Conversation], int], list[str]], name: str,
                 revision: str = "", cache: Optional[AnswerCache] = None, batch_size: int = 16):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self._generate = generate
        self.name, self.revision = name, revision
        self.cache = cache if cache is not None else AnswerCache()
        self.batch_size = batch_size
        self.calls = 0
        self.seconds = 0.0
        self.splits = 0               # batches split in half after running out of GPU memory
        self.batch_sizes: dict = {}   # batch size -> number of batches answered at that size

    def key(self, conversation: Conversation, max_new_tokens: int) -> str:
        blob = json.dumps([self.name, self.revision, max_new_tokens, conversation], ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def chat(self, conversations: Sequence[Conversation], max_new_tokens: int,
             max_seconds: Optional[float] = None) -> list[Optional[str]]:
        """One answer per conversation, from the cache where possible, otherwise from the
        model in batches of up to ``batch_size`` (identical conversations are asked once).

        Fitting a free Colab GPU (protocol §9, D8), without changing any prompt or answer rule:

        - conversations not yet cached are asked longest first, so a batch holds prompts of
          similar length and needs little padding;
        - a batch that runs out of GPU memory is split in half and asked again, down to one
          conversation per batch;
        - with ``max_seconds``, no new batch starts once that much time has passed; the
          conversations not reached yet come back as ``None`` (everything answered is already
          in the cache, so a rerun continues where this one stopped).
        """
        keys = [self.key(c, max_new_tokens) for c in conversations]
        by_key = dict(zip(keys, conversations))
        todo = list(dict.fromkeys(k for k in keys if self.cache.get(k) is None))
        size = {k: len(json.dumps(by_key[k], ensure_ascii=False)) for k in todo}
        todo.sort(key=lambda k: -size[k])  # stable: equal lengths keep their order
        start = time.perf_counter()
        for i in range(0, len(todo), self.batch_size):
            if max_seconds is not None and time.perf_counter() - start >= max_seconds:
                break
            self._answer(todo[i : i + self.batch_size], by_key, max_new_tokens)
        return [self.cache.get(k) for k in keys]

    def _answer(self, batch: list[str], by_key: dict, max_new_tokens: int) -> None:
        t0 = time.perf_counter()
        try:
            answers = self._generate([by_key[k] for k in batch], max_new_tokens)
            out_of_memory = False
        except Exception as error:  # noqa: BLE001 - only out-of-memory is handled, the rest re-raised
            if not _is_out_of_memory(error) or len(batch) == 1:
                raise
            out_of_memory = True
        self.seconds += time.perf_counter() - t0
        if out_of_memory:
            # Split outside the except block: the exception's traceback holds the failed
            # batch's GPU tensors until it is cleared.
            self.splits += 1
            free = getattr(self._generate, "free_memory", None)
            if free:
                free()
            half = len(batch) // 2
            self._answer(batch[:half], by_key, max_new_tokens)
            self._answer(batch[half:], by_key, max_new_tokens)
            return
        if len(answers) != len(batch):
            raise RuntimeError(f"generate returned {len(answers)} answers for {len(batch)} conversations")
        self.calls += len(batch)
        self.batch_sizes[len(batch)] = self.batch_sizes.get(len(batch), 0) + 1
        for k, a in zip(batch, answers):
            self.cache.put(k, a)

    @classmethod
    def from_pretrained(cls, name: str = DEFAULT_MODEL, revision: str = DEFAULT_REVISION,
                        cache_path: Optional[str | Path] = None, batch_size: int = 16,
                        device: Optional[str] = None) -> "ChatModel":
        """Load ``name`` at ``revision`` from the Hugging Face hub (needs ``transformers``
        and ``torch``; a GPU in practice). float16 on GPUs without bfloat16 (a Colab T4)."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left")
        try:
            model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype)
        except TypeError:  # transformers before 4.56 calls it torch_dtype
            model = AutoModelForCausalLM.from_pretrained(name, revision=revision, torch_dtype=dtype)
        model.to(device).eval()
        return cls(HFGenerator(tokenizer, model), name, revision, AnswerCache(cache_path), batch_size)


class HFGenerator:
    """Greedy batched generation with a ``transformers`` tokenizer and causal LM: the chat
    template is applied, prompts are left-padded, and only the new tokens are decoded."""

    def __init__(self, tokenizer, model, prefill_chunk_size: Optional[int] = 1024):
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"  # a causal LM must continue right after the prompt
        self.tokenizer, self.model = tokenizer, model
        # Prompts longer than this are read in chunks of this many tokens, carrying the key/value
        # cache forward (D8). The answer is the same; the attention memory grows with the chunk,
        # not with the square of the prompt, so a 5,000-token prompt fits a free Colab T4.
        self.prefill_chunk_size = prefill_chunk_size
        self.chunked = 0  # batches whose prompts were read in chunks

    def free_memory(self) -> None:
        """Release cached GPU memory after a batch ran out of it (``ChatModel`` calls this)."""
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __call__(self, conversations: Sequence[Conversation], max_new_tokens: int) -> list[str]:
        import torch
        from transformers import GenerationConfig

        tok = self.tokenizer
        texts = [tok.apply_chat_template(list(c), tokenize=False, add_generation_prompt=True) for c in conversations]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        # A fresh config: greedy, whatever sampling defaults the model's own config sets
        config = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=tok.pad_token_id,
                                  eos_token_id=self.model.generation_config.eos_token_id or tok.eos_token_id)
        if self.prefill_chunk_size and enc["input_ids"].shape[1] > self.prefill_chunk_size:
            if "prefill_chunk_size" not in vars(GenerationConfig()):
                raise RuntimeError("chunked prefill needs a newer transformers (GenerationConfig.prefill_chunk_size)")
            config.prefill_chunk_size = self.prefill_chunk_size
            self.chunked += 1
        with torch.no_grad():
            out = self.model.generate(**enc, generation_config=config)
        new = out[:, enc["input_ids"].shape[1]:]
        return [t.strip() for t in tok.batch_decode(new, skip_special_tokens=True)]
