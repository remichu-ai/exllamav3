import torch

import GLM.bench_step3_decode_vs_ctx as bench


class _CharacterTokenizer:
    def encode(self, text, encode_special_tokens=True):
        del encode_special_tokens
        return torch.tensor([[ord(char) for char in text]], dtype=torch.long)


def test_creative_workload_preserves_question_at_context_tail(monkeypatch):
    monkeypatch.setattr(bench, "_load_natural_corpus", lambda: "background prose ")
    tokenizer = _CharacterTokenizer()

    ids = bench.build_input_ids(
        tokenizer,
        model=None,
        target_len=1024,
        creative_text=True,
    )
    question_ids = tokenizer.encode(bench.CREATIVE_QUESTION)[0]

    assert ids.shape == (1, 1024)
    assert torch.equal(ids[0, -question_ids.numel():], question_ids)


def test_code_workload_preserves_question_at_context_tail(monkeypatch):
    monkeypatch.setattr(bench, "_load_code_corpus", lambda: "def helper(): pass\n")
    tokenizer = _CharacterTokenizer()

    ids = bench.build_input_ids(
        tokenizer,
        model=None,
        target_len=1024,
        code_task=True,
    )
    question_ids = tokenizer.encode(bench.CODE_QUESTION)[0]

    assert ids.shape == (1, 1024)
    assert torch.equal(ids[0, -question_ids.numel():], question_ids)
