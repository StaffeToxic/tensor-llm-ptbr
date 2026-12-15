"""Unit tests for sliding-window perplexity and inference speed benchmarking."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from tnllm.evaluate.perplexity import compute_perplexity_from_ids, evaluate_perplexity
from tnllm.evaluate.speed import measure_speed


def _make_tiny_llama(seed: int = 42, vocab_size: int = 64) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = LlamaForCausalLM(cfg)
    model.eval()
    return model


def _manual_sliding_window_ppl(
    model: LlamaForCausalLM,
    input_ids: torch.Tensor,
    context: int,
    stride: int,
) -> tuple[float, int, float]:
    """Reference manual sliding-window calculation scoring each token exactly once."""
    ids = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids
    seq_len = ids.size(1)
    nll_total = 0.0
    scored_positions: list[int] = []
    prev_end = 0

    with torch.no_grad():
        for begin in range(0, seq_len, stride):
            end = min(begin + context, seq_len)
            window = ids[:, begin:end]
            logits = model(input_ids=window).logits.float()

            # Score positions in [max(begin + 1, prev_end), end - 1]
            start_pos = max(begin + 1, prev_end)
            for pos in range(start_pos, end):
                local_idx = pos - begin
                log_probs = F.log_softmax(logits[0, local_idx - 1], dim=-1)
                target = int(ids[0, pos].item())
                nll_total += float(-log_probs[target].item())
                scored_positions.append(pos)

            prev_end = end
            if end == seq_len:
                break

    assert scored_positions == list(range(1, seq_len)), "Every token 1..L-1 must be scored once"
    ppl = math.exp(nll_total / len(scored_positions))
    return ppl, len(scored_positions), nll_total


def test_perplexity_single_window_matches_manual():
    model = _make_tiny_llama(seed=7)
    gen = torch.Generator().manual_seed(123)
    ids = torch.randint(0, 64, (12,), generator=gen, dtype=torch.long)

    expected_ppl, expected_tokens, expected_nll = _manual_sliding_window_ppl(
        model, ids, context=16, stride=8
    )
    res = compute_perplexity_from_ids(
        model, ids, context=16, stride=8, total_bytes=40, device="cpu"
    )

    assert res.tokens == expected_tokens == 11
    assert math.isclose(res.value, expected_ppl, rel_tol=1e-6, abs_tol=1e-6)
    assert res.nll_per_byte is not None
    assert math.isclose(res.nll_per_byte, expected_nll / 40, rel_tol=1e-6, abs_tol=1e-6)


def test_perplexity_sliding_window_matches_manual_and_counts_each_token_once():
    model = _make_tiny_llama(seed=11)
    gen = torch.Generator().manual_seed(456)
    ids = torch.randint(0, 64, (25,), generator=gen, dtype=torch.long)

    expected_ppl, expected_tokens, expected_nll = _manual_sliding_window_ppl(
        model, ids, context=10, stride=4
    )
    res = compute_perplexity_from_ids(
        model, ids, context=10, stride=4, total_bytes=100, device="cpu"
    )

    assert res.tokens == expected_tokens == 24
    assert math.isclose(res.value, expected_ppl, rel_tol=1e-5, abs_tol=1e-6)
    assert res.nll_per_byte is not None
    assert math.isclose(res.nll_per_byte, expected_nll / 100, rel_tol=1e-5, abs_tol=1e-6)


def test_perplexity_sabotaged_tokens_does_not_match_clean_reference():
    """Corrupting the input sequence must fail the equivalence check against the clean reference."""
    model = _make_tiny_llama(seed=11)
    gen = torch.Generator().manual_seed(456)
    clean_ids = torch.randint(0, 64, (25,), generator=gen, dtype=torch.long)
    sabotaged_ids = clean_ids.clone()
    sabotaged_ids[5] = (sabotaged_ids[5] + 1) % 64

    clean_res = compute_perplexity_from_ids(model, clean_ids, context=10, stride=4, device="cpu")
    sabotaged_res = compute_perplexity_from_ids(
        model, sabotaged_ids, context=10, stride=4, device="cpu"
    )

    assert not math.isclose(clean_res.value, sabotaged_res.value, rel_tol=1e-5)


def test_evaluate_perplexity_with_tokenizer_and_max_tokens():
    class _ByteTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [b % 64 for b in text.encode("utf-8")]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(65 + (i % 26)) for i in ids)

    model = _make_tiny_llama(seed=19)
    tok = _ByteTokenizer()
    res = evaluate_perplexity(
        model,
        tok,
        ["olá mundo em português", "redes tensoriais para modelos de linguagem"],
        context=10,
        stride=5,
        max_tokens=20,
        device="cpu",
    )

    assert res.tokens == 19
    assert math.isfinite(res.value) and res.value > 0
    assert res.nll_per_byte is not None and res.nll_per_byte > 0
    as_dict = res.to_dict()
    assert set(as_dict.keys()) == {"value", "tokens", "nll_per_byte"}


def test_perplexity_invalid_arguments():
    model = _make_tiny_llama(seed=3)
    ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)

    with pytest.raises(ValueError, match="context"):
        compute_perplexity_from_ids(model, ids, context=1, stride=1)
    with pytest.raises(ValueError, match="stride"):
        compute_perplexity_from_ids(model, ids, context=4, stride=5)
    with pytest.raises(ValueError, match="at least 2 tokens"):
        compute_perplexity_from_ids(model, torch.tensor([1]), context=4, stride=2)


def test_measure_speed_cpu_fallback():
    model = _make_tiny_llama(seed=21)
    res = measure_speed(
        model,
        context=8,
        new_tokens=4,
        warmup=1,
        repeats=3,
        device="cpu",
        seed=1234,
    )

    assert res.device == "cpu"
    payload = res.to_dict()
    assert set(payload.keys()) == {"ttft_ms", "prefill_tok_s", "decode_tok_s"}
    for key, metric in payload.items():
        assert set(metric.keys()) == {"median", "std"}
        assert math.isfinite(metric["median"]) and metric["median"] > 0, key
        assert math.isfinite(metric["std"]) and metric["std"] >= 0, key


def test_measure_speed_cuda_events_when_available():
    if not torch.cuda.is_available():
        return
    model = _make_tiny_llama(seed=22).to("cuda")
    res = measure_speed(
        model,
        context=8,
        new_tokens=4,
        warmup=1,
        repeats=3,
        device="cuda",
        seed=1234,
    )

    assert res.device.startswith("cuda")
    assert res.ttft_ms.median > 0
    assert res.prefill_tok_s.median > 0
    assert res.decode_tok_s.median > 0
