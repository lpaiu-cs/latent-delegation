from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import torch

from src.models.backbone_loader import load_backbones
from src.models.hooks import assert_frozen
from src.models.hybrid_gemma import GemmaCausalLMRunner
from src.utils.io import load_config
from src.v1_0.comm_channel import collect_layer_states, graft_and_finish, last_logits
from src.v1_0.comm_data import CommExample, build_comm_examples
from src.v1_0 import run_comm


CONFIG_PATH = Path("configs/v1_0/debug_tiny_comm.yaml")


@lru_cache(maxsize=1)
def _setup() -> tuple[object, GemmaCausalLMRunner, list[CommExample]]:
    config = load_config(CONFIG_PATH)
    torch.manual_seed(config.training.seed)
    backbones = load_backbones(config, load_large=False, load_small=True)
    backbones.small_model.eval()
    examples, _, _ = build_comm_examples(config, backbones.tokenizer, "dev")
    return backbones, GemmaCausalLMRunner(backbones.small_model), examples


def _q_span(example: CommExample) -> slice:
    return slice(len(example.sender_ids) - example.q_len, len(example.sender_ids))


def test_q_span_alignment_and_skip_count() -> None:
    config = load_config(CONFIG_PATH)
    backbones, _, _ = _setup()
    examples, slice_definition, sample_metadata = build_comm_examples(config, backbones.tokenizer, "dev")
    assert slice_definition["skipped_for_length"] == 1
    assert len(examples) == len(sample_metadata) == 5
    assert len({example.article_id for example in examples}) >= 2
    assert len({example.q_len for example in examples}) >= 2
    bos = backbones.tokenizer.bos_token_id
    for example in examples:
        m = example.q_len
        assert example.sender_ids[0] == bos and example.receiver_ids[0] == bos
        assert len(example.receiver_ids) == 1 + m
        assert example.sender_ids[-m:] == example.receiver_ids[1 : 1 + m]


def test_backbone_is_frozen() -> None:
    backbones, _, _ = _setup()
    assert_frozen(backbones.small_model, "small_model")


def test_self_graft_reproduces_floor() -> None:
    _, runner, examples = _setup()
    example = examples[0]
    m = example.q_len
    with torch.no_grad():
        state, receiver = collect_layer_states(runner, example.receiver_ids)
        floor = last_logits(runner, receiver[-1])
        for k in (0, runner.num_layers // 2, runner.num_layers - 1):
            logits = graft_and_finish(runner, state, receiver[k], k, slice(1, 1 + m), receiver[k][:, 1 : 1 + m])
            assert torch.allclose(logits, floor, atol=1e-5)


def test_top_layer_span_graft_equals_ceiling_and_mid_graft_changes_logits() -> None:
    _, runner, examples = _setup()
    example = examples[0]
    m = example.q_len
    top = runner.num_layers - 1
    with torch.no_grad():
        _, sender_span = collect_layer_states(runner, example.sender_ids, _q_span(example))
        state, receiver = collect_layer_states(runner, example.receiver_ids)
        ceiling = last_logits(runner, sender_span[-1])
        floor = last_logits(runner, receiver[-1])
        top_graft = graft_and_finish(runner, state, receiver[top], top, slice(1, 1 + m), sender_span[top])
        mid = runner.num_layers // 2
        mid_graft = graft_and_finish(runner, state, receiver[mid], mid, slice(1, 1 + m), sender_span[mid])
    assert torch.allclose(top_graft, ceiling, atol=1e-5)
    assert not torch.allclose(mid_graft, floor, atol=1e-4)


def test_shuffled_graft_handles_shorter_and_longer_donors() -> None:
    backbones, runner, examples = _setup()
    # The synthetic set has Q-span lengths 16, 20 and 28; the 20-token one has donors on both sides.
    receiver_example = next(example for example in examples if example.q_len == 20)
    donors = [example for example in examples if example.article_id != receiver_example.article_id]
    shorter = min(donors, key=lambda example: example.q_len)
    longer = max(donors, key=lambda example: example.q_len)
    m = receiver_example.q_len
    assert shorter.q_len < m < longer.q_len
    k = 3
    with torch.no_grad():
        state, receiver = collect_layer_states(runner, receiver_example.receiver_ids)
        for donor in (shorter, longer):
            _, donor_span = collect_layer_states(runner, donor.sender_ids, _q_span(donor))
            n = min(m, donor.q_len)
            logits = graft_and_finish(runner, state, receiver[k], k, slice(1 + m - n, 1 + m), donor_span[k][:, -n:])
            assert logits.shape == (1, backbones.small_model.config.vocab_size)


def test_donor_index_uses_previous_different_article() -> None:
    _, _, examples = _setup()
    for index, example in enumerate(examples):
        assert examples[run_comm.donor_index(examples, index)].article_id != example.article_id


def test_phase0_cli_smoke(tmp_path: Path) -> None:
    report_path = tmp_path / "report.md"
    results = run_comm.main(
        [
            "--config", str(CONFIG_PATH),
            "--mode", "phase0",
            "--split", "dev",
            "--layers", "0", "12", "25",
            "--output-dir", str(tmp_path),
            "--report-path", str(report_path),
        ]
    )
    saved = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    for key in ("arms", "per_layer", "selected_layer", "bootstrap", "gates", "example_count", "skipped_for_length"):
        assert key in saved
    assert saved["selected_layer"] in (0, 12)
    assert set(saved["per_layer"]["12"]) == {"graft_span", "graft_last", "graft_shuffled"}
    assert results["example_count"] == 5
    # Exactness at the top layer carries through the pipeline.
    assert abs(saved["per_layer"]["25"]["graft_span"]["nll"] - saved["arms"]["ceiling"]["nll"]) < 1e-4
    for name in ("summary.csv", "per_example.csv", "sample_ids.json", "metadata.json", "config_snapshot.yaml"):
        assert (tmp_path / name).exists()
    assert report_path.exists()
