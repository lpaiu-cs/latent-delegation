from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import pytest
import torch

from src.utils.io import load_config
from src.v0_9.task_scoring import sample_indices
from src.v1_0 import phase1, phase1d, phase1e, phase1f, run_comm
from src.v1_0.comm_channel import collect_layer_states, graft_and_finish
from src.v1_0.comm_data import SYNTHETIC_ROWS, build_comm_examples, encode_example, passage_slot, wide_receiver_ids
from src.v1_0.comm_ridge import RidgeAccumulator


CONFIG_PATH = Path("configs/v1_0/debug_tiny_comm.yaml")


@lru_cache(maxsize=1)
def _setup() -> tuple[object, object, list]:
    config = load_config(CONFIG_PATH)
    sender, receiver, tokenizer = phase1._load_pair(config)
    examples, _, _ = build_comm_examples(config, tokenizer, "dev")
    return sender, receiver, examples


def test_ridge_solver_recovers_affine_map() -> None:
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(400, 12, dtype=torch.float64, generator=generator) * 3 + 1
    w_true = torch.randn(12, 7, dtype=torch.float64, generator=generator)
    b_true = torch.randn(7, dtype=torch.float64, generator=generator)
    y = x @ w_true + b_true
    accumulator = RidgeAccumulator.zeros(12, 7)
    for chunk in range(0, 400, 64):  # streamed in uneven chunks
        accumulator.add(x[chunk : chunk + 64], y[chunk : chunk + 64])
    weight, bias, r2 = accumulator.solve(1e-10)
    assert torch.allclose(weight, w_true, atol=1e-6)
    assert torch.allclose(bias, b_true, atol=1e-6)
    assert r2 == pytest.approx(1.0, abs=1e-8)


def test_zero_delta_reproduces_floor_and_noctx_shape() -> None:
    sender, receiver, examples = _setup()
    example = examples[0]
    m = example.q_len
    with torch.no_grad():
        states = phase1.forward_example(sender, receiver, example, [8, 10], [12, 20])
        for j in (12, 20):
            logits = phase1.inject(receiver, states, j, slice(1, 1 + m), torch.zeros(m, receiver.hidden_size))
            assert torch.allclose(logits, states.floor_logits, atol=1e-5)
    for k in (8, 10):
        assert states.x_noctx[k].shape == states.x_ctx[k].shape == (m, sender.hidden_size)
    assert states.y[12].shape == (m, receiver.hidden_size)


def test_oracle_injection_equals_phase0_replace_graft() -> None:
    sender, receiver, examples = _setup()
    example = examples[1]
    m = example.q_len
    span = slice(len(example.sender_ids) - m, len(example.sender_ids))
    j = 12
    with torch.no_grad():
        states = phase1.forward_example(sender, receiver, example, [8], [j])
        oracle = phase1.inject(receiver, states, j, slice(1, 1 + m), states.y[j])
        _, c = collect_layer_states(receiver, example.sender_ids, span, [j])
        state, r = collect_layer_states(receiver, example.receiver_ids)
        replaced = graft_and_finish(receiver, state, r[j], j, slice(1, 1 + m), c[j])
    assert torch.allclose(oracle, replaced, atol=1e-4)
    assert not torch.allclose(oracle, states.floor_logits, atol=1e-4)


def test_batched_injection_matches_per_variant() -> None:
    sender, receiver, examples = _setup()
    example = examples[0]
    m, q, answer_ids = example.q_len, slice(1, 1 + example.q_len), [4, 5, 6, 7]
    with torch.no_grad():
        states = phase1.forward_example(sender, receiver, example, [8, 10], [12])
        inputs = phase1.map_inputs(sender, receiver, example, 8, 10, 12)
    assert torch.equal(inputs.x_ctx, states.x_ctx[8]) and torch.equal(inputs.x_noctx, states.x_noctx[10])
    assert torch.equal(inputs.r[12], states.r[12])

    generator = torch.Generator().manual_seed(1)
    maps = [{"W": (torch.randn(64, 96, generator=generator) * 0.1).requires_grad_(), "b": torch.zeros(96)} for _ in range(2)]
    xs = [inputs.x_ctx, inputs.x_noctx]
    single, single_grads = [], []
    for x, ridge_map in zip(xs, maps):
        logits = phase1.inject(receiver, inputs, 12, q, phase1.apply_map(x, ridge_map))
        phase1.gold_nll(logits, answer_ids, example.gold_index).sum().backward()
        single.append(logits.detach())
        single_grads.append(ridge_map["W"].grad.clone())
        ridge_map["W"].grad = None
    deltas = torch.stack([phase1.apply_map(x, ridge_map) for x, ridge_map in zip(xs, maps)])
    batched = phase1.inject_batch(receiver, inputs, 12, q, deltas)
    phase1.gold_nll(batched, answer_ids, example.gold_index).sum().backward()
    assert batched.shape[0] == 2 and deltas.shape == (2, m, receiver.hidden_size)
    for i in range(2):
        assert torch.allclose(batched[i : i + 1].detach(), single[i], atol=1e-5)
        assert torch.allclose(maps[i]["W"].grad, single_grads[i], atol=1e-5, rtol=1e-4)
        assert single_grads[i].abs().sum() > 0


def _cli(*args: str) -> dict:
    return run_comm.main(["--config", str(CONFIG_PATH), *args])


def test_phase1_cli_end_to_end(tmp_path: Path) -> None:
    ridge_dir, dev_dir, test_dir = tmp_path / "ridge", tmp_path / "dev", tmp_path / "test"
    _cli("--mode", "ridge", "--output-dir", str(ridge_dir))
    payload = torch.load(ridge_dir / "ridge.pt", weights_only=True)
    expected = {phase1.ridge_key(a, k, j, lam) for a in ("ctx", "noctx") for k in (8, 10) for j in (12, 20) for lam in (0.001, 0.01, 0.1)}
    assert set(payload["maps"]) == expected
    assert payload["maps"]["ctx@8,12,0.01"]["W"].shape == (64, 96)

    with pytest.raises(SystemExit):
        _cli("--mode", "phase1", "--split", "test", "--output-dir", str(test_dir))

    _cli("--mode", "phase1", "--split", "dev", "--ridge-path", str(ridge_dir / "ridge.pt"), "--output-dir", str(dev_dir))
    selection = json.loads((dev_dir / "selection.json").read_text(encoding="utf-8"))
    assert {"ctx", "noctx", "dev_table", "ridge_path"} <= set(selection)
    assert selection["ctx"]["key"].startswith("ctx@") and selection["noctx"]["key"].startswith("noctx@")

    _cli("--mode", "phase1", "--split", "test", "--selection", str(dev_dir / "selection.json"), "--output-dir", str(test_dir))
    results = json.loads((test_dir / "results.json").read_text(encoding="utf-8"))
    assert set(results["arms"]) == set(phase1.TEST_ARMS)
    assert results["arms"]["text_note"]["n"] == 3 and results["arms"]["floor"]["n"] == 5
    assert results["arms"]["text_answer"]["mean_sender_generated_tokens"] == 1.0
    assert 1 <= results["arms"]["text_note"]["mean_sender_generated_tokens"] <= 4
    assert set(results["bootstrap"]) == {f"{a}_minus_{b}" for a, b in phase1.COMPARISONS}
    assert results["bootstrap"]["latent_ridge_minus_text_note"]["n"] == 3
    assert set(results["criteria"]) == {
        "latent_ridge_minus_floor_ci_above_zero",
        "latent_ridge_minus_noctx_ci_above_zero",
        "shuffled_minus_floor_ci_not_above_zero",
    }
    for name in ("rows.jsonl", "per_example.csv", "summary.csv", "sample_ids.json", "metadata.json", "config_snapshot.yaml"):
        assert (test_dir / name).exists()


def test_phase1b_end_to_end(tmp_path: Path) -> None:
    ridge_dir, dev_dir, test_dir, ft_dir, ft_test_dir = (tmp_path / n for n in ("ridge", "dev", "test", "ft", "ft_test"))
    _cli("--mode", "ridge", "--output-dir", str(ridge_dir))
    _cli("--mode", "phase1", "--split", "dev", "--ridge-path", str(ridge_dir / "ridge.pt"), "--output-dir", str(dev_dir))
    init = json.loads((dev_dir / "selection.json").read_text(encoding="utf-8"))
    # The debug tokenizer is hash()-randomised, so dev may pick different j per arm; phase1b needs one j.
    j = init["ctx"]["j"]
    noctx_rows = [r for r in init["dev_table"] if r.get("map_arm") == "noctx" and r["j"] == j]
    init["noctx"] = {n: min(noctx_rows, key=lambda r: r["nll"])[n] for n in ("key", "k", "j", "lambda", "accuracy", "nll")}
    init_path = tmp_path / "init_selection.json"
    init_path.write_text(json.dumps(init), encoding="utf-8")
    _cli("--mode", "phase1", "--split", "test", "--selection", str(init_path), "--output-dir", str(test_dir))
    _cli("--mode", "phase1b", "--selection", str(init_path), "--output-dir", str(ft_dir))

    selection = json.loads((ft_dir / "selection.json").read_text(encoding="utf-8"))
    keys = {selection[arm]["key"] for arm in phase1.MAP_ARMS}
    assert set(phase1.load_ridge(selection["ridge_path"], torch.device("cpu"), keys)["maps"]) == keys
    history = selection["history"]
    for row in history:
        if row["examples_seen"] == 0:
            assert row["dev_nll"] == pytest.approx(init[row["arm"]]["nll"], abs=1e-4)
            assert row["w_rel_change"] == 0.0
    ridge_ids = json.loads((ridge_dir / "sample_ids.json").read_text(encoding="utf-8"))["samples"]
    ft_ids = json.loads((ft_dir / "sample_ids.json").read_text(encoding="utf-8"))["samples"]
    assert ft_ids[: len(ridge_ids)] == ridge_ids  # the ridge examples are a prefix of the phase1b walk
    assert max(row["examples_seen"] for row in history) == len(ft_ids)
    assert any(row["w_rel_change"] > 0 for row in history)
    assert (ft_dir / "history.csv").exists() and (ft_dir / "metadata.json").exists()

    _cli(
        "--mode", "phase1", "--split", "test", "--selection", str(ft_dir / "selection.json"),
        "--reference-rows", str(test_dir / "rows.jsonl"), "--output-dir", str(ft_test_dir),
        "--report-path", str(ft_test_dir / "report.md"),
    )  # fmt: skip
    results =json.loads((ft_test_dir / "results.json").read_text(encoding="utf-8"))
    assert results["bootstrap"]["latent_ridge_minus_reference_latent_ridge"]["n"] == 5
    for name in (
        "latent_ridge_minus_reference_latent_ridge",
        "latent_ridge_noctx_minus_reference_latent_ridge_noctx",
        "latent_minus_noctx_minus_reference",
    ):
        assert set(results["bootstrap"][name]) >= {"correct", "nll"}

    def did_mean(rows_path: Path) -> float:
        rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
        return sum(r["latent_ridge_correct"] - r["latent_ridge_noctx_correct"] for r in rows) / len(rows)

    expected = did_mean(ft_test_dir / "rows.jsonl") - did_mean(test_dir / "rows.jsonl")
    observed = results["bootstrap"]["latent_minus_noctx_minus_reference"]["correct"]["delta_mean"]
    assert observed == pytest.approx(expected, abs=1e-9)
    assert "latent_minus_noctx_minus_reference" in (ft_test_dir / "report.md").read_text(encoding="utf-8")

    reference_bytes = (test_dir / "rows.jsonl").read_bytes()
    (test_dir / "rows.jsonl").write_bytes(reference_bytes + b'{"truncated')
    with pytest.raises(SystemExit):
        _cli(
            "--mode", "phase1", "--split", "test", "--selection", str(ft_dir / "selection.json"),
            "--reference-rows", str(test_dir / "rows.jsonl"), "--output-dir", str(ft_test_dir),
        )  # fmt: skip
    assert (test_dir / "rows.jsonl").read_bytes() == reference_bytes + b'{"truncated'


def test_finetuning_keeps_backbones_frozen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_config(CONFIG_PATH)
    sender, receiver, tokenizer = phase1._load_pair(config)
    models = {"sender": sender.causal_lm, "receiver": receiver.causal_lm}
    before = {(m, n): p.detach().clone() for m, model in models.items() for n, p in model.named_parameters()}
    generator = torch.Generator().manual_seed(0)
    keys = ["ctx@8,12,0.01", "noctx@8,12,0.01", "ctx@10,20,0.001", "noctx@10,20,0.1"]
    maps = {key: {"W": torch.randn(64, 96, generator=generator) * 0.1, "b": torch.zeros(96)} for key in keys}
    torch.save({"maps": maps}, tmp_path / "init.pt")
    selection = {"ridge_path": str(tmp_path / "init.pt")}
    selection.update({arm: {"key": f"{arm}@8,12,0.01", "k": 8, "j": 12, "lambda": 0.01} for arm in phase1.MAP_ARMS})
    (tmp_path / "selection.json").write_text(json.dumps(selection), encoding="utf-8")
    monkeypatch.setattr(phase1, "_load_pair", lambda _config: (sender, receiver, tokenizer))

    results = _cli("--mode", "phase1b", "--selection", str(tmp_path / "selection.json"), "--max-examples", "2", "--output-dir", str(tmp_path / "ft"))
    assert any(row["w_rel_change"] > 0 for row in results["history"])
    results = _cli("--mode", "phase1c", "--ridge-path", str(tmp_path / "init.pt"), "--max-examples", "2", "--output-dir", str(tmp_path / "1c"))
    assert {row["form"] for row in results["history"] if row["w_rel_change"] > 0} == {"linear", "multi_layer", "mlp"}
    wide = {name: f"{name}@{-1 if name == 'emb' else 8},16,0.01" for name in ("wide", "control", "emb")}
    torch.save({"maps": {key: {"W": torch.randn(64, 96, generator=generator) * 0.1, "b": torch.zeros(96)} for key in wide.values()}}, tmp_path / "wide.pt")
    wide_selection = {"ridge_path": str(tmp_path / "wide.pt"), "receiver_layer": 16}
    wide_selection.update({name: {"key": key, "k": -1 if name == "emb" else 8, "j": 16, "lambda": 0.01} for name, key in wide.items()})
    (tmp_path / "wide.json").write_text(json.dumps(wide_selection), encoding="utf-8")
    results = _cli("--mode", "phase1d", "--selection", str(tmp_path / "wide.json"), "--max-examples", "2", "--output-dir", str(tmp_path / "1d"))
    assert sum(row["w_rel_change"] > 0 for row in results["history"]) == 3  # wide, control and emb all moved
    results = _cli("--mode", "phase1e", "--ridge-path", str(tmp_path / "init.pt"), "--max-examples", "2", "--output-dir", str(tmp_path / "1e"))
    assert sum(row["w_rel_change"] > 0 and row["reader_share"] > 0 for row in results["history"]) == 3
    results = _cli("--mode", "phase1f_fit", "--ridge-path", str(tmp_path / "init.pt"), "--max-examples", "2", "--output-dir", str(tmp_path / "1f_fit"))
    assert sum(row["w_rel_change"] > 0 for row in results["history"]) == 8
    results = _cli("--mode", "phase1f", "--selection", str(tmp_path / "1f_fit" / "selection.json"), "--max-examples", "2", "--output-dir", str(tmp_path / "1f"))
    assert sum(row["w_rel_change"] > 0 for row in results["history"]) == 5
    for (m, n), old in before.items():
        param = dict(models[m].named_parameters())[n]
        assert not param.requires_grad and param.grad is None, (m, n)
        assert torch.equal(param, old), (m, n)


def test_phase1_dev_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ridge_dir, dev_dir = tmp_path / "ridge", tmp_path / "dev"
    _cli("--mode", "ridge", "--max-examples", "2", "--output-dir", str(ridge_dir))
    dev_args = ("--mode", "phase1", "--split", "dev", "--ridge-path", str(ridge_dir / "ridge.pt"), "--output-dir", str(dev_dir))
    _cli(*dev_args, "--max-examples", "2")
    first_lines = (dev_dir / "rows.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(first_lines) == 2

    calls: list[str] = []
    original = phase1.forward_example

    def counting(sender, receiver, example, *rest):  # type: ignore[no-untyped-def]
        calls.append(example.example_id)
        return original(sender, receiver, example, *rest)

    monkeypatch.setattr(phase1, "forward_example", counting)
    results = _cli(*dev_args)
    lines = (dev_dir / "rows.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(calls) == 3 and results["example_count"] == 5
    assert lines[:2] == first_lines and len(lines) == 5
    assert not {json.loads(line)["example_id"] for line in first_lines} & set(calls)


def test_fresh_continues_dev_walk_without_overlap() -> None:
    config = load_config(CONFIG_PATH)
    _, _, tokenizer = phase1._load_pair(config)
    _, _, dev = build_comm_examples(config, tokenizer, "dev")
    fresh_examples, fresh_slice, fresh = build_comm_examples(config, tokenizer, "fresh")
    assert fresh and len(fresh_examples) == len(fresh)
    assert not {r["example_id"] for r in dev} & {r["example_id"] for r in fresh}
    assert fresh_slice["skipped_leading_examples"] == len(dev) == 5
    # dev then fresh is the length-passing part of the dev permutation, in order.
    perm = sample_indices(len(SYNTHETIC_ROWS), len(SYNTHETIC_ROWS), config.raw["comm"]["dev"]["sampling_seed"])
    walk = [r["dataset_index"] for r in dev + fresh]
    max_len = config.raw["comm"]["max_sender_tokens"]
    assert walk == [i for i in perm if len(encode_example(tokenizer, SYNTHETIC_ROWS[i], "x").sender_ids) <= max_len]


def test_batched_injection_matches_per_variant_for_all_forms() -> None:
    sender, receiver, examples = _setup()
    example = examples[1]
    q, answer_ids, layers = slice(1, 1 + example.q_len), [4, 5, 6, 7], [10, 16, 22]
    with torch.no_grad():
        states = phase1.forward_example(sender, receiver, example, layers, [12])
        inputs = phase1.map_inputs(sender, receiver, example, layers, layers, 12)
    # Training (map_inputs) and evaluation (forward_example + join_layers) build the same input.
    assert torch.equal(inputs.x_ctx, phase1.join_layers([states.x_ctx[k] for k in layers]))
    assert torch.equal(inputs.x_noctx, phase1.join_layers([states.x_noctx[k] for k in layers]))
    blocks = inputs.x_ctx.split(64, dim=-1)
    rms = [b.pow(2).mean(dim=-1).sqrt() for b in blocks]
    assert torch.equal(blocks[0], states.x_ctx[10]) and not torch.allclose(rms[0], states.x_ctx[22].pow(2).mean(dim=-1).sqrt())
    assert all(torch.allclose(r, rms[0], rtol=1e-4) for r in rms[1:])  # every block at the layer-10 RMS
    assert torch.equal(phase1.join_layers([states.x_ctx[16]]), states.x_ctx[16])  # one layer: unchanged

    g = torch.Generator().manual_seed(2)

    def rand(*shape: int) -> torch.Tensor:
        return (torch.randn(*shape, generator=g) * 0.1).requires_grad_()

    maps = [  # (input features, map): linear, multi-layer, residual MLP with a non-zero W2
        (64, {"W": rand(64, 96), "b": rand(96)}),
        (192, {"W": rand(192, 96), "b": rand(96)}),
        (64, {"W": rand(64, 96), "b": rand(96), "W1": rand(64, 32), "W2": rand(32, 96)}),
    ]
    xs = [inputs.x_ctx[:, :dim] for dim, _ in maps]
    single, single_grads = [], []
    for x, (_, m) in zip(xs, maps):
        logits = phase1.inject(receiver, inputs, 12, q, phase1.apply_map(x, m))
        phase1.gold_nll(logits, answer_ids, example.gold_index).sum().backward()
        single.append(logits.detach())
        single_grads.append({n: t.grad.clone() for n, t in m.items()})
        for t in m.values():
            t.grad = None
    batched = phase1.inject_batch(receiver, inputs, 12, q, torch.stack([phase1.apply_map(x, m) for x, (_, m) in zip(xs, maps)]))
    phase1.gold_nll(batched, answer_ids, example.gold_index).sum().backward()
    for i, (_, m) in enumerate(maps):
        assert torch.allclose(batched[i : i + 1].detach(), single[i], atol=1e-5)
        for n, t in m.items():
            assert torch.allclose(t.grad, single_grads[i][n], atol=1e-5, rtol=1e-4), (i, n)
            assert single_grads[i][n].abs().sum() > 0, (i, n)


def test_phase1c_end_to_end(tmp_path: Path) -> None:
    ridge_dir, dev_dir, run_dir = tmp_path / "ridge", tmp_path / "dev", tmp_path / "1c"
    _cli("--mode", "ridge", "--output-dir", str(ridge_dir))
    _cli("--mode", "phase1", "--split", "dev", "--ridge-path", str(ridge_dir / "ridge.pt"), "--output-dir", str(dev_dir))
    ridge_nll = {r["key"]: r["nll"] for r in json.loads((dev_dir / "selection.json").read_text(encoding="utf-8"))["dev_table"] if "key" in r}
    results = _cli("--mode", "phase1c", "--ridge-path", str(ridge_dir / "ridge.pt"), "--output-dir", str(run_dir), "--report-path", str(run_dir / "dev.md"))

    init_keys = load_config(CONFIG_PATH).raw["comm"]["phase1c"]["init_keys"]
    start = [r for r in results["history"] if r["examples_seen"] == 0]
    assert len(start) == 6 and all(r["w_rel_change"] == 0.0 for r in start)
    for r in start:  # every form starts as its arm's ridge map
        assert r["dev_nll"] == pytest.approx(ridge_nll[init_keys[r["arm"]]], abs=1e-4), r
    assert "form" in (run_dir / "history.csv").read_text(encoding="utf-8").splitlines()[0].split(",")

    rows_by_form = {}
    for form in ("linear", "multi_layer", "mlp"):
        selection = json.loads((run_dir / f"selection_{form}.json").read_text(encoding="utf-8"))
        keys = {selection[arm]["key"] for arm in phase1.MAP_ARMS}
        loaded = phase1.load_ridge(selection["ridge_path"], torch.device("cpu"), keys)["maps"]
        assert set(loaded) == keys
        w = loaded[selection["ctx"]["key"]]
        assert w["W"].shape == ((192 if form == "multi_layer" else 64), 96) and ("W1" in w) == (form == "mlp")
        out_dir = tmp_path / f"fresh_{form}"
        reference = [] if form == "linear" else ["--reference-rows", str(rows_by_form["linear"])]
        _cli(
            "--mode", "phase1", "--split", "fresh", "--selection", str(run_dir / f"selection_{form}.json"), *reference,
            "--output-dir", str(out_dir), "--report-path", str(out_dir / "report.md"),
        )  # fmt: skip
        rows_by_form[form] = out_dir / "rows.jsonl"
        fresh = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        report = (out_dir / "report.md").read_text(encoding="utf-8")
        assert fresh["split"] == "fresh" and fresh["arms"]["floor"]["n"] == fresh["example_count"] > 0
        assert report.startswith(f"# v1.0 latent channel, fresh split ({fresh['example_count']} examples)")
        assert ("latent_minus_noctx_minus_reference" in report) == (form != "linear")


def _wide_ridge_selection(tmp_path: Path) -> Path:
    """Phase 1d steps 0-2 on the debug config; returns the wide_dev selection.json."""

    try:
        _cli("--mode", "wide_oracle", "--split", "dev", "--output-dir", str(tmp_path / "oracle"))
    except SystemExit as error:  # 5 debug examples: some hash seeds give ceiling acc == floor acc, so R(j) is undefined
        assert "R(j) is undefined" in str(error)
        (tmp_path / "oracle" / "selection.json").write_text(json.dumps({"receiver_layer": 8}), encoding="utf-8")
    _cli("--mode", "wide_ridge", "--selection", str(tmp_path / "oracle" / "selection.json"), "--output-dir", str(tmp_path / "wide_ridge"))
    _cli("--mode", "wide_dev", "--ridge-path", str(tmp_path / "wide_ridge" / "ridge.pt"), "--output-dir", str(tmp_path / "wide_dev"))
    return tmp_path / "wide_dev" / "selection.json"


@pytest.mark.parametrize("mode", ["phase1c", "phase1d", "phase1e", "phase1f_fit", "phase1f"])
def test_finetune_resume_matches_uninterrupted_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    ridge_dir, full_dir, cut_dir = tmp_path / "ridge", tmp_path / "full", tmp_path / "cut"
    if mode in ("phase1c", "phase1e", "phase1f_fit"):
        _cli("--mode", "ridge", "--output-dir", str(ridge_dir))
        args: tuple[str, ...] = ("--mode", mode, "--ridge-path", str(ridge_dir / "ridge.pt"))
    elif mode == "phase1f":
        _cli("--mode", "ridge", "--output-dir", str(ridge_dir))
        _cli("--mode", "phase1f_fit", "--ridge-path", str(ridge_dir / "ridge.pt"), "--output-dir", str(tmp_path / "fit"))
        args = ("--mode", "phase1f", "--selection", str(tmp_path / "fit" / "selection.json"))
    else:
        args = ("--mode", "phase1d", "--selection", str(_wide_ridge_selection(tmp_path)))
    full = _cli(*args, "--output-dir", str(full_dir))

    original, saves = phase1._save_checkpoint, []

    def crash_after_second_eval(path: Path, payload: dict) -> None:  # checkpoints at 0 and 2 examples, then dies
        original(path, payload)
        saves.append(payload["seen"])
        if len(saves) == 2:
            raise RuntimeError("simulated crash")

    monkeypatch.setattr(phase1, "_save_checkpoint", crash_after_second_eval)
    with pytest.raises(RuntimeError):
        _cli(*args, "--output-dir", str(cut_dir))
    monkeypatch.setattr(phase1, "_save_checkpoint", original)
    assert saves == [0, 2] and not (cut_dir / "maps.pt").exists()

    resumed = _cli(*args, "--output-dir", str(cut_dir))
    assert resumed["resumed_from_examples_seen"] == 2 and full["resumed_from_examples_seen"] == 0
    assert resumed["history"] == full["history"]
    assert [s["key"] for s in resumed["selection"]] == [s["key"] for s in full["selection"]]
    full_maps = torch.load(full_dir / "maps.pt", weights_only=True)["maps"]
    cut_maps = torch.load(cut_dir / "maps.pt", weights_only=True)["maps"]
    assert full_maps.keys() == cut_maps.keys()
    for key, m in full_maps.items():
        assert all(torch.equal(t, cut_maps[key][n]) for n, t in m.items()), key
    if mode == "phase1c":
        multi = next(s for s in full["selection"] if s["form"] == "multi_layer")
        assert multi["learning_rate"] == pytest.approx(3.333e-3) and "lr0.003333" in multi["key"]

    with pytest.raises(SystemExit):  # different settings never overwrite a checkpoint
        _cli(*args, "--max-examples", "3", "--output-dir", str(cut_dir))


def _wide_setup() -> tuple[object, object, list, int]:
    sender, receiver, examples = _setup()
    _, _, tokenizer = phase1._load_pair(load_config(CONFIG_PATH))
    return sender, receiver, examples, phase1d.filler_token_id(tokenizer, load_config(CONFIG_PATH).raw["comm"]["phase1d"]["filler_text"])


def test_wide_receiver_ids_align_with_sender() -> None:
    _, _, examples, filler = _wide_setup()
    for example in examples:
        ids, slot = wide_receiver_ids(example, filler), passage_slot(example)
        assert len(ids) == len(example.sender_ids) and ids[0] == example.sender_ids[0]
        assert ids[slot] == [filler] * (slot.stop - slot.start) and slot.stop - slot.start > 0
        assert ids[slot.stop :] == example.sender_ids[slot.stop :] == example.receiver_ids[1:]
    _, _, tokenizer = phase1._load_pair(load_config(CONFIG_PATH))
    with pytest.raises(ValueError):  # the debug tokenizer drops whitespace: "\n" is zero tokens
        phase1d.filler_token_id(tokenizer, "\n")


def test_wide_replace_exactness() -> None:
    _, receiver, examples, filler = _wide_setup()
    example, j = examples[0], 8
    slot = passage_slot(example)
    with torch.no_grad():
        runs = phase1d.receiver_runs(receiver, example, [j], filler)
        own = phase1d._replace(receiver, runs, j, slot, runs["r"][j][:, slot])  # filler run's own states
        state, r = collect_layer_states(receiver, example.sender_ids, layers=[j])
        oracle = graft_and_finish(receiver, state, r[j], j, slot, runs["c"][j], add=False)  # "filler" = real input
    assert torch.allclose(own, runs["wide_floor"], atol=1e-5)
    assert torch.allclose(oracle, runs["ceiling"], atol=1e-5)
    assert not torch.allclose(runs["wide_floor"], runs["ceiling"], atol=1e-4)


def test_wide_batched_replace_matches_per_variant() -> None:
    sender, receiver, examples, filler = _wide_setup()
    example, j, answer_ids = examples[1], 8, [4, 5, 6, 7]
    slot = passage_slot(example)
    with torch.no_grad():
        inputs = phase1d.wide_inputs(sender, receiver, example, 4, j, filler)
    xs = [inputs.x_ctx, inputs.x_noctx, inputs.x_emb]
    g = torch.Generator().manual_seed(3)
    maps = [{"W": (torch.randn(64, 96, generator=g) * 0.1).requires_grad_(), "b": torch.zeros(96).requires_grad_()} for _ in xs]
    single, grads = [], []
    for x, m in zip(xs, maps):
        logits = phase1.inject_batch(receiver, inputs, j, slot, phase1.apply_map(x, m).unsqueeze(0), add=False)
        phase1.gold_nll(logits, answer_ids, example.gold_index).sum().backward()
        single.append(logits.detach())
        grads.append({n: t.grad.clone() for n, t in m.items()})
        for t in m.values():
            t.grad = None
    batched = phase1.inject_batch(receiver, inputs, j, slot, torch.stack([phase1.apply_map(x, m) for x, m in zip(xs, maps)]), add=False)
    phase1.gold_nll(batched, answer_ids, example.gold_index).sum().backward()
    for i, m in enumerate(maps):
        assert torch.allclose(batched[i : i + 1].detach(), single[i], atol=1e-5)
        for n, t in m.items():
            assert torch.allclose(t.grad, grads[i][n], atol=1e-5, rtol=1e-4) and grads[i][n].abs().sum() > 0, (i, n)


def test_wide_messages_ignore_the_question() -> None:
    sender, receiver, _, filler = _wide_setup()
    config = load_config(CONFIG_PATH)
    _, _, tokenizer = phase1._load_pair(config)
    examples = [encode_example(tokenizer, row, str(i)) for i, row in enumerate(SYNTHETIC_ROWS)]
    a, b = next((a, b) for a in examples for b in examples if a.article_id == b.article_id and a.receiver_ids != b.receiver_ids)
    assert passage_slot(a) == passage_slot(b)
    with torch.no_grad():
        xa, xb = (phase1d.wide_inputs(sender, receiver, ex, 4, 8, filler) for ex in (a, b))
    assert torch.equal(xa.x_noctx, xb.x_noctx) and torch.equal(xa.x_ctx, xb.x_ctx) and torch.equal(xa.x_emb, xb.x_emb)


def test_phase1d_end_to_end(tmp_path: Path) -> None:
    selection_path = _wide_ridge_selection(tmp_path)
    oracle = json.loads((tmp_path / "oracle" / "selection.json").read_text(encoding="utf-8"))
    j = oracle["receiver_layer"]
    assert j in (4, 8, 12, 16) and set(oracle.get("recovery", {"4": 0, "8": 0, "12": 0, "16": 0})) == {"4", "8", "12", "16"}
    ridge = torch.load(tmp_path / "wide_ridge" / "ridge.pt", weights_only=True)
    expected = {f"{a}@{k},{j},{lam:g}" for a in ("wide", "control") for k in (4, 8, 12) for lam in (0.001, 0.01, 0.1)}
    assert set(ridge["maps"]) == expected | {f"emb@-1,{j},{lam:g}" for lam in (0.001, 0.01, 0.1)}
    init = json.loads(selection_path.read_text(encoding="utf-8"))
    assert init["control"]["k"] == init["wide"]["k"] and init["emb"]["k"] == -1
    dev_nll = {r["key"]: r["nll"] for r in init["dev_table"] if "key" in r}

    run_dir = tmp_path / "1d"
    results = _cli("--mode", "phase1d", "--selection", str(selection_path), "--output-dir", str(run_dir), "--report-path", str(run_dir / "dev.md"))
    names = {("wide", "ctx"): "wide", ("wide", "noctx"): "control", ("emb", "ctx"): "emb"}
    for row in results["history"]:
        if row["examples_seen"] == 0:  # the fine-tuning loop starts at the selected ridge maps' dev NLL
            assert row["dev_nll"] == pytest.approx(dev_nll[init[names[(row["form"], row["arm"])]]["key"]], abs=1e-4)

    # Same maths with one receiver pass per variant.
    raw = load_config(CONFIG_PATH).raw
    raw["comm"]["phase1d"]["batch_variants"] = False
    import yaml

    unbatched_config = tmp_path / "unbatched.yaml"
    unbatched_config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    unbatched = run_comm.main(["--config", str(unbatched_config), "--mode", "phase1d", "--selection", str(selection_path), "--output-dir", str(tmp_path / "1d_unbatched")])
    for a, b in zip(results["history"], unbatched["history"]):
        assert a["dev_nll"] == pytest.approx(b["dev_nll"], abs=1e-5) and a["w_rel_change"] == pytest.approx(b["w_rel_change"], abs=1e-5)

    # Step 4 with --reference-rows against a narrow-channel run and against the wide run.
    _cli("--mode", "ridge", "--output-dir", str(tmp_path / "ridge"))
    _cli("--mode", "phase1", "--split", "dev", "--ridge-path", str(tmp_path / "ridge" / "ridge.pt"), "--output-dir", str(tmp_path / "dev"))
    _cli("--mode", "phase1", "--split", "fresh", "--selection", str(tmp_path / "dev" / "selection.json"), "--output-dir", str(tmp_path / "narrow"))
    wide_dir, emb_dir = tmp_path / "fresh_wide", tmp_path / "fresh_emb"
    wide = _cli(
        "--mode", "phase1", "--split", "fresh", "--selection", str(run_dir / "selection_wide.json"),
        "--reference-rows", str(tmp_path / "narrow" / "rows.jsonl"), "--output-dir", str(wide_dir),
        "--report-path", str(wide_dir / "report.md"),
    )  # fmt: skip
    emb = _cli(
        "--mode", "phase1", "--split", "fresh", "--selection", str(run_dir / "selection_emb.json"),
        "--reference-rows", str(wide_dir / "rows.jsonl"), "--output-dir", str(emb_dir),
    )  # fmt: skip
    assert set(wide["arms"]) == set(phase1d.TEST_ARMS_WIDE) and wide["channel"] == "wide"
    assert {f"{a}_minus_{b}" for a, b in phase1d.COMPARISONS_WIDE} <= set(wide["bootstrap"])

    def d_mean(rows_path: Path) -> float:
        rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
        return sum(r["latent_ridge_correct"] - r["latent_ridge_noctx_correct"] for r in rows) / len(rows)

    observed = wide["bootstrap"]["latent_minus_noctx_minus_reference"]["correct"]["delta_mean"]
    assert observed == pytest.approx(d_mean(wide_dir / "rows.jsonl") - d_mean(tmp_path / "narrow" / "rows.jsonl"), abs=1e-9)
    assert "latent_ridge_minus_reference_latent_ridge" in emb["bootstrap"]
    assert emb["selection"]["ctx"]["key"].startswith("emb@-1,") and emb["selection"]["noctx"]["key"] == wide["selection"]["noctx"]["key"]
    assert "oracle_wide" in (wide_dir / "report.md").read_text(encoding="utf-8")


def _reader_setup(index: int = 0) -> tuple[object, object, object, dict]:
    sender, receiver, examples, filler = _wide_setup()
    example = examples[index]
    with torch.no_grad():
        inputs = phase1e.reader_inputs(sender, receiver, example, 10, 8, 20, filler)
    spec = load_config(CONFIG_PATH).raw["comm"]["phase1e"]
    g = torch.Generator().manual_seed(4)
    reader = phase1e.init_reader(spec, 42, 64, 96)
    base = {"W": torch.randn(64, 96, generator=g) * 0.1, "b": torch.randn(96, generator=g) * 0.1}
    return receiver, example, inputs, {**base, **reader}


def test_reader_with_zero_wo_equals_linear_map() -> None:
    receiver, example, inputs, m = _reader_setup()
    q = slice(1, 1 + example.q_len)
    assert torch.equal(m["Wo"], torch.zeros_like(m["Wo"]))
    linear = {"W": m["W"], "b": m["b"]}
    assert torch.equal(phase1.apply_map(inputs.x_ctx, m, inputs.x_p["passage"]), phase1.apply_map(inputs.x_ctx, linear))
    with torch.no_grad():
        a = phase1.inject(receiver, inputs, 20, q, phase1.apply_map(inputs.x_ctx, m, inputs.x_p["passage"]))
        b = phase1.inject(receiver, inputs, 20, q, phase1.apply_map(inputs.x_ctx, linear))
    assert torch.equal(a, b)
    with pytest.raises(ValueError):
        phase1.apply_map(inputs.x_ctx, m)  # a reader map needs x_p


def test_reader_is_permutation_invariant_and_reads_the_passage() -> None:
    _, _, inputs, m = _reader_setup()
    m = {**m, "Wo": torch.randn(m["Wo"].shape, generator=torch.Generator().manual_seed(5))}
    x_p = inputs.x_p["passage"]
    out = phase1.reader_out(inputs.x_ctx, x_p, m)
    perm = torch.randperm(x_p.shape[0], generator=torch.Generator().manual_seed(6))
    assert torch.allclose(phase1.reader_out(inputs.x_ctx, x_p[perm], m), out, atol=1e-5)
    assert not torch.allclose(phase1.reader_out(inputs.x_ctx, inputs.x_p["emb"], m), out, atol=1e-4)
    assert out.shape == (inputs.x_ctx.shape[0], 96)


@pytest.mark.parametrize("wo_zero", [True, False])
def test_reader_batched_matches_per_variant(wo_zero: bool) -> None:
    receiver, example, inputs, base = _reader_setup(1)
    q, answer_ids = slice(1, 1 + example.q_len), [4, 5, 6, 7]
    g = torch.Generator().manual_seed(7)
    pairs = [(inputs.x_ctx, inputs.x_p["passage"]), (inputs.x_ctx, inputs.x_p["emb"]), (inputs.x_noctx, inputs.x_p["filler"])]
    maps = []
    for _ in pairs:
        m = {n: t.clone() for n, t in base.items()}
        if not wo_zero:
            m["Wo"] = torch.randn(m["Wo"].shape, generator=g) * 0.1
        maps.append({n: t.requires_grad_() for n, t in m.items()})
    single, grads = [], []
    for (x, x_p), m in zip(pairs, maps):
        logits = phase1.inject_batch(receiver, inputs, 20, q, phase1.apply_map(x, m, x_p).unsqueeze(0))
        phase1.gold_nll(logits, answer_ids, example.gold_index).sum().backward()
        single.append(logits.detach())
        grads.append({n: t.grad.clone() for n, t in m.items()})
        for t in m.values():
            t.grad = None
    batched = phase1.inject_batch(receiver, inputs, 20, q, torch.stack([phase1.apply_map(x, m, x_p) for (x, x_p), m in zip(pairs, maps)]))
    phase1.gold_nll(batched, answer_ids, example.gold_index).sum().backward()
    for i, m in enumerate(maps):
        assert torch.allclose(batched[i : i + 1].detach(), single[i], atol=1e-5)
        for n, t in m.items():
            assert torch.allclose(t.grad, grads[i][n], atol=1e-5, rtol=1e-4), (i, n)
        assert grads[i]["Wo"].abs().sum() > 0  # Wo learns even from Wo = 0
        for n in ("Wq", "Wk", "Wv"):  # the rest of the reader only once Wo is non-zero
            assert (grads[i][n].abs().sum() > 0) == (not wo_zero), (i, n)


def test_phase1e_end_to_end(tmp_path: Path) -> None:
    _cli("--mode", "ridge", "--output-dir", str(tmp_path / "ridge"))
    _cli("--mode", "phase1", "--split", "dev", "--ridge-path", str(tmp_path / "ridge" / "ridge.pt"), "--output-dir", str(tmp_path / "dev"))
    ridge_nll = {r["key"]: r["nll"] for r in json.loads((tmp_path / "dev" / "selection.json").read_text(encoding="utf-8"))["dev_table"] if "key" in r}
    _cli("--mode", "phase1", "--split", "fresh", "--selection", str(tmp_path / "dev" / "selection.json"), "--output-dir", str(tmp_path / "narrow"))
    run_dir = tmp_path / "1e"
    results = _cli("--mode", "phase1e", "--ridge-path", str(tmp_path / "ridge" / "ridge.pt"), "--output-dir", str(run_dir), "--report-path", str(run_dir / "dev.md"))
    init_keys = load_config(CONFIG_PATH).raw["comm"]["phase1e"]["init_keys"]
    for row in results["history"]:
        assert "reader_share" in row
        if row["examples_seen"] == 0:  # Wo = 0: every variant starts as its ridge map
            assert row["dev_nll"] == pytest.approx(ridge_nll[init_keys[row["arm"]]], abs=1e-4) and row["reader_share"] == 0.0
    assert any(row["reader_share"] > 0 for row in results["history"])
    assert "Reader share" in (run_dir / "dev.md").read_text(encoding="utf-8")

    reader_dir, emb_dir = tmp_path / "fresh_reader", tmp_path / "fresh_reader_emb"
    reader = _cli(
        "--mode", "phase1", "--split", "fresh", "--selection", str(run_dir / "selection_reader.json"),
        "--reference-rows", str(tmp_path / "narrow" / "rows.jsonl"), "--output-dir", str(reader_dir),
    )  # fmt: skip
    emb = _cli(
        "--mode", "phase1", "--split", "fresh", "--selection", str(run_dir / "selection_reader_emb.json"),
        "--reference-rows", str(reader_dir / "rows.jsonl"), "--output-dir", str(emb_dir),
    )  # fmt: skip
    assert set(reader["arms"]) == set(phase1.TEST_ARMS) and reader["channel"] == "narrow"
    assert "latent_minus_noctx_minus_reference" in reader["bootstrap"] and "latent_ridge_minus_reference_latent_ridge" in emb["bootstrap"]
    assert reader["selection"]["noctx"]["key"] == emb["selection"]["noctx"]["key"] and emb["selection"]["ctx"]["key"].startswith("reader_emb@")
    maps = phase1.load_ridge(run_dir / "maps.pt", torch.device("cpu"))["maps"]
    assert all({"Wq", "Wk", "Wv", "Wo"} <= set(m) for m in maps.values())


def test_phase1f_target_is_the_oracle_delta() -> None:
    sender, receiver, examples, filler = _wide_setup()
    example = examples[2]
    q = slice(1, 1 + example.q_len)
    with torch.no_grad():
        states = phase1.forward_example(sender, receiver, example, [10], [20])
        inputs = phase1f.fit_inputs(sender, receiver, example, 10, 8, 20, filler)
        oracle = phase1.inject(receiver, states, 20, q, states.y[20])
        injected = phase1.inject(receiver, inputs, 20, q, inputs.y)
    assert torch.allclose(inputs.y, states.y[20], atol=1e-5)
    assert torch.allclose(injected, oracle, atol=1e-5)


def test_phase1f_regression_overfits_and_grows_the_reader() -> None:
    _, _, inputs, m = _reader_setup()
    sender, receiver, examples, filler = _wide_setup()
    with torch.no_grad():
        inputs = phase1f.fit_inputs(sender, receiver, examples[0], 10, 8, 20, filler)
    params = {n: t.to(inputs.y.device, copy=True).requires_grad_() for n, t in m.items()}
    optimizer = torch.optim.Adam(params.values(), lr=1e-2)
    losses = []
    for step in range(30):
        loss = (phase1.apply_map(inputs.x_ctx, params, inputs.x_p["passage"]) - inputs.y).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        if step == 0:
            assert params["Wo"].grad.abs().sum() > 0 and params["Wq"].grad.abs().sum() == 0  # Wo = 0 blocks Wq at first
        if step == 1:
            assert all(params[n].grad.abs().sum() > 0 for n in ("Wq", "Wk", "Wv", "Wo"))  # Wo != 0 after one step
        optimizer.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < 0.5 * losses[0]


def _config_with(tmp_path: Path, **changes: Any) -> Path:
    """Debug config with `comm` entries replaced (dotted keys)."""

    import yaml

    raw = load_config(CONFIG_PATH).raw
    for dotted, value in changes.items():
        node = raw["comm"]
        *parents, leaf = dotted.split(".")
        for name in parents:
            node = node[name]
        node[leaf] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_phase1f_end_to_end(tmp_path: Path) -> None:
    ridge_path = tmp_path / "ridge" / "ridge.pt"
    _cli("--mode", "ridge", "--output-dir", str(tmp_path / "ridge"))
    fit_dir, task_dir = tmp_path / "fit", tmp_path / "task"
    fit = _cli("--mode", "phase1f_fit", "--ridge-path", str(ridge_path), "--output-dir", str(fit_dir), "--report-path", str(fit_dir / "dev.md"))
    assert len({(r["form"], r["arm"], r["learning_rate"]) for r in fit["history"]}) == 8
    start = {(r["form"], r["arm"], r["learning_rate"]): r for r in fit["history"] if r["examples_seen"] == 0}

    # Stage 1 at 0 examples: linear's dev MSE is the ridge map's, and every reader variant equals its linear twin.
    sender, receiver, tokenizer = phase1._load_pair(load_config(CONFIG_PATH))
    filler = phase1d.filler_token_id(tokenizer, "~")
    ridge = phase1.load_ridge(ridge_path, receiver.model.embed_tokens.weight.device)["maps"]
    dev = build_comm_examples(load_config(CONFIG_PATH), tokenizer, "dev")[0]
    sse, count = 0.0, 0
    with torch.no_grad():
        for example in dev:
            inputs = phase1f.fit_inputs(sender, receiver, example, 10, 8, 20, filler)
            sse += float((phase1.apply_map(inputs.x_ctx, ridge["ctx@10,20,0.001"]) - inputs.y).pow(2).sum())
            count += inputs.y.numel()
    assert start[("linear", "ctx", 0.01)]["dev_mse"] == pytest.approx(sse / count, rel=1e-5)
    for (form, arm, lr), row in start.items():
        twin = start[("linear", arm, 0.01)]
        assert row["dev_mse"] == pytest.approx(twin["dev_mse"], rel=1e-6) and row["dev_nll"] == pytest.approx(twin["dev_nll"], abs=1e-5)
    selection = json.loads((fit_dir / "selection.json").read_text(encoding="utf-8"))
    assert {"linear", "linear_control", "reader", "reader_emb", "reader_control"} <= set(selection)
    assert selection["reader"]["reader_learning_rate"] in (0.01, 0.1) and selection["linear"]["reader_learning_rate"] is None

    # Stage 2 starts where stage 1 ended.
    task = _cli("--mode", "phase1f", "--selection", str(fit_dir / "selection.json"), "--output-dir", str(task_dir), "--report-path", str(task_dir / "dev.md"))
    names = {("linear", "ctx"): "linear", ("linear", "noctx"): "linear_control", ("reader", "ctx"): "reader", ("reader_emb", "ctx"): "reader_emb", ("reader", "noctx"): "reader_control"}
    for row in task["history"]:
        if row["examples_seen"] == 0:
            assert row["dev_nll"] == pytest.approx(selection[names[(row["form"], row["arm"])]]["nll"], abs=1e-4)

    linear_dir, reader_dir = tmp_path / "fresh_linear", tmp_path / "fresh_reader"
    _cli("--mode", "phase1", "--split", "fresh", "--selection", str(task_dir / "selection_linear.json"), "--output-dir", str(linear_dir))
    reader = _cli(
        "--mode", "phase1", "--split", "fresh", "--selection", str(task_dir / "selection_reader.json"),
        "--reference-rows", str(linear_dir / "rows.jsonl"), "--output-dir", str(reader_dir),
    )  # fmt: skip
    emb = _cli(
        "--mode", "phase1", "--split", "fresh", "--selection", str(task_dir / "selection_reader_emb.json"),
        "--reference-rows", str(reader_dir / "rows.jsonl"), "--output-dir", str(tmp_path / "fresh_reader_emb"),
    )  # fmt: skip
    assert "latent_minus_noctx_minus_reference" in reader["bootstrap"] and "latent_ridge_minus_reference_latent_ridge" in emb["bootstrap"]

    # test_rest continues the test walk. The debug test split uses all but two rows of one article, so shrink it
    # here to leave rows of two articles for the shuffled arm's donor.
    config = _config_with(tmp_path, **{"test.sample_count": 3})
    rest = run_comm.main(["--config", str(config), "--mode", "phase1", "--split", "test_rest", "--selection", str(task_dir / "selection_linear.json"), "--output-dir", str(tmp_path / "test_rest")])
    _, _, test_ids = build_comm_examples(load_config(config), tokenizer, "test")
    _, rest_slice, rest_ids = build_comm_examples(load_config(config), tokenizer, "test_rest")
    assert rest["split"] == "test_rest" and rest["example_count"] == len(rest_ids) > 0
    assert not {r["example_id"] for r in test_ids} & {r["example_id"] for r in rest_ids}
    assert rest_slice["continues"] == "test" and rest_slice["skipped_leading_examples"] == 3
