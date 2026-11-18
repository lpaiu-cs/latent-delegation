"""v1.0 Phase 1: affine channel from a sender model to a different receiver model.

Modes (called from `run_comm.py`): `run_ridge` fits the maps on the train split; `run_phase1` selects
(k, j, λ) per arm on dev or confirms a fixed selection on test; `run_phase1b` fine-tunes the selected maps
with the task loss and selects (learning rate, examples seen) on dev; `run_phase1c` does the same for several
channel forms (linear, multi-layer input, residual MLP) at once. Phase 1 runs append one JSON row per
example to `rows.jsonl` and skip ids already present, so a crashed run resumes (phase1b does not resume).
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import json
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch

from src.eval.metrics import greedy_generate
from src.models.backbone_loader import load_backbones
from src.models.hybrid_gemma import GemmaCausalLMRunner, LayerRunState
from src.utils.io import (
    ExperimentConfig,
    ensure_dir,
    export_run_metadata,
    save_config_snapshot,
    save_csv,
    save_json,
    save_text,
)
from src.utils.logging_utils import get_logger
from src.utils.seed import seed_everything
from src.v0_9.aggregate_generalization import paired_bootstrap_delta
from src.v1_0.comm_channel import collect_layer_states, graft_and_finish, last_logits, score_choices
from src.v1_0.comm_data import (
    LETTERS,
    CommExample,
    answer_token_ids,
    build_comm_examples,
    hinted_receiver_ids,
    passage_slot,
    wide_receiver_ids,
)
from src.v1_0.comm_ridge import RidgeAccumulator
from src.v1_0.run_comm import _mean, _q_span, _recovery, donor_index


LOGGER = get_logger(__name__)
MAP_ARMS = ("ctx", "noctx")
TEST_ARMS = (
    "floor",
    "ceiling",
    "sender_alone",
    "oracle",
    "latent_ridge",
    "latent_ridge_noctx",
    "latent_ridge_shuffled",
    "text_answer",
    "text_note",
)
# Tokens the sender emits per arm (text_note is measured per example).
SENDER_TOKENS = {"sender_alone": 1, "text_answer": 1}
COMPARISONS = (
    ("latent_ridge", "floor"),
    ("latent_ridge", "latent_ridge_noctx"),
    ("latent_ridge_shuffled", "floor"),
    ("latent_ridge", "sender_alone"),
    ("latent_ridge", "text_answer"),
    ("latent_ridge", "text_note"),
    ("oracle", "latent_ridge"),
    ("ceiling", "floor"),
)
TIMING_DEFINITIONS = {
    "floor": "receiver forward on the question",
    "ceiling": "receiver forward on passage + question",
    "sender_alone": "sender forward on passage + question",
    "oracle": "injection + receiver layers j+1..L-1 (computing y is not counted)",
    "latent_ridge": "sender forward on passage + question + map + injection/finish (receiver layers 0..j shared with floor)",
    "latent_ridge_noctx": "sender forward on the question + map + injection/finish",
    "latent_ridge_shuffled": "map + injection/finish (donor sender forward not counted)",
    "text_answer": "sender forward on passage + question + receiver forward on hinted question",
    "text_note": "sender greedy note generation (no KV cache) + receiver forward on noted question",
}
T = TypeVar("T")
RMS_EPS = 1e-6  # numerical floor of the MLP map's input RMS normalisation (not a tuned hyperparameter)


def ridge_key(arm: str, k: int, j: int, lam: float) -> str:
    """Key of one fitted map in `ridge.pt`, e.g. `ctx@8,12,0.01`."""

    return f"{arm}@{k},{j},{lam:g}"


@dataclass
class ExampleStates:
    """Per-example sender/receiver states for the ridge channel. Q-span tensors are [m, H]."""

    sender_logits: torch.Tensor
    x_ctx: dict[int, torch.Tensor]
    x_noctx: dict[int, torch.Tensor]
    receiver_state: LayerRunState
    r: dict[int, torch.Tensor]
    floor_logits: torch.Tensor
    ceiling_logits: torch.Tensor
    y: dict[int, torch.Tensor]
    seconds: dict[str, float]


def _device(runner: GemmaCausalLMRunner) -> torch.device:
    return runner.model.embed_tokens.weight.device


def _timed(device: torch.device, fn: Callable[[], T]) -> tuple[T, float]:
    """Run `fn`, returning (result, wall-clock seconds) with CUDA synchronisation around it."""

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return result, time.perf_counter() - start


def oracle_delta(c_span: torch.Tensor, r_full: torch.Tensor, m: int) -> torch.Tensor:
    """y = receiver layer-j Q-span states with the passage [1, m, H] minus those of the question-only run [1, T, H]
    at positions 1..m, float32 [m, H]: what the `oracle` arm injects, the ridge target and the Phase 1f stage-1 target."""

    return c_span[0].float() - r_full[0, 1 : 1 + m].float()


def forward_example(
    sender: GemmaCausalLMRunner,
    receiver: GemmaCausalLMRunner,
    example: CommExample,
    sender_layers: list[int],
    receiver_layers: list[int],
) -> ExampleStates:
    """Four passes: sender on passage+question and on question only, receiver on question only and on both.

    Keeps only the requested layers. `y[j] = c[j] - r[j][1:1+m]` is float32.
    """

    m = example.q_len
    q = slice(1, 1 + m)
    span = _q_span(example)

    def sender_ctx() -> tuple[torch.Tensor, list[torch.Tensor | None]]:
        state, states = collect_layer_states(sender, example.sender_ids, span, sender_layers)
        return last_logits(sender, state.hidden_states), states

    def receiver_run(ids: list[int], positions: slice) -> tuple[LayerRunState, list[torch.Tensor | None], torch.Tensor]:
        state, states = collect_layer_states(receiver, ids, positions, receiver_layers)
        return state, states, last_logits(receiver, state.hidden_states)

    (sender_logits, x_ctx), t_sc = _timed(_device(sender), sender_ctx)
    (_, x_noctx), t_sn = _timed(
        _device(sender), lambda: collect_layer_states(sender, example.receiver_ids, q, sender_layers)
    )
    (r_state, r, floor_logits), t_rq = _timed(_device(receiver), lambda: receiver_run(example.receiver_ids, slice(None)))
    (_, c, ceiling_logits), t_rc = _timed(_device(receiver), lambda: receiver_run(example.sender_ids, span))
    return ExampleStates(
        sender_logits=sender_logits,
        x_ctx={k: x_ctx[k][0] for k in sender_layers},
        x_noctx={k: x_noctx[k][0] for k in sender_layers},
        receiver_state=r_state,
        r={j: r[j] for j in receiver_layers},
        floor_logits=floor_logits,
        ceiling_logits=ceiling_logits,
        y={j: oracle_delta(c[j], r[j], m) for j in receiver_layers},
        seconds={"sender_ctx": t_sc, "sender_noctx": t_sn, "receiver_q": t_rq, "receiver_ctx": t_rc},
    )


def join_layers(parts: list[torch.Tensor]) -> torch.Tensor:
    """Concatenate Q-span states of several sender layers [m, H] along features into a new [m, len·H] tensor.

    Every block after the first is rescaled per position to the first block's RMS (no parameters), so deep layers
    with larger states do not dominate the input. One layer is returned unchanged (as a copy)."""

    def rms(x: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)

    reference = rms(parts[0])
    return torch.cat([parts[0], *((p.float() * (reference / rms(p))).to(p.dtype) for p in parts[1:])], dim=-1)


def _move(obj: Any, device: torch.device, memo: dict[int, Any] | None = None) -> Any:
    """Copy the tensors inside dataclasses / dicts / tuples / lists to `device`; a tensor shared twice stays shared."""

    memo = {} if memo is None else memo
    if id(obj) in memo:
        return memo[id(obj)]
    if isinstance(obj, torch.Tensor):
        moved: Any = obj.to(device)
    elif isinstance(obj, dict):
        moved = {key: _move(value, device, memo) for key, value in obj.items()}
    elif isinstance(obj, (tuple, list)):
        moved = type(obj)(_move(value, device, memo) for value in obj)
    elif dataclasses.is_dataclass(obj):
        moved = dataclasses.replace(obj, **{f.name: _move(getattr(obj, f.name), device, memo) for f in dataclasses.fields(obj)})
    else:
        return obj
    memo[id(obj)] = moved
    return moved


@dataclass
class MapInputs:
    """Lean per-example inputs for training/scoring two maps: Q-span sender states and the receiver up to layer j."""

    x_ctx: torch.Tensor
    x_noctx: torch.Tensor
    receiver_state: LayerRunState
    r: dict[int, torch.Tensor]
    x_emb: torch.Tensor | None = None  # wide channel only: sender input embeddings at the passage slot
    x_p: dict[str, torch.Tensor] | None = None  # reader only: passage-slot states by name
    y: torch.Tensor | None = None  # regression only (Phase 1f stage 1): the `oracle_delta` target [m, H]


def sender_parts(sender: GemmaCausalLMRunner, ids: list[int], positions: slice, layers: int | list[int]) -> list[torch.Tensor]:
    """Sender states [P, H] at `positions` after each of the ascending `layers`, running no layer above the last.

    Layer -1 means the input embeddings (the hidden state before any layer). Returns views of the full-sequence
    states: copy them (e.g. via `join_layers`) before caching. Call under `torch.no_grad()`."""

    layers = [layers] if isinstance(layers, int) else list(layers)
    if layers != sorted(set(layers)) or layers[0] < -1:
        raise ValueError(f"sender layers must be ascending, distinct and >= -1: {layers}")
    tensor = torch.tensor([ids], dtype=torch.long, device=_device(sender))
    state, parts, done = sender.prepare_from_input_ids(tensor), [], -1
    for layer in layers:
        state, done = sender.run_layers(state, done + 1, layer), max(done, layer)
        parts.append(state.hidden_states[0, positions])
    return parts


def run_to(runner: GemmaCausalLMRunner, ids: list[int], layer: int) -> LayerRunState:
    """Run `ids` through layers 0..`layer` only and return the run state (call under `torch.no_grad()`)."""

    tensor = torch.tensor([ids], dtype=torch.long, device=_device(runner))
    return runner.run_layers(runner.prepare_from_input_ids(tensor), 0, layer)


def map_inputs(
    sender: GemmaCausalLMRunner,
    receiver: GemmaCausalLMRunner,
    example: CommExample,
    k_ctx: int | list[int],
    k_noctx: int | list[int],
    j: int,
) -> MapInputs:
    """Sender on passage+question through layer(s) `k_ctx` and on the question through `k_noctx`; receiver on the
    question through layer j. No floor/ceiling passes and no layers above k / j. Call under `torch.no_grad()`.

    A list of ascending sender layers gives their Q-span states joined by `join_layers` [m, len·H]."""

    # join_layers copies, so the cached Q-span does not keep the full-sequence hidden state alive.
    x_ctx = join_layers(sender_parts(sender, example.sender_ids, _q_span(example), k_ctx))
    x_noctx = join_layers(sender_parts(sender, example.receiver_ids, slice(1, 1 + example.q_len), k_noctx))
    state = run_to(receiver, example.receiver_ids, j)
    return MapInputs(x_ctx=x_ctx, x_noctx=x_noctx, receiver_state=state, r={j: state.hidden_states})


def inject_batch(
    receiver: GemmaCausalLMRunner, states: MapInputs, j: int, positions: slice, deltas: torch.Tensor, add: bool = True
) -> torch.Tensor:
    """Batched `inject`: one receiver pass for V messages [V, P, H]; returns last logits [V, vocab].

    `add=True` adds them to the layer-j output at `positions`, `add=False` replaces it (wide channel). Rows do not
    interact, so each row equals (and back-propagates like) a separate single-row call."""

    hidden = states.r[j].expand(deltas.shape[0], -1, -1)
    return graft_and_finish(receiver, states.receiver_state, hidden, j, positions, deltas, add=add)


def inject(
    receiver: GemmaCausalLMRunner, states: ExampleStates | MapInputs, j: int, positions: slice, delta: torch.Tensor
) -> torch.Tensor:
    """Add `delta` [P, H] to the receiver's layer-j output at `positions`, finish the receiver, return last logits.

    Differentiable w.r.t. `delta` when called outside `torch.no_grad()`."""

    return graft_and_finish(receiver, states.receiver_state, states.r[j], j, positions, delta.unsqueeze(0), add=True)


def _rms_normalise(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)


def reader_out(x_q: torch.Tensor, x_p: torch.Tensor, ridge_map: dict[str, torch.Tensor]) -> torch.Tensor:
    """Reader(x_q, x_p) [m, H_out]: one multi-head cross-attention layer from the Q-span states x_q [m, H] to the
    passage states x_p [P, H], in float32, no biases, no positional encoding (permuting x_p leaves it unchanged).

    Inputs are divided by their per-position RMS. `Wq`, `Wk` [heads, H, d_k], `Wv` [heads, H, d_v] give per-head
    queries, keys and values; softmax(q·kᵀ/√d_k) over the P positions; the concatenated heads go through `Wo`."""

    device = ridge_map["Wo"].device
    q_hat, p_hat = (_rms_normalise(x.to(device, torch.float32)) for x in (x_q, x_p))
    q = torch.einsum("md,hdk->hmk", q_hat, ridge_map["Wq"])
    k = torch.einsum("pd,hdk->hpk", p_hat, ridge_map["Wk"])
    v = torch.einsum("pd,hdv->hpv", p_hat, ridge_map["Wv"])
    attention = torch.softmax(q @ k.transpose(1, 2) / q.shape[-1] ** 0.5, dim=-1)  # [heads, m, P]
    return (attention @ v).transpose(0, 1).reshape(x_q.shape[0], -1) @ ridge_map["Wo"]


def apply_map(x: torch.Tensor, ridge_map: dict[str, torch.Tensor], x_p: torch.Tensor | None = None) -> torch.Tensor:
    """delta = x·W + b in float32 on the map's device.

    A map with `W1`, `W2` adds the residual MLP `GELU(x̂·W1)·W2`, x̂ = x divided by its per-position RMS. A map with
    reader weights (`Wq`, `Wk`, `Wv`, `Wo`) adds `reader_out(x, x_p)` and needs the passage states `x_p`."""

    x = x.to(ridge_map["W"].device, torch.float32)
    delta = x @ ridge_map["W"] + ridge_map["b"]
    if "W1" in ridge_map:
        delta = delta + torch.nn.functional.gelu(_rms_normalise(x) @ ridge_map["W1"]) @ ridge_map["W2"]
    if "Wq" in ridge_map:
        if x_p is None:
            raise ValueError("a reader map needs the passage states x_p")
        delta = delta + reader_out(x, x_p, ridge_map)
    return delta


def final_logits(runner: GemmaCausalLMRunner, input_ids: list[int]) -> torch.Tensor:
    """Plain forward of `input_ids`; return last-position logits [1, V]."""

    state, _ = collect_layer_states(runner, input_ids, layers=())
    return last_logits(runner, state.hidden_states)


def generate_note(sender: GemmaCausalLMRunner, tokenizer: Any, prompt_ids: list[int], max_new_tokens: int) -> tuple[str, int]:
    """Greedy-decode a note, stopping at EOS or once a newline / double quote appears.

    Returns (note cut at the first newline or double quote, number of generated tokens).
    """

    ids = torch.tensor([prompt_ids], dtype=torch.long, device=_device(sender))
    start = ids.shape[1]
    text = ""
    for _ in range(max_new_tokens):
        ids = greedy_generate(sender.causal_lm, ids, torch.ones_like(ids), 1)
        if int(ids[0, -1]) == tokenizer.eos_token_id:
            break
        text = tokenizer.decode(ids[0, start:].tolist(), skip_special_tokens=True)
        if "\n" in text or '"' in text:
            break
    note = text.split("\n", 1)[0].split('"', 1)[0].strip()
    return note, ids.shape[1] - start


def _load_pair(config: ExperimentConfig) -> tuple[GemmaCausalLMRunner, GemmaCausalLMRunner, Any]:
    phase1 = config.raw["comm"]["phase1"]
    names = {phase1["sender_model"], phase1["receiver_model"]}
    seed_everything(config.training.seed)
    backbones = load_backbones(config, load_large="large" in names, load_small="small" in names)
    models = {"large": backbones.large_model, "small": backbones.small_model}
    for model in models.values():
        if model is not None:
            model.eval()
    return GemmaCausalLMRunner(models[phase1["sender_model"]]), GemmaCausalLMRunner(models[phase1["receiver_model"]]), backbones.tokenizer


def _log_progress(label: str, count: int, total: int, start: float) -> None:
    if count % 25 == 0 or count == total:
        LOGGER.info("%s %d/%d elapsed %.1fs", label, count, total, time.perf_counter() - start)


def _write_run_files(
    output_dir: Path, args: argparse.Namespace, config: ExperimentConfig, extra: dict[str, Any], slice_definition: dict[str, Any], samples: list[dict[str, Any]]
) -> None:
    save_config_snapshot(output_dir / "config_snapshot.yaml", config)
    export_run_metadata(output_dir / "metadata.json", config, {"config_path": args.config, "max_examples": args.max_examples, **extra})
    save_json(output_dir / "sample_ids.json", {"slice_definition": slice_definition, "samples": samples})


def run_ridge(args: argparse.Namespace, config: ExperimentConfig) -> dict[str, Any]:
    """Fit every (arm, k, j, λ) ridge map on the train split; write `ridge.pt` and `ridge_fit.json`."""

    phase1 = config.raw["comm"]["phase1"]
    sender, receiver, tokenizer = _load_pair(config)
    sender_layers, receiver_layers = list(phase1["sender_layers"]), list(phase1["receiver_layers"])
    examples, slice_definition, samples = build_comm_examples(config, tokenizer, "train")
    if args.max_examples is not None:
        examples, samples = examples[: args.max_examples], samples[: args.max_examples]
    output_dir = ensure_dir(args.output_dir)
    _write_run_files(output_dir, args, config, {"stage": "v1_0_phase1_ridge", "split": "train"}, slice_definition, samples)

    accumulators = {
        (arm, k, j): RidgeAccumulator.zeros(sender.hidden_size, receiver.hidden_size)
        for arm in MAP_ARMS
        for k in sender_layers
        for j in receiver_layers
    }
    start = time.perf_counter()
    with torch.no_grad():
        for count, example in enumerate(examples, 1):
            states = forward_example(sender, receiver, example, sender_layers, receiver_layers)
            for (arm, k, j), accumulator in accumulators.items():
                accumulator.add(states.x_ctx[k] if arm == "ctx" else states.x_noctx[k], states.y[j])
            _log_progress("ridge train", count, len(examples), start)

    maps: dict[str, dict[str, torch.Tensor]] = {}
    fits: list[dict[str, Any]] = []
    for (arm, k, j), accumulator in accumulators.items():
        for lam in phase1["ridge_lambdas"]:
            weight, bias, r2 = accumulator.solve(float(lam))
            key = ridge_key(arm, k, j, lam)
            maps[key] = {"W": weight.float(), "b": bias.float()}
            fits.append({"key": key, "arm": arm, "k": k, "j": j, "lambda": lam, "train_r2": r2})
    token_count = next(iter(accumulators.values())).n
    summary = {
        "sender_model": phase1["sender_model"],
        "receiver_model": phase1["receiver_model"],
        "sender_hidden": sender.hidden_size,
        "receiver_hidden": receiver.hidden_size,
        "sender_layers": sender_layers,
        "receiver_layers": receiver_layers,
        "lambdas": list(phase1["ridge_lambdas"]),
        "example_count": len(examples),
        "token_count": token_count,
    }
    torch.save({"maps": maps, **summary}, output_dir / "ridge.pt")
    save_json(output_dir / "ridge_fit.json", {**summary, "slice_definition": slice_definition, "fits": fits})
    save_csv(output_dir / "ridge_fit.csv", fits)
    return {**summary, "fits": fits}


def load_ridge(path: str | Path, device: torch.device, keys: set[str] | None = None) -> dict[str, Any]:
    """Load `ridge.pt`, keeping only `keys` (default: all maps) and moving them to `device`."""

    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["maps"] = {
        key: {name: t.to(device) for name, t in m.items()}
        for key, m in payload["maps"].items()
        if keys is None or key in keys
    }
    return payload


def _put(row: dict[str, Any], arm: str, score: tuple[bool, float]) -> None:
    row[f"{arm}_correct"] = int(score[0])
    row[f"{arm}_nll"] = score[1]


def _read_rows(rows_path: Path, read_only: bool = False) -> dict[str, dict[str, Any]]:
    """Read finished rows; drop (and rewrite away) an unparsable line left by a crash mid-write.

    With `read_only` (another run's results) the file is never written: a missing file or bad line is an error."""

    if read_only and not rows_path.exists():
        raise SystemExit(f"{rows_path} does not exist.")
    if not rows_path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    lines = rows_path.read_text(encoding="utf-8").splitlines()
    bad = False
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if read_only:
                raise SystemExit(f"{rows_path} has an unparsable line; refusing to use it as a reference.")
            bad = True
            continue
        rows[row["example_id"]] = row
    if bad:
        rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows.values()), encoding="utf-8")
    return rows


def _check_signature(output_dir: Path, signature: dict[str, Any]) -> None:
    """Refuse to resume into rows produced with different settings."""

    signature = json.loads(json.dumps(signature))
    path = output_dir / "run_signature.json"
    if (output_dir / "rows.jsonl").exists() and path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != signature:
            raise SystemExit(f"{output_dir} holds rows from a run with different settings; use a new --output-dir.")
    save_json(path, signature)


def _score_rows(
    args: argparse.Namespace,
    config: ExperimentConfig,
    examples: list[CommExample],
    row_fn: Callable[[int], dict[str, Any]],
    signature: dict[str, Any],
    run_extra: dict[str, Any],
    slice_definition: dict[str, Any],
    samples: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Score `row_fn(index)` for the first `--max-examples` examples into `rows.jsonl`, resuming finished ids.

    Refuses to resume rows written under a different `signature`; also writes the run files and `per_example.csv`."""

    output_dir = ensure_dir(args.output_dir)
    indices = list(range(len(examples)))[: args.max_examples]
    _check_signature(output_dir, signature)
    _write_run_files(output_dir, args, config, run_extra, slice_definition, samples[: args.max_examples])
    rows_path = output_dir / "rows.jsonl"
    done = _read_rows(rows_path)
    todo = [i for i in indices if examples[i].example_id not in done]
    label = f"{run_extra['stage']} {run_extra['split']}"
    LOGGER.info("%s: %d done, %d to run", label, len(indices) - len(todo), len(todo))
    start = time.perf_counter()
    with torch.no_grad(), rows_path.open("a", encoding="utf-8") as handle:
        for count, index in enumerate(todo, 1):
            row = row_fn(index)
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            done[row["example_id"]] = row
            _log_progress(label, count, len(todo), start)
    rows = [done[examples[i].example_id] for i in indices]
    save_csv(output_dir / "per_example.csv", rows)
    return rows


def _summarize(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    accuracy, nll = _mean(rows, f"{arm}_correct"), _mean(rows, f"{arm}_nll")
    return {
        "n": len(rows),
        "accuracy": accuracy,
        "nll": nll,
        "recovery_acc": _recovery(_mean(rows, "floor_correct"), accuracy, _mean(rows, "ceiling_correct")),
        "recovery_nll": _recovery(_mean(rows, "floor_nll"), nll, _mean(rows, "ceiling_nll")),
    }


def _dev_row(
    sender: GemmaCausalLMRunner,
    receiver: GemmaCausalLMRunner,
    example: CommExample,
    ridge: dict[str, Any],
    answer_ids: list[int],
) -> dict[str, Any]:
    states = forward_example(sender, receiver, example, ridge["sender_layers"], ridge["receiver_layers"])
    q = slice(1, 1 + example.q_len)
    gold = example.gold_index
    row: dict[str, Any] = {"example_id": example.example_id, "article_id": example.article_id, "gold_index": gold}
    _put(row, "floor", score_choices(states.floor_logits, answer_ids, gold))
    _put(row, "ceiling", score_choices(states.ceiling_logits, answer_ids, gold))
    _put(row, "sender_alone", score_choices(states.sender_logits, answer_ids, gold))
    for j in ridge["receiver_layers"]:
        _put(row, f"oracle@{j}", score_choices(inject(receiver, states, j, q, states.y[j]), answer_ids, gold))
    for arm in MAP_ARMS:
        x = states.x_ctx if arm == "ctx" else states.x_noctx
        for k in ridge["sender_layers"]:
            for j in ridge["receiver_layers"]:
                for lam in ridge["lambdas"]:
                    key = ridge_key(arm, k, j, lam)
                    logits = inject(receiver, states, j, q, apply_map(x[k], ridge["maps"][key]))
                    _put(row, f"ridge_{key}", score_choices(logits, answer_ids, gold))
    return row


def _test_row(
    sender: GemmaCausalLMRunner,
    receiver: GemmaCausalLMRunner,
    tokenizer: Any,
    examples: list[CommExample],
    index: int,
    selection: dict[str, Any],
    ridge: dict[str, Any],
    answer_ids: list[int],
    phase1: dict[str, Any],
    donor_cache: dict[int, tuple[torch.Tensor, torch.Tensor | None]],
) -> dict[str, Any]:
    example = examples[index]
    sel_ctx, sel_noctx = selection["ctx"], selection["noctx"]
    jc, jn = sel_ctx["j"], sel_noctx["j"]
    # A map reads its sender layers concatenated in this order (one layer unless the map is multi-layer).
    layers_c, layers_n = (sel.get("sender_layers", [sel["k"]]) for sel in (sel_ctx, sel_noctx))
    map_ctx, map_noctx = ridge["maps"][sel_ctx["key"]], ridge["maps"][sel_noctx["key"]]
    states = forward_example(sender, receiver, example, sorted({*layers_c, *layers_n}), sorted({jc, jn}))
    x_ctx = join_layers([states.x_ctx[k] for k in layers_c])
    x_noctx = join_layers([states.x_noctx[k] for k in layers_n])
    # Reader maps (Phase 1e) also attend over passage-slot states: ctx over the real passage, noctx over fillers.
    rdev, sdev = _device(receiver), _device(sender)
    xp_ctx, t_pc = (
        _timed(sdev, lambda: sender_parts(sender, example.sender_ids, passage_slot(example), sel_ctx["passage_layer"])[0])
        if "passage_layer" in sel_ctx
        else (None, 0.0)
    )
    xp_noctx, t_pn = (
        _timed(
            sdev,
            lambda: sender_parts(
                sender, wide_receiver_ids(example, selection["filler_id"]), passage_slot(example), sel_noctx["passage_layer"]
            )[0],
        )
        if "passage_layer" in sel_noctx
        else (None, 0.0)
    )
    m = example.q_len
    q = slice(1, 1 + m)
    gold = example.gold_index
    donor = donor_index(examples, index)
    row: dict[str, Any] = {
        "example_id": example.example_id,
        "article_id": example.article_id,
        "gold_index": gold,
        "donor_id": examples[donor].example_id,
    }
    t = states.seconds
    seconds = {"floor": t["receiver_q"], "ceiling": t["receiver_ctx"], "sender_alone": t["sender_ctx"]}
    logits = {"floor": states.floor_logits, "ceiling": states.ceiling_logits, "sender_alone": states.sender_logits}

    logits["oracle"], seconds["oracle"] = _timed(rdev, lambda: inject(receiver, states, jc, q, states.y[jc]))
    logits["latent_ridge"], dt = _timed(rdev, lambda: inject(receiver, states, jc, q, apply_map(x_ctx, map_ctx, xp_ctx)))
    seconds["latent_ridge"] = t["sender_ctx"] + t_pc + dt
    logits["latent_ridge_noctx"], dt = _timed(
        rdev, lambda: inject(receiver, states, jn, q, apply_map(x_noctx, map_noctx, xp_noctx))
    )
    seconds["latent_ridge_noctx"] = t["sender_noctx"] + t_pn + dt

    if donor in donor_cache:
        donor_x, donor_xp = donor_cache[donor]
    else:
        donor_example = examples[donor]
        donor_states = collect_layer_states(sender, donor_example.sender_ids, _q_span(donor_example), layers_c)[1]
        donor_x = join_layers([donor_states[k][0] for k in layers_c])
        donor_xp = (
            sender_parts(sender, donor_example.sender_ids, passage_slot(donor_example), sel_ctx["passage_layer"])[0]
            if xp_ctx is not None
            else None
        )
    donor_cache.clear()
    donor_cache[index] = (x_ctx, xp_ctx)
    n = min(m, donor_x.shape[0])
    logits["latent_ridge_shuffled"], seconds["latent_ridge_shuffled"] = _timed(
        rdev, lambda: inject(receiver, states, jc, slice(1 + m - n, 1 + m), apply_map(donor_x[-n:], map_ctx, donor_xp))
    )

    letter = LETTERS[int(states.sender_logits[0, answer_ids].argmax())]
    row["sender_answer"] = letter
    hint_ids = hinted_receiver_ids(tokenizer, example, f"Another reader who saw the passage answered: {letter}\n\n")
    logits["text_answer"], dt = _timed(rdev, lambda: final_logits(receiver, hint_ids))
    seconds["text_answer"] = t["sender_ctx"] + dt

    if index < phase1["text_note_examples"]:
        (note, note_tokens), t_gen = _timed(
            sdev, lambda: generate_note(sender, tokenizer, example.note_ids, phase1["note_max_new_tokens"])
        )
        note_ids = hinted_receiver_ids(tokenizer, example, f"Note from a reader of the passage: {note}\n\n")
        logits["text_note"], dt = _timed(rdev, lambda: final_logits(receiver, note_ids))
        seconds["text_note"] = t_gen + dt
        row["text_note_text"] = note
        row["text_note_tokens"] = note_tokens

    for arm, arm_logits in logits.items():
        _put(row, arm, score_choices(arm_logits, answer_ids, gold))
        row[f"{arm}_seconds"] = seconds[arm]
    return row


def _select(summary_rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    """Lowest dev NLL; ties -> higher accuracy -> smaller k, j, λ."""

    candidates = [row for row in summary_rows if row.get("map_arm") == arm]
    best = min(candidates, key=lambda r: (r["nll"], -r["accuracy"], r["k"], r["j"], r["lambda"]))
    return {name: best[name] for name in ("key", "k", "j", "lambda", "accuracy", "nll", "recovery_acc", "recovery_nll")}


def _dev_report(results: dict[str, Any]) -> str:
    lines = [f"# v1.0 Phase 1a dev ({results['example_count']} examples)", "", "| arm | acc | NLL | R_acc |", "|---|---|---|---|"]
    for arm, metrics in results["arms"].items():
        r_acc = metrics["recovery_acc"]
        lines.append(f"| {arm} | {metrics['accuracy']:.3f} | {metrics['nll']:.3f} | {'n/a' if r_acc is None else f'{r_acc:.3f}'} |")
    lines += ["", f"- selection ctx: {results['selection']['ctx']['key']}", f"- selection noctx: {results['selection']['noctx']['key']}"]
    return "\n".join(lines) + "\n"


def _test_report(results: dict[str, Any]) -> str:
    lines = [
        f"# v1.0 latent channel, {results['split']} split ({results['example_count']} examples)",
        "",
        "| arm | n | acc | NLL | R_acc | sender tokens | median s |",
        "|---|---|---|---|---|---|---|",
    ]
    sel = results["selection"]
    lines[1:1] = ["", f"Maps evaluated: `{results['ridge_path']}` (ctx `{sel['ctx']['key']}`, noctx `{sel['noctx']['key']}`)"]
    for arm, m in results["arms"].items():
        if m["n"] == 0:
            continue
        r_acc = m["recovery_acc"]
        lines.append(
            f"| {arm} | {m['n']} | {m['accuracy']:.3f} | {m['nll']:.3f} | {'n/a' if r_acc is None else f'{r_acc:.3f}'} "
            f"| {m['mean_sender_generated_tokens']:.2f} | {m['median_seconds']:.4f} |"
        )
    lines += ["", "## Paired bootstrap (correct)", ""]
    for name, boot in results["bootstrap"].items():
        c = boot["correct"]
        lines.append(f"- {name} (n={boot['n']}): {c['delta_mean']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}]")
    lines += ["", "## Criteria (reported, not enforced)", ""]
    lines += [f"- {name}: {value}" for name, value in results["criteria"].items()]
    lines += ["", f"Timings: {results['timing_note']}"]
    return "\n".join(lines) + "\n"


def run_phase1(args: argparse.Namespace, config: ExperimentConfig) -> dict[str, Any]:
    """Dev: score oracle + every ridge map and select per arm. Test/fresh: score all arms at a given selection."""

    if args.split is None:
        raise SystemExit("--mode phase1 requires --split dev|test|fresh.")
    if args.reference_rows and args.split == "dev":
        raise SystemExit("--reference-rows is only for --split test|fresh.")
    # Read before any model work so a bad reference fails fast.
    reference = _read_rows(Path(args.reference_rows), read_only=True) if args.reference_rows else None
    selection: dict[str, Any] | None = None
    if args.split != "dev":
        if args.selection is None:
            raise SystemExit(f"--split {args.split} requires --selection (only dev selects anything).")
        selection = json.loads(Path(args.selection).read_text(encoding="utf-8"))
        ridge_path = Path(args.ridge_path or selection["ridge_path"])
    else:
        if args.ridge_path is None:
            raise SystemExit("--split dev requires --ridge-path.")
        ridge_path = Path(args.ridge_path)

    phase1 = config.raw["comm"]["phase1"]
    sender, receiver, tokenizer = _load_pair(config)
    ridge = load_ridge(ridge_path, _device(receiver), None if selection is None else {selection[arm]["key"] for arm in MAP_ARMS})
    examples, slice_definition, samples = build_comm_examples(config, tokenizer, args.split)
    # Donors and the text_note subset are defined on the full split so capped and resumed runs agree.
    answer_ids = answer_token_ids(tokenizer)

    output_dir = ensure_dir(args.output_dir)
    stat = ridge_path.stat()
    selection_keys = None if selection is None else {arm: selection[arm]["key"] for arm in MAP_ARMS}
    wide = selection is not None and selection.get("channel") == "wide"
    donor_cache: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}
    if selection is None:
        row_fn: Callable[[int], dict[str, Any]] = lambda i: _dev_row(sender, receiver, examples[i], ridge, answer_ids)
    elif wide:
        from src.v1_0.phase1d import COMPARISONS_WIDE, TEST_ARMS_WIDE, TIMING_DEFINITIONS_WIDE, filler_token_id, wide_test_row

        filler_id = filler_token_id(tokenizer, config.raw["comm"]["phase1d"]["filler_text"])
        row_fn = lambda i: wide_test_row(sender, receiver, examples[i], selection, ridge, answer_ids, filler_id)
    else:
        row_fn = lambda i: _test_row(sender, receiver, tokenizer, examples, i, selection, ridge, answer_ids, phase1, donor_cache)
    rows = _score_rows(
        args,
        config,
        examples,
        row_fn,
        {
            "split": args.split,
            "ridge": {"path": str(ridge_path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns},
            "selection": selection_keys,
            "config": config.raw,
        },
        {"stage": f"v1_0_phase1_{args.split}", "split": args.split, "ridge_path": str(ridge_path), "selection": selection_keys},
        slice_definition,
        samples,
    )

    if selection is None:
        arm_names = ["floor", "ceiling", "sender_alone"] + [f"oracle@{j}" for j in ridge["receiver_layers"]]
        summary_rows = [{"arm": arm, **_summarize(rows, arm)} for arm in arm_names]
        for arm in MAP_ARMS:
            for k in ridge["sender_layers"]:
                for j in ridge["receiver_layers"]:
                    for lam in ridge["lambdas"]:
                        key = ridge_key(arm, k, j, lam)
                        summary_rows.append(
                            {"arm": f"ridge_{key}", "map_arm": arm, "key": key, "k": k, "j": j, "lambda": lam, **_summarize(rows, f"ridge_{key}")}
                        )
        chosen = {arm: _select(summary_rows, arm) for arm in MAP_ARMS}
        save_json(
            output_dir / "selection.json",
            {
                "ridge_path": str(ridge_path),
                "rule": "per arm: lowest mean dev gold NLL; ties -> higher accuracy -> smaller k, j, lambda",
                "example_count": len(rows),
                **chosen,
                "dev_table": summary_rows,
            },
        )
        results = {
            "mode": "phase1",
            "split": "dev",
            "example_count": len(rows),
            "slice_definition": slice_definition,
            "ridge_path": str(ridge_path),
            "arms": {row["arm"]: {k: v for k, v in row.items() if k != "arm"} for row in summary_rows},
            "selection": chosen,
        }
        report = _dev_report(results)
    else:
        note_rows = [row for row in rows if "text_note_correct" in row]
        arms: dict[str, Any] = {}
        for arm in TEST_ARMS_WIDE if wide else TEST_ARMS:
            arm_rows = note_rows if arm == "text_note" else rows
            metrics = _summarize(arm_rows, arm)
            if arm_rows:
                metrics["mean_sender_generated_tokens"] = (
                    _mean(arm_rows, "text_note_tokens") if arm == "text_note" else float(SENDER_TOKENS.get(arm, 0))
                )
                metrics["median_seconds"] = statistics.median(float(row[f"{arm}_seconds"]) for row in arm_rows)
            arms[arm] = metrics
        summary_rows = [{"arm": arm, **metrics} for arm, metrics in arms.items()]
        bootstrap: dict[str, Any] = {}
        for a, b in COMPARISONS_WIDE if wide else COMPARISONS:
            subset = note_rows if "text_note" in (a, b) else rows
            bootstrap[f"{a}_minus_{b}"] = {
                "n": len(subset),
                **{
                    metric: paired_bootstrap_delta(
                        [float(row[f"{a}_{metric}"]) for row in subset],
                        [float(row[f"{b}_{metric}"]) for row in subset],
                        num_samples=phase1["bootstrap_samples"],
                        seed=phase1["bootstrap_seed"],
                    )
                    for metric in ("correct", "nll")
                },
            }
        if reference is not None:
            missing = [row["example_id"] for row in rows if row["example_id"] not in reference]
            if missing:
                raise SystemExit(f"--reference-rows lacks {len(missing)} example ids of this run, e.g. {missing[:3]}.")
            ref_rows = [reference[row["example_id"]] for row in rows]
            # name -> arms whose per-row value is compared (the second, if any, is subtracted first: diff-in-diff).
            terms = {
                "latent_ridge_minus_reference_latent_ridge": ("latent_ridge", None),
                "latent_ridge_noctx_minus_reference_latent_ridge_noctx": ("latent_ridge_noctx", None),
                "latent_minus_noctx_minus_reference": ("latent_ridge", "latent_ridge_noctx"),
            }
            for name, (plus, minus) in terms.items():

                def value(row: dict[str, Any], metric: str, plus: str = plus, minus: str | None = minus) -> float:
                    return float(row[f"{plus}_{metric}"]) - (float(row[f"{minus}_{metric}"]) if minus else 0.0)

                bootstrap[name] = {
                    "n": len(rows),
                    "reference_rows": str(args.reference_rows),
                    **{
                        metric: paired_bootstrap_delta(
                            [value(row, metric) for row in rows],
                            [value(row, metric) for row in ref_rows],
                            num_samples=phase1["bootstrap_samples"],
                            seed=phase1["bootstrap_seed"],
                        )
                        for metric in ("correct", "nll")
                    },
                }
        criteria = {
            "latent_ridge_minus_floor_ci_above_zero": bootstrap["latent_ridge_minus_floor"]["correct"]["ci_low"] > 0.0,
            "latent_ridge_minus_noctx_ci_above_zero": bootstrap["latent_ridge_minus_latent_ridge_noctx"]["correct"]["ci_low"] > 0.0,
        }
        if not wide:
            criteria["shuffled_minus_floor_ci_not_above_zero"] = not bootstrap["latent_ridge_shuffled_minus_floor"]["correct"]["ci_low"] > 0.0
        results = {
            "mode": "phase1",
            "split": args.split,
            "example_count": len(rows),
            "text_note_example_count": len(note_rows),
            "slice_definition": slice_definition,
            "ridge_path": str(ridge_path),
            "selection": {
                arm: {name: selection[arm].get(name) for name in ("key", "k", "j", "lambda", "form", "sender_layers")}
                for arm in MAP_ARMS
            },
            "channel": "wide" if wide else "narrow",
            "oracle_layer": selection["ctx"]["j"],
            "arms": arms,
            "bootstrap": bootstrap,
            "criteria": criteria,
            "timing_note": "median wall-clock seconds per example for each arm's own extra work, measured under whatever "
            "GPU load existed during the run (device: " + str(_device(receiver)) + ")",
            "timing_definitions": TIMING_DEFINITIONS_WIDE if wide else TIMING_DEFINITIONS,
        }
        report = _test_report(results)

    save_json(output_dir / "results.json", results)
    save_csv(output_dir / "summary.csv", summary_rows)
    if args.report_path:
        ensure_dir(Path(args.report_path).parent)
        save_text(args.report_path, report)
    return results


FINETUNE_RULE = (
    "per (form, arm): lowest mean dev gold NLL over (learning_rate, examples_seen), examples_seen=0 being the init; "
    "ties -> fewer examples_seen -> smaller learning_rate"
)


def gold_nll(logits: torch.Tensor, answer_ids: list[int], gold_index: int) -> torch.Tensor:
    """Differentiable twin of `score_choices`: per-row gold NLL [B] over the answer tokens of [B, vocab] logits, float32."""

    return -torch.log_softmax(logits[:, answer_ids].float(), dim=-1)[:, gold_index]


def _finetune_report(title: str, results: dict[str, Any], chosen: list[dict[str, Any]]) -> str:
    lines = [
        f"# {title} ({results['train_example_count']} train, {results['dev_example_count']} dev examples)",
        "",
        "| examples seen | form | arm | lr | dev acc | dev NLL | train loss | ‖W−W0‖/‖W0‖ | dev MSE | dev R² |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in results["history"]:
        train = row.get("train_nll", row.get("train_mse"))
        mse, r2 = row.get("dev_mse"), row.get("dev_r2")
        lines.append(
            f"| {row['examples_seen']} | {row['form']} | {row['arm']} | {row['learning_rate']:g} | {row['dev_accuracy']:.3f} "
            f"| {row['dev_nll']:.4f} | {'n/a' if train is None else f'{train:.4f}'} | {row['w_rel_change']:.4f} "
            f"| {'n/a' if mse is None else f'{mse:.5f}'} | {'n/a' if r2 is None else f'{r2:.4f}'} |"
        )
    shares = [row for row in results["history"] if "reader_share" in row]
    if shares:
        lines += ["", "Reader share (median over dev Q-span positions of |Reader| / |x·W + b|):", ""]
        lines += [f"- {r['examples_seen']} {r['form']} {r['arm']}: {r['reader_share']:.4f}" for r in shares]
    lines += ["", f"Rule: {results.get('rule', FINETUNE_RULE)}.", ""]
    for s in chosen:
        lines.append(
            f"- {s['form']} {s['arm']}: `{s['key']}` from `{s['init_key']}` (lr {s['learning_rate']:g}, "
            f"{s['examples_seen']} examples), dev acc {s['accuracy']:.3f}, NLL {s['nll']:.4f}"
        )
    return "\n".join(lines) + "\n"


def _vram(device: torch.device) -> dict[str, float]:
    """This process's peak allocated/reserved and the device's free memory in GB; empty off CUDA."""

    if device.type != "cuda":
        return {}
    gb = 1024**3
    return {
        "max_allocated_gb": torch.cuda.max_memory_allocated(device) / gb,
        "max_reserved_gb": torch.cuda.max_memory_reserved(device) / gb,
        "free_gb": torch.cuda.mem_get_info(device)[0] / gb,
    }


def _save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Write `payload` to a temporary file and rename it over `path`, so a crash never leaves a torn checkpoint."""

    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _finetune(
    args: argparse.Namespace,
    config: ExperimentConfig,
    spec: dict[str, Any],
    stage: str,
    models: tuple[GemmaCausalLMRunner, GemmaCausalLMRunner, Any],
    prefix: Callable[[CommExample], MapInputs],
    select_x: Callable[[MapInputs, str, str], torch.Tensor],
    positions: Callable[[CommExample], slice],
    add: bool,
    j: int,
    inits: dict[tuple[str, str], dict[str, torch.Tensor]],
    learning_rates: dict[str, list[float]],
    run_extra: dict[str, Any],
    param_learning_rates: dict[str, float] | None = None,
    regression: bool = False,
) -> dict[str, Any]:
    """Train every (form, arm, learning rate) variant from `inits[(form, arm)]` in one pass over the train split.

    Objective: the receiver's gold answer NLL (default; selection by dev NLL), or with `regression` the mean squared
    error between the message and `inputs.y` (no receiver pass in training; selection by dev MSE, and dev MSE / R²
    are logged next to the injected dev accuracy and NLL).

    The channel is given by `prefix(example)` (no-grad sender/receiver states up to layer j), `select_x(inputs,
    form, arm)` (the map input of a variant, or `(x, x_p)` for a reader map) and `positions(example)` (where the message is added, or with
    `add=False` replaced, in the receiver's layer-j output). All variants see the same examples in the same order,
    in one batched receiver pass per example (or one pass per variant with `spec["batch_variants"]` false; same
    maths, lower peak memory). A variant uses the learning rates `learning_rates[form]`; `param_learning_rates`
    overrides it for named map tensors (e.g. the reader's). Reader variants also log `reader_share`. Evaluates on dev at 0 examples, every `eval_every_examples` and at the end; keeps a CPU
    copy of the best point per (form, arm). After every evaluation the full state goes to `checkpoint.pt`; rerunning
    the same command resumes from it, and a checkpoint from different settings is an error.
    """

    sender, receiver, tokenizer = models
    device, cpu = _device(receiver), torch.device("cpu")
    accum, eval_every = int(spec["grad_accum_examples"]), int(spec["eval_every_examples"])
    train, train_slice, train_samples = build_comm_examples(config, tokenizer, "train", spec["train_examples"])
    dev, dev_slice, _ = build_comm_examples(config, tokenizer, "dev")
    train, train_samples, dev = train[: args.max_examples], train_samples[: args.max_examples], dev[: args.max_examples]
    if "order_seed" in spec:
        order = np.random.default_rng(spec["order_seed"]).permutation(len(train))
        train = [train[i] for i in order]
        train_samples = [train_samples[i] for i in order]
    answer_ids = answer_token_ids(tokenizer)
    output_dir = ensure_dir(args.output_dir)
    _write_run_files(
        output_dir,
        args,
        config,
        {"stage": stage, "split": "train", "dev_slice_definition": dev_slice, "dev_example_ids": [e.example_id for e in dev], **run_extra},
        train_slice,
        train_samples,
    )

    variants = [(form, arm, lr) for form, arm in inits for lr in learning_rates[form]]
    params = {
        (form, arm, lr): {
            name: torch.nn.Parameter(t.detach().to(device, torch.float32, copy=True)) for name, t in inits[(form, arm)].items()
        }
        for form, arm, lr in variants
    }
    w0 = {v: inits[v]["W"].detach().to(cpu, torch.float32) for v in inits}  # inits stay on the CPU
    overrides = param_learning_rates or {}
    optimizers = {
        v: torch.optim.Adam(
            [{"params": [t], "lr": overrides.get(n, v[2])} for n, t in params[v].items()] if overrides else params[v].values(),
            lr=v[2],
        )
        for v in variants
    }
    train_losses: dict[tuple[str, str, float], list[float]] = {v: [] for v in variants}
    history: list[dict[str, Any]] = []
    best: dict[tuple[str, str], dict[str, Any]] = {}

    checkpoint_path = output_dir / "checkpoint.pt"
    signature = json.loads(
        json.dumps(
            {
                "stage": stage,
                "config": config.raw,
                "run_extra": run_extra,
                "variants": variants,
                "add": add,
                "j": j,
                "train_ids": [e.example_id for e in train],
                "dev_ids": [e.example_id for e in dev],
            }
        )
    )
    done = 0
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=cpu, weights_only=True)
        if checkpoint["signature"] != signature:
            raise SystemExit(f"{checkpoint_path} is from a run with different settings; use a new --output-dir.")
        done, history, best = checkpoint["seen"], checkpoint["history"], checkpoint["best"]
        for v in variants:
            for name, t in params[v].items():
                t.data.copy_(checkpoint["params"][v][name])
                grad = checkpoint["grads"][v].get(name)
                t.grad = None if grad is None else grad.to(device)
            optimizers[v].load_state_dict(checkpoint["optimizers"][v])
        LOGGER.info("%s resuming from %s at %d examples seen", stage, checkpoint_path, done)

    start = time.perf_counter()
    with torch.no_grad():
        dev_inputs = []  # kept on the CPU, moved to the device one example at a time
        for count, example in enumerate(dev, 1):
            dev_inputs.append(_move(prefix(example), cpu))
            _log_progress(f"{stage} dev prefix", count, len(dev), start)

    chunks = [list(range(len(variants)))] if spec.get("batch_variants", True) else [[i] for i in range(len(variants))]

    def map_input(inputs: MapInputs, i: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = select_x(inputs, *variants[i][:2])
        return x if isinstance(x, tuple) else (x, None)

    def chunk_logits(inputs: MapInputs, example: CommExample, chunk: list[int]) -> torch.Tensor:
        """One receiver pass for the variants `chunk`; row r is `variants[chunk[r]]`."""

        messages = torch.stack([apply_map(map_input(inputs, i)[0], params[variants[i]], map_input(inputs, i)[1]) for i in chunk])
        return inject_batch(receiver, inputs, j, positions(example), messages, add=add)

    def regression_losses(inputs: MapInputs) -> torch.Tensor:
        """Per-variant mean squared error between the message and `inputs.y` (float32, over positions and dims)."""

        y = inputs.y.to(device, torch.float32)
        losses = []
        for i in range(len(variants)):
            x, x_p = map_input(inputs, i)
            losses.append((apply_map(x, params[variants[i]], x_p) - y).pow(2).mean())
        return torch.stack(losses)

    def evaluate(seen: int) -> None:
        with torch.no_grad():
            dev_scores = []
            # regression: pooled SSE over all dev positions and dims; SST around the per-dimension dev mean of y
            sse = torch.zeros(len(variants), dtype=torch.float64)
            if regression:
                ys = torch.cat([inputs.y.double() for inputs in dev_inputs])
                sst, count = float((ys - ys.mean(dim=0)).pow(2).sum()), ys.numel()
            # |Reader output| / |x·W + b| per dev position, for reader variants
            shares: dict[int, list[torch.Tensor]] = {i: [] for i, v in enumerate(variants) if "Wq" in params[v]}
            for ex, inputs in zip(dev, dev_inputs):
                on_device = _move(inputs, device)
                logits = torch.cat([chunk_logits(on_device, ex, chunk) for chunk in chunks])
                dev_scores.append([score_choices(logits[i : i + 1], answer_ids, ex.gold_index) for i in range(len(variants))])
                if regression:
                    sse += regression_losses(on_device).double().cpu() * on_device.y.numel()
                for i, ratios in shares.items():
                    x, x_p = map_input(on_device, i)
                    p = params[variants[i]]
                    base = apply_map(x, {"W": p["W"], "b": p["b"]})
                    ratios.append((reader_out(x, x_p, p).norm(dim=-1) / base.norm(dim=-1)).cpu())
            for i, (form, arm, lr) in enumerate(variants):
                p = params[(form, arm, lr)]
                scores = [row[i] for row in dev_scores]
                accuracy = sum(c for c, _ in scores) / max(1, len(scores))
                nll = sum(n for _, n in scores) / max(1, len(scores))
                losses = train_losses[(form, arm, lr)]
                history.append(
                    {
                        "examples_seen": seen,
                        "form": form,
                        "arm": arm,
                        "learning_rate": lr,
                        "dev_accuracy": accuracy,
                        "dev_nll": nll,
                        ("train_mse" if regression else "train_nll"): sum(losses) / len(losses) if losses else None,
                        **({"dev_mse": float(sse[i]) / count, "dev_r2": 1.0 - float(sse[i]) / sst} if regression else {}),
                        "w_rel_change": float((p["W"].detach().cpu() - w0[(form, arm)]).norm() / w0[(form, arm)].norm()),
                        **({"reader_share": float(torch.cat(shares[i]).median())} if i in shares else {}),
                    }
                )
                losses.clear()
                rank = ((float(sse[i]) / count) if regression else nll, seen, lr)
                if (form, arm) not in best or rank < best[(form, arm)]["rank"]:
                    best[(form, arm)] = {
                        "rank": rank,
                        "accuracy": accuracy,
                        "nll": nll,
                        **({"dev_mse": float(sse[i]) / count, "dev_r2": 1.0 - float(sse[i]) / sst} if regression else {}),
                        "map": {n: t.detach().cpu().clone() for n, t in p.items()},
                    }
        _save_checkpoint(
            checkpoint_path,
            {
                "signature": signature,
                "seen": seen,
                "history": history,
                "best": best,
                "params": {v: {n: t.detach().cpu() for n, t in params[v].items()} for v in variants},
                "grads": {v: {n: t.grad.cpu() for n, t in params[v].items() if t.grad is not None} for v in variants},
                "optimizers": {v: optimizers[v].state_dict() for v in variants},
            },
        )
        LOGGER.info(
            "%s eval @%d elapsed %.1fs dev NLL %s %s",
            stage,
            seen,
            time.perf_counter() - start,
            " ".join(
                f"{r['form']}/{r['arm']}/{r['learning_rate']:g}={r['dev_nll']:.4f}"
                + (f" (reader_share {r['reader_share']:.3f})" if "reader_share" in r else "")
                for r in history[-len(variants) :]
            ),
            " ".join(f"{name}={value:.2f}" for name, value in _vram(device).items()),
        )

    if not done:
        evaluate(0)
    for seen, example in enumerate(train, 1):
        if seen <= done:
            continue
        with torch.no_grad():
            inputs = prefix(example)
        if regression:  # no receiver pass: the loss is on the message itself
            losses = regression_losses(inputs)
            (losses.sum() / accum).backward()
            for i, loss in enumerate(losses.detach().tolist()):
                train_losses[variants[i]].append(loss)
        for chunk in [] if regression else chunks:  # backward per chunk frees its graph before the next pass
            losses = gold_nll(chunk_logits(inputs, example, chunk), answer_ids, example.gold_index)
            (losses.sum() / accum).backward()  # rows are independent, so each variant's gradient is its own
            for i, loss in zip(chunk, losses.detach().tolist()):
                train_losses[variants[i]].append(loss)
        if seen % accum == 0 or seen == len(train):
            for optimizer in optimizers.values():
                optimizer.step()
                optimizer.zero_grad()
        if seen % 25 == 0 or seen == len(train):
            running = " ".join(
                f"{f}/{a}/{lr:g}={sum(train_losses[(f, a, lr)]) / max(1, len(train_losses[(f, a, lr)])):.4f}" for f, a, lr in variants
            )
            free = _vram(device).get("free_gb")
            LOGGER.info(
                "%s train %d/%d elapsed %.1fs train %s since last eval %s%s",
                stage, seen, len(train), time.perf_counter() - start, "MSE" if regression else "NLL", running,
                "" if free is None else f" free_gb={free:.2f}",
            )  # fmt: skip
        if seen % eval_every == 0 or seen == len(train):
            evaluate(seen)

    save_csv(output_dir / "history.csv", history)
    return {
        "output_dir": output_dir,
        "best": best,
        "results": {
            "mode": stage,
            "train_example_count": len(train),
            "dev_example_count": len(dev),
            "train_slice_definition": train_slice,
            "dev_slice_definition": dev_slice,
            "j": j,
            "learning_rates": learning_rates,
            "grad_accum_examples": accum,
            "eval_every_examples": eval_every,
            "seconds": time.perf_counter() - start,
            "objective": "regression (dev MSE)" if regression else "gold NLL (dev NLL)",
            "resumed_from_examples_seen": done,
            "vram": _vram(device),
            "history": history,
        },
    }


def _chosen(best: dict[str, Any], form: str, arm: str, key: str, k: int, j: int, lam: Any, init_key: str) -> dict[str, Any]:
    metric, seen, lr = best["rank"]
    nll = best.get("nll", metric)
    return {
        "key": key,
        "form": form,
        "arm": arm,
        "k": k,
        "j": j,
        "lambda": lam,
        "init_key": init_key,
        "learning_rate": lr,
        "examples_seen": seen,
        "accuracy": best["accuracy"],
        "nll": nll,
    }


def _save_finetune(
    args: argparse.Namespace,
    run: dict[str, Any],
    title: str,
    selection: Any,
    chosen: list[dict[str, Any]],
    maps: dict[str, Any],
    extra: dict[str, Any],
) -> dict[str, Any]:
    """Write `maps.pt`, `results.json` and the optional dev report of a fine-tuning run; return the results."""

    torch.save({"maps": maps, **extra}, run["output_dir"] / "maps.pt")
    results = {**run["results"], "selection": selection, **extra}
    save_json(run["output_dir"] / "results.json", results)
    if args.report_path:
        ensure_dir(Path(args.report_path).parent)
        save_text(args.report_path, _finetune_report(title, results, chosen))
    return results


def run_phase1b(args: argparse.Namespace, config: ExperimentConfig) -> dict[str, Any]:
    """Fine-tune the Phase 1a maps (W, b only) with the gold answer NLL in one pass over train; select per arm on dev.

    Every (arm, learning rate) variant sees the same examples in the same order. Writes `maps.pt` and a
    `selection.json` that `--mode phase1 --split test` consumes unchanged.
    """

    if args.selection is None:
        raise SystemExit("--mode phase1b requires --selection (the Phase 1a dev selection.json).")
    init = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    ridge_path = Path(args.ridge_path or init["ridge_path"])
    j = init["ctx"]["j"]
    if init["noctx"]["j"] != j:
        raise SystemExit(f"phase1b needs one receiver layer j for both arms; got ctx {j}, noctx {init['noctx']['j']}.")
    k = {arm: init[arm]["k"] for arm in MAP_ARMS}
    spec = config.raw["comm"]["phase1b"]
    models = _load_pair(config)
    init_maps = load_ridge(ridge_path, torch.device("cpu"), {init[arm]["key"] for arm in MAP_ARMS})["maps"]
    run = _finetune(
        args,
        config,
        spec,
        "phase1b",
        models,
        lambda ex: map_inputs(models[0], models[1], ex, k["ctx"], k["noctx"], j),
        lambda inputs, form, arm: getattr(inputs, f"x_{arm}"),
        lambda ex: slice(1, 1 + ex.q_len),
        True,
        j,
        {("linear", arm): init_maps[init[arm]["key"]] for arm in MAP_ARMS},
        {"linear": sorted(float(lr) for lr in spec["learning_rates"])},
        {"init_selection": str(args.selection), "init_ridge_path": str(ridge_path), "sender_layers": k},
    )
    chosen: dict[str, dict[str, Any]] = {}
    maps: dict[str, dict[str, torch.Tensor]] = {}
    for arm in MAP_ARMS:
        best = run["best"][("linear", arm)]
        _, seen, lr = best["rank"]
        key = f"{arm}@{k[arm]},{j},ft-lr{lr:g}-n{seen}"
        maps[key] = best["map"]
        chosen[arm] = _chosen(best, "linear", arm, key, k[arm], j, init[arm]["lambda"], init[arm]["key"])
    maps_path = run["output_dir"] / "maps.pt"
    save_json(
        run["output_dir"] / "selection.json",
        {"ridge_path": str(maps_path), "rule": FINETUNE_RULE, "init_selection": str(args.selection), **chosen, "history": run["results"]["history"]},
    )
    return _save_finetune(
        args, run, "v1.0 Phase 1b dev", chosen, list(chosen.values()), maps,
        {"init_ridge_path": str(ridge_path), "init_selection": str(args.selection)},
    )  # fmt: skip


def run_phase1c(args: argparse.Namespace, config: ExperimentConfig) -> dict[str, Any]:
    """Phase 1c: train the channel forms of `comm.phase1c.forms` (× ctx/noctx) together from the ridge maps.

    Forms: `linear` (x_k·W + b), `multi_layer` (Q-span states of layers k + extra_sender_layers joined by
    `join_layers`, W starts as [W_ridge; 0]) and `mlp` (x_k·W + b + GELU(x̂·W1)·W2, W2 = 0). At 0 examples every form equals its
    arm's ridge map. A form spec may set its own `learning_rate`. Writes one `selection_<form>.json` per form for `--mode phase1 --split test|fresh`.
    """

    if args.ridge_path is None:
        raise SystemExit("--mode phase1c requires --ridge-path (ridge.pt from --mode ridge).")
    spec = config.raw["comm"]["phase1c"]
    k, j = int(spec["sender_layer"]), int(spec["receiver_layer"])
    forms: dict[str, dict[str, Any]] = {name: dict(form or {}) for name, form in spec["forms"].items()}
    if unknown := set(forms) - {"linear", "multi_layer", "mlp"}:
        raise SystemExit(f"unknown phase1c forms: {sorted(unknown)}")
    layers = [k, *forms.get("multi_layer", {}).get("extra_sender_layers", [])]
    init_keys: dict[str, str] = dict(spec["init_keys"])
    for arm in MAP_ARMS:
        if not init_keys[arm].startswith(f"{arm}@{k},{j},"):
            raise SystemExit(f"init key {init_keys[arm]!r} is not a {arm} map from sender layer {k} to receiver layer {j}.")

    models = _load_pair(config)
    sender, receiver, _ = models
    hs = sender.hidden_size
    ridge = load_ridge(args.ridge_path, torch.device("cpu"), set(init_keys.values()))["maps"]  # inits stay on the CPU
    inits: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
    for form, form_spec in forms.items():
        for arm in MAP_ARMS:
            w, b = ridge[init_keys[arm]]["W"], ridge[init_keys[arm]]["b"]
            if form == "linear":
                inits[(form, arm)] = {"W": w, "b": b}
            elif form == "multi_layer":
                inits[(form, arm)] = {"W": torch.cat([w, w.new_zeros(hs * (len(layers) - 1), w.shape[1])]), "b": b}
            else:
                torch.manual_seed(config.training.seed)  # same W1 for both arms
                w1 = torch.nn.Linear(hs, int(form_spec["hidden_size"]), bias=False).weight.detach().T
                inits[(form, arm)] = {"W": w, "b": b, "W1": w1, "W2": w.new_zeros(w1.shape[1], w.shape[1])}
    input_dims = {form: hs * len(layers) if form == "multi_layer" else hs for form in forms}
    run = _finetune(
        args,
        config,
        spec,
        "phase1c",
        models,
        lambda ex: map_inputs(sender, receiver, ex, layers, layers, j),
        lambda inputs, form, arm: getattr(inputs, f"x_{arm}")[:, : input_dims[form]],
        lambda ex: slice(1, 1 + ex.q_len),
        True,
        j,
        inits,
        {form: [float(form_spec.get("learning_rate", spec["learning_rate"]))] for form, form_spec in forms.items()},
        {"init_ridge_path": str(args.ridge_path), "init_keys": init_keys, "sender_layers": layers},
    )
    maps_path = run["output_dir"] / "maps.pt"
    chosen: list[dict[str, Any]] = []
    maps: dict[str, dict[str, torch.Tensor]] = {}
    for form in forms:
        form_layers = layers if form == "multi_layer" else [k]
        per_arm: dict[str, dict[str, Any]] = {}
        for arm in MAP_ARMS:
            best = run["best"][(form, arm)]
            _, seen, lr = best["rank"]
            key = f"{arm}@{'+'.join(map(str, form_layers))},{j},{form}-lr{lr:g}-n{seen}"
            maps[key] = best["map"]
            lam = float(init_keys[arm].rsplit(",", 1)[1])
            per_arm[arm] = {**_chosen(best, form, arm, key, k, j, lam, init_keys[arm]), "sender_layers": form_layers}
        chosen += per_arm.values()
        save_json(
            run["output_dir"] / f"selection_{form}.json",
            {"ridge_path": str(maps_path), "rule": FINETUNE_RULE, "form": form, **per_arm},
        )
    extra = {"init_ridge_path": str(args.ridge_path), "init_keys": init_keys}
    return _save_finetune(args, run, "v1.0 Phase 1c dev", chosen, chosen, maps, extra)
