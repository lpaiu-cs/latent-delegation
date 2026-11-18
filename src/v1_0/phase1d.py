"""v1.0 Phase 1d: the wide channel (plan note §20).

The receiver reads BOS + filler × P + question, aligned 1:1 with the sender's BOS + passage prefix + question; the
receiver's layer-j output at the passage slot (positions 1..P) is REPLACED by `apply_map(x, map)`. Map inputs:
`wide` = sender layer-k states at the slot with the real passage, `control` = the same with the filler input,
`emb` = the sender's input embeddings (layer -1) of the real passage. Steps (modes of `run_comm.py`):

- `wide_oracle` (step 0): oracle curve over `comm.phase1d.receiver_layers` on dev, picks j.
- `wide_ridge` (step 1): ridge maps on comm.train; keys `wide@k,j,λ`, `control@k,j,λ`, `emb@-1,j,λ`.
- `wide_dev` (step 2): scores every ridge map on dev; selects wide (k, λ), control (λ at that k), emb (λ).
- `phase1d` (step 3): fine-tunes wide / control / emb together through `_finetune`.
- step 4 is `--mode phase1 --split fresh|test` with `selection_wide.json` / `selection_emb.json` (`channel: wide`).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from src.models.hybrid_gemma import GemmaCausalLMRunner
from src.utils.io import ExperimentConfig, ensure_dir, save_csv, save_json, save_text
from src.v1_0.comm_channel import collect_layer_states, graft_and_finish, last_logits, score_choices
from src.v1_0.comm_data import CommExample, _encode_piece, answer_token_ids, build_comm_examples, passage_slot, wide_receiver_ids
from src.v1_0 import phase1
from src.v1_0.comm_ridge import RidgeAccumulator
from src.v1_0.phase1 import (
    FINETUNE_RULE,
    LOGGER,
    MapInputs,
    _chosen,
    _device,
    _finetune,
    _log_progress,
    _put,
    _save_finetune,
    _score_rows,
    _summarize,
    _timed,
    _write_run_files,
    apply_map,
    final_logits,
    load_ridge,
    ridge_key,
    run_to,
    sender_parts,
)
from src.v1_0.run_comm import _recovery


EMB_LAYER = -1  # "sender layer" of the emb arm: the input embeddings
TEST_ARMS_WIDE = ("floor", "ceiling", "wide_floor", "oracle_wide", "latent_ridge", "latent_ridge_noctx")
COMPARISONS_WIDE = (
    ("latent_ridge", "latent_ridge_noctx"),
    ("latent_ridge", "floor"),
    ("latent_ridge", "wide_floor"),
    ("latent_ridge_noctx", "floor"),
    ("wide_floor", "floor"),
    ("oracle_wide", "latent_ridge"),
    ("ceiling", "latent_ridge"),
)
TIMING_DEFINITIONS_WIDE = {
    "floor": "receiver forward on the question",
    "ceiling": "receiver forward on passage + question",
    "wide_floor": "receiver forward on fillers + question",
    "oracle_wide": "replace at layer j + receiver layers j+1..L-1 (the receiver's own passage states not counted)",
    "latent_ridge": "sender forward on passage + question up to the map's layer + map + replace/finish "
    "(receiver layers 0..j shared with wide_floor)",
    "latent_ridge_noctx": "sender forward on fillers + question up to the map's layer + map + replace/finish",
}


def filler_token_id(tokenizer: Any, text: str) -> int:
    """The single token id `text` encodes to (without special tokens); raise if it is not exactly one token."""

    ids = _encode_piece(tokenizer, text)
    if len(ids) != 1:
        raise ValueError(f"filler_text {text!r} encodes to {len(ids)} tokens {ids}; it must be exactly one.")
    return ids[0]


def wide_inputs(
    sender: GemmaCausalLMRunner, receiver: GemmaCausalLMRunner, example: CommExample, k: int, j: int, filler_id: int
) -> MapInputs:
    """No-grad inputs of the three trained variants: `x_ctx` = wide@k, `x_noctx` = control@k, `x_emb` = emb, all at
    the passage slot, plus the receiver's filler run through layer j. Call under `torch.no_grad()`."""

    slot, wide_ids = passage_slot(example), wide_receiver_ids(example, filler_id)
    emb, x_wide = sender_parts(sender, example.sender_ids, slot, [EMB_LAYER, k])
    x_control = sender_parts(sender, wide_ids, slot, k)[0]
    state = run_to(receiver, wide_ids, j)
    return MapInputs(
        x_ctx=x_wide.clone(), x_noctx=x_control.clone(), receiver_state=state, r={j: state.hidden_states}, x_emb=emb.clone()
    )


def receiver_runs(receiver: GemmaCausalLMRunner, example: CommExample, js: list[int], filler_id: int) -> dict[str, Any]:
    """Receiver on the question (floor), on passage + question (ceiling; layer-j passage-slot states `c[j]`) and on
    the wide input (wide_floor; full layer-j states `r[j]` and run state), with per-pass seconds."""

    device, slot = _device(receiver), passage_slot(example)

    def run(ids: list[int], positions: slice) -> tuple[Any, list[torch.Tensor | None], torch.Tensor]:
        state, states = collect_layer_states(receiver, ids, positions, js)
        return state, states, last_logits(receiver, state.hidden_states)

    floor, t_floor = _timed(device, lambda: final_logits(receiver, example.receiver_ids))
    (_, c, ceiling), t_ceiling = _timed(device, lambda: run(example.sender_ids, slot))
    (wide_state, r, wide_floor), t_wide = _timed(device, lambda: run(wide_receiver_ids(example, filler_id), slice(None)))
    return {
        "floor": floor,
        "ceiling": ceiling,
        "wide_floor": wide_floor,
        "c": {j: c[j] for j in js},
        "r": {j: r[j] for j in js},
        "state": wide_state,
        "seconds": {"floor": t_floor, "ceiling": t_ceiling, "wide_floor": t_wide},
    }


def _replace(receiver: GemmaCausalLMRunner, runs: dict[str, Any], j: int, slot: slice, message: torch.Tensor) -> torch.Tensor:
    """Replace the wide run's layer-j passage slot by `message` [V, P, H] (or [P, H]) and finish; last logits [V, vocab]."""

    message = message if message.dim() == 3 else message.unsqueeze(0)
    hidden = runs["r"][j].expand(message.shape[0], -1, -1)
    return graft_and_finish(receiver, runs["state"], hidden, j, slot, message, add=False)


def _base_row(example: CommExample, runs: dict[str, Any], answer_ids: list[int]) -> dict[str, Any]:
    row: dict[str, Any] = {"example_id": example.example_id, "article_id": example.article_id, "gold_index": example.gold_index}
    for arm in ("floor", "ceiling", "wide_floor"):
        _put(row, arm, score_choices(runs[arm], answer_ids, example.gold_index))
    return row


def _spec_and_models(config: ExperimentConfig) -> tuple[dict[str, Any], GemmaCausalLMRunner, GemmaCausalLMRunner, Any, int]:
    spec = config.raw["comm"]["phase1d"]
    sender, receiver, tokenizer = phase1._load_pair(config)  # via the module so tests can substitute models
    return spec, sender, receiver, tokenizer, filler_token_id(tokenizer, spec["filler_text"])


def _report(title: str, table: list[dict[str, Any]], lines: list[str]) -> str:
    out = [f"# {title}", "", "| arm | n | acc | NLL | R_acc |", "|---|---|---|---|---|"]
    for row in table:
        r_acc = row.get("recovery_acc")
        out.append(
            f"| {row['arm']} | {row['n']} | {row['accuracy']:.3f} | {row['nll']:.4f} | {'n/a' if r_acc is None else f'{r_acc:.3f}'} |"
        )
    return "\n".join(out + [""] + lines) + "\n"


def _finish(args: argparse.Namespace, results: dict[str, Any], table: list[dict[str, Any]], report: str) -> dict[str, Any]:
    output_dir = ensure_dir(args.output_dir)
    save_json(output_dir / "results.json", results)
    save_csv(output_dir / "summary.csv", table)
    if args.report_path:
        ensure_dir(Path(args.report_path).parent)
        save_text(args.report_path, report)
    return results


def run_wide_oracle(args: argparse.Namespace, config: ExperimentConfig) -> dict[str, Any]:
    """Step 0: oracle_wide@j for every j of `comm.phase1d.receiver_layers` on dev; choose the injection layer.

    R(j) = (acc oracle_wide@j − acc floor) / (acc ceiling − acc floor), floor = question only. Rule: the deepest j
    with R ≥ min_oracle_recovery; else the j with the largest R (flagged); `stop` flags max R < stop_below_recovery.
    Writes `selection.json` (`receiver_layer`) for `--mode wide_ridge`."""

    if args.split != "dev":
        raise SystemExit("--mode wide_oracle selects the injection layer and runs on --split dev only.")
    spec, _, receiver, tokenizer, filler_id = _spec_and_models(config)
    js = sorted(int(j) for j in spec["receiver_layers"])
    examples, slice_definition, samples = build_comm_examples(config, tokenizer, "dev")
    answer_ids = answer_token_ids(tokenizer)

    def row_fn(index: int) -> dict[str, Any]:
        example = examples[index]
        runs = receiver_runs(receiver, example, js, filler_id)
        row = _base_row(example, runs, answer_ids)
        for j in js:
            logits = _replace(receiver, runs, j, passage_slot(example), runs["c"][j])
            _put(row, f"oracle_wide@{j}", score_choices(logits, answer_ids, example.gold_index))
        return row

    extra = {"stage": "v1_0_phase1d_oracle", "split": "dev", "receiver_layers": js, "filler_id": filler_id}
    rows = _score_rows(args, config, examples, row_fn, {**extra, "config": config.raw}, extra, slice_definition, samples)
    table = [{"arm": arm, **_summarize(rows, arm)} for arm in ("floor", "ceiling", "wide_floor", *(f"oracle_wide@{j}" for j in js))]
    floor, ceiling = (_summarize(rows, arm)["accuracy"] for arm in ("floor", "ceiling"))
    recovery = {j: _recovery(floor, _summarize(rows, f"oracle_wide@{j}")["accuracy"], ceiling) for j in js}
    valid = {j: r for j, r in recovery.items() if r is not None}
    if not valid:
        raise SystemExit("ceiling and floor accuracy are equal on these examples; R(j) is undefined.")
    passing = [j for j, r in valid.items() if r >= spec["min_oracle_recovery"]]
    best_r = max(valid.values())
    chosen = max(passing) if passing else max(j for j, r in valid.items() if r == best_r)
    results = {
        "mode": "wide_oracle",
        "receiver_layer": chosen,
        "rule": f"deepest j with R >= {spec['min_oracle_recovery']}; else the j with the largest R",
        "no_layer_reaches_min_recovery": not passing,
        "stop_max_recovery_below": best_r < spec["stop_below_recovery"],
        "recovery": {str(j): r for j, r in recovery.items()},
        "example_count": len(rows),
        "slice_definition": slice_definition,
        "filler_id": filler_id,
        "arms": table,
    }
    save_json(ensure_dir(args.output_dir) / "selection.json", results)
    lines = [f"- R(j): " + ", ".join(f"{j}: {'n/a' if r is None else f'{r:.3f}'}" for j, r in recovery.items())]
    lines += [f"- chosen j = {chosen} ({results['rule']})"]
    if not passing:
        lines.append(f"- FLAG: no j reaches R >= {spec['min_oracle_recovery']}")
    if results["stop_max_recovery_below"]:
        lines.append(f"- FLAG: max R {best_r:.3f} < {spec['stop_below_recovery']}: stop and revisit the input layout (§20)")
    return _finish(args, results, table, _report(f"v1.0 Phase 1d oracle curve, dev ({len(rows)} examples)", table, lines))


def _wide_x(sender: GemmaCausalLMRunner, example: CommExample, ks: list[int], filler_id: int) -> dict[tuple[str, int], torch.Tensor]:
    """Every ridge input of one example: (`emb`, -1), (`wide`, k) and (`control`, k) for k in `ks`."""

    slot = passage_slot(example)
    passage = sender_parts(sender, example.sender_ids, slot, [EMB_LAYER, *ks])
    control = sender_parts(sender, wide_receiver_ids(example, filler_id), slot, ks)
    return {("emb", EMB_LAYER): passage[0], **{("wide", k): x for k, x in zip(ks, passage[1:])}, **{("control", k): x for k, x in zip(ks, control)}}


def run_wide_ridge(args: argparse.Namespace, config: ExperimentConfig) -> dict[str, Any]:
    """Step 1: ridge maps sender passage-slot states → receiver layer-j passage states (receiver read the passage).

    j comes from the step-0 `selection.json` (`--selection`). Writes `ridge.pt` with keys `wide@k,j,λ`,
    `control@k,j,λ`, `emb@-1,j,λ` and `ridge_fit.json`."""

    if args.selection is None:
        raise SystemExit("--mode wide_ridge requires --selection (the step-0 selection.json with receiver_layer).")
    j = int(json.loads(Path(args.selection).read_text(encoding="utf-8"))["receiver_layer"])
    spec, sender, receiver, tokenizer, filler_id = _spec_and_models(config)
    ks = sorted(int(k) for k in spec["sender_layers"])
    lambdas = list(config.raw["comm"]["phase1"]["ridge_lambdas"])
    examples, slice_definition, samples = build_comm_examples(config, tokenizer, "train")
    examples, samples = examples[: args.max_examples], samples[: args.max_examples]
    output_dir = ensure_dir(args.output_dir)
    _write_run_files(output_dir, args, config, {"stage": "v1_0_phase1d_ridge", "split": "train", "receiver_layer": j}, slice_definition, samples)

    names = [("emb", EMB_LAYER), *(("wide", k) for k in ks), *(("control", k) for k in ks)]
    accumulators = {name: RidgeAccumulator.zeros(sender.hidden_size, receiver.hidden_size) for name in names}
    start = time.perf_counter()
    with torch.no_grad():
        for count, example in enumerate(examples, 1):
            y = run_to(receiver, example.sender_ids, j).hidden_states[0, passage_slot(example)]
            for name, x in _wide_x(sender, example, ks, filler_id).items():
                accumulators[name].add(x, y)
            _log_progress("wide ridge train", count, len(examples), start)

    maps: dict[str, dict[str, torch.Tensor]] = {}
    fits: list[dict[str, Any]] = []
    for (arm, k), accumulator in accumulators.items():
        for lam in lambdas:
            weight, bias, r2 = accumulator.solve(float(lam))
            key = ridge_key(arm, k, j, lam)
            maps[key] = {"W": weight.float(), "b": bias.float()}
            fits.append({"key": key, "arm": arm, "k": k, "j": j, "lambda": lam, "train_r2": r2})
    summary = {
        "channel": "wide",
        "receiver_layer": j,
        "sender_layers": ks,
        "lambdas": lambdas,
        "filler_id": filler_id,
        "example_count": len(examples),
        "token_count": accumulators[names[0]].n,
    }
    torch.save({"maps": maps, **summary}, output_dir / "ridge.pt")
    save_json(output_dir / "ridge_fit.json", {**summary, "slice_definition": slice_definition, "fits": fits})
    save_csv(output_dir / "ridge_fit.csv", fits)
    return {**summary, "fits": fits}


def run_wide_dev(args: argparse.Namespace, config: ExperimentConfig) -> dict[str, Any]:
    """Step 2: score floor / ceiling / wide_floor / oracle_wide@j and every wide ridge map on dev (replace at j).

    Selection: wide = lowest dev NLL over (k, λ); control = lowest over λ at wide's k; emb = lowest over λ (ties ->
    higher accuracy -> smaller k, λ). Writes `selection.json` for `--mode phase1d`."""

    if args.ridge_path is None:
        raise SystemExit("--mode wide_dev requires --ridge-path (ridge.pt from --mode wide_ridge).")
    spec, sender, receiver, tokenizer, filler_id = _spec_and_models(config)
    ridge_path = Path(args.ridge_path)
    ridge = load_ridge(ridge_path, _device(receiver))
    j, ks, lambdas = ridge["receiver_layer"], ridge["sender_layers"], ridge["lambdas"]
    candidates = [(arm, k, lam) for arm, k in [("emb", EMB_LAYER), *(("wide", k) for k in ks), *(("control", k) for k in ks)] for lam in lambdas]
    examples, slice_definition, samples = build_comm_examples(config, tokenizer, "dev")
    answer_ids = answer_token_ids(tokenizer)

    def row_fn(index: int) -> dict[str, Any]:
        example = examples[index]
        slot = passage_slot(example)
        runs = receiver_runs(receiver, example, [j], filler_id)
        row = _base_row(example, runs, answer_ids)
        _put(row, f"oracle_wide@{j}", score_choices(_replace(receiver, runs, j, slot, runs["c"][j]), answer_ids, example.gold_index))
        xs = _wide_x(sender, example, ks, filler_id)
        keys = [ridge_key(arm, k, j, lam) for arm, k, lam in candidates]
        messages = torch.stack([apply_map(xs[(arm, k)], ridge["maps"][key]) for (arm, k, _), key in zip(candidates, keys)])
        logits = _replace(receiver, runs, j, slot, messages)  # every candidate in one receiver pass
        for i, key in enumerate(keys):
            _put(row, f"ridge_{key}", score_choices(logits[i : i + 1], answer_ids, example.gold_index))
        return row

    stat = ridge_path.stat()
    extra = {"stage": "v1_0_phase1d_ridge_dev", "split": "dev", "ridge_path": str(ridge_path)}
    signature = {**extra, "ridge": {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}, "config": config.raw}
    rows = _score_rows(args, config, examples, row_fn, signature, extra, slice_definition, samples)

    table = [{"arm": arm, **_summarize(rows, arm)} for arm in ("floor", "ceiling", "wide_floor", f"oracle_wide@{j}")]
    for arm, k, lam in candidates:
        key = ridge_key(arm, k, j, lam)
        table.append({"arm": f"ridge_{key}", "map_arm": arm, "key": key, "k": k, "j": j, "lambda": lam, **_summarize(rows, f"ridge_{key}")})

    def pick(arm: str, k: int | None = None) -> dict[str, Any]:
        rows_arm = [r for r in table if r.get("map_arm") == arm and (k is None or r["k"] == k)]
        best = min(rows_arm, key=lambda r: (r["nll"], -r["accuracy"], r["k"], r["lambda"]))
        return {name: best[name] for name in ("key", "k", "j", "lambda", "accuracy", "nll", "recovery_acc", "recovery_nll")}

    chosen = {"wide": pick("wide")}
    chosen["control"] = pick("control", chosen["wide"]["k"])
    chosen["emb"] = pick("emb")
    selection = {
        "ridge_path": str(ridge_path),
        "channel": "wide",
        "receiver_layer": j,
        "rule": "wide: lowest dev NLL over (k, lambda); control: lowest over lambda at wide's k; emb: lowest over lambda; "
        "ties -> higher accuracy -> smaller k, lambda",
        "example_count": len(rows),
        **chosen,
        "dev_table": table,
    }
    save_json(ensure_dir(args.output_dir) / "selection.json", selection)
    results = {"mode": "wide_dev", "example_count": len(rows), "slice_definition": slice_definition, "selection": chosen, "arms": table}
    lines = [f"- {name}: `{entry['key']}` (dev acc {entry['accuracy']:.3f}, NLL {entry['nll']:.4f})" for name, entry in chosen.items()]
    return _finish(args, results, table, _report(f"v1.0 Phase 1d wide ridge, dev ({len(rows)} examples, j = {j})", table, lines))


def run_phase1d(args: argparse.Namespace, config: ExperimentConfig) -> dict[str, Any]:
    """Step 3: fine-tune the selected wide / control / emb ridge maps together (replace at the passage slot).

    Writes `maps.pt`, `selection_wide.json` (ctx = wide, noctx = control) and `selection_emb.json` (ctx = emb,
    noctx = the same control) for `--mode phase1 --split fresh|test`."""

    if args.selection is None:
        raise SystemExit("--mode phase1d requires --selection (selection.json from --mode wide_dev).")
    init = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    spec, sender, receiver, tokenizer, filler_id = _spec_and_models(config)
    ridge_path = Path(args.ridge_path or init["ridge_path"])
    j, k = int(init["receiver_layer"]), int(init["wide"]["k"])
    names = {("wide", "ctx"): "wide", ("wide", "noctx"): "control", ("emb", "ctx"): "emb"}
    ridge = load_ridge(ridge_path, torch.device("cpu"), {init[name]["key"] for name in names.values()})["maps"]
    lr = float(spec["learning_rate"])
    run = _finetune(
        args,
        config,
        spec,
        "phase1d",
        (sender, receiver, tokenizer),
        lambda ex: wide_inputs(sender, receiver, ex, k, j, filler_id),
        lambda inputs, form, arm: inputs.x_emb if form == "emb" else getattr(inputs, f"x_{arm}"),
        passage_slot,
        False,
        j,
        {variant: ridge[init[name]["key"]] for variant, name in names.items()},
        {"wide": [lr], "emb": [lr]},
        {
            "init_selection": str(args.selection),
            "init_ridge_path": str(ridge_path),
            "init_keys": {name: init[name]["key"] for name in names.values()},
            "sender_layer": k,
            "filler_id": filler_id,
        },
    )
    maps_path = run["output_dir"] / "maps.pt"
    maps: dict[str, dict[str, torch.Tensor]] = {}
    chosen: dict[str, dict[str, Any]] = {}
    for (form, arm), name in names.items():
        best = run["best"][(form, arm)]
        _, seen, used_lr = best["rank"]
        layer = EMB_LAYER if name == "emb" else k
        key = f"{name}@{layer},{j},1d-lr{used_lr:g}-n{seen}"
        maps[key] = best["map"]
        chosen[name] = _chosen(best, form, arm, key, layer, j, init[name]["lambda"], init[name]["key"])
    common = {"ridge_path": str(maps_path), "channel": "wide", "rule": FINETUNE_RULE, "receiver_layer": j}
    save_json(run["output_dir"] / "selection_wide.json", {**common, "form": "wide", "ctx": chosen["wide"], "noctx": chosen["control"]})
    save_json(run["output_dir"] / "selection_emb.json", {**common, "form": "emb", "ctx": chosen["emb"], "noctx": chosen["control"]})
    extra = {"init_ridge_path": str(ridge_path), "init_selection": str(args.selection)}
    return _save_finetune(args, run, "v1.0 Phase 1d dev", list(chosen.values()), list(chosen.values()), maps, extra)


def wide_test_row(
    sender: GemmaCausalLMRunner,
    receiver: GemmaCausalLMRunner,
    example: CommExample,
    selection: dict[str, Any],
    ridge: dict[str, Any],
    answer_ids: list[int],
    filler_id: int,
) -> dict[str, Any]:
    """Step 4 row: floor, ceiling, wide_floor, oracle_wide (at the selection's j) and the selection's ctx map
    (`latent_ridge`, real passage input) and noctx map (`latent_ridge_noctx`, filler input), with per-arm seconds."""

    sel_ctx, sel_noctx = selection["ctx"], selection["noctx"]
    j, slot = int(sel_ctx["j"]), passage_slot(example)
    rdev, sdev = _device(receiver), _device(sender)
    runs = receiver_runs(receiver, example, [j], filler_id)
    row = _base_row(example, runs, answer_ids)
    seconds = dict(runs["seconds"])
    x_ctx, t_ctx = _timed(sdev, lambda: sender_parts(sender, example.sender_ids, slot, int(sel_ctx["k"]))[0])
    x_noctx, t_noctx = _timed(sdev, lambda: sender_parts(sender, wide_receiver_ids(example, filler_id), slot, int(sel_noctx["k"]))[0])
    logits = {}
    logits["oracle_wide"], seconds["oracle_wide"] = _timed(rdev, lambda: _replace(receiver, runs, j, slot, runs["c"][j]))
    logits["latent_ridge"], dt = _timed(rdev, lambda: _replace(receiver, runs, j, slot, apply_map(x_ctx, ridge["maps"][sel_ctx["key"]])))
    seconds["latent_ridge"] = t_ctx + dt
    logits["latent_ridge_noctx"], dt = _timed(
        rdev, lambda: _replace(receiver, runs, j, slot, apply_map(x_noctx, ridge["maps"][sel_noctx["key"]]))
    )
    seconds["latent_ridge_noctx"] = t_noctx + dt
    for arm, arm_logits in logits.items():
        _put(row, arm, score_choices(arm_logits, answer_ids, example.gold_index))
    for arm, value in seconds.items():
        row[f"{arm}_seconds"] = value
    return row
