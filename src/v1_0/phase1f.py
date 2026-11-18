"""v1.0 Phase 1f: reader retest with a regression stage before the task loss (plan note §26).

Channel as Phase 1e (delta = x_q·W + b [+ Reader(x_q, x_p)] added at the receiver's layer-j Q-span). Five variants:
`linear` / `linear_control` (no reader) and `reader` / `reader_emb` / `reader_control` (as Phase 1e).

- `--mode phase1f_fit` (stage 1): regression of the message on y = `oracle_delta` (no backward through the receiver),
  reader variants at every `reader_learning_rates` value; selection by dev MSE. Writes `maps.pt`, `selection.json`.
- `--mode phase1f` (stage 2): the five stage-1 maps trained on the gold NLL as in Phase 1e. Writes `maps.pt` and
  `selection_linear.json`, `selection_reader.json`, `selection_reader_emb.json` for `--mode phase1 --split …`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from src.models.hybrid_gemma import GemmaCausalLMRunner
from src.utils.io import ExperimentConfig, save_json
from src.v1_0 import phase1
from src.v1_0.comm_data import CommExample
from src.v1_0.phase1 import MAP_ARMS, MapInputs, _chosen, _finetune, _save_finetune, load_ridge, oracle_delta, run_to
from src.v1_0.phase1d import EMB_LAYER, filler_token_id
from src.v1_0.phase1e import READER_TENSORS, init_reader, reader_inputs
from src.v1_0.run_comm import _q_span


# (form, arm) -> (variant name, x_q attribute, x_p name or None for no reader)
VARIANTS = {
    ("linear", "ctx"): ("linear", "x_ctx", None),
    ("linear", "noctx"): ("linear_control", "x_noctx", None),
    ("reader", "ctx"): ("reader", "x_ctx", "passage"),
    ("reader_emb", "ctx"): ("reader_emb", "x_ctx", "emb"),
    ("reader", "noctx"): ("reader_control", "x_noctx", "filler"),
}
FIT_RULE = (
    "per variant: lowest pooled dev MSE over (reader learning rate, examples_seen), examples_seen=0 being the ridge "
    "init; ties -> fewer examples_seen -> smaller reader learning rate"
)


def _select_x(inputs: MapInputs, form: str, arm: str) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    _, attr, x_p = VARIANTS[(form, arm)]
    x = getattr(inputs, attr)
    return x if x_p is None else (x, inputs.x_p[x_p])


def fit_inputs(
    sender: GemmaCausalLMRunner, receiver: GemmaCausalLMRunner, example: CommExample, k: int, kp: int, j: int, filler_id: int
) -> MapInputs:
    """`reader_inputs` plus the stage-1 target `y` = `oracle_delta` (receiver layer-j Q-span with − without the
    passage). Call under `torch.no_grad()`."""

    inputs = reader_inputs(sender, receiver, example, k, kp, j, filler_id)
    with_passage = run_to(receiver, example.sender_ids, j).hidden_states[:, _q_span(example)]
    inputs.y = oracle_delta(with_passage, inputs.r[j], example.q_len)
    return inputs


def _common(config: ExperimentConfig) -> tuple[dict[str, Any], int, int, int, tuple[Any, Any, Any], int]:
    spec = config.raw["comm"]["phase1f"]
    k, kp, j = int(spec["sender_layer"]), int(spec["passage_layer"]), int(spec["receiver_layer"])
    for arm in MAP_ARMS:
        if not spec["init_keys"][arm].startswith(f"{arm}@{k},{j},"):
            raise SystemExit(f"init key {spec['init_keys'][arm]!r} is not a {arm} map from sender layer {k} to receiver layer {j}.")
    models = phase1._load_pair(config)  # via the module so tests can substitute models
    filler_id = filler_token_id(models[2], config.raw["comm"]["phase1d"]["filler_text"])
    return spec, k, kp, j, models, filler_id


def _entry(best: dict[str, Any], form: str, arm: str, key: str, k: int, kp: int, j: int, lam: float, init_key: str) -> dict[str, Any]:
    name, _, x_p = VARIANTS[(form, arm)]
    entry = {**_chosen(best, form, arm, key, k, j, lam, init_key), "variant": name}
    if x_p is not None:
        entry["passage_layer"] = EMB_LAYER if x_p == "emb" else kp
    return entry


def run_phase1f_fit(args: argparse.Namespace, config: ExperimentConfig) -> dict[str, Any]:
    """Stage 1: from the ridge maps (`--ridge-path`) and Wo = 0, regress every variant's message on `oracle_delta`.

    W, b use `fit.learning_rate`; each reader variant runs once per `fit.reader_learning_rates` value (that value is
    the variant's `learning_rate` in the history). Writes `maps.pt` and `selection.json` (the stage-2 init)."""

    if args.ridge_path is None:
        raise SystemExit("--mode phase1f_fit requires --ridge-path (ridge.pt from --mode ridge).")
    spec, k, kp, j, models, filler_id = _common(config)
    fit = spec["fit"]
    sender, receiver, _ = models
    init_keys: dict[str, str] = dict(spec["init_keys"])
    ridge = load_ridge(args.ridge_path, torch.device("cpu"), set(init_keys.values()))["maps"]
    reader = init_reader(spec, config.training.seed, sender.hidden_size, receiver.hidden_size)  # same for all variants
    inits = {
        (form, arm): {**ridge[init_keys[arm]], **({} if VARIANTS[(form, arm)][2] is None else reader)} for form, arm in VARIANTS
    }
    lr = float(fit["learning_rate"])
    reader_lrs = sorted(float(value) for value in fit["reader_learning_rates"])
    run = _finetune(
        args,
        config,
        fit,
        "phase1f_fit",
        models,
        lambda ex: fit_inputs(sender, receiver, ex, k, kp, j, filler_id),
        _select_x,
        lambda ex: slice(1, 1 + ex.q_len),
        True,
        j,
        inits,
        {"linear": [lr], "reader": reader_lrs, "reader_emb": reader_lrs},
        {"init_ridge_path": str(args.ridge_path), "init_keys": init_keys, "passage_layer": kp, "filler_id": filler_id},
        param_learning_rates={"W": lr, "b": lr},
        regression=True,
    )
    maps: dict[str, dict[str, torch.Tensor]] = {}
    chosen: dict[str, dict[str, Any]] = {}
    for (form, arm), (name, _, x_p) in VARIANTS.items():
        best = run["best"][(form, arm)]
        _, seen, used_lr = best["rank"]
        key = f"{name}@{k},{j},1f-fit-lr{used_lr:g}-n{seen}"
        maps[key] = best["map"]
        entry = _entry(best, form, arm, key, k, kp, j, float(init_keys[arm].rsplit(",", 1)[1]), init_keys[arm])
        entry.update(dev_mse=best["dev_mse"], dev_r2=best["dev_r2"], reader_learning_rate=None if x_p is None else used_lr)
        chosen[name] = entry
    run["results"]["rule"] = FIT_RULE
    save_json(
        run["output_dir"] / "selection.json",
        {"ridge_path": str(run["output_dir"] / "maps.pt"), "stage": "fit", "rule": FIT_RULE, "filler_id": filler_id, **chosen},
    )
    extra = {"init_ridge_path": str(args.ridge_path), "init_keys": init_keys}
    return _save_finetune(args, run, "v1.0 Phase 1f stage 1 (regression) dev", list(chosen.values()), list(chosen.values()), maps, extra)


def run_phase1f(args: argparse.Namespace, config: ExperimentConfig) -> dict[str, Any]:
    """Stage 2: train the five stage-1 maps (`--selection` = stage-1 selection.json) on the gold NLL as Phase 1e.

    Writes `maps.pt`, `selection_linear.json`, `selection_reader.json` and `selection_reader_emb.json`."""

    if args.selection is None:
        raise SystemExit("--mode phase1f requires --selection (selection.json from --mode phase1f_fit).")
    init = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    spec, k, kp, j, models, filler_id = _common(config)
    task = spec["task"]
    sender, receiver, _ = models
    names = {variant: VARIANTS[variant][0] for variant in VARIANTS}
    stage1 = load_ridge(Path(args.ridge_path or init["ridge_path"]), torch.device("cpu"), {init[n]["key"] for n in names.values()})["maps"]
    lr = float(task["learning_rate"])
    reader_lr = task.get("reader_learning_rate")
    run = _finetune(
        args,
        config,
        task,
        "phase1f",
        models,
        lambda ex: reader_inputs(sender, receiver, ex, k, kp, j, filler_id),
        _select_x,
        lambda ex: slice(1, 1 + ex.q_len),
        True,
        j,
        {variant: stage1[init[name]["key"]] for variant, name in names.items()},
        {"linear": [lr], "reader": [lr], "reader_emb": [lr]},
        {"init_selection": str(args.selection), "init_keys": {n: init[n]["key"] for n in names.values()}, "filler_id": filler_id},
        param_learning_rates=None if reader_lr is None else {name: float(reader_lr) for name in READER_TENSORS},
    )
    maps: dict[str, dict[str, torch.Tensor]] = {}
    chosen: dict[str, dict[str, Any]] = {}
    for (form, arm), name in names.items():
        best = run["best"][(form, arm)]
        _, seen, used_lr = best["rank"]
        key = f"{name}@{k},{j},1f-lr{used_lr:g}-n{seen}"
        maps[key] = best["map"]
        chosen[name] = _entry(best, form, arm, key, k, kp, j, init[name]["lambda"], init[name]["key"])
    common = {"ridge_path": str(run["output_dir"] / "maps.pt"), "channel": "narrow", "rule": phase1.FINETUNE_RULE, "filler_id": filler_id}
    for ctx, noctx in (("linear", "linear_control"), ("reader", "reader_control"), ("reader_emb", "reader_control")):
        save_json(run["output_dir"] / f"selection_{ctx}.json", {**common, "form": ctx, "ctx": chosen[ctx], "noctx": chosen[noctx]})
    extra = {"init_selection": str(args.selection)}
    return _save_finetune(args, run, "v1.0 Phase 1f stage 2 (task loss) dev", list(chosen.values()), list(chosen.values()), maps, extra)
