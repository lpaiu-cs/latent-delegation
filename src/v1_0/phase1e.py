"""v1.0 Phase 1e: question-conditioned reader on the narrow channel (plan note §23).

delta = x_q·W + b + Reader(x_q, x_p) is ADDED to the receiver's layer-j output at the question span (the receiver
reads the question only). Variants, trained together by `_finetune`:

- `reader` (ctx): x_q = sender layer-k Q-span states with the passage; x_p = sender layer `passage_layer` states at
  the passage slot with the real passage.
- `reader_emb` (ctx): same x_q; x_p = sender input embeddings (layer -1) at the passage slot.
- `control` (noctx): x_q = sender layer-k Q-span states on the question only; x_p = sender layer `passage_layer`
  states at the passage slot of the wide filler input (BOS + filler × P + question).

`--mode phase1e` writes `selection_reader.json` and `selection_reader_emb.json` for `--mode phase1 --split fresh|test`.
"""

from __future__ import annotations

import argparse
from typing import Any

import torch

from src.models.hybrid_gemma import GemmaCausalLMRunner
from src.v1_0 import phase1
from src.v1_0.comm_data import CommExample, passage_slot, wide_receiver_ids
from src.v1_0.phase1 import FINETUNE_RULE, MAP_ARMS, MapInputs, _chosen, _finetune, _save_finetune, load_ridge, run_to, sender_parts
from src.v1_0.phase1d import EMB_LAYER, filler_token_id
from src.v1_0.run_comm import _q_span
from src.utils.io import ExperimentConfig, save_json


READER_TENSORS = ("Wq", "Wk", "Wv", "Wo")
# (form, arm) -> (selection name, x_q attribute, x_p name)
VARIANTS = {
    ("reader", "ctx"): ("reader", "x_ctx", "passage"),
    ("reader_emb", "ctx"): ("reader_emb", "x_ctx", "emb"),
    ("reader", "noctx"): ("control", "x_noctx", "filler"),
}


def reader_inputs(
    sender: GemmaCausalLMRunner, receiver: GemmaCausalLMRunner, example: CommExample, k: int, kp: int, j: int, filler_id: int
) -> MapInputs:
    """No-grad inputs of the three variants: Q-span `x_ctx` / `x_noctx` at layer k (as `map_inputs`), passage-slot
    `x_p` = {passage: layer kp, emb: input embeddings, filler: layer kp of the filler input}, and the receiver's
    question-only run through layer j. Call under `torch.no_grad()`."""

    layers = sorted({EMB_LAYER, kp, k})
    full = dict(zip(layers, sender_parts(sender, example.sender_ids, slice(None), layers)))  # one sender pass
    slot = passage_slot(example)
    x_noctx = sender_parts(sender, example.receiver_ids, slice(1, 1 + example.q_len), k)[0]
    filler = sender_parts(sender, wide_receiver_ids(example, filler_id), slot, kp)[0]
    state = run_to(receiver, example.receiver_ids, j)
    return MapInputs(
        x_ctx=full[k][_q_span(example)].clone(),
        x_noctx=x_noctx.clone(),
        receiver_state=state,
        r={j: state.hidden_states},
        x_p={"passage": full[kp][slot].clone(), "emb": full[EMB_LAYER][slot].clone(), "filler": filler.clone()},
    )


def init_reader(spec: dict[str, Any], seed: int, h_in: int, h_out: int) -> dict[str, torch.Tensor]:
    """Reader weights: Wq/Wk/Wv from `nn.Linear` default init seeded by `seed`, split into heads; Wo = 0."""

    heads, key_dim, value_dim = int(spec["heads"]), int(spec["key_dim"]), int(spec["value_dim"])
    if key_dim % heads or value_dim % heads:
        raise SystemExit(f"key_dim {key_dim} and value_dim {value_dim} must be divisible by heads {heads}.")
    torch.manual_seed(seed)

    def per_head(width: int) -> torch.Tensor:  # [heads, h_in, width / heads], heads = consecutive output blocks
        weight = torch.nn.Linear(h_in, width, bias=False).weight.detach().T  # [h_in, width]
        return weight.reshape(h_in, heads, width // heads).permute(1, 0, 2).contiguous()

    wq, wk, wv = per_head(key_dim), per_head(key_dim), per_head(value_dim)
    return {"Wq": wq, "Wk": wk, "Wv": wv, "Wo": torch.zeros(value_dim, h_out)}


def run_phase1e(args: argparse.Namespace, config: ExperimentConfig) -> dict[str, Any]:
    """Train reader / reader_emb / control from the ridge maps of `comm.phase1e.init_keys` (`--ridge-path`).

    At 0 examples every variant equals its ridge map (Wo = 0). Logs and stores `reader_share` per variant."""

    if args.ridge_path is None:
        raise SystemExit("--mode phase1e requires --ridge-path (ridge.pt from --mode ridge).")
    spec = config.raw["comm"]["phase1e"]
    k, kp, j = int(spec["sender_layer"]), int(spec["passage_layer"]), int(spec["receiver_layer"])
    init_keys: dict[str, str] = dict(spec["init_keys"])
    for arm in MAP_ARMS:
        if not init_keys[arm].startswith(f"{arm}@{k},{j},"):
            raise SystemExit(f"init key {init_keys[arm]!r} is not a {arm} map from sender layer {k} to receiver layer {j}.")
    sender, receiver, tokenizer = phase1._load_pair(config)  # via the module so tests can substitute models
    filler_id = filler_token_id(tokenizer, config.raw["comm"]["phase1d"]["filler_text"])
    ridge = load_ridge(args.ridge_path, torch.device("cpu"), set(init_keys.values()))["maps"]
    reader = init_reader(spec, config.training.seed, sender.hidden_size, receiver.hidden_size)  # same for all variants
    inits = {(form, arm): {**ridge[init_keys[arm]], **reader} for form, arm in VARIANTS}
    lr = float(spec["learning_rate"])
    reader_lr = float(spec.get("reader_learning_rate", lr))
    run = _finetune(
        args,
        config,
        spec,
        "phase1e",
        (sender, receiver, tokenizer),
        lambda ex: reader_inputs(sender, receiver, ex, k, kp, j, filler_id),
        lambda inputs, form, arm: (getattr(inputs, VARIANTS[(form, arm)][1]), inputs.x_p[VARIANTS[(form, arm)][2]]),
        lambda ex: slice(1, 1 + ex.q_len),
        True,
        j,
        inits,
        {"reader": [lr], "reader_emb": [lr]},
        {"init_ridge_path": str(args.ridge_path), "init_keys": init_keys, "passage_layer": kp, "filler_id": filler_id},
        param_learning_rates={name: reader_lr for name in READER_TENSORS},
    )
    maps_path = run["output_dir"] / "maps.pt"
    maps: dict[str, dict[str, torch.Tensor]] = {}
    chosen: dict[str, dict[str, Any]] = {}
    for (form, arm), (name, _, x_p_name) in VARIANTS.items():
        best = run["best"][(form, arm)]
        _, seen, used_lr = best["rank"]
        key = f"{name}@{k},{j},1e-lr{used_lr:g}-n{seen}"
        maps[key] = best["map"]
        lam = float(init_keys[arm].rsplit(",", 1)[1])
        chosen[name] = {
            **_chosen(best, form, arm, key, k, j, lam, init_keys[arm]),
            "passage_layer": EMB_LAYER if x_p_name == "emb" else kp,
            "reader_learning_rate": reader_lr,
        }
    common = {"ridge_path": str(maps_path), "channel": "narrow", "rule": FINETUNE_RULE, "filler_id": filler_id}
    for ctx in ("reader", "reader_emb"):
        save_json(run["output_dir"] / f"selection_{ctx}.json", {**common, "form": ctx, "ctx": chosen[ctx], "noctx": chosen["control"]})
    extra = {"init_ridge_path": str(args.ridge_path), "init_keys": init_keys}
    return _save_finetune(args, run, "v1.0 Phase 1e dev", list(chosen.values()), list(chosen.values()), maps, extra)
