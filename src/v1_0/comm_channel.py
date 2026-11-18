"""Training-free residual-stream graft primitives for v1.0 Phase 0."""

from __future__ import annotations

from collections.abc import Collection

import torch
import torch.nn.functional as F

from src.models.hybrid_gemma import GemmaCausalLMRunner, LayerRunState


def collect_layer_states(
    runner: GemmaCausalLMRunner,
    input_ids: list[int],
    positions: slice = slice(None),
    layers: Collection[int] | None = None,
) -> tuple[LayerRunState, list[torch.Tensor | None]]:
    """Run every layer once; return the final run state and each layer's output at `positions` ([1, P, H]).

    With `layers`, only those layers' outputs are kept (other entries are None) to bound memory.
    """

    device = runner.model.embed_tokens.weight.device
    state = runner.prepare_from_input_ids(torch.tensor([input_ids], dtype=torch.long, device=device))
    layer_states: list[torch.Tensor | None] = []
    for layer_idx in range(runner.num_layers):
        state = runner.run_layers(state, layer_idx, layer_idx)
        keep = layers is None or layer_idx in layers
        layer_states.append(state.hidden_states[:, positions].clone() if keep else None)
    return state, layer_states


def last_logits(runner: GemmaCausalLMRunner, hidden_states: torch.Tensor) -> torch.Tensor:
    """Return next-token logits at the last position ([1, V])."""

    return runner.logits_from_hidden(hidden_states[:, -1:])[:, -1]


def graft_and_finish(
    runner: GemmaCausalLMRunner,
    state: LayerRunState,
    hidden_k: torch.Tensor,
    layer_k: int,
    positions: slice,
    message: torch.Tensor,
    add: bool = False,
) -> torch.Tensor:
    """Replace (or with `add`, increment) `hidden_k[:, positions]` (layer k output) by `message`,
    run layers k+1..L-1, return last logits. `message` is cast to the hidden dtype and device first."""

    hidden = hidden_k.clone()
    if add:
        hidden[:, positions] += message.to(hidden)
    else:
        hidden[:, positions] = message.to(hidden)
    finished = runner.run_layers(state.with_hidden(hidden), layer_k + 1, runner.num_layers - 1)
    return last_logits(runner, finished.hidden_states)


def score_choices(logits: torch.Tensor, answer_ids: list[int], gold_index: int) -> tuple[bool, float]:
    """Restrict [1, V] logits to the 4 answer tokens; return (argmax == gold, gold NLL) in float32."""

    log_probs = F.log_softmax(logits[0, answer_ids].float(), dim=-1)
    return int(log_probs.argmax()) == gold_index, float(-log_probs[gold_index])
