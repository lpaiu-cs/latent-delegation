"""CLI for v1.0 latent communication: Phase 0 same-model graft sweep; Phase 1a ridge channel (see phase1.py)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from src.models.backbone_loader import load_backbones
from src.models.hybrid_gemma import GemmaCausalLMRunner
from src.utils.io import ensure_dir, export_run_metadata, load_config, save_config_snapshot, save_csv, save_json, save_text
from src.utils.logging_utils import configure_logging, get_logger
from src.utils.seed import seed_everything
from src.v0_9.aggregate_generalization import paired_bootstrap_delta
from src.v1_0.comm_channel import collect_layer_states, graft_and_finish, last_logits, score_choices
from src.v1_0.comm_data import CommExample, answer_token_ids, build_comm_examples


LOGGER = get_logger(__name__)
VARIANTS = ("graft_span", "graft_last", "graft_shuffled")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--mode",
        choices=["phase0", "ridge", "phase1", "phase1b", "phase1c", "wide_oracle", "wide_ridge", "wide_dev", "phase1d", "phase1e", "phase1f_fit", "phase1f"],
        required=True,
        help="phase1d steps: wide_oracle (0), wide_ridge (1), wide_dev (2), phase1d (3), phase1 --split fresh|test (4); "
        "phase1e: reader training from ridge.pt; phase1f_fit (stage 1, --ridge-path) then phase1f (stage 2, --selection)",
    )
    parser.add_argument(
        "--split", choices=["dev", "test", "fresh", "test_rest"], default=None, help="phase0/phase1/wide_oracle; other modes fix their splits"
    )
    parser.add_argument("--layers", type=int, nargs="+", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report-path", default=None)
    parser.add_argument(
        "--max-examples", type=int, default=None, help="cap examples (smoke runs); phase1b/phase1c/phase1d cap BOTH train and dev; phase1e too"
    )
    parser.add_argument(
        "--ridge-path", default=None, help="phase1/phase1b/phase1d: map file (overrides the selection's ridge_path); phase1c/phase1e/phase1f_fit/wide_dev: ridge.pt"
    )
    parser.add_argument(
        "--selection",
        default=None,
        help="phase1 --split test|fresh: selection json of a dev/phase1b/phase1c/phase1d run; phase1b: initial maps (Phase 1a "
        "dev); wide_ridge: step-0 selection.json (receiver_layer); phase1d: wide_dev selection.json",
    )
    parser.add_argument(
        "--reference-rows", default=None, help="phase1 --split test|fresh: rows.jsonl of another run on the same split to compare with"
    )
    return parser.parse_args(argv)


def donor_index(examples: list[CommExample], index: int) -> int:
    """Previous example (cyclically) whose article id differs from `examples[index]`."""

    for step in range(1, len(examples)):
        candidate = (index - step) % len(examples)
        if examples[candidate].article_id != examples[index].article_id:
            return candidate
    raise ValueError("graft_shuffled needs at least two distinct article ids.")


def _q_span(example: CommExample) -> slice:
    return slice(len(example.sender_ids) - example.q_len, len(example.sender_ids))


def _recovery(floor: float, graft: float, ceiling: float) -> float | None:
    gap = ceiling - floor
    return None if abs(gap) < 1e-9 else (graft - floor) / gap


def score_example(
    runner: GemmaCausalLMRunner,
    example: CommExample,
    sender_span: list[torch.Tensor],
    donor_span: list[torch.Tensor],
    layers: list[int],
    answer_ids: list[int],
) -> dict[str, tuple[bool, float]]:
    """Score floor, ceiling and the three graft variants at each layer, given per-layer sender/donor Q-span states."""

    state, receiver_states = collect_layer_states(runner, example.receiver_ids)
    m = example.q_len
    n = min(m, donor_span[0].shape[1])
    scores = {
        "floor": score_choices(last_logits(runner, receiver_states[-1]), answer_ids, example.gold_index),
        "ceiling": score_choices(last_logits(runner, sender_span[-1]), answer_ids, example.gold_index),
    }
    for k in layers:
        grafts = {
            "graft_span": (slice(1, 1 + m), sender_span[k]),
            "graft_last": (slice(m, m + 1), sender_span[k][:, -1:]),
            "graft_shuffled": (slice(1 + m - n, 1 + m), donor_span[k][:, -n:]),
        }
        for variant, (positions, message) in grafts.items():
            logits = graft_and_finish(runner, state, receiver_states[k], k, positions, message)
            scores[f"{variant}@{k}"] = score_choices(logits, answer_ids, example.gold_index)
    return scores


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    return sum(float(row[key]) for row in rows) / max(1, len(rows))


def _select_layer(per_layer: dict[str, Any], num_layers: int, exclude_last: int) -> int | None:
    candidates = [int(k) for k in per_layer if int(k) <= num_layers - 1 - exclude_last]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda k: (-per_layer[str(k)]["graft_span"]["accuracy"], per_layer[str(k)]["graft_span"]["nll"], k),
    )


def _report(results: dict[str, Any]) -> str:
    arms = results["arms"]
    lines = [
        f"# v1.0 Phase 0 ({results['split']})",
        "",
        f"- Model: `{results['model']}` ({results['num_layers']} layers), examples: {results['example_count']}, "
        f"skipped for length: {results['skipped_for_length']}",
        f"- floor acc {arms['floor']['accuracy']:.3f} / NLL {arms['floor']['nll']:.3f}; "
        f"ceiling acc {arms['ceiling']['accuracy']:.3f} / NLL {arms['ceiling']['nll']:.3f}",
        f"- Selected layer (dev rule): {results['selected_layer']}",
        "",
        "| k | span acc | span R_acc | last acc | shuffled acc |",
        "|---|---|---|---|---|",
    ]
    for k, row in results["per_layer"].items():
        r_acc = row["graft_span"]["recovery_acc"]
        lines.append(
            f"| {k} | {row['graft_span']['accuracy']:.3f} | {'n/a' if r_acc is None else f'{r_acc:.3f}'} "
            f"| {row['graft_last']['accuracy']:.3f} | {row['graft_shuffled']['accuracy']:.3f} |"
        )
    lines += ["", "## Gates (reported, not enforced)", ""]
    for k, gates in results["gates"].items():
        lines.append(f"- k={k}: " + ", ".join(f"{name}={value}" for name, value in gates.items()))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run Phase 0 (or dispatch to Phase 1a modes) and write results, summary, per-example rows, sample ids and metadata."""

    configure_logging()
    args = parse_args(argv)
    if args.mode != "phase0":
        # Local import: phase1 imports helpers from this module.
        from src.v1_0.phase1 import run_phase1, run_phase1b, run_phase1c, run_ridge
        from src.v1_0.phase1d import run_phase1d, run_wide_dev, run_wide_oracle, run_wide_ridge
        from src.v1_0.phase1e import run_phase1e
        from src.v1_0.phase1f import run_phase1f, run_phase1f_fit

        runner = {
            "ridge": run_ridge,
            "phase1": run_phase1,
            "phase1b": run_phase1b,
            "phase1c": run_phase1c,
            "wide_oracle": run_wide_oracle,
            "wide_ridge": run_wide_ridge,
            "wide_dev": run_wide_dev,
            "phase1d": run_phase1d,
            "phase1e": run_phase1e,
            "phase1f_fit": run_phase1f_fit,
            "phase1f": run_phase1f,
        }[args.mode]
        return runner(args, load_config(args.config))
    if args.split is None:
        raise SystemExit("--mode phase0 requires --split dev|test.")
    if args.split == "test" and args.layers is None:
        raise SystemExit("--split test requires explicit --layers (the test split must not select layers).")
    config = load_config(args.config)
    phase0 = config.raw["comm"]["phase0"]
    seed_everything(config.training.seed)

    model_key = phase0["model"]
    backbones = load_backbones(config, load_large=model_key == "large", load_small=model_key == "small")
    model = backbones.large_model if model_key == "large" else backbones.small_model
    model.eval()
    runner = GemmaCausalLMRunner(model)
    num_layers = runner.num_layers
    if args.layers is not None:
        layers = args.layers
    elif phase0["layers"] == "all":
        layers = list(range(num_layers))
    else:
        layers = list(phase0["layers"])
    if any(not 0 <= k < num_layers for k in layers):
        raise SystemExit(f"--layers must lie in [0, {num_layers - 1}]")

    examples, slice_definition, sample_metadata = build_comm_examples(config, backbones.tokenizer, args.split)
    if args.max_examples is not None:
        examples = examples[: args.max_examples]
        sample_metadata = sample_metadata[: args.max_examples]
    answer_ids = answer_token_ids(backbones.tokenizer)

    output_dir = ensure_dir(args.output_dir)
    save_config_snapshot(output_dir / "config_snapshot.yaml", config)
    export_run_metadata(
        output_dir / "metadata.json",
        config,
        {"stage": "v1_0_phase0", "split": args.split, "model": model_key, "layers": layers, "config_path": args.config},
    )
    save_json(output_dir / "sample_ids.json", {"slice_definition": slice_definition, "samples": sample_metadata})

    rows: list[dict[str, Any]] = []
    previous: tuple[int, list[torch.Tensor]] | None = None
    with torch.no_grad():
        for index, example in enumerate(examples):
            _, sender_span = collect_layer_states(runner, example.sender_ids, _q_span(example))
            donor = donor_index(examples, index)
            # Donor is usually the previous example; recompute only on a miss (e.g. wrap-around) to stream.
            if previous is not None and previous[0] == donor:
                donor_span = previous[1]
            else:
                _, donor_span = collect_layer_states(runner, examples[donor].sender_ids, _q_span(examples[donor]))
            scores = score_example(runner, example, sender_span, donor_span, layers, answer_ids)
            previous = (index, sender_span)
            row: dict[str, Any] = {
                "example_id": example.example_id,
                "article_id": example.article_id,
                "gold_index": example.gold_index,
                "donor_id": examples[donor].example_id,
            }
            for arm, (correct, nll) in scores.items():
                row[f"{arm}_correct"] = int(correct)
                row[f"{arm}_nll"] = nll
            rows.append(row)
            LOGGER.info("phase0 %s %d/%d", args.split, index + 1, len(examples))

    arms = {arm: {"accuracy": _mean(rows, f"{arm}_correct"), "nll": _mean(rows, f"{arm}_nll")} for arm in ("floor", "ceiling")}
    per_layer: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    for k in layers:
        per_layer[str(k)] = {}
        for variant in VARIANTS:
            accuracy = _mean(rows, f"{variant}@{k}_correct")
            nll = _mean(rows, f"{variant}@{k}_nll")
            metrics = {
                "accuracy": accuracy,
                "nll": nll,
                "recovery_acc": _recovery(arms["floor"]["accuracy"], accuracy, arms["ceiling"]["accuracy"]),
                "recovery_nll": _recovery(arms["floor"]["nll"], nll, arms["ceiling"]["nll"]),
            }
            per_layer[str(k)][variant] = metrics
            summary_rows.append({"layer": k, "variant": variant, **metrics})

    selected_layer = (
        _select_layer(per_layer, num_layers, phase0["exclude_last_layers_for_selection"]) if args.split == "dev" else None
    )
    report_layers = layers if args.split == "test" else ([] if selected_layer is None else [selected_layer])
    gap_ok = arms["ceiling"]["accuracy"] - arms["floor"]["accuracy"] >= phase0["min_gap"]
    bootstrap: dict[str, Any] = {}
    gates: dict[str, Any] = {}
    for k in report_layers:
        bootstrap[str(k)] = {
            f"{variant}_minus_floor": {
                metric: paired_bootstrap_delta(
                    [float(row[f"{variant}@{k}_{metric}"]) for row in rows],
                    [float(row[f"floor_{metric}"]) for row in rows],
                    num_samples=phase0["bootstrap_samples"],
                    seed=phase0["bootstrap_seed"],
                )
                for metric in ("correct", "nll")
            }
            for variant in ("graft_span", "graft_shuffled")
        }
        recovery = per_layer[str(k)]["graft_span"]["recovery_acc"]
        gates[str(k)] = {
            "gap_ok": gap_ok,
            "recovery_ok": recovery is not None and recovery >= phase0["min_recovery"],
            "shuffled_not_above_floor": bootstrap[str(k)]["graft_shuffled_minus_floor"]["correct"]["ci_low"] <= 0.0,
        }

    results = {
        "mode": args.mode,
        "split": args.split,
        "model": model_key,
        "num_layers": num_layers,
        "layers": layers,
        "slice_definition": slice_definition,
        "example_count": len(rows),
        "skipped_for_length": slice_definition["skipped_for_length"],
        "arms": arms,
        "per_layer": per_layer,
        "selected_layer": selected_layer,
        "bootstrap": bootstrap,
        "gates": gates,
    }
    save_json(output_dir / "results.json", results)
    save_csv(output_dir / "summary.csv", summary_rows)
    save_csv(output_dir / "per_example.csv", rows)
    if args.report_path:
        ensure_dir(Path(args.report_path).parent)
        save_text(args.report_path, _report(results))
    return results


if __name__ == "__main__":
    main()
