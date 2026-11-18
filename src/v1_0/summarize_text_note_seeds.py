"""Estimate paired channel differences over fixed questions and training-order seeds."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from src.v1_0.report_text_note_comparison import ROOT as ORIGINAL

SPEC = Path("configs/v1_0/text_note_seeds.yaml")


def paired_delta(differences: np.ndarray, articles: list[str], draws: int, seed: int) -> dict:
    """Average seeds within question, then resample passages without splitting their questions."""
    assert differences.ndim == 2 and differences.shape[1] == len(articles)
    groups = defaultdict(list)
    for article, delta in zip(articles, differences.mean(axis=0), strict=True):
        groups[article].append(delta)
    totals = np.asarray([sum(values) for values in groups.values()])
    sizes = np.asarray([len(values) for values in groups.values()])
    indices = np.random.default_rng(seed).integers(len(groups), size=(draws, len(groups)))
    distribution = totals[indices].sum(axis=1) / sizes[indices].sum(axis=1)
    lower, upper = np.quantile(distribution, [.025, .975])
    return dict(delta=float(differences.mean()), lower=float(lower), upper=float(upper))


def read_rows(path: Path) -> list[dict]:
    """Read an ordered set of stored item-level outcomes."""
    if path.suffix == ".csv":
        with path.open(encoding="utf8", newline="") as file:
            return list(csv.DictReader(file))
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def main() -> None:
    """Check seed outputs against the original slice and write the final estimate and decision."""
    cfg = yaml.safe_load(SPEC.read_text())
    output = ORIGINAL / "order_replication"
    seeds = [42, *cfg["order_seeds"]]
    report = {}
    for split in ("high", "middle"):
        historic = "high_rows.jsonl" if split == "high" else "per_example.csv"
        original_rows = read_rows(ORIGINAL / historic)
        ids = [row["example_id"] for row in original_rows]
        articles = [row["article_id"] for row in original_rows]
        assert len(ids) == len(set(ids))
        if split == "high":
            manifest = json.loads((ORIGINAL / "high_manifest.json").read_text())
            assert ids == [f"high-test:{i}" for i in manifest["indices"]]
            assert len(set(articles)) == manifest["selected_articles"]
        deltas = []
        seed_results = {}
        for seed in seeds:
            rows = original_rows if seed == 42 else read_rows(output / str(seed) / f"{split}_rows.jsonl")
            assert ids == [r["example_id"] for r in rows] and articles == [r["article_id"] for r in rows]
            text_key = "correct" if seed == 42 and split == "middle" else "text"
            latent = np.asarray([int(r["latent"]) for r in rows])
            text = np.asarray([int(r[text_key]) for r in rows])
            assert np.isin(latent, [0, 1]).all() and np.isin(text, [0, 1]).all()
            delta = latent - text
            interval = paired_delta(delta[None, :], articles, cfg["bootstrap_draws"], cfg["bootstrap_seed"])
            seed_results[seed] = dict(latent=int(latent.sum()), text=int(text.sum()), **interval)
            if split == "high":
                seed_results[seed]["latent_noctx"] = sum(int(r["latent_noctx"]) for r in rows)
            deltas.append(delta)
        combined = paired_delta(np.stack(deltas), articles, cfg["bootstrap_draws"], cfg["bootstrap_seed"])
        positive = all(x.mean() > 0 for x in deltas) and combined["lower"] > 0
        negative = all(x.mean() < 0 for x in deltas) and combined["upper"] < 0
        report[split] = dict(n=len(ids), articles=len(set(articles)), per_seed=seed_results, mean=combined,
                             decision="latent" if positive else "text" if negative else "inconclusive")
    (output / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

