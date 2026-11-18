"""Repeat the two frozen-receiver experiments with paired training orders."""
import argparse
from pathlib import Path

import yaml

from src.utils.io import load_config
from src.v1_0.phase1 import run_phase1c
from src.v1_0.text_note_comparison import OUT

SPEC = Path("configs/v1_0/text_note_seeds.yaml")
ROOT = OUT / "order_replication"


def main():
    """Run one stage for one of the prespecified training-order seeds."""
    options = yaml.safe_load(SPEC.read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["latent", "text", "evaluate"])
    parser.add_argument("seed", type=int, choices=options["order_seeds"])
    args = parser.parse_args()
    target = ROOT / str(args.seed)
    params = yaml.safe_load(Path(options["base"]).read_text())
    if args.stage == "latent":
        config = load_config(params["base"])
        spec = config.raw["comm"]["phase1c"]
        spec.update(forms={"linear": spec["forms"]["linear"]}, order_seed=args.seed)
        run_phase1c(argparse.Namespace(config=params["base"], max_examples=None,
                        output_dir=target / "latent", report_path=None, ridge_path=options["ridge"]), config)
    elif args.stage == "text":
        from src.v1_0.text_note_comparison import main as train_text
        train_text(order_seed=args.seed, run_dir=target / "text")
    else:
        from src.v1_0.text_note_holdout import evaluate
        evaluate(yaml.safe_load(Path("configs/v1_0/text_note_holdout.yaml").read_text()), replica=target)


if __name__ == "__main__":
    main()
