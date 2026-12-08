"""Resolve a matched 128-update experiment from the released Long expert."""
import argparse
from pathlib import Path

import yaml

from scripts.chunk_recipes import load_recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("outputs/literature-screen"))
    args = parser.parse_args()
    for objective in ("mf", "endpoint_shortcut"):
        output = args.directory / objective
        output.mkdir(parents=True, exist_ok=True)
        train = yaml.safe_load(Path("config/libero_long_mean_flow.yaml").read_text())
        train["project"].update(name=objective, output_dir=str(output.parent), save_interval=129)
        train["data"].update(max_steps=128, batch_size=8)
        train["train"].update(gradient_accumulation_steps=1, warmup_steps=8)
        train["model"]["mean_flow_objective"] = objective
        evaluate = load_recipe("baseline")
        evaluate["eval"]["finetuned_checkpoint"] = str(output / "checkpoint_final.pt")
        for filename, config in (("train.yaml", train), ("eval.yaml", evaluate)):
            path = output / filename
            if path.exists() and yaml.safe_load(path.read_text()) != config:
                raise ValueError(f"Settings changed for {path}")
            path.write_text(yaml.safe_dump(config, sort_keys=False))


if __name__ == "__main__":
    main()
