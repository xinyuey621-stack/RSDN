"""Recompute official test rankings from a frozen scalable RSDN run."""
import argparse
import json
from pathlib import Path

from .data import load_graph, make_synthetic
from .downstream import test_saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, help="Override the existing local OGB data root")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=65536)
    parser.add_argument("--query-batch-size", type=int, default=64)
    args = parser.parse_args()
    config = json.loads((args.run_dir / "config.json").read_text())
    if config["synthetic"]:
        graph = make_synthetic(seed=config["seed"], directed=config["dataset"] == "ogbl-citation2")
    else:
        data_root = args.data_root if args.data_root is not None else Path(config["data_root"])
        graph = load_graph(config["dataset"], data_root, Path(config["cache_dir"]), download=False)
    result = test_saved(args.run_dir, graph, device=args.device, batch_size=args.batch_size,
                        query_batch_size=args.query_batch_size)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
