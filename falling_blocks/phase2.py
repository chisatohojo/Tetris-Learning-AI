"""Phase 2 pilot, recoverable training, and held-out comparison."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "train", "evaluate", "all"])
    parser.add_argument("--config", type=Path, default=Path("configs/phase2.json"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/phase1.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase2-formal"))
    parser.add_argument("--pilot-file", type=Path, default=Path("configs/phase2-execution.json"))
    parser.add_argument("--baselines", type=Path, default=Path("artifacts/phase1-formal/episodes.csv"))
    parser.add_argument("--condition")
    parser.add_argument("--until", type=int)
    args = parser.parse_args()
    from .evaluation import read_protocol
    from .q_training import atomic_json, train

    config = json.loads(args.config.read_text(encoding="utf-8"))
    protocol = read_protocol(args.protocol)
    if config["schema"] != 1 or sorted(set(config["checkpoints"])) != config["checkpoints"]:
        parser.error("Invalid Phase 2 settings")
    if args.condition and args.condition not in config["conditions"]:
        parser.error("Unknown condition")
    if args.stage in {"all", "pilot", "evaluate"} and (args.condition is not None or args.until is not None):
        parser.error("--condition and --until apply only to train")
    if args.stage == "pilot":
        args.output.mkdir(parents=True, exist_ok=True)
        short = {**config, "pieces": 2400, "checkpoints": [0, 2400],
                 "learning_starts": 256, "epsilon_start": 0.45, "epsilon_end": 0.45,
                 "log_interval": 800}
        rows = []
        for workers in (1, 2, 4, 8):
            for inference in ("cpu", "cuda"):
                result = train(short, "DDQN-B", args.output / f"{workers}-{inference}", workers,
                               inference, protocol["seeds"]["validation"], checkpoints=False)
                rows.append({"workers": workers, "inference": inference,
                             **{key: result[key] for key in ("pieces_per_s", "elapsed_s", "updates",
                                                             "peak_torch_vram_bytes")}})
        selected = max(rows, key=lambda row: row["pieces_per_s"])
        atomic_json(args.output / "selection.json", {
            "trials": rows, "selected": selected, "projected_training_s": 6 * config["pieces"] / selected["pieces_per_s"],
        })
        return
    if args.stage in {"train", "all"}:
        from functools import partial
        from .q_analysis import evaluate_validation20

        selection = json.loads(args.pilot_file.read_text(encoding="utf-8"))["selected"]
        conditions = [args.condition] if args.condition else config["conditions"]
        for condition in conditions:
            train(config, condition, args.output / condition, selection["workers"],
                  selection["inference"], protocol["seeds"]["train"], until=args.until,
                  on_checkpoint=partial(evaluate_validation20, args.output, protocol, condition))
    if args.stage in {"evaluate", "all"}:
        from .q_analysis import evaluate_models
        evaluate_models(config, protocol, args.output, args.baselines)


if __name__ == "__main__":
    main()
