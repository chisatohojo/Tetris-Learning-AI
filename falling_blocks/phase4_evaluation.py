"""Evaluate Phase 4 with the same validation and S/L runners as Phase 2.4."""

import torch

from .experiment import write_csv
from .phase21 import load, save
from .q_study_evaluation import benchmark, best_validation, validate_step
from .q_training import exclusive


def evaluate(folder, protocol, config):
    status = load(folder / "done.json")
    if (status["metadata"]["config"] != config or status["placements"] != 1_000_000
            or status["updates"] != 247_500):
        raise ValueError("Training is inconsistent with the frozen Phase 4 recipe")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    evaluation = folder / "evaluation"
    with exclusive(evaluation):
        done = evaluation / "done.json"
        if done.exists():
            return load(done)
        v_first, v_last = protocol["seeds"]["validation"]
        b_first = protocol["seeds"]["final"][0]
        small, large = [], []
        for point in config["checkpoints"]:
            data = validate_step(folder, point, v_first)
            if sorted(row["seed"] for row in data["100"]["rows"]) != list(range(v_first, v_last + 1)):
                raise ValueError("Unexpected validation seed panel")
            small.append(data["20"])
            large.append({name: value for name, value in data["100"].items() if name != "rows"})
        write_csv(evaluation / "validation20.csv", small)
        write_csv(evaluation / "validation100.csv", large)
        selected = best_validation(large)
        choice = evaluation / "choice.json"
        if choice.exists() and load(choice) != selected:
            raise ValueError("Validation selection changed")
        if not choice.exists():
            save(choice, selected)
        points = sorted({config["pieces"], selected["placements"]})
        rows = []
        for point in points:
            for split, budget in protocol["conditions"].items():
                sample = benchmark(folder, point, split, budget, b_first)["rows"]
                expected = list(range(b_first, b_first + budget["episodes"]))
                if sorted(row["seed"] for row in sample) != expected:
                    raise ValueError(f"Unexpected formal seed panel for {split}")
                rows.extend({**row, "placements": point, "root_seed": config["seed"]} for row in sample)
        write_csv(evaluation / "episodes.csv", rows)
        result = {"selected": selected, "evaluated": points, "episodes": len(rows)}
        save(done, result)
        return result
