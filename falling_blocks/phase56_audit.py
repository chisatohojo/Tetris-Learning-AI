"""Independent consistency checks for archived Phase 5.6 runs."""
from .phase56 import OUTPUT, FACTORS, load, save, location

import numpy as np
import torch

from .afterstate import HEADER, WIDTH, LIMIT, ROWS, SCORES
from .phase54_evaluation import check_panel, select
from .phase5_catalog import csv_rows
from .q_variant_training import load_recovery
from .replay import verify


def check_links(rows, lanes, start):
    """Compare every available intra-episode pair of successive replay entries."""
    # Every formal log and save interval is divisible by the lane count.
    # End the check before the final lane group, whose successor was not sampled.
    indices = np.arange(start, min(start + 4096, len(rows) - lanes))
    indices = indices[rows[indices, -2] == 0]
    current = rows[indices]
    successor = rows[indices + lanes]
    delta = current[:, HEADER:WIDTH].reshape(-1, LIMIT, 7)
    match = (delta[:, :, 4] > 0) & ((delta[:, :, 6] & 127) == successor[:, -4, None])
    if not (match.sum(1) == 1).all():
        raise ValueError("Selected action missing or duplicated in predecessor")
    selected = delta[match]
    code, flags = selected[:, 5], selected[:, 6]
    np.testing.assert_array_equal(SCORES[code], successor[:, -3])
    np.testing.assert_array_equal(flags >= 128, successor[:, -2])
    board = np.pad(current[:, :200], ((0, 0), (0, 10)))
    ix = np.arange(len(board))
    board[ix[:, None], selected[:, :4]] = selected[:, 4:5]
    cleared = board.reshape(-1, 21, 10)[ix[:, None], ROWS[code]]
    np.testing.assert_array_equal(cleared.reshape(-1, 200), successor[:, :200])
    aux = current[:, 222:HEADER].reshape(-1, 2, 25)[ix, (successor[:, -4] >= 40).astype(int)]
    np.testing.assert_array_equal(aux, successor[:, WIDTH:WIDTH+25])
    np.testing.assert_array_equal(aux[:, :16], successor[:, 205:221])
    np.testing.assert_array_equal(aux[:, 16], successor[:, 200])
    known = aux[:, 21:25] != 0
    np.testing.assert_array_equal(aux[:, 17:21], np.where(known, successor[:, 201:205], 0))
    return len(ix)


def audit():
    torch.set_num_threads(1)
    manifest = load(OUTPUT / "manifest.json")
    results = []
    for factor in FACTORS:
        for root in manifest["roots"]:
            run = location(OUTPUT, factor, root)
            state = load_recovery(run / "recovery")
            lanes = state["metadata"]["workers"]
            if state["replay"]["cursor"] != 0 or state["updates"] != 247500 or 1000 % lanes:
                raise ValueError("Expected aligned final replay")
            rows = state["replay"]["storage"].numpy()
            links = sum(check_links(rows, lanes, i) for i in range(0, len(rows), 4096))
            if not (rows[:-lanes, -1] == 0).all() or not (rows[-lanes:, -1] + rows[-lanes:, -2] == 1).all():
                raise ValueError("Invalid final truncations")
            del rows, state
            points = manifest["base"]["checkpoints"]
            if [int(p.stem) for p in sorted((run / "models").glob("*.pt"))] != points:
                raise ValueError("Missing lightweight model")
            folder = run / "evaluation"
            validation = csv_rows(folder / "validation.csv")
            scores = []
            for record in validation:
                step = int(record["placements"])
                games = load(folder / f"validation-{step:07}.json")
                check_panel(games, 10000, 100)
                scores.append(dict(placements=step, **{k:sum(r[k] for r in games)/100
                                                     for k in ("score", "pieces", "lines")}))
            if [r["placements"] for r in scores] != points or select(scores) != load(folder / "choice.json"):
                raise ValueError("Checkpoint selection mismatch")
            events = list((run / "events").glob("*.jsonl"))
            for event in events:
                with event.open(encoding="utf-8") as stream:
                    verify(stream)
            results.append(dict(factor=factor, root=root, links=links, events=len(events)))
    save(OUTPUT / "analysis/audit.json", results)


if __name__ == "__main__":
    audit()
