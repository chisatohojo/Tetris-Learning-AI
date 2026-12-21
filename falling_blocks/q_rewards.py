"""Phase 5.4–5.5 reward accounting. No change to the environment or MLP inputs."""

import numpy as np

LINE_TOTALS = {"A": (1, 11, 41, 91, 161), "B": (1, 11, 41, 121, 241),
               "C": (1, 11, 41, 91, 321)}


def line_lut(totals):
    """Game delta -> training total. Only game points are ever byte-sized."""
    if tuple(totals) not in LINE_TOTALS.values():
        raise ValueError("Unknown line rewards")
    lut = np.full(161, np.nan, dtype=np.float32)
    lut[[0, 10, 40, 90, 160]] = totals
    return lut

# Each transition retains actual episode score, game delta and separate learning terms.
RECORD = np.dtype([("score", "<i4"), ("delta", "u1"), ("survival", "<f4"),
                   ("shaping", "<f4"), ("total", "<f4"), ("terminal", "?"), ("truncated", "?")])
RECIPES = {
    "A": (0., 0., 0., 0.), "B": (.01, 0., 0., 0.), "C": (.1, 0., 0., 0.),
    "D": (.5, 0., 0., 0.), "E": (1., 0., 0., 0.),
    "F": (0., -.5, 0., 0.), "G": (0., 0., -.5, 0.),
    "H": (0., 0., 0., -.5), "I": (0., -.5, -.5, -.5),
}


def recipe(key):
    alpha, h, m, b = RECIPES[key]
    return dict(factor=key, alpha=alpha, holes=h, height=m, bumpiness=b)


def components(spec, gamma, previous, stats, delta, terminal, truncated, placed):
    # stats are collected from the locked board before any lane reset.
    future = (spec["holes"] * stats[:, 2] + spec["height"] * stats[:, 1]
              + spec["bumpiness"] * stats[:, 3])
    future[terminal] = 0
    bonus = np.asarray(placed) * spec["alpha"]
    shaping = gamma * future - previous
    rows = np.empty(len(delta), RECORD)
    rows["score"], rows["delta"] = stats[:, 5], delta
    rows["survival"], rows["shaping"] = bonus, shaping
    rows["total"] = delta + bonus + shaping
    rows["terminal"], rows["truncated"] = terminal, truncated
    return rows, future


def resume_file(stack, path, length):
    stream = stack.enter_context(path.open("a+b"))
    if stream.seek(0, 2) < length:
        raise ValueError(f"Missing reward journal history: {path.name}")
    stream.truncate(length)
    stream.seek(length)
    return stream


class Journal:
    def __init__(self, stack, folder, counters, config, workers):
        self.spec = config["reward_experiment"]
        self.lut = line_lut(config["line_rewards"]) if "line_rewards" in config else None
        if self.lut is not None and (config.get("afterstate")!="D" or self.spec!=recipe("E")
                                     or "after_td" in config):
            raise ValueError("Line rewards require AS-D one-step")
        if self.spec != recipe(self.spec["factor"]):
            raise ValueError("Unexpected reward coefficients")
        self.gamma = config["conditions"]["DQN-C"][1]
        self.previous = counters.setdefault("potentials", [0.] * workers)
        self.counters = counters
        length = counters["placements"] - counters.get("journal_start", 0)
        self.transitions = resume_file(stack, folder / "rewards.bin", length * RECORD.itemsize)
        batches = counters.setdefault("diagnostic_batches", 0) - counters.get("diagnostic_start", 0)
        size = batches * 3 * config["batch_size"] * 4
        self.diagnostics = resume_file(stack, folder / "diagnostics.bin", size)

    def append(self, stats, delta, terminal, truncated):
        # Lane.step enforces exactly one lock per transition, including top-out.
        rows, future = components(self.spec, self.gamma, self.previous[:len(delta)], stats, delta,
                                  terminal, truncated, 1)
        if self.lut is not None:
            rows["total"] = self.lut[rows["delta"]]
            if not np.array_equal(rows["delta"], delta) or not np.isfinite(rows["total"]).all():
                raise ValueError("Invalid game points")
        self.previous[:len(delta)] = future.tolist()
        self.transitions.write(rows.tobytes())
        return rows["total"].copy()

    def flush(self, learner, length):
        if learner.updates and length:
            sample = learner.diagnostic.cpu().numpy()
            if not np.isfinite(sample).all():
                raise FloatingPointError("Non-finite Q / TD sample")
            self.diagnostics.write(sample.tobytes())
            self.counters["diagnostic_batches"] += 1
        self.diagnostics.flush()
        self.transitions.flush()
