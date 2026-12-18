"""Audit score/reward separation and collect comparable replay diagnostics."""

import numpy as np
import torch

from .env import board_features
from .phase21 import load, save
from .phase54 import A, PREVIOUS, baseline_folder
from .q_analysis import load_checkpoint
from .q_learning import network_for, td_target
from .q_rewards import RECORD, components, recipe


def describe(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return None
    if not np.isfinite(values).all():
        raise ValueError("Non-finite diagnostics")
    return dict(n=len(values), mean=float(values.mean()), sd=float(values.std()),
                mean_abs=float(np.abs(values).mean()), negative=float(np.mean(values < 0)),
                **dict(zip(("min", "p05", "p25", "median", "p75", "p95", "max"),
                           np.percentile(values, [0, 5, 25, 50, 75, 95, 100]).tolist())))


def distribution(data, source, **arrays):
    for group, mask in (("all", slice(None)), ("terminal", data), ("nonterminal", ~data)):
        for metric, values in arrays.items():
            stats = describe(values[mask])
            if stats:
                yield dict(source=source, group=group, metric=metric, **stats)


def legacy_rows(folder):
    # Exactly five nonoverlapping snapshots of the 200k ring. Never write to A.
    rows = np.zeros(1000000, RECORD)
    for end in range(200000, 1000001, 200000):
        state = torch.load(folder / f"recovery/{end:07}.pt", map_location="cpu", weights_only=False)
        buffer = state["replay"]
        if state["counters"]["placements"] != end or buffer["cursor"] or buffer["count"] != 200000:
            raise ValueError("Unexpected Phase 2.4 replay ring")
        target = rows[end-200000:end]
        for name, index in (("delta", -3), ("terminal", -2), ("truncated", -1)):
            target[name] = buffer["storage"][:, index].numpy()
        del buffer, state
    rows["total"] = rows["delta"]
    rows["score"] = running_scores(rows)
    return rows


def running_scores(rows):
    delta = rows["delta"].reshape(-1, 8)
    term = rows["terminal"].reshape(-1, 8)
    cumulative = delta.cumsum(axis=0)
    base = np.maximum.accumulate(cumulative * term, axis=0)
    cumulative[1:] -= base[:-1]
    return cumulative.ravel()


def check_rows(rows, factor):
    if len(rows) != 1000000 or not np.isin(rows["delta"], [0, 10, 40, 90, 160]).all():
        raise ValueError("Unexpected reward ledger")
    if rows["truncated"][:-8].any() or not np.array_equal(rows["truncated"][-8:], ~rows["terminal"][-8:]):
        raise ValueError("Unrecognized budget cut")
    np.testing.assert_array_equal(rows["score"], running_scores(rows))
    np.testing.assert_allclose(rows["survival"], recipe(factor)["alpha"])
    np.testing.assert_allclose(rows["total"], rows["delta"] + rows["survival"] + rows["shaping"], atol=2e-5)
    if factor in "ABCDE":
        assert not rows["shaping"].any()
    else:
        # Empty starts and zero terminal potential imply zero discounted shaping
        # on every naturally completed game. Boundary-cut games are excluded.
        for lane in rows.reshape(-1, 8).T:
            starts = np.flatnonzero(lane["terminal"]) + 1
            if not len(starts):
                continue
            ends = starts[-1]
            offsets = np.arange(ends) - np.repeat(np.r_[0, starts[:-1]], np.diff(np.r_[0, starts]))
            terms = lane["shaping"][:ends] * .995**offsets
            np.testing.assert_allclose(np.add.reduceat(terms, np.r_[0, starts[:-1]]), 0, atol=5e-5)


@torch.inference_mode()
def final_sample(state, seed, factor, rows):
    config = state["metadata"]["config"]
    online, target = network_for(config).eval(), network_for(config).eval()
    online.load_state_dict(state["online"])
    target.load_state_dict(state["target"])
    buffer = state["replay"]
    if buffer["count"] != 200000 or buffer["cursor"] != 0 or state["updates"] != 247500:
        raise ValueError("Invalid final recovery state")
    data = buffer["storage"]
    rewards = buffer.get("training_rewards", data[:, -3]).float()
    np.testing.assert_array_equal(rewards.numpy(), rows["total"][-200000:])
    np.testing.assert_array_equal(data[:, -3].numpy(), rows["delta"][-200000:])
    indices = np.random.default_rng(seed).choice(len(data), 8192, replace=False)
    # Check shaping against actual current/successor boards, independently of lane counters.
    sub = data[indices[:256]]
    spec = recipe(factor)
    def features(offset):
        return np.array([board_features(v.reshape(20, 10))[-5:-1] for v in sub[:, offset:offset+200].numpy()])
    before, after = features(0), features(222)
    phi = before @ [spec["height"], 0., spec["holes"], spec["bumpiness"]]
    stats = np.zeros((len(sub), 8))
    stats[:, 1:4] = after[:, [0, 2, 3]]
    manual, _ = components(spec, .995, phi, stats, sub[:, -3].numpy(), sub[:, -2].bool().numpy(),
                            sub[:, -1].bool().numpy(), 1)
    np.testing.assert_array_equal(manual["total"], rewards[indices[:256]].numpy())
    values = []
    for idx in np.array_split(indices, 16):
        batch = data[idx]
        q = online(batch[:, :222]).gather(1, batch[:, -4].long()[:, None]).flatten()
        y = td_target(rewards[idx], batch[:, -2].bool(), batch[:, 444:-4].bool(), target(batch[:, 222:444]), .995)
        values.append(torch.stack((q, y-q, batch[:, -2].float())).numpy())
    return np.concatenate(values, axis=1)


def audit_training(folder, original, factor, seed):
    initial = load_checkpoint(original / "models/0000000.pt")["online"]
    baseline = load_checkpoint(baseline_folder(PREVIOUS, seed) / "models/0000000.pt")["online"]
    if not all(torch.equal(v, baseline[k]) for k, v in initial.items()):
        raise ValueError("Initial weights differ from A")
    done = load(original / "done.json")
    if done["metadata"]["seed_range"] != [0, 9999]:
        raise ValueError("Wrong training seed range")
    if factor != A and (len(list((original / "recovery").glob("*.pt"))) != 3 or
                        len(list((original / "recovery").glob("r-*.pt"))) != 2):
        raise ValueError("Wrong recovery retention")
    rows = legacy_rows(original) if factor == A else np.fromfile(original / "rewards.bin", RECORD)
    check_rows(rows, factor)
    stats = list(distribution(rows["terminal"], "placements", **{k: rows[k] for k in
                              ("score", "delta", "survival", "shaping", "total")}))
    sampled = torch.load(original / "recovery/1000000.pt", map_location="cpu", weights_only=False)
    if sampled["metadata"] != done["metadata"]:
        raise ValueError("Recovery metadata differs")
    q, td, terminal = final_sample(sampled, seed, factor, rows)
    stats.extend(distribution(terminal.astype(bool), "final_replay", q=q, td=td))
    if factor != A:
        diagnostic = np.fromfile(original / "diagnostics.bin", "<f4").reshape(-1, 3, 128)
        if len(diagnostic) != 990:
            raise ValueError("Expected 990 sampled optimization batches")
        q, td, terminal = diagnostic.transpose(1, 0, 2).reshape(3, -1)
        stats.extend(distribution(terminal.astype(bool), "training_batches", q=q, td=td))
    sums = {name: rows[name].astype(float).reshape(-1, 1000).sum(axis=1).cumsum().tolist()
            for name in ("delta", "survival", "shaping", "total")}
    save(folder / "diagnostics.json", dict(distributions=stats, cumulative=sums))
