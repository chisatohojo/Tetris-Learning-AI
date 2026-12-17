from copy import deepcopy

import numpy as np

from falling_blocks.baselines import choose_action
from falling_blocks.env import FallingBlocks, Settings
from falling_blocks.q_equivalence import ResearchLane, from_encoded, representative_mask
from falling_blocks.q_variant_training import export_events
from falling_blocks.replay import verify


def test_equivalence_agrees_with_transitions_and_minimum_legal_ids():
    env = FallingBlocks(Settings("B"))
    rng = np.random.default_rng(18)
    observation, info = env.reset(seed=10000)
    duplicate = clearing = 0
    for _ in range(16):
        mask = info["action_mask"].astype(bool)
        expected = {}
        for action in np.flatnonzero(mask):
            after, reward, done, truncated, resulting = deepcopy(env).step(int(action))
            outcome = ((action >= 40), tuple(v.tobytes() for v in after.values()), reward, done, truncated,
                       resulting["lines_cleared"])
            duplicate += int(outcome in expected)
            clearing += resulting["lines_cleared"]
            expected.setdefault(outcome, action)
        selected = representative_mask(observation, mask)
        assert np.all(~selected | mask)
        assert list(np.flatnonzero(selected)) == sorted(expected.values())
        action = choose_action("H-B3", observation, mask, rng)
        observation, _, terminal, _, info = env.step(action)
        if terminal:
            observation, info = env.reset(seed=10001)
    assert duplicate > 0 and clearing > 0


def test_actual_first_line_event_replay(tmp_path):
    lane = ResearchLane(17, (10000, 10099), True)
    rng = np.random.default_rng(18)
    events = {}
    for placements in range(1, 180):
        observation, mask = lane.state()
        public = from_encoded(observation)
        assert mask.any()
        action = choose_action("H-B3", public, mask, rng)
        assert mask[action]
        after, next_mask, _, terminal, _, _, _, new = lane.step(action)
        if not terminal:
            assert np.array_equal(next_mask, representative_mask(from_encoded(after), next_mask))
        for label, seed, trace, lines in new:
            events.setdefault(label, (placements, seed, trace, lines))
        if len(events) == 2:
            break
    assert "first_clear" in events
    output = export_events(events, tmp_path)
    assert output["first_clear"]["lines"] >= 1
    for kind, details in output.items():
        with (tmp_path / details["replay"]).open(encoding="utf-8") as stream:
            assert verify(stream)["reason"] in ("user_quit", "top_out")
