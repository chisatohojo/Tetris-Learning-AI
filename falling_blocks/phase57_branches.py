"""Intervene on validation skips with independent copies of the same bag stream."""
from copy import deepcopy
from hashlib import sha256
from itertools import zip_longest

from .phase57 import M, folder, load, save
import numpy as np

from .env import FallingBlocks, Settings
from .phase57_evaluation import decision, model, snapshot
from .phase5_behavior import FEATURES, geometry
from .q_collection import encode

HORIZONS = (5,10,20,50,100,500)


def shuffled(groups):
    for items in zip_longest(*groups):
        yield from (i for i in items if i is not None)


def schedule(games):
    ordered = []
    for seed in np.random.default_rng(5703).permutation(sorted(games)).tolist():
        rng = np.random.default_rng([5703,seed])
        passes = games[seed]["passes"]
        groups = [rng.permutation([i for i in passes if i//250==j]).tolist()
                  for j in rng.permutation(4)]
        ordered.append([(seed,i) for i in shuffled(groups)])
    return shuffled(ordered)


def reset(seed):
    if not 10000 <= seed < 10100:
        raise ValueError("Intervention requires validation seed")
    env = FallingBlocks(Settings("B"))
    obs, info = env.reset(seed=seed)
    return env, obs, info


def extract(games, limit=200):
    streams, seen, selected = {}, set(), []
    for seed, index in schedule(games):
        if seed not in streams:
            streams[seed] = (*reset(seed), 0)
        env, obs, info, start = streams[seed]
        if start > index:
            env, obs, info = reset(seed)
            start = 0
        for a in bytes.fromhex(games[seed]["actions"])[start:index]:
            obs, _, done, _, info = env.step(a)
            if done:
                raise ValueError("Sampling after top-out")
        streams[seed] = env,obs,info,index
        digest = fingerprint(obs,info)
        if digest not in seen:
            selected.append(dict(seed=seed,index=index,digest=digest))
            seen.add(digest)
            if len(selected) == limit:
                break
    return selected


def fingerprint(obs,info):
    return sha256(encode(obs).tobytes()+info["action_mask"].tobytes()).hexdigest()


def forks(env):
    # Hidden state used only for integrity checks, never sent to policy.
    a,b = deepcopy(env),deepcopy(env)
    for copy in (a,b):
        left,right = env.engine,copy.engine
        if (right.randomizer is left.randomizer or right.queue.randomizer is not right.randomizer
                or left.randomizer.rng.bit_generator.state != right.randomizer.rng.bit_generator.state
                or left.randomizer.index != right.randomizer.index or left.queue.queue != right.queue.queue):
            raise ValueError("Bag or queue copy failed")
        np.testing.assert_array_equal(left.randomizer.bag,right.randomizer.bag)
        np.testing.assert_array_equal(encode(left._get_obs()), encode(right._get_obs()))
    return a,b


def rollout(env, policy, action, prediction, follow=None):
    actions = bytearray()
    scores, lines, boards = [], [], []
    for i in range(500):
        if i:
            action = policy(obs,info["action_mask"],None)
        if follow is not None and i<len(follow) and action != follow[i]:
            raise ValueError("Branch A diverged from recorded validation")
        actions.append(action)
        obs, score, terminal, _, info = env.step(action)
        scores.append(score)
        lines.append(info["lines_cleared"])
        boards.append(np.packbits(obs["board"] != 0))
        if terminal:
            break
    if follow is not None and len(actions)<min(500,len(follow)):
        raise ValueError("Branch A terminated too early")
    frame = np.zeros((len(actions),28),np.uint8)
    frame[:,3:] = boards
    geom = geometry(frame)
    predicted_q, predicted_v = prediction
    discount = .995**np.arange(len(actions))
    game = np.cumsum(discount*scores)
    learning = np.cumsum(discount*(np.array(scores)+policy.alpha))
    results = []
    for h in HORIZONS:
        n = min(h,len(actions))
        q = float(learning[n-1])
        v = (q-scores[0]-policy.alpha)/.995
        results.append(dict(horizon=h,score=int(sum(scores[:n])),lines=sum(lines[:n]),
                            pieces=n,reach=int(n==h),top_out=int(terminal and len(actions)<=h),
                            discounted=float(game[n-1]),q=predicted_q,v=predicted_v,
                            realized_q=q,realized_v=v,q_error=predicted_q-q,v_error=predicted_v-v,
                            **dict(zip(FEATURES,geom[n-1].tolist()))))
    return dict(actions=actions.hex(),results=results)


def compare(policy, item, game):
    seed, i = item["seed"], item["index"]
    env,obs,info = reset(seed)
    original = bytes.fromhex(game["actions"]+game["follow"])
    for action in original[:i]:
        obs, _, _, _, info = env.step(action)
    if fingerprint(obs,info)!=item["digest"]:
        raise ValueError("Different decision state")
    moves, a, q, value, future = decision(policy,obs,info["action_mask"])
    possible = np.flatnonzero(moves.score==moves.score.max())
    b = possible[future[possible].argmax()]
    if moves.score[a] or not moves.score[b] or moves.actions[a]!=original[i]:
        raise ValueError("Unexpected intervention")
    left,right = forks(env)

    def prediction(j):
        return float(q[j]), 0. if moves.terminal[j] else float(value[j])

    return dict(**item, A=rollout(left,policy,int(moves.actions[a]),prediction(a),original[i:]),
                B=rollout(right,policy,int(moves.actions[b]),prediction(b)))


def intervene(path,job):
    counts = {}
    for k,point in enumerate((M,5*M)):
        games = {s:load(folder("validation",job)/f"{point}-{s}.json") for s in range(10000,10100)}
        roster = path/f"{point}.json"
        if not roster.exists():
            save(roster,extract(games))
        chosen = load(roster)
        counts[str(point)] = len(chosen)
        policy = model(job,point)
        for i,item in enumerate(chosen):
            file = path/f"{point}-{i:03}.json"
            if not file.exists():
                save(file,compare(policy,item,games[item["seed"]]))
            if i%5==0 or i+1==len(chosen):
                snapshot(path,k+(i+1)/len(chosen),point,[g["short"] for g in games.values()])
            if (path/"pause.request").exists():
                return dict(paused=True,placements=k*200+i+1)
    return dict(counts=counts)
