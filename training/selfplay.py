import time
from multiprocessing import Pool, cpu_count

import numpy as np

from game.figgie_env import env, raw_env


def random_policy(obs, rng):
    return int(rng.choice(np.flatnonzero(obs["action_mask"])))


# plays one game, the wrappers only check our own mistakes so we skip them by default
def play_game(policy, seed, wrapped=False):
    e = env() if wrapped else raw_env()
    rng = np.random.default_rng(seed)
    e.reset(seed=seed)
    profits = {}
    for agent in e.agent_iter():
        obs, reward, done, cut, info = e.last()
        profits[agent] = profits.get(agent, 0) + reward
        if done or cut:
            e.step(None)
        else:
            e.step(policy(obs, rng))
    return profits


def play_games(seeds, policy=random_policy, wrapped=False):
    return [play_game(policy, s, wrapped) for s in seeds]


# splits the seeds over all cpu cores, every worker plays its own games
def parallel_games(games, policy=random_policy, workers=None):
    workers = workers or cpu_count()
    size = -(-games // workers)
    jobs = [(range(w * size, min(games, (w + 1) * size)), policy) for w in range(workers)]
    results = []
    with Pool(workers) as pool:
        for part in pool.starmap(play_games, jobs):
            results += part
    return results


if __name__ == "__main__":
    games = 400

    t = time.time()
    play_games(range(games), wrapped=True)
    slow = time.time() - t
    print("wrapped env:", round(games / slow), "games/sec")

    t = time.time()
    play_games(range(games))
    bare = time.time() - t
    print("bare env:", round(games / bare), "games/sec")

    t = time.time()
    parallel_games(games * 4)
    fast = time.time() - t
    print("bare env on", cpu_count(), "cores:", round(games * 4 / fast), "games/sec")
