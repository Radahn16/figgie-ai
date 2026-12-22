import random
import time
from multiprocessing import Pool, cpu_count

import numpy as np

from game.figgie import play_round, start_chips
from game.bots import random_player, greedy_player, value_player

# bots are made inside other functions so they can't be pickled, workers look them up by name
opponents = {"random": random_player, "greedy": greedy_player}


# value bot against three copies of one opponent, changing seats every game.
# profit is chips at the end minus the 350 we started with
def tournament(opponent, games=10000, start=0):
    profits = []
    others = []
    for i in range(start, start + games):
        seat = i % 4
        players = [opponent] * 4
        players[seat] = value_player
        market, goal, final = play_round(players)
        profits.append(final[seat] - start_chips)
        others.append((sum(final) - final[seat]) / 3 - start_chips)
    return profits, others


def chunk(job):
    name, start, games, seed = job
    random.seed(seed)
    return tournament(opponents[name], games, start)


# same as tournament() but the games are split over all cpu cores
def parallel_tournament(name, games=10000, workers=None, seed=0):
    workers = workers or cpu_count()
    size = -(-games // workers)
    jobs = []
    for w in range(workers):
        start = w * size
        if start < games:
            jobs.append((name, start, min(size, games - start), seed * 1000 + w))

    profits = []
    others = []
    with Pool(len(jobs)) as pool:
        for p, o in pool.map(chunk, jobs):
            profits += p
            others += o
    return profits, others


# mean and 95% confidence interval (normal approximation)
def mean_ci(xs):
    xs = np.array(xs, dtype=float)
    mean = xs.mean()
    half = 1.96 * xs.std(ddof=1) / np.sqrt(len(xs))
    return mean, mean - half, mean + half


if __name__ == "__main__":
    for name in opponents:
        t = time.time()
        profits, others = parallel_tournament(name, seed=2)
        mean, low, high = mean_ci(profits)
        their_mean, their_low, their_high = mean_ci(others)
        print("value bot vs 3", name, "bots, 10000 games, took", round(time.time() - t, 1), "s")
        print("  value bot profit:", round(mean, 2), "per game, 95% CI [", round(low, 2), ",", round(high, 2), "]")
        print("  each", name, "bot:", round(their_mean, 2), "per game, 95% CI [", round(their_low, 2), ",", round(their_high, 2), "]")
