import training.one_thread
import argparse
import multiprocessing as mp
import os

import numpy as np

from training.opponents import FastModel, make_version_player, pick_table, test_tables
from training.timed_game import TimedFiggie
from checks.tournament import mean_ci

# games that training never uses
final_seed = 1_000_000_000


# table is a bot table from opponents.py, or a model file to play against 3 copies of it
def play(job):
    path, table, games, seed = job
    model = FastModel(path)
    if table.endswith(".zip"):
        other = FastModel(table)
        make_table = lambda game: [make_version_player(other, game)] * 4
    else:
        make_table = lambda game: pick_table(table, game, [])
    e = TimedFiggie(make_table)
    profits = []
    wins = 0
    for i in range(games):
        obs, info = e.reset(seed=seed + i)
        done = False
        while not done:
            obs, reward, done, cut, info = e.step(model.choose(obs, e.action_masks()))
        profits.append(info["profit"])
        wins += info["won"]
    return profits, wins


# every table gets its own cards, otherwise the games would not be independent
def make_jobs(path, tables, games, seed, chunk):
    jobs = []
    for i, table in enumerate(tables):
        first = seed + i * 20_000
        for start in range(0, games, chunk):
            jobs.append((path, table, min(chunk, games - start), first + start))
    return jobs


# gives back {table: (profits, win rate)}. the same seed means the same cards, so two models can be compared
def check(pool, path, tables, games, seed=final_seed, chunk=50):
    jobs = make_jobs(path, tables, games, seed, chunk)
    parts = pool.map(play, jobs, chunksize=1)
    results = {}
    for table in tables:
        mine = [part for job, part in zip(jobs, parts) if job[1] == table]
        profits = np.concatenate([p for p, w in mine])
        results[table] = (profits, sum(w for p, w in mine) / len(profits))
    return results


def all_profits(results):
    return np.concatenate([profits for profits, wins in results.values()])


def show_check(results):
    for table, (profits, wins) in results.items():
        mean, low, high = mean_ci(profits)
        print(f"  vs {table:28} {mean:6.1f} per game  [{low:.1f}, {high:.1f}]  first {100 * wins:.1f}%")


# python3 -m checks.check_timed results/timed/best.zip results/selfplay/best.zip
# the first model is the new one, the others are what it has to beat
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--games", type=int, default=10000, help="games at each table")
    parser.add_argument("--tables", default="belief,greedy", help="comma separated, or all")
    a = parser.parse_args()
    if a.games > 20_000:
        parser.error("at most 20000 games at each table")
    tables = test_tables if a.tables == "all" else a.tables.split(",")

    with mp.get_context("spawn").Pool(os.cpu_count()) as pool:
        results = []
        for path in a.models:
            print(path, "in the 2 minute game,", a.games, "games at each table")
            results.append(check(pool, path, tables, a.games))
            show_check(results[-1])
        for path, old in zip(a.models[1:], results[1:]):
            for table in tables:
                mean, low, high = mean_ci(results[0][table][0] - old[table][0])
                print(f"{a.models[0]} minus {path} vs {table}: {mean:+.1f} [{low:+.1f}, {high:+.1f}]")
