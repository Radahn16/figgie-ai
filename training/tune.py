import argparse
import os
import random
import time
from multiprocessing import Pool, cpu_count

import torch
from sb3_contrib import MaskablePPO

from training.train_ppo import new_model, load_model
from training.train_selfplay import SelfPlayEnv, load_pool, eval_all, eval_tables, best_file

# eval during training uses seeds from 777 (same as train_selfplay),
# the final check uses seeds the runs never saw
final_seed = 100000

# how many chunks between adding our own newest version to the opponents
pool_every = 5


# same self-play table, but the reward can be changed.
# "profit" is chips won / 100 like before, "win" adds +1 for finishing with the most chips
class TuneEnv(SelfPlayEnv):
    def __init__(self, pool, reward="profit"):
        super().__init__(pool)
        self.reward = reward

    def step(self, action):
        obs, r, done, cut, info = super().step(action)
        if done and self.reward == "win" and info["final"][self.seat] == max(info["final"]):
            r += 1
        return obs, r, done, cut, info


def table_scores(by_table):
    return " ".join(f"{name} {by_table[name]:.1f}" for name in eval_tables)


# one starting model + learning rate + reward, trains in chunks until time runs out
# and saves a checkpoint after each chunk
def run(job):
    start, out, lr, reward, hours, steps, games = job
    # every run gets its own cpu core, torch would fight over them otherwise
    torch.set_num_threads(1)
    name = os.path.basename(start).replace(".zip", "") + "_lr" + str(lr) + "_" + reward
    path = os.path.join(out, name)
    os.makedirs(path, exist_ok=True)
    log_file = os.path.join(path, "log.csv")

    files, pool = load_pool()
    env = TuneEnv(pool, reward)
    if start == "fresh":
        model = new_model(env, learning_rate=lr)
    else:
        model = load_model(start, env, learning_rate=lr)
    model.set_random_seed(random.randrange(10 ** 6))

    # the starting model goes in the pool too, so the newest opponent is as strong as we are
    first = os.path.join(path, "ckpt_000")
    model.save(first)
    pool.append(MaskablePPO.load(first))

    with open(log_file, "w") as f:
        f.write("chunk,steps,minutes,win_rate,profit,low,high," + ",".join(eval_tables) + "\n")

    t = time.time()
    best = None
    chunk = 0
    while time.time() - t < hours * 3600:
        chunk += 1
        model.learn(steps, reset_num_timesteps=False)
        ckpt = os.path.join(path, "ckpt_" + str(chunk).zfill(3))
        model.save(ckpt)
        if chunk % pool_every == 0:
            pool.append(MaskablePPO.load(ckpt))

        win_rate, (mean, low, high), by_table = eval_all(model, games)
        minutes = (time.time() - t) / 60
        with open(log_file, "a") as f:
            tables = ",".join(f"{by_table[n]:.2f}" for n in eval_tables)
            f.write(f"{chunk},{model.num_timesteps},{minutes:.0f},{win_rate:.3f},{mean:.2f},{low:.2f},{high:.2f},{tables}\n")
        print(f"{name} chunk {chunk}: {mean:.2f} per game, win rate {win_rate:.3f} ({minutes:.0f} min) | {table_scores(by_table)}", flush=True)

        if best is None or mean > best[0]:
            best = (mean, ckpt)

    # picking the top of many noisy scores flatters it, so check it again on new games
    model = MaskablePPO.load(best[1])
    return (name, best[1]) + eval_all(model, games * 4, seed=final_seed)


def baseline(start, games):
    torch.set_num_threads(1)
    model = MaskablePPO.load(start)
    return ("start", start) + eval_all(model, games * 4, seed=final_seed)


if __name__ == "__main__":
    # python3 -m training.tune 8 --start results/selfplay/best.zip,fresh --lrs 0.0001,0.0003 --rewards win --out results/tune_memory
    parser = argparse.ArgumentParser()
    parser.add_argument("hours", type=float, nargs="?", default=8, help="hours for each run")
    parser.add_argument("steps", type=int, nargs="?", default=100000, help="steps between checkpoints")
    parser.add_argument("games", type=int, nargs="?", default=800, help="eval games per checkpoint, split over the tables")
    parser.add_argument("--start", default=best_file, help="models to start from, comma separated, fresh = a new one")
    parser.add_argument("--lrs", default="0.0001,0.0003", help="learning rates, comma separated")
    parser.add_argument("--rewards", default="profit,win", help="profit, win or both")
    parser.add_argument("--out", default="results/tune", help="folder for checkpoints and logs")
    a = parser.parse_args()
    for reward in a.rewards.split(","):
        if reward not in ["profit", "win"]:
            parser.error("unknown reward " + reward)
    starts = a.start.split(",")
    for start in starts:
        if start != "fresh" and not os.path.exists(start):
            parser.error("can't find " + start)
    os.makedirs(a.out, exist_ok=True)

    jobs = []
    for start in starts:
        for lr in a.lrs.split(","):
            for reward in a.rewards.split(","):
                jobs.append((start, a.out, float(lr), reward, a.hours, a.steps, a.games))
    workers = min(len(jobs), cpu_count())
    print(len(jobs), "runs on", workers, "cores, starting from", a.start, "for", a.hours, "hours each")

    with Pool(workers) as p:
        old = [p.apply_async(baseline, (start, a.games)) for start in starts if start != "fresh"]
        results = p.map(run, jobs, chunksize=1)
        results += [r.get() for r in old]

    results.sort(key=lambda r: r[3][0], reverse=True)
    with open(os.path.join(a.out, "results.csv"), "w") as f:
        f.write("run,checkpoint,win_rate,profit,low,high," + ",".join(eval_tables) + "\n")
        for name, ckpt, win_rate, (mean, low, high), by_table in results:
            tables = ",".join(f"{by_table[n]:.2f}" for n in eval_tables)
            f.write(f"{name},{ckpt},{win_rate:.3f},{mean:.2f},{low:.2f},{high:.2f},{tables}\n")

    print()
    print("final check on", a.games * 4, "new games, split over the tables:")
    for name, ckpt, win_rate, (mean, low, high), by_table in results:
        print(f"  {name:22} {mean:6.2f} per game  [{low:.2f}, {high:.2f}]  win rate {win_rate:.3f}  {ckpt}")
        print("      " + table_scores(by_table))
    winner = results[0][1]
    if results[0][0] == "start":
        print("nothing beat the starting model")
    else:
        compare = [s for s in starts if s != "fresh"]
        print("winner:", winner)
        print("check it on every table first: python3 -m checks.check_model", winner + ".zip", *compare)
        print("then to keep it: cp", winner + ".zip", best_file)
