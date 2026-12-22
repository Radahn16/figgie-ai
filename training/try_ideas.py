import training.one_thread
import argparse
import multiprocessing as mp
import os

import numpy as np

from checks.check_timed import check, all_profits, final_seed
from training.opponents import test_tables
from checks.tournament import mean_ci
from training.train_timed import make_parser, train

# every idea changes one thing about the normal run, so we can see which change really helps.
# START is replaced by the model we start from
ideas = {
    "normal": "",
    "win_reward": "--reward win",
    "only_bots": "--opponents bots",
    "no_memory": "--no_memory",
    "fast_lr": "--lr 0.0003",
    "big_batch": "--batch 2048",
    "copy_best": "--start fresh --copy START --net 256 256",
    "copy_value": "--start fresh --copy value --net 256 256",
}


def flags_for(name, start, folder, steps, seed):
    flags = ["--start", start, "--out", folder, "--max_steps", str(steps), "--hours", "100", "--seed", str(seed)]
    return flags + ideas[name].replace("START", start).split()


# python3 -m training.try_ideas --start results/selfplay/best.zip
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="results/selfplay/best.zip")
    parser.add_argument("--steps", type=int, default=3000000, help="training steps for each idea")
    parser.add_argument("--seeds", type=int, default=2, help="runs per idea, one run can just be lucky")
    parser.add_argument("--only", default=",".join(ideas), help="comma separated")
    parser.add_argument("--out", default="results/ideas")
    a = parser.parse_args()
    names = a.only.split(",")
    if not os.path.exists(a.start):
        raise SystemExit("can't find " + a.start)

    scores = {}
    for seed in range(a.seeds):
        for name in names:
            folder = os.path.join(a.out, f"{name}_{seed}")
            best = os.path.join(folder, "best.zip")
            done = os.path.join(folder, "done")
            # finished runs are skipped, so this can be stopped and started again
            if not os.path.exists(done):
                print("---", name, "seed", seed, "---", flush=True)
                train(make_parser().parse_args(flags_for(name, a.start, folder, a.steps, seed)))
                open(done, "w").close()
            with mp.get_context("spawn").Pool(os.cpu_count()) as pool:
                scores[name, seed] = all_profits(check(pool, best, test_tables, 1000, final_seed))

    with mp.get_context("spawn").Pool(os.cpu_count()) as pool:
        start = all_profits(check(pool, a.start, test_tables, 1000, final_seed))
    print()
    print(f"the model we started from: {start.mean():.1f} per game")
    print("average of the runs, and how far each one is from the starting model")
    rows = []
    for name in names:
        runs = [scores[name, seed] for seed in range(a.seeds)]
        rows.append((np.mean(runs), name, [mean_ci(r - start) for r in runs]))
    for mean, name, diffs in sorted(rows, reverse=True):
        print(f"  {name:12} {mean:6.1f}   " + "   ".join(f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]" for m, lo, hi in diffs))
    print("if the runs of one idea are as far apart as two ideas are, that is luck and not a real difference")
