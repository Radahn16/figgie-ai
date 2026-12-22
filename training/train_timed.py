import training.one_thread
import argparse
import multiprocessing as mp
import os
import shutil
import time

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import SubprocVecEnv

from checks.check_timed import check, all_profits, show_check, final_seed
from training.copy_play import copy_player, record_parallel, gamma
from training.opponents import TableMaker, test_tables, training_tables
from training.timed_game import TimedFiggie, timed_size
from checks.tournament import mean_ci

# only the bots, to see how much the older versions really help
only_bots = {"mixed styles": 1}


class MakeEnv:
    def __init__(self, folder, shares, reward, memory):
        self.args = (TableMaker(folder, shares), reward, memory)

    def __call__(self):
        # one small net per process, torch would fight over the cores otherwise
        torch.set_num_threads(1)
        return TimedFiggie(*self.args)


# "fresh" is a new net. a saved one gets the new inputs with weight 0, so it starts out playing like before
def load_start(path, env, net=(64, 64), lr=0.0001, batch=512, seed=None):
    weights = None
    if path != "fresh":
        old = MaskablePPO.load(path, device="cpu")
        weights = old.policy.state_dict()
        net = [weights[k].shape[0] for k in sorted(weights)
               if k.startswith("mlp_extractor.policy_net") and k.endswith("weight")]

    model = MaskablePPO("MlpPolicy", env, learning_rate=lr, batch_size=batch, n_steps=1024, n_epochs=5,
                        gamma=gamma, ent_coef=0.005, target_kl=0.02, seed=seed, device="cpu",
                        policy_kwargs={"net_arch": list(net)})
    if weights is not None:
        for name in ["mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"]:
            extra = torch.zeros(weights[name].shape[0], timed_size - weights[name].shape[1])
            weights[name] = torch.cat([weights[name], extra], dim=1)
        model.policy.load_state_dict(weights)
    return model


# the old value guesses are for another game. with those the first updates go in bad directions,
# so first only the value part trains while the way it plays stays frozen
def freeze_playing(model, frozen):
    for part in [model.policy.mlp_extractor.policy_net, model.policy.action_net]:
        for w in part.parameters():
            w.requires_grad = not frozen


# same cards for both, better only if the whole 95% interval of the difference is above 0
def clearly_better(new, old):
    mean, low, high = mean_ci(np.array(new) - np.array(old))
    return low > 0


def train(a):
    os.makedirs(a.out, exist_ok=True)
    best_file = os.path.join(a.out, "best.zip")
    log_file = os.path.join(a.out, "log.csv")
    shares = training_tables if a.opponents == "all" else only_bots
    workers = a.workers or os.cpu_count()

    makers = [MakeEnv(a.out, shares, a.reward, not a.no_memory) for i in range(workers)]
    env = SubprocVecEnv(makers, start_method="spawn")
    env.seed(a.seed)
    model = load_start(a.start, env, a.net, a.lr, a.batch, a.seed)
    if a.copy:
        print("copying", a.copy, "for", a.copy_games, "games")
        copy_player(model, record_parallel(a.copy, a.copy_games, a.seed + 500_000_000))

    model.save(best_file)
    model.save(os.path.join(a.out, "v000"))
    with open(log_file, "w") as f:
        f.write("chunk,steps,minutes,profit,low,high,best," + ",".join(test_tables) + "\n")

    pool = mp.get_context("spawn").Pool(workers)
    each = max(50, a.games // len(test_tables))
    # the first check of a new version uses the same cards every time, the second one uses cards it never saw
    best = all_profits(check(pool, best_file, test_tables, each, seed=1_000_000))
    print(f"start: {best.mean():.1f} per game", flush=True)

    if not a.copy:
        freeze_playing(model, True)
        model.learn(a.warmup)
        freeze_playing(model, False)

    t = time.time()
    version = 0
    bad = 0
    chunk = 0
    steps = 0
    while time.time() - t < a.hours * 3600 and (a.max_steps == 0 or steps < a.max_steps):
        chunk += 1
        todo = min(a.steps, a.max_steps - steps) if a.max_steps else a.steps
        model.learn(todo, reset_num_timesteps=False)
        steps += todo
        version += 1
        path = os.path.join(a.out, "v" + str(version).zfill(3) + ".zip")
        model.save(path)

        results = check(pool, path, test_tables, each, seed=1_000_000)
        new = all_profits(results)
        kept = False
        if new.mean() > best.mean():
            seed = 2_000_000 + chunk * 200_000
            kept = clearly_better(all_profits(check(pool, path, test_tables, each * 2, seed)),
                                  all_profits(check(pool, best_file, test_tables, each * 2, seed)))
        if kept:
            shutil.copy(path, best_file)
            best = new
            bad = 0
        else:
            bad += 1

        mean, low, high = mean_ci(new)
        minutes = (time.time() - t) / 60
        tables = [f"{results[n][0].mean():.1f}" for n in test_tables]
        with open(log_file, "a") as f:
            f.write(f"{chunk},{steps},{minutes:.0f},{mean:.2f},{low:.2f},{high:.2f},{kept}," + ",".join(tables) + "\n")
        print(f"chunk {chunk} ({minutes:.0f} min): {mean:.1f} per game" + (" NEW BEST" if kept else ""), "|",
              " ".join(n + " " + x for n, x in zip(test_tables, tables)), flush=True)

        # last time a long run only got worse, so don't wander off too far
        if bad == a.give_up:
            lr = model.learning_rate / 2
            print("no better version in", bad, "chunks, back to the best one with learning rate", lr)
            model = load_start(best_file, env, lr=lr, batch=a.batch)
            bad = 0

    pool.close()
    env.close()
    return best_file


def make_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=8)
    parser.add_argument("--start", default="results/selfplay/best.zip", help="a saved model, or fresh")
    parser.add_argument("--out", default="results/timed", help="folder for the versions, the log and best.zip")
    parser.add_argument("--copy", default="", help="first copy this player, a model file or a bot like value")
    parser.add_argument("--copy_games", type=int, default=4000)
    parser.add_argument("--net", type=int, nargs="+", default=[64, 64], help="net size, only for fresh")
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--reward", choices=["profit", "win"], default="profit")
    parser.add_argument("--opponents", choices=["all", "bots"], default="all")
    parser.add_argument("--no_memory", action="store_true")
    parser.add_argument("--steps", type=int, default=250000, help="steps between versions")
    parser.add_argument("--warmup", type=int, default=100000)
    parser.add_argument("--games", type=int, default=3000, help="test games for each version")
    parser.add_argument("--give_up", type=int, default=8, help="go back to the best after this many bad versions")
    parser.add_argument("--max_steps", type=int, default=0, help="stop after this many steps, 0 = only the clock")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    return parser


if __name__ == "__main__":
    a = make_parser().parse_args()
    if a.start != "fresh" and not os.path.exists(a.start):
        raise SystemExit("can't find " + a.start)
    if os.path.exists(os.path.join(a.out, "best.zip")):
        raise SystemExit(a.out + " already has a run in it, pick another --out")

    best_file = train(a)
    old = a.start if a.start != "fresh" else os.path.join(a.out, "v000.zip")
    print()
    print("final test on new cards")
    with mp.get_context("spawn").Pool(a.workers or os.cpu_count()) as pool:
        new_results = check(pool, best_file, test_tables, 1000, final_seed)
        old_results = check(pool, old, test_tables, 1000, final_seed)
    print(best_file)
    show_check(new_results)
    print(old)
    show_check(old_results)
    mean, low, high = mean_ci(all_profits(new_results) - all_profits(old_results))
    print(f"difference: {mean:+.1f} per game [{low:+.1f}, {high:+.1f}]")
