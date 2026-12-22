import glob
import os
import random
import sys
import time
from datetime import datetime

import numpy as np
from sb3_contrib import MaskablePPO

from training.train_ppo import FiggieVsBots, make_ppo_player, choose, new_model, load_model, show
from game.bots import make_belief_player, value_player, greedy_player, random_player
from checks.tournament import mean_ci

folder = "results/selfplay"
log_file = os.path.join(folder, "eval_log.csv")
best_file = os.path.join(folder, "best.zip")
bots = {
    "belief": make_belief_player(),
    "value": value_player,
    "greedy": greedy_player,
    "random": random_player,
}
fixed_bots = list(bots.values())
# a model is scored at all of these, "mixed" is a different mix of bots every game
eval_tables = ["belief", "value", "greedy", "mixed"]


# the other three seats are fixed bots, copies of the current agent or older saved versions.
# the fixed bots keep it from drifting into habits that only work against itself
class SelfPlayEnv(FiggieVsBots):
    def __init__(self, pool, latest_chance=0.5, bot_chance=0.5):
        super().__init__()
        self.pool = pool
        self.latest_chance = latest_chance
        self.bot_chance = bot_chance

    def pick_bots(self):
        bots = []
        for i in range(4):
            if random.random() < self.bot_chance:
                bots.append(random.choice(fixed_bots))
            elif random.random() < self.latest_chance:
                bots.append(make_ppo_player(self.pool[-1], self.game))
            else:
                bots.append(make_ppo_player(random.choice(self.pool), self.game))
        return bots


def load_pool():
    files = sorted(glob.glob(os.path.join(folder, "v*.zip")))
    return files, [MaskablePPO.load(f) for f in files]


def pick_table(name):
    if name == "mixed":
        return [random.choice(fixed_bots) for i in range(4)]
    return [bots[name]] * 4


# a win is finishing with the most chips at the table
def play_table(model, name, games, seed):
    e = FiggieVsBots()
    e.pick_bots = lambda: pick_table(name)
    profits = []
    wins = 0
    for i in range(games):
        obs, info = e.reset(seed=seed + i)
        done = False
        while not done:
            obs, reward, done, cut, info = e.step(choose(model, obs, e.action_masks()))
        profits.append(info["profit"])
        if info["final"][e.seat] == max(info["final"]):
            wins += 1
    return profits, wins


def eval_vs_belief(model, games=500, seed=777):
    profits, wins = play_table(model, "belief", games, seed)
    return wins / games, mean_ci(profits)


# splits the games evenly over the tables, so a model can't score well by only beating one bot.
# gives back the overall win rate and profit, plus the average profit at each table
def eval_all(model, games=800, seed=777):
    each = max(2, games // len(eval_tables))
    everything = []
    wins = 0
    by_table = {}
    for name in eval_tables:
        profits, w = play_table(model, name, each, seed)
        everything += profits
        wins += w
        by_table[name] = float(np.mean(profits))
    return wins / len(everything), mean_ci(everything), by_table


def log(version, steps, win_rate, result, kept):
    new = not os.path.exists(log_file)
    with open(log_file, "a") as f:
        if new:
            f.write("time,version,steps,win_rate,profit,low,high,kept\n")
        mean, low, high = result
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        f.write(f"{now},{version},{steps},{win_rate:.3f},{mean:.2f},{low:.2f},{high:.2f},{kept}\n")


if __name__ == "__main__":
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 50000
    games = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    os.makedirs(folder, exist_ok=True)

    if os.path.exists(best_file):
        print("carrying on from", best_file)
        model = load_model(best_file, FiggieVsBots())
    elif os.path.exists("results/ppo_vs_bots.zip"):
        print("starting from results/ppo_vs_bots.zip")
        model = load_model("results/ppo_vs_bots.zip", FiggieVsBots())
    else:
        print("no saved model, starting fresh")
        model = new_model(FiggieVsBots())
    model.save(best_file)

    files, pool = load_pool()
    version = len(files)
    if version == 0:
        model.save(os.path.join(folder, "v000"))
        pool.append(MaskablePPO.load(os.path.join(folder, "v000")))

    win_rate, result = eval_vs_belief(model, games)
    best = result[0]
    if version == 0:
        log(0, model.num_timesteps, win_rate, result, "yes")
    print("best so far vs belief bot:", round(best, 2), "per game, win rate", round(win_rate, 3))

    for r in range(rounds):
        t = time.time()
        model = MaskablePPO.load(best_file)
        model.set_env(SelfPlayEnv(pool))
        # a new seed every round, otherwise each retry from the best model plays out the same
        model.set_random_seed(int(time.time()))
        model.learn(steps, reset_num_timesteps=False)
        win_rate, result = eval_vs_belief(model, games)

        print(f"round {r + 1}/{rounds}, took {time.time() - t:.0f}s")
        show("  vs belief bot:", result)
        if result[0] > best:
            best = result[0]
            version += 1
            name = os.path.join(folder, "v" + str(version).zfill(3))
            model.save(name)
            model.save(best_file)
            pool.append(MaskablePPO.load(name))
            log(version, model.num_timesteps, win_rate, result, "yes")
            print("  new best! saved as", name)
        else:
            log(version, model.num_timesteps, win_rate, result, "no")
            print("  not better than", round(best, 2), "so back to the best model")

    print("best model is", best_file, "with", round(best, 2), "per game vs belief bot")
    print("log written to", log_file)
