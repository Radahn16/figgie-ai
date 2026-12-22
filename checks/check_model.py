import glob
import os
import random
import sys

from sb3_contrib import MaskablePPO

from training.train_ppo import FiggieVsBots, make_ppo_player, choose, show
from game.bots import random_player, value_player, make_belief_player, make_greedy_player
from checks.tournament import mean_ci

# new seeds, none of the training or tuning evals used these
seed = 500000
bots = {
    "random": random_player,
    "greedy": make_greedy_player(),
    "value": value_player,
    "belief": make_belief_player(),
}


# plays the model against a table, table(e) gives back the 4 seats (the model's own seat is skipped)
def play(model, table, games):
    e = FiggieVsBots()
    e.pick_bots = lambda: table(e)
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
    return wins / games, mean_ci(profits)


def tables():
    t = {}
    for name, bot in bots.items():
        t["3 " + name] = lambda e, bot=bot: [bot] * 4
    # a different mix of bots every game, closer to a real table
    t["mixed bots"] = lambda e: [random.choice(list(bots.values())) for i in range(4)]
    # older self-play versions, if there are any
    for f in sorted(glob.glob(os.path.join("results", "selfplay", "v*.zip"))):
        old = MaskablePPO.load(f)
        t["3 " + os.path.basename(f)[:-4]] = lambda e, old=old: [make_ppo_player(old, e.game)] * 4
    return t


if __name__ == "__main__":
    files = sys.argv[1:] or [os.path.join("results", "selfplay", "best.zip")]
    games = 500
    table_list = tables()
    for f in files:
        model = MaskablePPO.load(f)
        print()
        print(f, "on", games, "new games, profit per game and how often it ends with the most chips")
        for name, table in table_list.items():
            win_rate, result = play(model, table, games)
            show(f"  vs {name:12} win rate {win_rate:.3f},", result)
