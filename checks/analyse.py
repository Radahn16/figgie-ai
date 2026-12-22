import os
import random
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sb3_contrib import MaskablePPO

from game.figgie import suits
from game.figgie_env import raw_env
from training.train_ppo import FiggieVsBots, choose
from game.bots import random_player, value_player, make_belief_player, make_greedy_player

# seeds nothing else uses, so these games are new to the model
seed = 900000
out = "results/analysis"
bots = {
    "belief": make_belief_player(),
    "value": value_player,
    "greedy": make_greedy_player(),
    "random": random_player,
}

# same colour for a player type in every chart, random is the grey baseline
colours = {"AI": "#257de0", "belief": "#f47230", "value": "#00b894", "greedy": "#f2a600", "random": "#999999"}
order = ["AI", "belief", "value", "greedy", "random"]


# the normal game, but it writes down every move and how many goal cards everyone holds
class LoggedGame(raw_env):
    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.moves = []
        self.goal_held = [[h.count(self.goal) for h in self.market.hands]]

    def act(self, p, move):
        before = len(self.market.trades)
        super().act(p, move)
        traded = len(self.market.trades) > before
        if traded:
            buyer, seller, suit, price = self.market.trades[-1]
            # a bid or offer that crossed the book is really a buy or a sell
            kind = "buy" if buyer == p else "sell"
        else:
            kind = move[0]
            suit = move[1] if len(move) > 1 else None
        self.moves.append((self.turn, p, kind, suit, traded))
        self.goal_held.append([h.count(self.goal) for h in self.market.hands])


# plays the model against a mixed table of bots and keeps a log of each game
def play_games(model, games):
    e = FiggieVsBots()
    e.game = LoggedGame()
    logs = []
    for i in range(games):
        names = [random.choice(list(bots)) for j in range(4)]
        e.pick_bots = lambda: [bots[n] for n in names]
        obs, info = e.reset(seed=seed + i)
        names[e.seat] = "AI"
        done = False
        while not done:
            obs, reward, done, cut, info = e.step(choose(model, obs, e.action_masks()))
        g = e.game
        logs.append({"names": names, "goal": g.goal, "moves": g.moves,
                     "held": np.array(g.goal_held), "final": info["final"]})
    return logs


# chart 1: does it hang on to goal cards? average goal cards in hand over the game
def goal_cards_chart(logs):
    lines = {}
    for name in order:
        rows = [log["held"][:, p] for log in logs for p in range(4) if log["names"][p] == name]
        if rows:
            lines[name] = np.mean(rows, axis=0)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, line in lines.items():
        style = "--" if name == "random" else "-"
        ax.plot(line, style, color=colours[name], lw=2.5 if name == "AI" else 2)
        ax.text(len(line) + 2, line[-1], name, color="#333333", va="center", fontsize=10)
    ax.set_xlabel("turn")
    ax.set_ylabel("goal cards in hand")
    ax.set_title("Goal cards held through the game (average per player)", loc="left")
    tidy(ax)
    ax.set_xlim(0, len(line) + 20)
    ax.set_ylim(bottom=0)
    save(fig, "1_goal_cards.png")
    return lines


# chart 2: does it bluff? a bluff here is bidding on a suit and then ending the game as a net seller of it
def bluff_chart(logs):
    bluffs = {n: [0, 0] for n in order}
    goal_bids = {n: [0, 0] for n in order}
    for log in logs:
        net = np.zeros((4, 4))
        for turn, p, kind, suit, traded in log["moves"]:
            if kind == "buy":
                net[p, suits.index(suit)] += 1
            if kind == "sell":
                net[p, suits.index(suit)] -= 1
        for turn, p, kind, suit, traded in log["moves"]:
            if kind != "bid":
                continue
            name = log["names"][p]
            bluffs[name][1] += 1
            goal_bids[name][1] += 1
            if net[p, suits.index(suit)] < 0:
                bluffs[name][0] += 1
            if suit == log["goal"]:
                goal_bids[name][0] += 1

    names = [n for n in order if bluffs[n][1] > 0]
    bluff_rate = [100 * bluffs[n][0] / bluffs[n][1] for n in names]
    goal_rate = [100 * goal_bids[n][0] / goal_bids[n][1] for n in names]

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, rates, title in [(left, bluff_rate, "Bids on a suit it ends up selling"),
                             (right, goal_rate, "Bids on the real goal suit")]:
        ax.barh(y, rates, height=0.6, color=[colours[n] for n in names])
        for yy, r in zip(y, rates):
            ax.text(r + 1, yy, f"{r:.0f}%", va="center", fontsize=10, color="#333333")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlim(0, 105)
        ax.set_xlabel("% of its bids")
        tidy(ax)
    left.set_yticks(y)
    left.set_yticklabels(names)
    # a quarter of bids would land on the goal suit by pure chance
    right.axvline(25, color="#999999", lw=1, ls=":")
    right.text(26, y[-1] - 0.45, "chance", color="#666666", fontsize=9)
    save(fig, "2_bluffing.png")
    return dict(zip(names, bluff_rate)), dict(zip(names, goal_rate))


# chart 3: does it sell early? sells per game in each fifth of the game, goal suit and other suits apart
def selling_chart(logs, windows=5):
    turns = len(logs[0]["held"]) - 1
    size = turns // windows
    sells = {n: np.zeros((2, windows)) for n in order}
    seats = {n: 0 for n in order}
    for log in logs:
        for name in log["names"]:
            seats[name] += 1
        for turn, p, kind, suit, traded in log["moves"]:
            if kind == "sell":
                row = 0 if suit == log["goal"] else 1
                sells[log["names"][p]][row, min(turn // size, windows - 1)] += 1

    names = [n for n in order if seats[n] > 0]
    x = np.arange(windows)
    labels = [f"{w * size}-{(w + 1) * size}" for w in range(windows)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for row, ax, title in [(0, axes[0], "Goal-suit cards sold"), (1, axes[1], "Other cards sold")]:
        for name in names:
            per_game = sells[name][row] / seats[name]
            style = "--" if name == "random" else "-"
            ax.plot(x, per_game, style, marker="o", ms=6, color=colours[name], lw=2.5 if name == "AI" else 2, label=name)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("turns")
        tidy(ax)
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("cards sold per player per game")
    axes[1].legend(frameon=False, fontsize=9)
    save(fig, "3_selling.png")
    return {n: sells[n] / seats[n] for n in names}


def tidy(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="both", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=150)
    plt.close(fig)
    print("saved", os.path.join(out, name))


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "selfplay", "best.zip")
    games = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    os.makedirs(out, exist_ok=True)
    random.seed(seed)

    model = MaskablePPO.load(path)
    print("playing", games, "games with", path, "against a mixed table of bots...")
    logs = play_games(model, games)

    held = goal_cards_chart(logs)
    bluff, goal_bids = bluff_chart(logs)
    sold = selling_chart(logs)

    print()
    print(f"{'player':8} {'goal start':>10} {'goal end':>9} {'bluff %':>8} {'goal bid %':>10} {'goal sold':>10} {'early goal sold':>16}")
    for name in held:
        s = sold[name]
        print(f"{name:8} {held[name][0]:10.2f} {held[name][-1]:9.2f} {bluff.get(name, 0):8.0f} "
              f"{goal_bids.get(name, 0):10.0f} {s[0].sum():10.2f} {s[0][:2].sum():16.2f}")
    print("(early = first two fifths of the game)")
