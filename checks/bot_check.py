import random
import sys

import numpy as np

from game.figgie import suits, make_deck, deal, goal_suit, score, Market, start_chips
from game.bots import random_player, value_player, make_belief_player, make_greedy_player

# a quick look at how the bots trade with each other, no AI needed.
# same numbers as the selling chart in analyse.py: cards sold per player per game, in fifths of the game
bots = {
    "belief": make_belief_player(),
    "value": value_player,
    "greedy": make_greedy_player(),
    "random": random_player,
}
turns = 200
windows = 5


def play(names):
    deck, sizes = make_deck()
    goal = goal_suit(sizes)
    market = Market(deal(deck, 4))
    sells = []
    for t in range(turns):
        p = t % 4
        before = len(market.trades)
        market.act(p, bots[names[p]](market, p))
        if len(market.trades) > before:
            buyer, seller, suit, price = market.trades[-1]
            sells.append((t, seller, suit == goal, price))
    payouts = score(market.hands, goal)
    profit = [market.chips[p] + payouts[p] - start_chips for p in range(4)]
    return sells, profit


if __name__ == "__main__":
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    random.seed(1)
    size = turns // windows
    goal_sold = {n: np.zeros(windows) for n in bots}
    other_sold = {n: np.zeros(windows) for n in bots}
    goal_price = {n: [] for n in bots}
    profits = {n: [] for n in bots}
    seats = {n: 0 for n in bots}

    for g in range(games):
        names = [random.choice(list(bots)) for i in range(4)]
        sells, profit = play(names)
        for p in range(4):
            seats[names[p]] += 1
            profits[names[p]].append(profit[p])
        for t, p, is_goal, price in sells:
            name = names[p]
            if is_goal:
                goal_sold[name][t // size] += 1
                goal_price[name].append(price)
            else:
                other_sold[name][t // size] += 1

    print(games, "games of mixed bot tables")
    print(f"{'bot':8} {'goal sold':>10} {'early goal':>11} {'other sold':>11} {'early other':>12} {'goal price':>11} {'profit':>8}")
    for n in bots:
        gs = goal_sold[n] / seats[n]
        os = other_sold[n] / seats[n]
        price = np.mean(goal_price[n]) if goal_price[n] else 0
        print(f"{n:8} {gs.sum():10.2f} {gs[:2].sum():11.2f} {os.sum():11.2f} {os[:2].sum():12.2f} "
              f"{price:11.1f} {np.mean(profits[n]):8.1f}")
    print("(early = first two fifths, turns 0-80. goal price = average price it sold goal cards for)")
