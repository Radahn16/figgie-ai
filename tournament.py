import math
import random

from figgie import play_round, start_chips
from bots import random_player, greedy_player, value_player


# value bot against three copies of one opponent, changing seats every game.
# profit is chips at the end minus the 350 we started with
def tournament(opponent, games=10000):
    profits = []
    others = []
    for i in range(games):
        seat = i % 4
        players = [opponent] * 4
        players[seat] = value_player
        market, goal, final = play_round(players)
        profits.append(final[seat] - start_chips)
        others.append((sum(final) - final[seat]) / 3 - start_chips)
    return profits, others


# mean and 95% confidence interval (normal approximation)
def mean_ci(xs):
    n = len(xs)
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / (n - 1)
    half = 1.96 * math.sqrt(var / n)
    return mean, mean - half, mean + half


if __name__ == "__main__":
    random.seed(2)
    for name, opponent in [("random", random_player), ("greedy", greedy_player)]:
        profits, others = tournament(opponent)
        mean, low, high = mean_ci(profits)
        their_mean, their_low, their_high = mean_ci(others)
        print("value bot vs 3", name, "bots, 10000 games")
        print("  value bot profit:", round(mean, 2), "per game, 95% CI [", round(low, 2), ",", round(high, 2), "]")
        print("  each", name, "bot:", round(their_mean, 2), "per game, 95% CI [", round(their_low, 2), ",", round(their_high, 2), "]")
