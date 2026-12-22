import time

from game.figgie import play_round
from game.bots import random_player, greedy_player


def games_per_second(players, games=2000):
    start = time.time()
    for i in range(games):
        play_round(players)
    return games / (time.time() - start)


if __name__ == "__main__":
    print("4 random:", round(games_per_second([random_player] * 4)), "games/sec")
    print("4 greedy:", round(games_per_second([greedy_player] * 4)), "games/sec")
    print("2 greedy 2 random:", round(games_per_second([greedy_player, random_player] * 2)), "games/sec")