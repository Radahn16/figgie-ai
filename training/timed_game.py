import random

import gymnasium as gym
import numpy as np

from game.figgie import suits, score, start_chips
from game.figgie_env import raw_env, decode, num_actions
from training.train_ppo import seat_obs, input_size

ticks = 120

memory_size = 3 * 4 + 4
timed_size = input_size + memory_size


class TimedGame(raw_env):
    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.tick = 0
        self.last_price = [0] * 4
        self.sums = {"bid": np.zeros((4, 4)), "offer": np.zeros((4, 4))}
        self.counts = {"bid": np.zeros((4, 4)), "offer": np.zeros((4, 4))}

    def play_tick(self, moves):
        seen = {}
        for p, move in moves.items():
            seen[p] = self.price_of(move)
        order = list(moves)
        random.shuffle(order)
        for p in order:
            if not self.too_late(moves[p], seen[p]):
                self.act(p, moves[p])

        self.tick += 1
        self.turn = self.turns * self.tick / ticks
        self.market.turns_played = self.turn

    def price_of(self, move):
        if move[0] == "buy":
            quote = self.market.offers[move[1]]
        elif move[0] == "sell":
            quote = self.market.bids[move[1]]
        else:
            return None
        return None if quote is None else quote[0]

    def too_late(self, move, seen):
        if move[0] not in ("buy", "sell"):
            return False
        now = self.price_of(move)
        if now is None or seen is None:
            return True
        return now > seen if move[0] == "buy" else now < seen

    def act(self, p, move):
        before = len(self.market.trades)
        worked = self.market.act(p, move)
        if worked and move[0] in ("bid", "offer"):
            s = suits.index(move[1])
            self.sums[move[0]][p, s] += move[2]
            self.counts[move[0]][p, s] += 1
            history = self.bid_history if move[0] == "bid" else self.offer_history
            history.append((p, move[1], move[2]))
        if len(self.market.trades) > before:
            buyer, seller, suit, price = self.market.trades[-1]
            s = suits.index(suit)
            self.net[buyer, s] += 1
            self.net[seller, s] -= 1
            self.last_price[s] = price

    def price_memory(self, p):
        others = [q for q in range(4) if q != p]
        averages = []
        for kind in ["bid", "offer"]:
            total = self.sums[kind][others].sum(axis=0)
            count = self.counts[kind][others].sum(axis=0)
            averages += list(total / np.maximum(count, 1))
        return averages


def timed_obs(game, seat):
    obs, mask = seat_obs(game, seat)
    others = [(seat + i) % 4 for i in range(1, 4)]
    bids = game.sums["bid"][others] / np.maximum(game.counts["bid"][others], 1)
    return np.concatenate([obs, bids.ravel() / 10, np.array(game.last_price) / 10]).astype(np.float32), mask


class TimedFiggie(gym.Env):
    def __init__(self, make_table, reward="profit", memory=True):
        super().__init__()
        self.make_table = make_table
        self.reward = reward
        self.memory = memory
        self.game = TimedGame()
        self.observation_space = gym.spaces.Box(-10, 10, shape=(timed_size,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(num_actions)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            random.seed(seed)
        self.game.reset()
        self.seat = random.randrange(4)
        self.table = self.make_table(self.game)
        self.speeds = [random.uniform(0.3, 1) for p in range(4)]
        return self.my_obs(), {}

    def my_obs(self):
        obs, self.mask = timed_obs(self.game, self.seat)
        if not self.memory:
            obs[input_size:] = 0
        return obs

    def action_masks(self):
        return self.mask

    def step(self, action):
        g = self.game
        moves = {self.seat: decode(int(action))}
        for p in range(4):
            if p != self.seat and random.random() < self.speeds[p]:
                moves[p] = self.table[p](g.market, p)
        g.play_tick(moves)

        if g.tick < ticks:
            return self.my_obs(), 0.0, False, False, {}
        payouts = score(g.market.hands, g.goal)
        final = [g.market.chips[p] + payouts[p] for p in range(4)]
        profit = final[self.seat] - start_chips
        won = final[self.seat] == max(final)
        reward = profit / 100
        if self.reward == "win" and won:
            reward += 1
        return self.my_obs(), reward, True, False, {"profit": profit, "final": final, "won": won}
