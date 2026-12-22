import random

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv
from pettingzoo.utils import AgentSelector, wrappers

from game.figgie import suits, make_deck, deal, goal_suit, score, Market, start_chips
from game.bots import legal_moves, max_price

# action ids: 0 is pass, then each suit gets a block of 2 + 2 * max_price:
# buy, sell, bid at 1..max_price, offer at 1..max_price
block = 2 + 2 * max_price
num_actions = 1 + 4 * block
obs_size = 45


def encode(move):
    if move[0] == "pass":
        return 0
    base = 1 + suits.index(move[1]) * block
    if move[0] == "buy":
        return base
    if move[0] == "sell":
        return base + 1
    if move[0] == "bid":
        return base + 1 + move[2]
    return base + 1 + max_price + move[2]


def decode(action):
    if action == 0:
        return ("pass",)
    suit = suits[(action - 1) // block]
    i = (action - 1) % block
    if i == 0:
        return ("buy", suit)
    if i == 1:
        return ("sell", suit)
    if i <= 1 + max_price:
        return ("bid", suit, i - 1)
    return ("offer", suit, i - 1 - max_price)


def env(**kwargs):
    e = raw_env(**kwargs)
    e = wrappers.AssertOutOfBoundsWrapper(e)
    e = wrappers.OrderEnforcingWrapper(e)
    return e


class raw_env(AECEnv):
    metadata = {"name": "figgie_v0", "render_modes": ["human"], "is_parallelizable": False}

    def __init__(self, turns=200, render_mode=None):
        super().__init__()
        self.turns = turns
        self.render_mode = render_mode
        self.possible_agents = ["player_" + str(i) for i in range(4)]
        self.seat = {name: i for i, name in enumerate(self.possible_agents)}

        obs_box = spaces.Box(-40, 1400, shape=(obs_size,), dtype=np.float32)
        mask_box = spaces.Box(0, 1, shape=(num_actions,), dtype=np.int8)
        self.observation_spaces = {}
        self.action_spaces = {}
        for a in self.possible_agents:
            self.observation_spaces[a] = spaces.Dict({"observation": obs_box, "action_mask": mask_box})
            self.action_spaces[a] = spaces.Discrete(num_actions)

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def reset(self, seed=None, options=None):
        if seed is not None:
            random.seed(seed)
        deck, sizes = make_deck()
        self.goal = goal_suit(sizes)
        self.market = Market(deal(deck, 4))
        self.turn = 0

        # net[p][s] = cards of suit s player p bought minus sold
        self.net = np.zeros((4, 4), dtype=np.float32)
        # every bid and offer so far, trades wipe the books but these stay
        self.bid_history = []
        self.offer_history = []

        self.agents = self.possible_agents[:]
        self.rewards = {a: 0 for a in self.agents}
        self._cumulative_rewards = {a: 0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}

        self.selector = AgentSelector(self.agents)
        self.agent_selection = self.selector.reset()

    def action_mask(self, p):
        mask = np.zeros(num_actions, dtype=np.int8)
        mask[0] = 1
        for move in legal_moves(self.market, p):
            if move[0] == "bid" or move[0] == "offer":
                start = encode((move[0], move[1], move[2]))
                mask[start:start + move[3] - move[2] + 1] = 1
            elif move[0] != "pass":
                mask[encode(move)] = 1
        return mask

    def observe(self, agent):
        p = self.seat[agent]
        m = self.market
        # seats turned so index 0 is always me, then the players after me
        order = [(p + i) % 4 for i in range(4)]
        who = {order[i]: i + 1 for i in range(4)}

        hand = np.array([m.hands[p].count(s) for s in suits], dtype=np.float32)
        sizes = np.array([len(m.hands[q]) for q in order], dtype=np.float32)
        chips = np.array([m.chips[q] for q in order], dtype=np.float32)

        books = np.zeros((4, 4), dtype=np.float32)
        for i, s in enumerate(suits):
            if m.bids[s] is not None:
                books[0, i] = m.bids[s][0]
                books[1, i] = who[m.bids[s][1]]
            if m.offers[s] is not None:
                books[2, i] = m.offers[s][0]
                books[3, i] = who[m.offers[s][1]]

        obs = np.concatenate([
            hand,
            self.net[order].ravel(),
            sizes,
            chips,
            books.ravel(),
            [self.turns - self.turn],
        ]).astype(np.float32)
        return {"observation": obs, "action_mask": self.action_mask(p)}

    # average bid and offer the other players made in each suit, 0 if there were none.
    # people bid more for suits they believe in, so this says a lot about the goal suit
    def price_memory(self, p):
        averages = []
        for history in [self.bid_history, self.offer_history]:
            for suit in suits:
                prices = [price for q, s, price in history if s == suit and q != p]
                averages.append(sum(prices) / len(prices) if prices else 0)
        return averages

    def act(self, p, move):
        if move[0] == "bid":
            self.bid_history.append((p, move[1], move[2]))
        if move[0] == "offer":
            self.offer_history.append((p, move[1], move[2]))
        before = len(self.market.trades)
        self.market.act(p, move)
        if len(self.market.trades) > before:
            buyer, seller, suit, price = self.market.trades[-1]
            self.net[buyer, suits.index(suit)] += 1
            self.net[seller, suits.index(suit)] -= 1

    def step(self, action):
        agent = self.agent_selection
        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            return

        p = self.seat[agent]
        self._cumulative_rewards[agent] = 0
        self.rewards = {a: 0 for a in self.agents}

        self.act(p, decode(int(action)))

        self.turn += 1
        if self.turn >= self.turns:
            payouts = score(self.market.hands, self.goal)
            for a in self.agents:
                q = self.seat[a]
                self.rewards[a] = self.market.chips[q] + payouts[q] - start_chips
                self.terminations[a] = True
                self.infos[a] = {"goal": self.goal}

        self.agent_selection = self.selector.next()
        self._accumulate_rewards()
        if self.render_mode == "human":
            self.render()

    def render(self):
        m = self.market
        print("turn", self.turn, "| chips", m.chips)
        for s in suits:
            print("  ", s, "bid", m.bids[s], "offer", m.offers[s])

    def close(self):
        pass


if __name__ == "__main__":
    e = env()
    e.reset(seed=0)
    totals = {}
    for agent in e.agent_iter():
        obs, reward, done, cut, info = e.last()
        totals[agent] = totals.get(agent, 0) + reward
        if done or cut:
            action = None
        else:
            legal = np.flatnonzero(obs["action_mask"])
            action = int(np.random.choice(legal))
        e.step(action)
    print("goal suit:", e.unwrapped.goal)
    print("trades:", len(e.unwrapped.market.trades))
    print("profit:", totals)
