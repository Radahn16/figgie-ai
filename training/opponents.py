import glob
import os
import random

import numpy as np
from sb3_contrib import MaskablePPO

from game.figgie import suits, partner
from game.probability import trade_probs
from game.figgie_env import decode
from game.bots import (legal_moves, patience_edge, game_length, random_player, greedy_player, value_player,
                       make_greedy_player, make_belief_player, make_value_player)
from training.timed_game import timed_obs


# bids on the suit it has most of to make it look like the goal suit, then sells it to whoever believed it
def make_bluff_player(bluff_until=0.4, top_price=8):
    honest = make_value_player()

    def bluff_player(market, player):
        start = market.start_hands[player]
        suit = max(suits, key=start.count)
        early = market.turns_played < 200 * bluff_until

        for move in legal_moves(market, player):
            if move[:2] == ("bid", suit) and early and move[2] <= top_price:
                return ("bid", suit, min(move[2] + 1, move[3], top_price))
            if move == ("sell", suit) and not early and market.bids[suit][0] >= 4:
                return move
        move = honest(market, player)
        # buying the bluff suit back would undo the whole trick
        if not early and move[:2] in [("bid", suit), ("buy", suit)]:
            return ("pass",)
        return move

    return bluff_player


# pays almost full value right from the start and keeps collecting
def make_aggressive_player(bonus_weight=1, max_hold=10):
    return make_value_player(edge=0, max_hold=max_hold, bonus_weight=bonus_weight, noise=2, patience=0)


# plays like the Jane Street traders: picks a suit and collects 5 or 6 of it. bids low but takes a good offer
# right away, and stops waiting when somebody else buys the same suit or the time runs out
def make_trader_player(low_bid=3, patience=6, goal_cards=6, majority_value=60):
    def trader_player(market, player):
        probs = trade_probs(market.start_hands[player], market.trades, player)
        hand = market.hands[player]
        # likely to be the goal and already close to a majority
        target = max(suits, key=lambda s: probs[s] * hand.count(s))

        bought = dict.fromkeys(suits, 0)
        for buyer, seller, suit, price in market.trades:
            if buyer != player:
                bought[suit] += 1
        gap = 1 if bought[target] > 0 else patience_edge(market, 1, patience)

        # what the n-th card of a suit is worth. the 5th and 6th decide who gets the majority
        def worth(suit, n):
            if suit != target:
                return probs[suit] * 10
            return probs[suit] * (majority_value if n in (5, 6) else 20)

        quotes = []
        for move in legal_moves(market, player):
            if move[0] == "pass":
                continue
            suit = move[1]
            have = hand.count(suit)
            pay = worth(suit, have + 1) - gap
            ask = worth(suit, have) + gap
            # somebody is collecting this one, so our cards are worth more to them
            if bought[suit] > 1:
                ask += 2

            if move[0] == "buy" and have < goal_cards and market.offers[suit][0] <= pay:
                return move
            if move[0] == "sell" and market.bids[suit][0] >= ask:
                return move
            if move[0] == "bid" and suit == target and have < goal_cards:
                price = max(min(low_bid, int(pay)), move[2])
                if price <= min(pay, move[3]):
                    quotes.append(("bid", suit, price))
            if move[0] == "offer" and suit != target and move[2] <= round(ask) <= move[3]:
                quotes.append(("offer", suit, round(ask)))
        return random.choice(quotes) if quotes else ("pass",)

    return trader_player


# plays like the guy from the 5 day series. with 6 or more of one suit he chases its partner and pays extra,
# otherwise he only buys low and sells high. he flips a coin to decide if he hides which suit he wants
def make_chaser_player(skew=6, premium=2, cheap=4, expensive=7, goal_cards=6):
    now = {"market": None}

    def chaser_player(market, player):
        if now["market"] is not market:
            now["market"] = market
            now["hides"] = [random.random() < 0.5 for hand in market.hands]
        hiding = now["hides"][player] and market.turns_played < game_length / 2

        start = market.start_hands[player]
        hand = market.hands[player]
        most = max(suits, key=start.count)
        target = partner[most] if start.count(most) >= skew else None
        # high prices in a suit make him believe in it more
        probs = trade_probs(start, market.trades, player, by_price=True)

        quotes = []
        for move in legal_moves(market, player):
            if move[0] == "pass":
                continue
            suit = move[1]
            pay = cheap
            if suit == target and not hiding:
                pay = probs[suit] * 20 + premium

            if move[0] == "buy" and hand.count(suit) < goal_cards and market.offers[suit][0] <= pay:
                return move
            if move[0] == "sell" and suit != target and market.bids[suit][0] >= expensive:
                return move
            # when he hides he bids on everything, so nobody sees which one he is after
            if move[0] == "bid" and hand.count(suit) < goal_cards and (target is None or hiding or suit == target):
                if move[2] <= min(pay, move[3]):
                    quotes.append(("bid", suit, move[2]))
            if move[0] == "offer" and suit != target and move[2] <= expensive <= move[3]:
                quotes.append(("offer", suit, random.randint(expensive, min(move[3], 12))))
        return random.choice(quotes) if quotes else ("pass",)

    return chaser_player


# always the same bots, for testing
classic = {
    "belief": make_belief_player(),
    "value": value_player,
    "greedy": greedy_player,
    "random": random_player,
    "bluff": make_bluff_player(),
    "aggressive": make_aggressive_player(),
    "trader": make_trader_player(),
    "chaser": make_chaser_player(),
}

# for training, every bot comes out a bit different so there is no single habit to learn by heart
styles = {
    "belief": lambda: make_belief_player(goal_value=random.randint(14, 24), edge=random.randint(1, 4),
                                         patience=random.randint(0, 6)),
    "value": lambda: make_value_player(edge=random.randint(0, 3), bonus_weight=random.uniform(0.2, 1),
                                       patience=random.randint(0, 8)),
    "greedy": lambda: make_greedy_player(value=random.randint(4, 11), edge=random.randint(1, 3)),
    "random": lambda: random_player,
    "bluff": lambda: make_bluff_player(random.uniform(0.2, 0.6), random.randint(5, 12)),
    "aggressive": lambda: make_aggressive_player(random.uniform(0.8, 1.3), random.randint(7, 12)),
    "trader": lambda: make_trader_player(low_bid=random.randint(1, 5), patience=random.randint(2, 8),
                                         goal_cards=random.randint(5, 6)),
    "chaser": lambda: make_chaser_player(skew=random.randint(5, 6), premium=random.randint(0, 4),
                                         cheap=random.randint(3, 5)),
}

# every new version is scored at all of these
test_tables = ["belief", "value", "greedy", "bluff", "aggressive", "trader", "chaser", "mixed"]

# how often the learner sits at each kind of table while training.
# greedy gets its own table because it was the weakest result
training_tables = {"versions": 0.4, "greedy styles": 0.2, "mixed styles": 0.2, "everything": 0.2}


# a saved model with only the numbers it needs to play. predict() from sb3 is slow for one move at a time
class FastModel:
    def __init__(self, path):
        weights = MaskablePPO.load(path, device="cpu").policy.state_dict()
        names = sorted(n[:-7] for n in weights if n.startswith("mlp_extractor.policy_net") and n.endswith("weight"))
        self.layers = [(weights[n + ".weight"].numpy(), weights[n + ".bias"].numpy()) for n in names + ["action_net"]]
        # older models know fewer inputs
        self.inputs = self.layers[0][0].shape[1]

    def scores(self, obs, mask):
        x = obs[:self.inputs]
        for w, b in self.layers[:-1]:
            x = np.tanh(w @ x + b)
        w, b = self.layers[-1]
        return np.where(mask, w @ x + b, -np.inf)

    def choose(self, obs, mask):
        return int(np.argmax(self.scores(obs, mask)))

    # picks a move by its chance, so a table of copies doesn't play the same every time
    def sample(self, obs, mask):
        scores = self.scores(obs, mask)
        chances = np.cumsum(np.exp(scores - scores.max()))
        return int(np.searchsorted(chances, random.random() * chances[-1], side="right"))


def make_version_player(model, game):
    def version_player(market, player):
        obs, mask = timed_obs(game, player)
        return decode(model.sample(obs, mask))

    return version_player


# all the saved AIs we have, oldest first and the newest one of this run last
def find_versions(run_folder, old_folder="results/selfplay"):
    files = sorted(glob.glob(os.path.join(old_folder, "v*.zip")))
    for f in ["results/ppo_vs_bots.zip", os.path.join(old_folder, "best_old.zip"), os.path.join(old_folder, "best.zip")]:
        if os.path.exists(f):
            files.append(f)
    files += sorted(glob.glob(os.path.join(run_folder, "v*.zip")))
    return files


# half the time the newest version, otherwise any of the older ones
def pick_version(game, versions):
    model = versions[-1] if random.random() < 0.5 else random.choice(versions)
    return make_version_player(model, game)


# gives back 4 players, the one in the learner's seat is not used
def pick_table(name, game, versions):
    if name in classic:
        return [classic[name]] * 4
    if name == "mixed":
        return [random.choice(list(classic.values())) for p in range(4)]
    if name == "greedy styles":
        return [styles["greedy"]() for p in range(4)]
    if name == "mixed styles":
        return [random.choice(list(styles.values()))() for p in range(4)]
    if name == "versions":
        return [pick_version(game, versions) for p in range(4)]
    if name == "everything":
        table = []
        for p in range(4):
            if random.random() < 0.5:
                table.append(pick_version(game, versions))
            else:
                table.append(random.choice(list(styles.values()))())
        return table
    raise ValueError("no table called " + name)


# makes the table for each training game. it looks for new versions by itself, so self-play stays up to date
class TableMaker:
    def __init__(self, run_folder, shares=training_tables):
        self.run_folder = run_folder
        self.shares = shares
        self.loaded = {}

    def __call__(self, game):
        files = find_versions(self.run_folder)
        for f in files:
            if f not in self.loaded:
                self.loaded[f] = FastModel(f)
        name = random.choices(list(self.shares), weights=list(self.shares.values()))[0]
        return pick_table(name, game, [self.loaded[f] for f in files])
