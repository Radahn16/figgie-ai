from math import comb

import numpy as np

from game.figgie import suits, partner


def all_decks():
    decks = []
    for big in suits:
        for small in suits:
            if small == big:
                continue
            sizes = {}
            for suit in suits:
                sizes[suit] = 10
            sizes[big] = 12
            sizes[small] = 8
            decks.append(sizes)
    return decks


def hand_likelihood(hand, sizes):
    ways = 1
    for suit in suits:
        ways *= comb(sizes[suit], hand.count(suit))
    return ways / comb(40, len(hand))


decks = all_decks()
seen = {}

# same decks as numpy arrays, plus a lookup table for comb(n, k)
deck_sizes = np.array([[sizes[suit] for suit in suits] for sizes in decks])
deck_goal = np.array([suits.index(partner[max(sizes, key=sizes.get)]) for sizes in decks])
comb_table = np.array([[comb(n, k) for k in range(41)] for n in range(13)], dtype=float)


def goal_probs(hand):
    key = tuple(hand.count(suit) for suit in suits)
    if key not in seen:
        # the comb(40, len(hand)) part is the same for every deck so it cancels
        ways = comb_table[deck_sizes, key].prod(axis=1)
        probs = np.bincount(deck_goal, weights=ways / ways.sum(), minlength=4)
        seen[key] = {suit: float(probs[i]) for i, suit in enumerate(suits)}
    return dict(seen[key])


def trade_probs(hand, trades, me, shift=0.1, by_price=False):
    probs = goal_probs(hand)
    for buyer, seller, suit, price in trades:
        if buyer == me:
            continue
        if by_price:
            probs[suit] *= 1 + shift * price / 5
        else:
            probs[suit] *= 1 + shift

    total = sum(probs.values())
    for suit in suits:
        probs[suit] /= total
    return probs


if __name__ == "__main__":
    hand = ["spades"] * 5 + ["clubs"] * 2 + ["hearts"] * 2 + ["diamonds"]
    print(hand)
    probs = goal_probs(hand)
    for suit in suits:
        print(suit, round(probs[suit], 3))
