from math import comb

from figgie import suits, partner


# one suit has 12 cards, another has 8, the other two have 10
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


# multivariate hypergeometric
def hand_likelihood(hand, sizes):
    ways = 1
    for suit in suits:
        ways *= comb(sizes[suit], hand.count(suit))
    return ways / comb(40, len(hand))


def goal_probs(hand):
    decks = all_decks()
    probs = {}
    for suit in suits:
        probs[suit] = 0

    # all 12 decks start equally likely so the prior cancels out
    total = 0
    for sizes in decks:
        total += hand_likelihood(hand, sizes)

    for sizes in decks:
        for suit in suits:
            if sizes[suit] == 12:
                probs[partner[suit]] += hand_likelihood(hand, sizes) / total
    return probs


# each time someone else buys a suit, it looks a bit more like the goal.
# with by_price, paying 10 counts twice as much as paying 5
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
