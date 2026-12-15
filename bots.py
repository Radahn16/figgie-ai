import random

from figgie import suits

max_price = 20


# every move the player can make right now (one random price per bid/offer)
def legal_moves(market, player):
    moves = [("pass",)]
    chips = market.chips[player]
    hand = market.hands[player]

    for suit in suits:
        bid = market.bids[suit]
        offer = market.offers[suit]

        low = 1
        if bid is not None:
            low = bid[0] + 1
        high = min(chips, max_price)
        # don't hit our own offer
        if offer is not None and offer[1] == player:
            high = min(high, offer[0] - 1)
        if low <= high:
            moves.append(("bid", suit, random.randint(low, high)))

        if suit in hand:
            low = 1
            high = max_price
            if offer is not None:
                high = offer[0] - 1
            if bid is not None and bid[1] == player:
                low = bid[0] + 1
            if low <= high:
                moves.append(("offer", suit, random.randint(low, high)))

        if offer is not None and offer[1] != player and offer[0] <= chips:
            moves.append(("buy", suit))

        if bid is not None and bid[1] != player and suit in hand:
            moves.append(("sell", suit))

    return moves


def random_player(market, player):
    return random.choice(legal_moves(market, player))
