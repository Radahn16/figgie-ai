import random

from figgie import suits

max_price = 20


# every move the player can make right now.
# bids and offers come with a price range (low, high) instead of a price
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
            moves.append(("bid", suit, low, high))

        if suit in hand:
            low = 1
            high = max_price
            if offer is not None:
                high = offer[0] - 1
            if bid is not None and bid[1] == player:
                low = bid[0] + 1
            if low <= high:
                moves.append(("offer", suit, low, high))

        if offer is not None and offer[1] != player and offer[0] <= chips:
            moves.append(("buy", suit))

        if bid is not None and bid[1] != player and suit in hand:
            moves.append(("sell", suit))

    return moves


def random_player(market, player):
    move = random.choice(legal_moves(market, player))
    # only pick a price once we know it's a bid or offer
    if move[0] == "bid" or move[0] == "offer":
        return (move[0], move[1], random.randint(move[2], move[3]))
    return move


# thinks every card is worth the same fixed value
def make_greedy_player(value=7, edge=1):
    def greedy_player(market, player):
        moves = legal_moves(market, player)

        for move in moves:
            if move[0] == "buy" and market.offers[move[1]][0] < value:
                return move
            if move[0] == "sell" and market.bids[move[1]][0] > value:
                return move

        quotes = []
        for move in moves:
            if move[0] == "bid" and move[2] <= value - edge <= move[3]:
                quotes.append(("bid", move[1], value - edge))
            if move[0] == "offer" and move[2] <= value + edge <= move[3]:
                quotes.append(("offer", move[1], value + edge))
        if len(quotes) == 0:
            return ("pass",)
        return random.choice(quotes)

    return greedy_player


greedy_player = make_greedy_player()