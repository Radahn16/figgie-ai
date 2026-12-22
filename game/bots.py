import random

from game.figgie import suits
from game.probability import goal_probs, trade_probs
from game.values import quote_prices

max_price = 20
game_length = 200


# real people wait for a good price early on, and only get cheaper near the end.
# so the gap they want from their value starts at edge + patience and shrinks to edge
def patience_edge(market, edge, patience):
    left = max(0, 1 - market.turns_played / game_length)
    return edge + patience * left


# bids and offers come with a (low, high) price range
def legal_moves(market, player):
    moves = [("pass",)]
    chips = market.chips[player]
    hand = market.hands[player]
    top = min(chips, max_price)

    for suit in suits:
        bid = market.bids[suit]
        offer = market.offers[suit]
        have = suit in hand

        low = 1
        if bid is not None:
            low = bid[0] + 1
        high = top
        if offer is not None and offer[1] == player and offer[0] <= high:
            high = offer[0] - 1
        if low <= high:
            moves.append(("bid", suit, low, high))

        if have:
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

        if bid is not None and bid[1] != player and have:
            moves.append(("sell", suit))

    return moves


def random_player(market, player):
    move = random.choice(legal_moves(market, player))
    if move[0] == "bid" or move[0] == "offer":
        return (move[0], move[1], random.randint(move[2], move[3]))
    return move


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


def make_belief_player(goal_value=20, edge=2, use_trades=True, shift=0.1, by_price=False, patience=4):
    def belief_player(market, player):
        hand = market.start_hands[player]
        if use_trades:
            probs = trade_probs(hand, market.trades, player, shift, by_price)
        else:
            probs = goal_probs(hand)

        values = {}
        for suit in suits:
            values[suit] = probs[suit] * goal_value
        gap = patience_edge(market, edge, patience)

        # only take a price that beats its value by the gap, not just any price over it
        moves = legal_moves(market, player)
        for move in moves:
            if move[0] == "buy" and market.offers[move[1]][0] <= values[move[1]] - gap:
                return move
            if move[0] == "sell" and market.bids[move[1]][0] >= values[move[1]] + gap:
                return move

        quotes = []
        for move in moves:
            if move[0] == "bid":
                price = round(values[move[1]] - gap)
            elif move[0] == "offer":
                price = round(values[move[1]] + gap)
            else:
                continue
            if move[2] <= price <= move[3]:
                quotes.append((move[0], move[1], price))
        if len(quotes) == 0:
            return ("pass",)
        return random.choice(quotes)

    return belief_player


def make_value_player(edge=1, max_hold=6, bonus_weight=0.5, shift=0.1, noise=1, patience=6):
    def value_player(market, player):
        probs = trade_probs(market.start_hands[player], market.trades, player, shift)
        hand = market.hands[player]
        gap = patience_edge(market, edge, patience)
        quotes = quote_prices(probs, hand, gap, max_hold, bonus_weight)

        moves = legal_moves(market, player)

        for move in moves:
            if move[0] == "buy":
                bid = quotes[move[1]][0]
                if bid is not None and market.offers[move[1]][0] <= bid:
                    return move
            if move[0] == "sell":
                offer = quotes[move[1]][1]
                if offer is not None and market.bids[move[1]][0] >= offer:
                    return move

        choices = []
        for move in moves:
            if move[0] == "bid":
                price = quotes[move[1]][0]
            elif move[0] == "offer":
                price = quotes[move[1]][1]
            else:
                continue
            if price is None:
                continue
            price += random.randint(-noise, noise)
            if move[2] <= price <= move[3]:
                choices.append((move[0], move[1], price))
        if len(choices) == 0:
            return ("pass",)
        return random.choice(choices)

    return value_player


value_player = make_value_player()
