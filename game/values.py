from game.figgie import suits, pot, per_card

# goal suit usually has 10 cards
bonus = pot - per_card * 10

# past this many, extra cards don't help win the bonus
cards_to_win = 5


def card_value(prob, holding, bonus_weight=0.5):
    value = per_card
    if holding < cards_to_win:
        value += bonus_weight * bonus / cards_to_win
    return prob * value


# returns {suit: (bid, offer)}, None means don't quote
def quote_prices(probs, hand, edge=1, max_hold=6, bonus_weight=0.5):
    quotes = {}
    for suit in suits:
        holding = hand.count(suit)

        bid = None
        buy_value = card_value(probs[suit], holding, bonus_weight)
        if holding < max_hold and buy_value - edge >= 1:
            bid = round(buy_value - edge)

        offer = None
        if holding > 0:
            sell_value = card_value(probs[suit], holding - 1, bonus_weight)
            offer = round(sell_value + edge)
            if bid is not None and offer <= bid:
                offer = bid + 1

        quotes[suit] = (bid, offer)
    return quotes


if __name__ == "__main__":
    from game.probability import goal_probs

    hand = ["spades"] * 5 + ["clubs"] * 2 + ["hearts"] * 2 + ["diamonds"]
    probs = goal_probs(hand)
    quotes = quote_prices(probs, hand)
    for suit in suits:
        print(suit, "holding", hand.count(suit), "goal chance", round(probs[suit], 3),
              "bid", quotes[suit][0], "offer", quotes[suit][1])
