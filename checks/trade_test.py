import random

from game.figgie import make_deck, deal, goal_suit, Market, play_round
from game.probability import goal_probs, trade_probs
from game.bots import make_belief_player

hand_only = make_belief_player(use_trades=False)


# how much chance player 0 gives the real goal suit, before and after reading trades
def belief_check(games=500, shift=0.1, by_price=False):
    before = 0
    after = 0
    for i in range(games):
        deck, sizes = make_deck()
        hands = deal(deck, 4)
        goal = goal_suit(sizes)
        market = Market(hands)
        for t in range(200):
            p = t % 4
            market.act(p, hand_only(market, p))
        before += goal_probs(hands[0])[goal]
        after += trade_probs(hands[0], market.trades, 0, shift, by_price)[goal]
    return before / games, after / games


# one trade reader vs three hand-only bots, changing seats every game
def profit_check(games=4000, shift=0.1, by_price=False):
    reader = make_belief_player(shift=shift, by_price=by_price)
    reader_total = 0
    others_total = 0
    for i in range(games):
        seat = i % 4
        players = [hand_only] * 4
        players[seat] = reader
        market, goal, final = play_round(players)
        reader_total += final[seat]
        others_total += (sum(final) - final[seat]) / 3
    return reader_total / games, others_total / games


if __name__ == "__main__":
    random.seed(1)
    for by_price in [False, True]:
        rule = "by price" if by_price else "count"
        for shift in [0.1, 0.2]:
            before, after = belief_check(shift=shift, by_price=by_price)
            reader, others = profit_check(shift=shift, by_price=by_price)
            print(rule, "shift", shift,
                  "| goal chance", round(before, 3), "->", round(after, 3),
                  "| reader", round(reader, 1), "vs hand-only", round(others, 1))
