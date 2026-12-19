from figgie import suits, Market, play_round
from values import card_value, quote_prices, cards_to_win
from bots import legal_moves, make_value_player, value_player, make_belief_player

even = {"spades": 0.25, "clubs": 0.25, "hearts": 0.25, "diamonds": 0.25}


def test_sure_goal_card_pays_10_plus_bonus_bit():
    assert card_value(1, 0, bonus_weight=0) == 10
    assert card_value(1, 0) > 10


def test_impossible_suit_is_worth_nothing():
    assert card_value(0, 2) == 0


def test_bonus_stops_after_enough_cards():
    assert card_value(0.5, cards_to_win - 1) > card_value(0.5, cards_to_win)
    assert card_value(0.5, cards_to_win) == card_value(0.5, cards_to_win + 3)


def test_likelier_suit_is_worth_more():
    assert card_value(0.6, 2) > card_value(0.2, 2)


def test_bid_below_offer():
    hand = ["spades"] * 3 + ["clubs"] * 3 + ["hearts"] * 2 + ["diamonds"] * 2
    quotes = quote_prices(even, hand)
    for suit in suits:
        bid, offer = quotes[suit]
        assert bid < offer


def test_quotes_around_value():
    hand = ["spades"] * 2 + ["clubs"] * 8
    probs = {"spades": 0.7, "clubs": 0.1, "hearts": 0.1, "diamonds": 0.1}
    bid, offer = quote_prices(probs, hand, edge=1)["spades"]
    assert bid == round(card_value(0.7, 2) - 1)
    assert offer == round(card_value(0.7, 1) + 1)


def test_no_offer_without_the_card():
    hand = ["spades"] * 10
    quotes = quote_prices(even, hand)
    assert quotes["hearts"][1] is None


def test_stop_buying_when_holding_too_many():
    probs = {"spades": 0.9, "clubs": 0.04, "hearts": 0.03, "diamonds": 0.03}
    assert quote_prices(probs, ["spades"] * 5, max_hold=6)["spades"][0] is not None
    assert quote_prices(probs, ["spades"] * 6, max_hold=6)["spades"][0] is None


def test_no_bid_on_worthless_suit():
    probs = {"spades": 1, "clubs": 0, "hearts": 0, "diamonds": 0}
    assert quote_prices(probs, ["spades"])["clubs"][0] is None


def test_value_player_buys_cheap_offer():
    hands = [["clubs"] * 10, ["spades"] * 10, ["hearts"] * 10, ["diamonds"] * 10]
    market = Market(hands)
    # player 0 has 10 clubs, so spades is very likely the goal
    market.offer(1, "spades", 2)
    assert value_player(market, 0) == ("buy", "spades")


def test_value_player_moves_are_legal():
    for i in range(50):
        market, goal, final = play_round([value_player] * 4, turns=100)
        for p in range(4):
            move = value_player(market, p)
            if move[0] in ("bid", "offer"):
                found = False
                for m in legal_moves(market, p):
                    if m[0] == move[0] and m[1] == move[1] and m[2] <= move[2] <= m[3]:
                        found = True
                assert found
            else:
                assert move in legal_moves(market, p)


def test_value_player_never_rejected():
    for i in range(50):
        market, goal, final = play_round([value_player] * 4, turns=1)
        for t in range(200):
            p = t % 4
            assert market.act(p, value_player(market, p))


def test_max_hold_respected_when_buying():
    player = make_value_player(max_hold=3)
    for i in range(100):
        market, goal, final = play_round([player] * 4)
        for p in range(4):
            start = market.start_hands[p]
            for suit in suits:
                # it can only grow a suit by buying, and it stops at 3
                if market.hands[p].count(suit) > start.count(suit):
                    assert market.hands[p].count(suit) <= 3
