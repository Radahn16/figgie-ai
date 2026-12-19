from figgie import make_deck, deal, goal_suit, suits
from probability import all_decks, hand_likelihood, goal_probs, trade_probs


def test_twelve_decks():
    decks = all_decks()
    assert len(decks) == 12
    for sizes in decks:
        assert sorted(sizes.values()) == [8, 10, 10, 12]


def test_probs_add_to_one():
    probs = goal_probs(["spades"] * 4 + ["hearts"] * 3 + ["diamonds"] * 3)
    assert abs(sum(probs.values()) - 1) < 1e-9


def test_empty_hand_is_even():
    probs = goal_probs([])
    for suit in suits:
        assert abs(probs[suit] - 0.25) < 1e-9


def test_impossible_hand():
    # can't have 9 hearts if hearts only has 8
    sizes = {"spades": 10, "clubs": 12, "hearts": 8, "diamonds": 10}
    assert hand_likelihood(["hearts"] * 9 + ["spades"], sizes) == 0


def test_lots_of_spades_means_clubs():
    probs = goal_probs(["spades"] * 7 + ["hearts"] * 2 + ["diamonds"])
    assert max(probs, key=probs.get) == "clubs"
    assert probs["clubs"] > 0.6


def test_matches_real_deals():
    hand = ["spades"] * 5 + ["clubs"] * 2 + ["hearts"] * 2 + ["diamonds"]
    hits = 0
    goals = {}
    for suit in suits:
        goals[suit] = 0

    for i in range(300000):
        deck, sizes = make_deck()
        mine = deal(deck, 4)[0]
        if sorted(mine) == sorted(hand):
            hits += 1
            goals[goal_suit(sizes)] += 1

    assert hits > 200
    probs = goal_probs(hand)
    for suit in suits:
        assert abs(goals[suit] / hits - probs[suit]) < 0.08


hand = ["spades"] * 3 + ["clubs"] * 3 + ["hearts"] * 2 + ["diamonds"] * 2


def test_no_trades_same_as_hand():
    assert trade_probs(hand, [], 0) == goal_probs(hand)


def test_others_buying_raises_suit():
    trades = [(1, 2, "hearts", 6), (3, 2, "hearts", 7)]
    before = goal_probs(hand)
    after = trade_probs(hand, trades, 0)
    assert after["hearts"] > before["hearts"]
    assert after["spades"] < before["spades"]
    assert abs(sum(after.values()) - 1) < 1e-9


def test_own_buys_ignored():
    trades = [(0, 2, "hearts", 6), (0, 1, "hearts", 7)]
    assert trade_probs(hand, trades, 0) == goal_probs(hand)


def test_bigger_shift_moves_more():
    trades = [(1, 2, "hearts", 6)]
    small = trade_probs(hand, trades, 0, shift=0.1)
    big = trade_probs(hand, trades, 0, shift=0.5)
    assert big["hearts"] > small["hearts"]


def test_pricey_buy_counts_more():
    cheap = trade_probs(hand, [(1, 2, "hearts", 3)], 0, by_price=True)
    pricey = trade_probs(hand, [(1, 2, "hearts", 12)], 0, by_price=True)
    assert pricey["hearts"] > cheap["hearts"]
