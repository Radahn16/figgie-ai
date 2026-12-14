from figgie import make_deck, deal, goal_suit, score, suits


def test_deck_has_40_cards():
    deck, sizes = make_deck()
    assert len(deck) == 40


def test_deck_suit_sizes():
    for i in range(100):
        deck, sizes = make_deck()
        assert sorted(sizes.values()) == [8, 10, 10, 12]
        for suit in sizes:
            assert deck.count(suit) == sizes[suit]


def test_deal_four_players():
    deck, sizes = make_deck()
    hands = deal(deck, 4)
    assert len(hands) == 4
    for hand in hands:
        assert len(hand) == 10


def test_deal_five_players():
    deck, sizes = make_deck()
    hands = deal(deck, 5)
    for hand in hands:
        assert len(hand) == 8


def test_deal_loses_no_cards():
    deck, sizes = make_deck()
    hands = deal(deck, 4)
    all_cards = []
    for hand in hands:
        all_cards += hand
    assert sorted(all_cards) == sorted(deck)


def test_goal_suit_colours():
    assert goal_suit({"spades": 12, "clubs": 10, "hearts": 10, "diamonds": 8}) == "clubs"
    assert goal_suit({"clubs": 12, "spades": 8, "hearts": 10, "diamonds": 10}) == "spades"
    assert goal_suit({"hearts": 12, "spades": 10, "clubs": 10, "diamonds": 8}) == "diamonds"
    assert goal_suit({"diamonds": 12, "spades": 10, "clubs": 8, "hearts": 10}) == "hearts"


def test_goal_suit_has_8_or_10_cards():
    for i in range(100):
        deck, sizes = make_deck()
        assert sizes[goal_suit(sizes)] in (8, 10)


def test_score_clear_winner():
    hands = [["clubs"] * 5, ["clubs"] * 3, ["clubs"] * 2, []]
    assert score(hands, "clubs") == [50 + 100, 30, 20, 0]


def test_score_tie_splits_bonus():
    hands = [["clubs"] * 4, ["clubs"] * 4, [], []]
    assert score(hands, "clubs") == [40 + 60, 40 + 60, 0, 0]


def test_score_always_pays_out_whole_pot():
    for i in range(100):
        deck, sizes = make_deck()
        hands = deal(deck, 4)
        assert round(sum(score(hands, goal_suit(sizes))), 6) == 200

# trading

from figgie import Market, play_round, random_player, start_chips


def small_market():
    hands = [["spades", "spades"], ["clubs"], ["hearts"], []]
    return Market(hands)


def test_starting_chips_pay_ante():
    m = small_market()
    assert m.chips == [start_chips - 50] * 4


def test_bid_and_sell():
    m = small_market()
    assert m.act(1, ("bid", "spades", 7))
    assert m.act(0, ("sell", "spades"))
    assert m.hands[0] == ["spades"]
    assert m.hands[1] == ["clubs", "spades"]
    assert m.chips[0] == 307
    assert m.chips[1] == 293


def test_offer_and_buy():
    m = small_market()
    assert m.act(1, ("offer", "clubs", 9))
    assert m.act(3, ("buy", "clubs"))
    assert m.hands[3] == ["clubs"]
    assert m.chips[3] == 291
    assert m.chips[1] == 309


def test_new_bid_must_be_better():
    m = small_market()
    assert m.act(1, ("bid", "spades", 7))
    assert not m.act(2, ("bid", "spades", 7))
    assert m.act(2, ("bid", "spades", 8))
    assert m.bids["spades"] == (8, 2)


def test_new_offer_must_be_better():
    m = small_market()
    m.hands[1].append("spades")
    assert m.act(0, ("offer", "spades", 10))
    assert not m.act(1, ("offer", "spades", 11))
    assert m.act(1, ("offer", "spades", 9))
    assert m.offers["spades"] == (9, 1)


def test_cant_offer_card_you_dont_have():
    m = small_market()
    assert not m.act(3, ("offer", "spades", 5))
    assert m.offers["spades"] is None


def test_cant_sell_card_you_dont_have():
    m = small_market()
    m.act(1, ("bid", "hearts", 5))
    assert not m.act(3, ("sell", "hearts"))
    assert m.hands[3] == []


def test_cant_bid_more_than_your_chips():
    m = small_market()
    assert not m.act(0, ("bid", "clubs", 301))
    assert m.act(0, ("bid", "clubs", 300))


def test_cant_buy_without_enough_chips():
    m = small_market()
    m.act(0, ("offer", "spades", 50))
    m.chips[3] = 10
    assert not m.act(3, ("buy", "spades"))
    assert m.hands[3] == []


def test_cant_trade_with_yourself():
    m = small_market()
    m.act(0, ("offer", "spades", 5))
    assert not m.act(0, ("buy", "spades"))


def test_trade_clears_all_books():
    m = small_market()
    m.act(1, ("bid", "spades", 5))
    m.act(2, ("offer", "hearts", 12))
    m.act(0, ("sell", "spades"))
    for suit in m.bids:
        assert m.bids[suit] is None
        assert m.offers[suit] is None


def test_crossing_bid_trades_at_offer_price():
    m = small_market()
    m.act(0, ("offer", "spades", 6))
    assert m.act(2, ("bid", "spades", 10))
    assert m.hands[2] == ["hearts", "spades"]
    assert m.chips[2] == 294


def test_pass_and_bad_actions():
    m = small_market()
    assert m.act(0, ("pass",))
    assert not m.act(0, ("bid", "stars", 5))
    assert not m.act(0, ("bid", "clubs", 0))


def test_random_round_keeps_cards_and_chips():
    for i in range(50):
        market, goal, final = play_round([random_player] * 4)
        assert sum(len(h) for h in market.hands) == 40
        assert sum(market.chips) == 4 * 300
        assert min(market.chips) >= 0
        assert round(sum(final), 6) == 4 * 300 + 200


def test_crossing_offer_trades_at_bid_price():
    m = small_market()
    m.act(1, ("bid", "spades", 8))
    assert m.act(0, ("offer", "spades", 3))
    assert m.hands[0] == ["spades"]
    assert m.chips[0] == 308
    assert m.chips[1] == 292


def test_trades_gets_one_entry_per_trade():
    m = small_market()
    assert m.trades == []
    m.act(1, ("bid", "spades", 5))
    m.act(0, ("sell", "spades"))
    assert m.trades == [(1, 0, "spades", 5)]
    m.act(2, ("offer", "hearts", 4))
    m.act(3, ("buy", "hearts"))
    assert m.trades == [(1, 0, "spades", 5), (3, 2, "hearts", 4)]
    # a rejected move doesn't add anything
    m.act(3, ("sell", "diamonds"))
    assert len(m.trades) == 2


def test_play_round_trades_look_valid():
    for i in range(20):
        market, goal, final = play_round([random_player] * 4)
        for buyer, seller, suit, price in market.trades:
            assert buyer != seller
            assert price > 0


def test_make_deck_doesnt_change_suits():
    before = suits[:]
    for i in range(20):
        make_deck()
    assert suits == before


def test_any_suit_can_be_the_12():
    seen = set()
    for i in range(200):
        deck, sizes = make_deck()
        for suit in sizes:
            if sizes[suit] == 12:
                seen.add(suit)
    assert seen == set(suits)
