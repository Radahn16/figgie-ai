from game.figgie import Market
from game.bots import patience_edge, make_belief_player, make_value_player, game_length
from game.probability import goal_probs


def test_market_counts_turns():
    m = Market([["spades"] * 10, ["clubs"] * 10, ["hearts"] * 10, ["diamonds"] * 10])
    assert m.turns_played == 0
    m.act(0, ("pass",))
    m.act(1, ("bid", "spades", 5))
    assert m.turns_played == 2


def test_patience_shrinks_to_edge():
    m = Market([["spades"] * 10, ["clubs"] * 10, ["hearts"] * 10, ["diamonds"] * 10])
    assert patience_edge(m, 2, 4) == 6
    m.turns_played = game_length // 2
    assert patience_edge(m, 2, 4) == 4
    m.turns_played = game_length
    assert patience_edge(m, 2, 4) == 2


def hearts_market():
    hands = [["hearts"] * 3 + ["spades"] * 4 + ["clubs"] * 3, ["clubs"] * 10, ["spades"] * 10, ["diamonds"] * 10]
    return Market(hands)


def test_belief_waits_early_but_sells_late():
    player = make_belief_player(use_trades=False, edge=2, patience=4)
    value = goal_probs(hearts_market().hands[0])["hearts"] * 20
    price = int(value + 2) + 1

    early = hearts_market()
    early.bid(1, "hearts", price)
    assert player(early, 0) != ("sell", "hearts")

    late = hearts_market()
    late.bid(1, "hearts", price)
    late.turns_played = game_length - 1
    assert player(late, 0) == ("sell", "hearts")


def test_value_player_offers_higher_early():
    player = make_value_player(noise=0, patience=6)
    early_offers = []
    late_offers = []
    for i in range(50):
        m = hearts_market()
        move = player(m, 0)
        if move[0] == "offer":
            early_offers.append(move[2])
        m.turns_played = game_length
        move = player(m, 0)
        if move[0] == "offer":
            late_offers.append(move[2])
    assert min(early_offers) > min(late_offers)
