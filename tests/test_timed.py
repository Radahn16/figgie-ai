import random

import numpy as np
import pytest
from sb3_contrib import MaskablePPO

from game.figgie import Market, suits
from training.train_ppo import seat_obs, choose, input_size
from training.timed_game import TimedGame, TimedFiggie, timed_obs, timed_size, ticks
from training.opponents import (FastModel, make_bluff_player, make_trader_player, make_chaser_player,
                                find_versions, pick_table, styles, test_tables)
from game.bots import legal_moves
from training.train_timed import load_start, clearly_better
from checks.check_timed import make_jobs
from training.copy_play import record, copy_player


def play_random(e, seed):
    rng = np.random.default_rng(seed)
    obs, info = e.reset(seed=seed)
    moves = 0
    done = False
    while not done:
        assert e.observation_space.contains(obs)
        obs, r, done, cut, info = e.step(rng.choice(np.flatnonzero(e.action_masks())))
        moves += 1
    return moves, r, info


def new_game(hands=None, seed=0):
    g = TimedGame()
    g.reset(seed=seed)
    if hands:
        g.market = Market(hands)
    return g


one_suit_each = [[s] * 10 for s in suits]


def test_everyone_can_act_in_the_same_tick():
    g = new_game(one_suit_each)
    g.play_tick({0: ("offer", "spades", 9), 1: ("offer", "clubs", 8), 2: ("bid", "diamonds", 3), 3: ("pass",)})
    assert g.market.offers["spades"] == (9, 0)
    assert g.market.offers["clubs"] == (8, 1)
    assert g.market.bids["diamonds"] == (3, 2)
    assert g.tick == 1


def test_only_one_player_wins_a_race():
    buyers = set()
    for i in range(40):
        g = new_game(one_suit_each, seed=i)
        g.play_tick({0: ("offer", "spades", 5)})
        g.play_tick({1: ("buy", "spades"), 2: ("buy", "spades")})
        assert len(g.market.trades) == 1
        buyers.add(g.market.trades[0][0])
    assert buyers == {1, 2}


def test_never_pays_more_than_the_price_it_saw():
    for i in range(40):
        g = new_game([["spades"] * 10, ["clubs"] * 10, ["hearts"] * 10, ["spades"] * 10], seed=i)
        g.play_tick({0: ("offer", "spades", 5)})
        g.play_tick({1: ("buy", "spades"), 2: ("buy", "spades"), 3: ("offer", "spades", 4), 0: ("offer", "spades", 15)})
        assert all(price <= 5 for buyer, seller, suit, price in g.market.trades)


def test_clock_uses_the_old_200_scale():
    g = new_game()
    for t in range(ticks // 2):
        g.play_tick({p: ("pass",) for p in range(4)})
    assert g.turn == 100
    assert g.market.turns_played == 100


def test_game_lasts_120_ticks_and_adds_up():
    e = TimedFiggie(lambda game: [styles["greedy"]()] * 4)
    for seed in range(5):
        moves, reward, info = play_random(e, seed)
        assert moves == ticks == 120
        assert abs(sum(info["final"]) - 4 * 350) < 1e-6
        assert reward == info["profit"] / 100
        assert sum(len(h) for h in e.game.market.hands) == 40


def test_same_seed_same_timed_game():
    e = TimedFiggie(lambda game: pick_table("mixed", game, []))
    assert play_random(e, 3) == play_random(e, 3)


def test_old_models_see_the_same_first_inputs():
    g = new_game()
    obs, mask = timed_obs(g, 2)
    old, old_mask = seat_obs(g, 2)
    assert len(old) == input_size and len(obs) == timed_size
    assert np.array_equal(obs[:input_size], old)
    assert np.array_equal(mask, old_mask)


def test_memory_says_who_bid_and_what_the_last_price_was():
    g = new_game([["spades"] * 10, ["clubs"] * 10, ["hearts"] * 10, ["diamonds"] * 10])
    g.play_tick({1: ("bid", "spades", 6)})
    g.play_tick({0: ("sell", "spades")})
    extra = timed_obs(g, 0)[0][input_size:]
    assert extra[0] == pytest.approx(0.6)
    assert extra[12] == pytest.approx(0.6)
    assert np.count_nonzero(extra) == 2
    assert timed_obs(g, 3)[0][input_size + 4] == pytest.approx(0.6)


def test_price_memory_same_as_the_turn_game():
    g = new_game()
    rng = random.Random(1)
    for t in range(60):
        g.play_tick({p: random_move(g.market, p, rng) for p in range(4)})
    for p in range(4):
        assert g.price_memory(p) == pytest.approx(super(TimedGame, g).price_memory(p))


def random_move(market, p, rng):
    m = rng.choice(legal_moves(market, p))
    return m if len(m) < 3 else (m[0], m[1], rng.randint(m[2], m[3]))


def test_bots_only_make_legal_moves():
    for name, make in styles.items():
        for seed in range(5):
            g = new_game()
            bots = [make() for p in range(4)]
            for t in range(ticks):
                moves = {p: bots[p](g.market, p) for p in range(4)}
                for p, move in moves.items():
                    assert any(m[:2] == move[:2] and (len(m) < 3 or m[2] <= move[2] <= m[3])
                               for m in legal_moves(g.market, p)), name
                g.play_tick(moves)


def test_bluffer_bids_up_a_suit_early_then_sells_it():
    bot = make_bluff_player()
    hands = [["hearts"] * 6 + ["clubs"] * 4, ["clubs"] * 10, ["spades"] * 10, ["diamonds"] * 10]
    m = Market(hands)
    assert bot(m, 0)[:2] == ("bid", "hearts")
    m.turns_played = 150
    m.bid(1, "hearts", 9)
    assert bot(m, 0) == ("sell", "hearts")


def test_trader_bids_low_but_takes_a_good_offer():
    bot = make_trader_player()
    hands = [["hearts"] * 5 + ["diamonds"] * 3 + ["spades"] * 2, ["diamonds"] * 7 + ["clubs"] * 3,
             ["spades"] * 10, ["clubs"] * 10]
    m = Market(hands)
    m.offer(1, "diamonds", 20)
    seen = [bot(m, 0) for i in range(50)]
    bids = [move[2] for move in seen if move[:2] == ("bid", "diamonds")]
    assert bids and max(bids) <= 3
    assert ("buy", "diamonds") not in seen
    m.turns_played = 150
    m.offer(1, "diamonds", 6)
    assert bot(m, 0) == ("buy", "diamonds")


def test_trader_hurries_when_a_rival_buys_its_suit():
    bot = make_trader_player()
    hands = [["hearts"] * 5 + ["diamonds"] * 3 + ["spades"] * 2, ["diamonds"] * 7 + ["clubs"] * 3,
             ["spades"] * 10, ["clubs"] * 10]
    m = Market(hands)
    m.offer(1, "diamonds", 8)
    assert bot(m, 0) != ("buy", "diamonds")
    m.buy(2, "diamonds")
    m.offer(1, "diamonds", 8)
    assert bot(m, 0) == ("buy", "diamonds")


def test_chaser_only_pays_extra_with_a_skewed_hand():
    bot = make_chaser_player()
    rest = [["diamonds"] * 10, ["spades"] * 10, ["clubs"] * 10]
    m = Market([["hearts"] * 7 + ["spades"] * 2 + ["clubs"]] + rest)
    m.turns_played = 150
    m.offer(1, "diamonds", 9)
    assert bot(m, 0) == ("buy", "diamonds")
    m = Market([["hearts"] * 3 + ["spades"] * 3 + ["clubs"] * 2 + ["diamonds"] * 2] + rest)
    m.offer(1, "diamonds", 9)
    assert bot(m, 0) != ("buy", "diamonds")
    m.offer(1, "diamonds", 4)
    assert bot(m, 0) == ("buy", "diamonds")


def test_fast_model_is_the_same_as_the_real_one():
    model = MaskablePPO.load("results/ppo_vs_bots.zip")
    fast = FastModel("results/ppo_vs_bots.zip")
    e = TimedFiggie(lambda game: pick_table("mixed", game, []))
    obs, info = e.reset(seed=0)
    done = False
    while not done:
        a = choose(model, obs, e.action_masks())
        assert fast.choose(obs, e.action_masks()) == a
        obs, r, done, cut, info = e.step(a)


def test_find_versions_gets_every_saved_version(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "selfplay").mkdir()
    (tmp_path / "run").mkdir()
    for f in ["selfplay/v001.zip", "selfplay/best.zip", "run/v000.zip", "run/v001.zip", "run/best.zip"]:
        (tmp_path / f).write_text("")
    found = [f.replace(str(tmp_path) + "/", "") for f in find_versions(str(tmp_path / "run"), str(tmp_path / "selfplay"))]
    assert found == ["selfplay/v001.zip", "selfplay/best.zip", "run/v000.zip", "run/v001.zip"]


def test_every_table_has_four_players():
    versions = [FastModel("results/ppo_vs_bots.zip")]
    g = new_game()
    for name in test_tables + ["versions", "everything", "greedy styles"]:
        table = pick_table(name, g, versions)
        assert len(table) == 4
        for p in range(4):
            table[p](g.market, p)


def test_start_model_plays_like_before():
    fast_old = FastModel("results/ppo_vs_bots.zip")
    e = TimedFiggie(lambda game: pick_table("mixed", game, []))
    new = load_start("results/ppo_vs_bots.zip", e)
    assert new.observation_space.shape[0] == timed_size
    obs, info = e.reset(seed=1)
    done = False
    while not done:
        a = fast_old.choose(obs, e.action_masks())
        assert choose(new, obs, e.action_masks()) == a
        obs, r, done, cut, info = e.step(a)


def test_only_clear_wins_count_as_better():
    rng = np.random.default_rng(0)
    old = rng.normal(20, 40, 4000)
    assert clearly_better(old + rng.normal(5, 10, 4000), old)
    assert not clearly_better(old + rng.normal(0, 10, 4000), old)
    assert not clearly_better(old - 5, old)


def test_copying_gets_closer_to_the_teacher():
    data = record("results/ppo_vs_bots.zip", games=20, seed=0)
    assert len(data[0]) == 20 * ticks
    e = TimedFiggie(lambda game: pick_table("mixed", game, []))
    model = load_start("fresh", e, net=[32])
    losses = copy_player(model, data, epochs=4)
    assert losses[-1] < losses[0]


def test_every_table_gets_its_own_cards():
    jobs = make_jobs("a.zip", ["belief", "greedy"], 120, 1000, 50)
    seeds = [s for path, table, games, seed in jobs for s in range(seed, seed + games)]
    assert len(seeds) == len(set(seeds)) == 240
    assert [j[1:] for j in make_jobs("b.zip", ["belief", "greedy"], 120, 1000, 50)] == [j[1:] for j in jobs]
