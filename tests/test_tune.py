import numpy as np
from sb3_contrib import MaskablePPO

from game.figgie_env import raw_env
from training.train_ppo import FiggieVsBots, choose, load_model, input_size
from training.train_selfplay import eval_all, eval_tables
from training.tune import TuneEnv


def test_win_reward_adds_bonus_for_top_seat():
    model = MaskablePPO.load("results/ppo_vs_bots.zip")
    for reward in ["profit", "win"]:
        e = TuneEnv([model], reward)
        rng = np.random.default_rng(0)
        obs, info = e.reset(seed=1)
        done = False
        while not done:
            obs, r, done, cut, info = e.step(rng.choice(np.flatnonzero(e.action_masks())))
        bonus = 1 if reward == "win" and info["final"][e.seat] == max(info["final"]) else 0
        assert r == info["profit"] / 100 + bonus


def test_price_memory_survives_trades():
    g = raw_env()
    g.reset(seed=0)
    g.market.hands[1] = ["hearts"] * 10
    g.act(0, ("bid", "hearts", 4))
    g.act(2, ("bid", "hearts", 8))
    g.act(1, ("sell", "hearts"))
    assert g.market.bids["hearts"] is None
    assert g.price_memory(3)[2] == 6
    assert g.price_memory(0)[2] == 8
    g.act(1, ("offer", "hearts", 9))
    assert g.price_memory(3)[6] == 9
    g.reset(seed=1)
    assert g.price_memory(3) == [0] * 8


def test_old_model_plays_the_same_after_loading():
    old = MaskablePPO.load("results/ppo_vs_bots.zip")
    e = FiggieVsBots(["value"])
    new = load_model("results/ppo_vs_bots.zip", e)
    assert old.observation_space.shape[0] == input_size - 8
    assert new.observation_space.shape[0] == input_size
    for game in range(3):
        obs, info = e.reset(seed=game)
        done = False
        while not done:
            action = choose(old, obs, e.action_masks())
            assert action == choose(new, obs, e.action_masks())
            obs, r, done, cut, info = e.step(action)


def test_eval_covers_every_table():
    model = MaskablePPO.load("results/ppo_vs_bots.zip")
    win_rate, (mean, low, high), by_table = eval_all(model, 8)
    assert list(by_table) == eval_tables
    assert 0 <= win_rate <= 1
    assert abs(sum(by_table.values()) / len(by_table) - mean) < 1e-9
