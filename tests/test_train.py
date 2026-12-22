import numpy as np
from stable_baselines3.common.env_checker import check_env

from training.train_ppo import FiggieVsBots


def test_gym_env_check():
    check_env(FiggieVsBots(["random", "belief"]))


def test_agent_gets_50_moves_and_a_profit():
    e = FiggieVsBots(["value"])
    rng = np.random.default_rng(0)
    for game in range(5):
        obs, info = e.reset(seed=game)
        moves = 0
        done = False
        while not done:
            assert e.observation_space.contains(obs)
            action = rng.choice(np.flatnonzero(e.action_masks()))
            obs, reward, done, cut, info = e.step(action)
            moves += 1
        assert moves == 50
        assert reward == info["profit"] / 100


def test_net_trades_get_filled_in():
    e = FiggieVsBots(["value"])
    rng = np.random.default_rng(0)
    e.reset(seed=3)
    done = False
    while not done:
        obs, reward, done, cut, info = e.step(rng.choice(np.flatnonzero(e.action_masks())))
    assert len(e.game.market.trades) > 0
    assert np.abs(e.game.net).sum() > 0
    assert e.game.net.sum() == 0
