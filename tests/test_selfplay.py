import numpy as np
from sb3_contrib import MaskablePPO

from training.train_ppo import FiggieVsBots
from training.train_selfplay import SelfPlayEnv, eval_vs_belief


def test_selfplay_game_runs():
    model = MaskablePPO("MlpPolicy", FiggieVsBots(), n_steps=64, batch_size=32)
    e = SelfPlayEnv([model, model])
    rng = np.random.default_rng(0)
    obs, info = e.reset(seed=1)
    moves = 0
    done = False
    while not done:
        obs, reward, done, cut, info = e.step(rng.choice(np.flatnonzero(e.action_masks())))
        moves += 1
    assert moves == 50
    assert len(info["final"]) == 4


def test_win_rate_between_0_and_1():
    model = MaskablePPO("MlpPolicy", FiggieVsBots(), n_steps=64, batch_size=32)
    win_rate, result = eval_vs_belief(model, games=5)
    assert 0 <= win_rate <= 1
