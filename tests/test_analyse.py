from sb3_contrib import MaskablePPO

from training.train_ppo import FiggieVsBots
from checks.analyse import play_games, goal_cards_chart, bluff_chart, selling_chart
from checks import analyse


def test_analyse_makes_charts(tmp_path):
    analyse.out = str(tmp_path)
    model = MaskablePPO("MlpPolicy", FiggieVsBots(), n_steps=64, batch_size=64, verbose=0)
    logs = play_games(model, 3)

    assert len(logs) == 3
    for log in logs:
        assert log["names"].count("AI") == 1
        assert log["held"].shape == (201, 4)
        assert len(set(log["held"].sum(axis=1))) == 1

    held = goal_cards_chart(logs)
    assert "AI" in held
    bluff_chart(logs)
    selling_chart(logs)
    for name in ["1_goal_cards.png", "2_bluffing.png", "3_selling.png"]:
        assert (tmp_path / name).exists()
