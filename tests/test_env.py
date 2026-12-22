import numpy as np
from pettingzoo.test import api_test, seed_test

from game.figgie import suits
from game.bots import legal_moves, value_player
from game.figgie_env import env, raw_env, encode, decode, num_actions


def play_random(e, seed):
    rng = np.random.default_rng(seed)
    e.reset(seed=seed)
    totals = {}
    for agent in e.agent_iter():
        obs, reward, done, cut, info = e.last()
        totals[agent] = totals.get(agent, 0) + reward
        if done or cut:
            e.step(None)
        else:
            e.step(int(rng.choice(np.flatnonzero(obs["action_mask"]))))
    return totals


def test_pettingzoo_api():
    api_test(env(), num_cycles=300)


def test_same_seed_same_game():
    seed_test(env)


def test_encode_decode_round_trip():
    for action in range(num_actions):
        assert encode(decode(action)) == action


def test_mask_matches_legal_moves():
    e = raw_env()
    e.reset(seed=3)
    for t in range(200):
        p = t % 4
        mask = e.observe(e.agent_selection)["action_mask"]
        for action in np.flatnonzero(mask):
            move = decode(action)
            ok = False
            for m in legal_moves(e.market, p):
                if m[:2] == move[:2] and (len(m) < 3 or m[2] <= move[2] <= m[3]):
                    ok = True
            assert ok
        e.step(encode(value_player(e.market, p)))


def test_masked_moves_never_rejected():
    e = raw_env()
    rng = np.random.default_rng(0)
    for game in range(20):
        e.reset(seed=game)
        for t in range(200):
            obs = e.observe(e.possible_agents[t % 4])
            action = int(rng.choice(np.flatnonzero(obs["action_mask"])))
            assert e.market.act(t % 4, decode(action))


def test_random_game_keeps_cards_and_chips():
    e = env()
    for game in range(10):
        play_random(e, game)
        m = e.unwrapped.market
        assert sum(len(h) for h in m.hands) == 40
        assert sum(m.chips) == 4 * 300


def test_rewards_add_to_zero():
    e = env()
    totals = play_random(e, 5)
    assert len(totals) == 4
    assert abs(sum(totals.values())) < 1e-9


def test_observation_is_from_my_seat():
    e = raw_env()
    e.reset(seed=1)
    for i, agent in enumerate(e.possible_agents):
        obs = e.observe(agent)["observation"]
        hand = [e.market.hands[i].count(s) for s in suits]
        assert list(obs[:4]) == hand


def test_bare_env_plays_same_game_as_wrapped():
    from training.selfplay import play_game, random_policy
    for seed in range(5):
        assert play_game(random_policy, seed) == play_game(random_policy, seed, wrapped=True)


def test_parallel_games_match_one_core():
    from training.selfplay import play_games, parallel_games
    assert parallel_games(10, workers=3) == play_games(range(10))


def test_parallel_tournament():
    from checks.tournament import parallel_tournament
    profits, others = parallel_tournament("random", games=40, workers=4)
    assert len(profits) == 40 and len(others) == 40
    for p, o in zip(profits, others):
        assert abs(p + 3 * o) < 1e-9
