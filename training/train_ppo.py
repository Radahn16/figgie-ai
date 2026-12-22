import random
import sys

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from game.figgie import suits, score, start_chips
from game.figgie_env import raw_env, decode, obs_size, num_actions
from game.bots import random_player, make_belief_player, value_player
from game.probability import trade_probs
from checks.tournament import mean_ci

opponents = {
    "random": random_player,
    "belief": make_belief_player(),
    "value": value_player,
}

# hand, net trades, hand sizes, chips, books, turns left
scale = np.array([10] * 4 + [5] * 16 + [10] * 4 + [300] * 4 + [20] * 4 + [4] * 4 + [20] * 4 + [4] * 4 + [200], dtype=np.float32)

# what the net sees: the env's numbers, 4 goal suit guesses and 8 remembered prices
input_size = obs_size + 4 + 8


def seat_obs(game, seat):
    obs = game.observe(game.possible_agents[seat])
    mask = obs["action_mask"].astype(bool)
    # the bots' goal suit guess from probability.py, the net had trouble working it out alone
    m = game.market
    probs = trade_probs(m.start_hands[seat], m.trades, seat)
    guess = [probs[s] for s in suits]
    # new inputs go at the end, so older models can still read the start
    prices = np.array(game.price_memory(seat)) / 10
    return np.concatenate([obs["observation"] / scale, guess, prices]).astype(np.float32), mask


# older models were trained before the price memory, so they only get the inputs they know
def choose(model, obs, mask, deterministic=True):
    size = model.observation_space.shape[0]
    action, _ = model.predict(obs[:size], action_masks=mask, deterministic=deterministic)
    return int(action)


def new_model(env, **kwargs):
    return MaskablePPO("MlpPolicy", env, n_steps=2048, batch_size=256, ent_coef=0.01, verbose=0, **kwargs)


# loads a model to train it more. an older one gets the new inputs added with weight 0,
# so it plays exactly like before and can learn to use them from there
def load_model(path, env, **kwargs):
    old = MaskablePPO.load(path)
    if old.observation_space.shape[0] == input_size:
        return MaskablePPO.load(path, env=env, **kwargs)

    model = new_model(env, **kwargs)
    weights = old.policy.state_dict()
    for name in ["mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"]:
        extra = torch.zeros(weights[name].shape[0], input_size - weights[name].shape[1])
        weights[name] = torch.cat([weights[name].cpu(), extra], dim=1)
    model.policy.load_state_dict(weights)
    model.num_timesteps = old.num_timesteps
    return model


# lets a trained model sit at the table like any other bot
def make_ppo_player(model, game):
    def ppo_player(market, player):
        obs, mask = seat_obs(game, player)
        return decode(choose(model, obs, mask, deterministic=False))

    return ppo_player


# one learning player against three fixed bots, the bots move inside step()
class FiggieVsBots(gym.Env):
    def __init__(self, names=("random",)):
        super().__init__()
        self.names = list(names)
        self.game = raw_env()
        self.observation_space = gym.spaces.Box(-10, 10, shape=(input_size,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(num_actions)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            random.seed(seed)
        self.game.reset()
        self.seat = random.randrange(4)
        self.bots = self.pick_bots()
        self.play_bots()
        return self.my_obs(), {}

    def pick_bots(self):
        name = random.choice(self.names)
        return [opponents[name]] * 4

    def my_obs(self):
        obs, self.mask = seat_obs(self.game, self.seat)
        return obs

    def action_masks(self):
        return self.mask

    def play_bots(self):
        g = self.game
        while g.turn < g.turns and g.agent_selection != g.possible_agents[self.seat]:
            p = g.seat[g.agent_selection]
            g.act(p, self.bots[p](g.market, p))
            g.turn += 1
            g.agent_selection = g.selector.next()

    def step(self, action):
        g = self.game
        g.act(self.seat, decode(int(action)))
        g.turn += 1
        g.agent_selection = g.selector.next()
        self.play_bots()

        if g.turn < g.turns:
            return self.my_obs(), 0.0, False, False, {}
        payouts = score(g.market.hands, g.goal)
        profit = g.market.chips[self.seat] + payouts[self.seat] - start_chips
        final = [g.market.chips[p] + payouts[p] for p in range(4)]
        return self.my_obs(), profit / 100, True, False, {"profit": profit, "final": final}


def train(names, steps, model=None, seed=0):
    e = FiggieVsBots(names)
    if model is None:
        model = new_model(e, seed=seed)
    else:
        model.set_env(e)
    model.learn(steps, reset_num_timesteps=False)
    return model


def evaluate(model, name, games=2000, seed=12345):
    e = FiggieVsBots([name])
    profits = []
    for i in range(games):
        obs, info = e.reset(seed=seed + i)
        done = False
        while not done:
            obs, reward, done, cut, info = e.step(choose(model, obs, e.action_masks()))
        profits.append(info["profit"])
    return mean_ci(profits)


def show(label, result):
    mean, low, high = result
    print(label, round(mean, 2), "per game, 95% CI [", round(low, 2), ",", round(high, 2), "]")


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 300000

    model = train(["random"], steps)
    model.save("results/ppo_vs_random")
    show("vs random:", evaluate(model, "random"))

    # starting from the random-bot model it kept its bad habits, so this one starts fresh
    model = train(["random", "belief", "value"], steps * 3)
    model.save("results/ppo_vs_bots")
    for name in opponents:
        show("vs " + name + ":", evaluate(model, name))
