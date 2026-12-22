import multiprocessing as mp
import os

import numpy as np
import torch

from game.figgie_env import encode, decode
from training.opponents import FastModel, classic, pick_table
from training.timed_game import TimedFiggie, timed_obs

gamma = 0.999


# lets a strong player (a model file or the name of a bot) play, and writes down what it saw, what it did
# and how much it won in the end
def record(teacher, games, seed):
    model = None if teacher in classic else FastModel(teacher)
    e = TimedFiggie(lambda game: pick_table("mixed styles", game, []))
    all_obs, all_masks, all_moves, all_results = [], [], [], []
    for i in range(games):
        obs, info = e.reset(seed=seed + i)
        moves = 0
        done = False
        while not done:
            mask = e.action_masks()
            if model is None:
                action = encode(classic[teacher](e.game.market, e.seat))
            else:
                action = model.sample(obs, mask)
            all_obs.append(obs)
            all_masks.append(mask)
            all_moves.append(action)
            obs, reward, done, cut, info = e.step(action)
            moves += 1
        # a result far away counts a bit less, same as in training
        all_results += [reward * gamma ** (moves - 1 - t) for t in range(moves)]
    return (np.array(all_obs), np.array(all_masks), np.array(all_moves), np.array(all_results, dtype=np.float32))


def record_parallel(teacher, games, seed):
    workers = os.cpu_count()
    each = -(-games // workers)
    jobs = [(teacher, each, seed + w * each) for w in range(workers)]
    with mp.get_context("spawn").Pool(workers) as pool:
        parts = pool.starmap(record, jobs)
    return tuple(np.concatenate(column) for column in zip(*parts))


# teaches the model to make the same moves, and to guess how the game will end
def copy_player(model, data, epochs=5, batch=512, lr=0.0005):
    obs, masks, moves, results = [torch.as_tensor(d) for d in data]
    policy = model.policy
    device = policy.device
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    losses = []
    for epoch in range(epochs):
        total = 0
        order = torch.randperm(len(obs))
        for i in range(0, len(obs), batch):
            b = order[i:i + batch]
            values, chances, _ = policy.evaluate_actions(obs[b].to(device), moves[b].to(device), masks[b].numpy())
            copy_loss = -chances.mean()
            value_loss = ((values.flatten() - results[b].to(device)) ** 2).mean()
            loss = copy_loss + 0.5 * value_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += copy_loss.item() * len(b)
        losses.append(total / len(obs))
        print(f"  copying, epoch {epoch + 1}/{epochs}: loss {losses[-1]:.3f}", flush=True)
    return losses
