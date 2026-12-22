import csv
import os
import random
import sys
import time
from datetime import datetime

from sb3_contrib import MaskablePPO

from game.figgie import suits, score, start_chips
from game.figgie_env import raw_env
from game.bots import legal_moves, max_price
from training.train_ppo import make_ppo_player

results_file = "results/results.csv"

rules = f"""
FIGGIE
One suit has 12 cards, one has 8 and the other two have 10, but nobody knows which.
The goal suit is the other suit of the same colour as the 12 card one.
At the end every goal suit card pays 10 chips, and whoever has the most of them
gets the rest of the pot. Everything else is worth nothing.

What you can type (h or hearts both work, so "b h 6" is fine):
  buy hearts       buy at the offer on the table
  sell hearts      sell to the bid on the table
  buy hearts 6     bid 6 and wait for a seller
  sell hearts 9    offer one at 9 and wait for a buyer
  enter            pass
  help / quit      see this again / stop without saving
Prices go from 1 to {max_price}. After any trade all bids and offers are wiped.
"""


def read_move(text):
    words = text.split()
    if len(words) == 0 or words == ["pass"]:
        return ("pass",)
    if len(words) not in (2, 3):
        return None

    suit = None
    for s in suits:
        if s.startswith(words[1]):
            suit = s
    if suit is None or words[0] not in ("b", "buy", "s", "sell"):
        return None

    buying = words[0][0] == "b"
    if len(words) == 2:
        return ("buy" if buying else "sell", suit)
    if not words[2].isdecimal():
        return None
    return ("bid" if buying else "offer", suit, int(words[2]))


def problem(market, player, move):
    for legal in legal_moves(market, player):
        if legal[:2] == move[:2]:
            if len(move) < 3 or legal[2] <= move[2] <= legal[3]:
                return None
            return f"the price has to be from {legal[2]} to {legal[3]}"

    suit = move[1]
    if move[0] in ("sell", "offer") and suit not in market.hands[player]:
        return f"you have no {suit}"
    if move[0] == "buy":
        return f"there is no {suit} offer you can buy"
    if move[0] == "sell":
        return f"there is no {suit} bid you can sell to"
    return f"you can't put a better price on {suit} right now"


def show_table(game, me, names):
    m = game.market
    print()
    print(f"--- turn {game.turn // 4 + 1} of {game.turns // 4} --- you have {m.chips[me]} chips")
    print(f"{'':10}{'cards':8}{'best bid':14}best offer")
    for suit in suits:
        prices = []
        for quote in (m.bids[suit], m.offers[suit]):
            prices.append("-" if quote is None else f"{quote[0]} ({names[quote[1]]})")
        print(f"{suit:10}{m.hands[me].count(suit):<8}{prices[0]:14}{prices[1]}")


def ask(game, me, names):
    show_table(game, me, names)
    while True:
        text = input("your move: ").strip().lower()
        if text == "quit":
            sys.exit("stopped, this game was not saved")
        if text == "help":
            print(rules)
            continue
        move = read_move(text)
        if move is None:
            print('  try something like "buy hearts 6", or type help')
            continue
        wrong = problem(game.market, me, move)
        if wrong is None:
            return move
        print("  " + wrong)


def do_move(game, p, move, names):
    trades = game.market.trades
    before = len(trades)
    game.act(p, move)
    if len(trades) > before:
        buyer, seller, suit, price = trades[-1]
        print(f"  ** {names[buyer]} bought {suit} from {names[seller]} for {price} **")
    elif move[0] == "bid":
        print(f"  {names[p]} bid {move[2]} for {move[1]}")
    elif move[0] == "offer":
        print(f"  {names[p]} offered {move[1]} at {move[2]}")


def play_game(model, me):
    game = raw_env()
    game.reset()
    ai = make_ppo_player(model, game)

    names = {me: "you"}
    for p in range(4):
        if p != me:
            names[p] = "AI " + str(len(names))

    while game.turn < game.turns:
        p = game.turn % 4
        if p == me:
            move = ask(game, me, names)
        else:
            move = ai(game.market, p)
        do_move(game, p, move, names)
        game.turn += 1

    m = game.market
    payouts = score(m.hands, game.goal)
    profits = [m.chips[p] + payouts[p] - start_chips for p in range(4)]

    print()
    print("GAME OVER, the goal suit was", game.goal)
    for p in sorted(range(4), key=lambda p: -profits[p]):
        print(f"  {names[p]:6}{m.hands[p].count(game.goal)} {game.goal}, profit {profits[p]:+.0f}")
    return names, profits


def save(name, me, names, profits):
    ais = [p for p in range(4) if p != me]
    best = max(profits)
    winners = [name if p == me else names[p] for p in range(4) if profits[p] == best]

    new = not os.path.exists(results_file)
    with open(results_file, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "name", "profit", "ai_1", "ai_2", "ai_3", "winner"])
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        w.writerow([now, name] + [round(profits[p], 2) for p in [me] + ais] + [" and ".join(winners)])


if __name__ == "__main__":
    file = sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "selfplay", "best.zip")
    if not os.path.exists(file):
        sys.exit("can't find the model " + file)
    model = MaskablePPO.load(file)
    model.set_random_seed(int(time.time()))

    print(rules)
    name = input("your name: ").strip() or "guest"
    me = random.randrange(4)
    names, profits = play_game(model, me)
    save(name, me, names, profits)
    print("saved to", results_file)
