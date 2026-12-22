# Figgie AI

Figgie is a card game that Jane Street made to teach trading. I built it in Python and then trained an AI to play it, mostly by letting it play against bots and older versions of itself.

## The game

There are 40 cards. One suit has 12 cards, one has 8 and the other two have 10, but nobody knows which is which. The goal suit is the one with the same colour as the 12-card suit, so if there are 12 spades, clubs are the goal.

Four players each pay 50 chips into a pot of 200 and get 10 cards. Then they trade with bids and offers. At the end every goal card pays 10 chips, and whoever has the most goal cards takes the rest of the pot. All the other cards are worth nothing.

You can read the full rules on [Jane Street's page](https://www.janestreet.com/figgie/).

I made two versions:

- **Turn-based:** players move one after another, 200 turns in total. This is the one you can play.
- **2-minute:** 120 ticks of one second. Everyone can act in every tick, so two players can go for the same offer and only one gets it.

In both versions bids and offers go from 1 to 20 chips.

## How the AI works

I started with simple bots. The random one makes any legal move, and the greedy one thinks every card is worth 7. The belief bot is smarter: it looks at its own cards, works out how likely each suit is to be the goal, and changes its mind when it sees what others buy.

The AI is a small neural network trained with PPO (`MaskablePPO` from sb3-contrib, which only lets it pick legal moves). It sees its cards, the bids and offers, past trades, the time left and the same kind of goal suit guess that the belief bot uses.

It first learned the turn-based game against the bots and its own older versions. There it got chips as a reward, plus a bit extra for finishing first and for selling cards that probably weren't the goal suit. Then I trained it more on the 2-minute game, where the only reward was profit.

## Results

All the numbers are average profit per game for one AI against three bots. Chips only move between players, so four equally good players would average 0 and each finish first about 25% of the time.

**Turn-based game:** +22.8 chips per game against three belief bots over 10,000 games (95% confidence interval 22.0 to 23.6). It finished first in 78.8% of them.

**2-minute game:** 10,000 games against each kind of bot.

![Profit against each kind of bot](chart.png)

| Bots | Profit before | Profit after | First before | First after |
|---|---|---|---|---|
| belief | 15.9 | 18.0 | 72.4% | 72.7% |
| value | 15.6 | 18.3 | 70.5% | 72.7% |
| greedy | 13.7 | 12.2 | 61.3% | 51.1% |
| bluff | 24.6 | 26.0 | 74.3% | 70.1% |
| aggressive | 2.7 | 14.9 | 23.0% | 12.8% |
| trader | 10.0 | 11.1 | 52.6% | 52.4% |
| chaser | 12.6 | 15.9 | 68.1% | 69.6% |
| mixed | 26.5 | 27.8 | 52.2% | 51.5% |
| **average** | **15.2** | **18.0** | **59.3%** | **56.6%** |

"Before" is the AI that only knew the turn-based game, and "after" is the same AI with the extra training. Each profit could be off by about 1 chip, so I wouldn't read much into the small differences.

The biggest change was against aggressive bots, where profit went from 2.7 to 14.9. It got a little worse against greedy bots, and it finishes first slightly less often than before. I trained the same setup twice, and the second one averaged 17.4 instead of 18.0.

## What I don't know yet

- I haven't tested it properly against people. Beating my bots doesn't mean it would beat a good player.
- The two games are different, so +22.8 can't be compared with the 2-minute numbers.
- The trader and chaser bots are based on YouTube videos of people playing Figgie. I had to guess some of their settings.

## Run it

I used Python 3.12.

```
pip install numpy torch gymnasium pettingzoo stable-baselines3 sb3-contrib matplotlib pytest
```

Play the turn-based game against three copies of the AI:

```
python3 play.py
```

Run the tests:

```
python3 -m pytest -q
```

Test the 2-minute AI against all the bots (10,000 games each, so it takes a while):

```
python3 -m checks.check_timed results/best_timed.zip --games 10000 --tables all
```

## Folders

- `game/` has the rules, the bots and the probability code
- `training/` has everything that trains the AI
- `checks/` has the matches, speed tests and charts
- `tests/` has the tests
- `results/` has the trained models

## About this project

I built this one step at a time with Claude, an AI assistant, which wrote a lot of the code. It's a personal project and isn't connected to Jane Street.
