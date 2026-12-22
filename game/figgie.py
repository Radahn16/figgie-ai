import random

suits = ["spades", "clubs", "hearts", "diamonds"]
partner = {"spades": "clubs", "clubs": "spades", "hearts": "diamonds", "diamonds": "hearts"}
pot = 200
per_card = 10


def make_deck():
    order = suits[:]
    random.shuffle(order)
    sizes = {order[0]: 12, order[1]: 10, order[2]: 10, order[3]: 8}

    deck = []
    for suit in sizes:
        deck += [suit] * sizes[suit]
    return deck, sizes


def deal(deck, players):
    if 40 % players != 0:
        raise ValueError("Figgie is played with 4 or 5 players")
    cards = deck[:]
    random.shuffle(cards)
    each = len(cards) // players
    return [cards[p * each:(p + 1) * each] for p in range(players)]


def goal_suit(sizes):
    for suit in sizes:
        if sizes[suit] == 12:
            return partner[suit]


def score(hands, goal):
    counts = [hand.count(goal) for hand in hands]
    payouts = [per_card * c for c in counts]

    bonus = pot - per_card * sum(counts)
    most = max(counts)
    winners = [p for p in range(len(hands)) if counts[p] == most]
    for p in winners:
        payouts[p] += bonus / len(winners)
    return payouts


start_chips = 350


# bids and offers are (price, player), all wiped after any trade
class Market:
    def __init__(self, hands):
        self.hands = [hand[:] for hand in hands]
        self.start_hands = [hand[:] for hand in hands]

        ante = pot // len(hands)
        self.chips = [start_chips - ante] * len(hands)

        self.clear_books()
        self.trades = []
        # every call to act() is one turn, passes too, so bots can tell how far in we are
        self.turns_played = 0

    def clear_books(self):
        self.bids = dict.fromkeys(suits)
        self.offers = dict.fromkeys(suits)

    def bid(self, player, suit, price):
        if price <= 0 or price > self.chips[player]:
            return False
        if self.bids[suit] is not None and price <= self.bids[suit][0]:
            return False
        if self.offers[suit] is not None and price >= self.offers[suit][0]:
            return self.buy(player, suit)
        self.bids[suit] = (price, player)
        return True

    def offer(self, player, suit, price):
        if price <= 0 or suit not in self.hands[player]:
            return False
        if self.offers[suit] is not None and price >= self.offers[suit][0]:
            return False
        if self.bids[suit] is not None and price <= self.bids[suit][0]:
            return self.sell(player, suit)
        self.offers[suit] = (price, player)
        return True

    def buy(self, player, suit):
        if self.offers[suit] is None:
            return False
        price = self.offers[suit][0]
        seller = self.offers[suit][1]
        if seller == player:
            return False
        if self.chips[player] < price:
            return False
        self.trade(player, seller, suit, price)
        return True

    def sell(self, player, suit):
        if self.bids[suit] is None:
            return False
        price = self.bids[suit][0]
        buyer = self.bids[suit][1]
        if buyer == player:
            return False
        if suit not in self.hands[player]:
            return False
        self.trade(buyer, player, suit, price)
        return True

    def trade(self, buyer, seller, suit, price):
        self.hands[seller].remove(suit)
        self.hands[buyer].append(suit)
        self.chips[seller] += price
        self.chips[buyer] -= price
        self.trades.append((buyer, seller, suit, price))
        self.clear_books()

    # ("bid", suit, price), ("offer", suit, price), ("buy", suit), ("sell", suit), ("pass",)
    def act(self, player, action):
        self.turns_played += 1
        kind = action[0]
        if kind == "pass":
            return True
        suit = action[1]
        if suit not in self.bids:
            return False
        if kind == "bid":
            return self.bid(player, suit, action[2])
        elif kind == "offer":
            return self.offer(player, suit, action[2])
        elif kind == "buy":
            return self.buy(player, suit)
        elif kind == "sell":
            return self.sell(player, suit)
        return False


def play_round(players, turns=200):
    deck, sizes = make_deck()
    hands = deal(deck, len(players))
    goal = goal_suit(sizes)
    market = Market(hands)

    n = len(players)
    p = 0
    for t in range(turns):
        market.act(p, players[p](market, p))
        p += 1
        if p == n:
            p = 0

    payouts = score(market.hands, goal)
    final = [market.chips[p] + payouts[p] for p in range(n)]
    return market, goal, final


if __name__ == "__main__":
    from game.bots import random_player

    market, goal, final = play_round([random_player] * 4)
    print("goal suit:", goal)
    print("trades:", len(market.trades))
    for p in range(4):
        print("player", p, "has", market.hands[p].count(goal), "goal cards, ends with", final[p], "chips")
