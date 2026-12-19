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
        for i in range(sizes[suit]):
            deck.append(suit)
    return deck, sizes


def deal(deck, players):
    if 40 % players != 0:
        raise ValueError("Figgie is played with 4 or 5 players")
    cards = deck[:]
    random.shuffle(cards)
    each = len(cards) // players
    hands = []
    for p in range(players):
        hands.append(cards[p * each:(p + 1) * each])
    return hands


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


# The market for one round. Each suit only keeps its best bid and best
# offer, stored as (price, player). After any trade all of them get wiped,
# same as in real Figgie.
class Market:
    def __init__(self, hands):
        self.hands = []
        self.start_hands = []
        for hand in hands:
            self.hands.append(hand[:])
            self.start_hands.append(hand[:])

        # everyone pays the ante into the pot first
        ante = pot // len(hands)
        self.chips = []
        for hand in hands:
            self.chips.append(start_chips - ante)

        self.bids = {}
        self.offers = {}
        for suit in suits:
            self.bids[suit] = None
            self.offers[suit] = None
        self.trades = []

    def clear_books(self):
        for suit in suits:
            self.bids[suit] = None
            self.offers[suit] = None

    def bid(self, player, suit, price):
        # can't bid chips you don't have
        if price <= 0 or price > self.chips[player]:
            return False
        # has to beat the current bid
        if self.bids[suit] is not None and price <= self.bids[suit][0]:
            return False
        # if it's as high as the offer, just buy it
        if self.offers[suit] is not None and price >= self.offers[suit][0]:
            return self.buy(player, suit)
        self.bids[suit] = (price, player)
        return True

    def offer(self, player, suit, price):
        # can't offer a card you don't have
        if price <= 0 or suit not in self.hands[player]:
            return False
        # has to beat the current offer
        if self.offers[suit] is not None and price >= self.offers[suit][0]:
            return False
        # if it's as low as the bid, just sell into it
        if self.bids[suit] is not None and price <= self.bids[suit][0]:
            return self.sell(player, suit)
        self.offers[suit] = (price, player)
        return True

    # take the best offer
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

    # hit the best bid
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

    # actions look like ("bid", suit, price), ("offer", suit, price),
    # ("buy", suit), ("sell", suit) or ("pass",)
    # returns False if the move isn't allowed, then it just counts as a pass
    def act(self, player, action):
        if action[0] == "pass":
            return True
        suit = action[1]
        if suit not in suits:
            return False
        if action[0] == "bid":
            return self.bid(player, suit, action[2])
        elif action[0] == "offer":
            return self.offer(player, suit, action[2])
        elif action[0] == "buy":
            return self.buy(player, suit)
        elif action[0] == "sell":
            return self.sell(player, suit)
        return False


# players is a list of functions that take (market, player) and return an action
def play_round(players, turns=200):
    deck, sizes = make_deck()
    hands = deal(deck, len(players))
    goal = goal_suit(sizes)
    market = Market(hands)

    for t in range(turns):
        p = t % len(players)
        market.act(p, players[p](market, p))

    payouts = score(market.hands, goal)
    final = []
    for p in range(len(players)):
        final.append(market.chips[p] + payouts[p])
    return market, goal, final


if __name__ == "__main__":
    from bots import random_player

    market, goal, final = play_round([random_player] * 4)
    print("goal suit:", goal)
    print("trades:", len(market.trades))
    for p in range(4):
        print("player", p, "has", market.hands[p].count(goal), "goal cards, ends with", final[p], "chips")
