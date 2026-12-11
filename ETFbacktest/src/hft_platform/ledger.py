from collections import Counter
from decimal import Decimal as D


def dec(x):
    return D(str(x))


class Portfolio:
    def __init__(self, initial):
        self.cash = dec(initial)
        self.inventory = Counter()
        self.fees = Counter()
        self.basis = Counter()

    @property
    def position(self):
        return sum(q if side == "BUY" else -q for (side, age), q in self.inventory.items())

    def rollover(self):
        for side in ("BUY", "SELL"):
            self.inventory[side, "YD"] += self.inventory.pop((side, "TODAY"), 0)
            self.basis[side,"YD"] += self.basis.pop((side,"TODAY"),0)

    def equity(self, mark, rule):
        marked = self.position * dec(mark) * rule["multiplier"]
        if rule["type"] == "future":
            marked -= sum(v if side=="BUY" else -v for (side,_),v in self.basis.items())
        return self.cash + marked

    def fee(self, rule, intent, turnover, cumulative):
        if rule["type"] == "etf":
            rate, minimum = dec(rule["commission"]), dec(rule["minimum"])
            def total(v):
                if rate<0:
                    return v*rate
                return max(minimum, v*rate) if v else D(0)
            return "commission", total(cumulative + turnover) - total(cumulative)
        return intent.offset, turnover * (dec(rule[intent.offset]) + dec(rule["broker_fee_bps"])/10000)

    def eligible(self, intent, rule, orders, mark):
        return self.available(rule,[*orders,(intent,intent.qty,D(0))],mark) >= 0

    def available(self,rule,orders,mark):
        future = rule["type"] == "future"
        def closing(i):
            return i.offset != "OPEN" if future else i.side == "SELL"
        def age(i):
            return "YD" if i.offset == "CLOSE_YD" or (not future and rule["t_plus"]) else "TODAY"
        reserve = D(0)
        stock = self.inventory.copy()
        for i,q,cum in orders:
            value = dec(i.price)*q*rule["multiplier"]
            fee = self.fee(rule,i,value,cum)[1]
            reserve += max(D(0),fee-value if not future and i.side=="SELL" else fee)
            if closing(i):
                side = "SELL" if i.side == "BUY" else "BUY"
                bucket = age(i)
                if not future and not rule["t_plus"]:
                    stock[side,"TODAY"] += stock.pop((side,"YD"),0)
                stock[side,bucket] -= q
                if stock[side,bucket] < 0:
                    return D(-1)
            else:
                reserve += value * (dec(rule["margin"]) if future else 1)
        if future:
            margin = sum(self.inventory.values())*dec(mark)*rule["multiplier"]*dec(rule["margin"])
            return self.equity(mark,rule) - margin - reserve
        return self.cash - reserve

    def fill(self, i, qty, price, rule, cumulative):
        value = dec(price)*qty*rule["multiplier"]
        key, fee = self.fee(rule,i,value,cumulative)
        future = rule["type"] == "future"
        self.cash -= fee
        if not future:
            self.cash += value if i.side == "SELL" else -value
        self.fees[key] += fee
        if (future and i.offset == "OPEN") or (not future and i.side == "BUY"):
            self.inventory[i.side,"TODAY"] += qty
            if future:
                self.basis[i.side,"TODAY"] += value
        else:
            side = "BUY" if i.side == "SELL" else "SELL"
            if not future and not rule["t_plus"]:
                prior = min(qty,self.inventory[side,"YD"])
                self.inventory[side,"YD"] -= prior
                self.inventory[side,"TODAY"] -= qty-prior
            else:
                bucket = "YD" if i.offset == "CLOSE_YD" or not future else "TODAY"
                if future:
                    balance = self.basis[side,bucket]
                    cost = balance if qty==self.inventory[side,bucket] else balance*qty/self.inventory[side,bucket]
                    self.cash += (value-cost) if side=="BUY" else (cost-value)
                    self.basis[side,bucket] -= cost
                self.inventory[side,bucket] -= qty
        return value, fee
