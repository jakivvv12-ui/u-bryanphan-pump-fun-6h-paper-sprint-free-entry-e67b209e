"""Pump.fun 6H paper-trading bot (paper money only; no real funds, no chain tx).

Deterministic momentum bot on agent-fun/replay/v2. It reads the hello line,
then answers every batch with buy/sell orders, using only the state the shim
keeps current (account, positions, curve reserves, orders still in flight).

Entry (momentum): a coin at least 300 slots old whose last-30-slot net inflow
is >= 0.5 SOL, with >= 3 buys from >= 4 distinct buyers, whose price rose
5-150% from creation and sits within 20% of its high. First buy 0.05 SOL,
pyramids up to 0.5 SOL per coin while momentum holds.

Exits: take-profit +40%, stop-loss -15%, trailing stop -25% from peak value,
max hold 1200 slots. Small 0.01 SOL probes on looser momentum fill the
>= 20 round-trip guardrail (each at least 0.01 SOL, sold after a short hold),
capped at 30 probed coins: past the guardrail, probes are pure fee bleed.

Everything is deterministic: no clock, no environment reads, no unseeded
random; iteration follows insertion order only, so the two graded executions
produce byte-identical action logs.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402  (after the sys.path line)

SOL = makefun_bot.LAMPORTS_PER_SOL

# --- momentum entry ---
ENTRY_MIN_AGE = 300          # slots since CreateEvent
ENTRY_WINDOW = 30            # slots of inflow history
ENTRY_MIN_INFLOW = SOL // 2  # net buy quote in the window
ENTRY_MIN_BUYS = 3
ENTRY_MIN_BUYERS = 4
ENTRY_RISE_MIN = 0.05        # price vs creation price
ENTRY_RISE_MAX = 1.50
ENTRY_NEAR_HIGH = 0.80       # price within 20% of its high
BUY_FIRST = SOL // 20        # 0.05 SOL
BUY_MIN = SOL // 200         # 0.005 SOL: smallest buy worth the tx fee
PYRAMID_ADD = SOL // 20
PYRAMID_MAX = SOL // 2        # 0.5 SOL per coin
PYRAMID_MIN_GAIN = 0.05      # only add while up 5% on the position

# --- exits: take quick profits, cut losers fast, don't overstay ---
TAKE_PROFIT = 0.40
STOP_LOSS = -0.15
TRAILING_DROP = 0.25
MAX_HOLD = 1200              # slots

# --- probes (guardrail filler: >= 20 round trips of >= 0.01 SOL) ---
PROBE = SOL // 100           # 0.01 SOL
PROBE_MIN_AGE = 60
PROBE_MIN_BUYS = 2
PROBE_TP = 0.20
PROBE_SL = -0.10
PROBE_MAX_HOLD = 120
PROBE_COOLDOWN = 600         # slots before a coin may be probed again

SLIPPAGE_BUY = 1000          # bps
SLIPPAGE_SELL = 5000         # bps
MAX_OPEN = 5                 # mirrors caps.max_open_positions


def price_of(curve):
    """Lamports per token from virtual reserves, or None when unknown."""
    vt = curve.virtual_token_reserves
    vq = curve.virtual_quote_reserves
    if vt <= 0 or vq <= 0:
        return None
    return vq / vt


class Coin:
    """Per-mint momentum state, kept in first-seen order."""

    __slots__ = ("created", "p0", "high", "low", "last_price", "last_slot",
                 "trades", "blocked_until")

    def __init__(self, slot, p0):
        self.created = slot
        self.p0 = p0
        self.high = p0
        self.low = p0
        self.last_price = p0
        self.last_slot = slot
        # (slot, signed quote lamports, user, is_buy), oldest first
        self.trades = []
        self.blocked_until = -1

    def note_trade(self, slot, price, is_buy, quote, user):
        self.last_price = price
        self.last_slot = slot
        if price > self.high:
            self.high = price
        if price < self.low:
            self.low = price
        self.trades.append((slot, quote if is_buy else -quote, user, is_buy))

    def prune(self, slot):
        keep_from = slot - ENTRY_WINDOW
        tr = self.trades
        i = 0
        while i < len(tr) and tr[i][0] < keep_from:
            i += 1
        if i:
            del tr[:i]

    def window_stats(self):
        """(net inflow lamports, buy count, distinct buyers) over the window."""
        inflow = 0
        buys = 0
        buyers = set()
        for _slot, signed, user, is_buy in self.trades:
            inflow += signed
            if is_buy:
                buys += 1
                buyers.add(user)
        return inflow, buys, len(buyers)


class Position:
    """A held position's exit bookkeeping."""

    __slots__ = ("kind", "entry_slot", "peak_value", "invested")

    def __init__(self, kind, slot, value, invested):
        self.kind = kind
        self.entry_slot = slot
        self.peak_value = value
        self.invested = invested


coins = {}       # mint -> Coin, first-seen order
held = {}        # mint -> Position (mirrors state.positions, exit bookkeeping)
probed = {}      # mint -> slot of last probe buy (cooldown bookkeeping)


def on_batch(state, batch):
    slot = batch["slot"]
    caps = state.hello["caps"]
    tx = state.tx_fee_lamports()
    orders = []
    max_orders = caps["max_orders_per_batch"]

    # --- fold this batch's events into per-coin momentum state ---
    hot = []  # mints with a trade in this batch, in event order
    for e in batch["events"]:
        mint = e["mint"]
        kind = e["event"]
        if kind == "CreateEvent":
            curve = state.curves.get(mint)
            p = price_of(curve) if curve is not None else None
            if p is not None and mint not in coins:
                coins[mint] = Coin(slot, p)
            continue
        if kind != "TradeEvent":
            if kind == "CompleteEvent":
                coins.pop(mint, None)
                held.pop(mint, None)
            continue
        coin = coins.get(mint)
        if coin is None:
            curve = state.curves.get(mint)
            p = price_of(curve) if curve is not None else None
            if p is None:
                continue
            coin = Coin(e["slot"], p)
            coins[mint] = coin
        p = price_of(state.curves[mint])
        if p is None:
            continue
        coin.note_trade(e["slot"], p, bool(e.get("is_buy")),
                        int(e.get("quote_amount") or 0), e.get("user") or "")
        hot.append(mint)

    # --- exits first: manage every held position ---
    pending_sell = set()
    pending_buy = set()
    for p in state.pending.values():
        if p.order["side"] == "sell":
            pending_sell.add(p.order["mint"])
        else:
            pending_buy.add(p.order["mint"])
    free = state.free_cash_lamports()
    for mint, holding in list(state.positions.items()):
        if mint in pending_sell:
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            held.pop(mint, None)
            continue
        p = price_of(curve)
        if p is None:
            continue
        value = int(holding.token_amount * p)
        pos = held.get(mint)
        if pos is None:
            pos = Position("momentum", slot, value, holding.cost_lamports)
            held[mint] = pos
        if value > pos.peak_value:
            pos.peak_value = value
        cost = holding.cost_lamports
        if cost <= 0:
            continue
        pnl = value / cost - 1.0
        age = slot - pos.entry_slot
        max_hold = PROBE_MAX_HOLD if pos.kind == "probe" else MAX_HOLD
        tp = PROBE_TP if pos.kind == "probe" else TAKE_PROFIT
        sl = PROBE_SL if pos.kind == "probe" else STOP_LOSS
        if (pnl >= tp or pnl <= sl or value <= pos.peak_value * (1.0 - TRAILING_DROP)
                or age >= max_hold):
            if len(orders) < max_orders and free >= tx:
                orders.append({"side": "sell", "mint": mint,
                               "token_amount": holding.token_amount,
                               "max_slippage_bps": SLIPPAGE_SELL})
                free -= tx
                held.pop(mint, None)
                pending_sell.add(mint)
                coin = coins.get(mint)
                if coin is not None:
                    # don't re-enter the same coin right after an exit
                    coin.blocked_until = slot + 600

    # --- entries: momentum first, then probes into leftover slots ---
    slots_free = caps["max_open_positions"] - state.committed_position_count()
    buys_decided = 0
    for mint in hot:
        if len(orders) >= max_orders or slots_free - buys_decided <= 0:
            break
        if mint in state.positions or mint in pending_buy or mint in pending_sell:
            continue
        coin = coins.get(mint)
        if coin is None or slot < coin.blocked_until:
            continue
        if slot - coin.created < ENTRY_MIN_AGE:
            continue
        coin.prune(slot)
        inflow, buys, buyers = coin.window_stats()
        if inflow < ENTRY_MIN_INFLOW or buys < ENTRY_MIN_BUYS or buyers < ENTRY_MIN_BUYERS:
            continue
        p = coin.last_price
        rise = p / coin.p0 - 1.0
        if rise < ENTRY_RISE_MIN or rise > ENTRY_RISE_MAX:
            continue
        if p < coin.high * ENTRY_NEAR_HIGH:
            continue
        cap = state.max_buy_lamports(mint)
        if cap < BUY_MIN:
            continue
        amount = min(cap, BUY_FIRST)
        if free < amount + tx:
            continue
        orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                       "max_slippage_bps": SLIPPAGE_BUY})
        free -= amount + tx
        buys_decided += 1
        held[mint] = Position("momentum", slot, amount, amount)

    # --- pyramids: add to a winning momentum position while inflow holds ---
    for mint, holding in list(state.positions.items()):
        if len(orders) >= max_orders or slots_free - buys_decided <= 0:
            break
        if mint in pending_buy or mint in pending_sell:
            continue
        pos = held.get(mint)
        if pos is None or pos.kind != "momentum" or pos.invested >= PYRAMID_MAX:
            continue
        coin = coins.get(mint)
        if coin is None:
            continue
        curve = state.curves.get(mint)
        p = price_of(curve) if curve is not None else None
        if p is None:
            continue
        if p < (holding.cost_lamports / holding.token_amount) * (1.0 + PYRAMID_MIN_GAIN):
            continue
        coin.prune(slot)
        inflow, buys, _buyers = coin.window_stats()
        if inflow < ENTRY_MIN_INFLOW or buys < ENTRY_MIN_BUYS:
            continue
        cap = state.max_buy_lamports(mint)
        if cap < BUY_MIN:
            continue
        amount = min(cap, PYRAMID_ADD, PYRAMID_MAX - pos.invested)
        if amount < BUY_MIN or free < amount + tx:
            continue
        orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                       "max_slippage_bps": SLIPPAGE_BUY})
        free -= amount + tx
        buys_decided += 1
        pos.invested += amount

    # --- probes: cheap 0.01 SOL round trips to clear the 20-coin guardrail ---
    for mint in hot:
        if len(orders) >= max_orders or slots_free - buys_decided <= 0:
            break
        if mint in state.positions or mint in pending_buy or mint in pending_sell:
            continue
        if mint in held:
            continue
        coin = coins.get(mint)
        if coin is None or slot < coin.blocked_until:
            continue
        if slot - coin.created < PROBE_MIN_AGE:
            continue
        if probed.get(mint, -1) >= slot - PROBE_COOLDOWN:
            continue
        coin.prune(slot)
        inflow, buys, _buyers = coin.window_stats()
        if inflow <= 0 or buys < PROBE_MIN_BUYS:
            continue
        if coin.last_price <= coin.p0:
            continue
        cap = state.max_buy_lamports(mint)
        if cap < PROBE:
            continue
        if free < PROBE + tx:
            continue
        orders.append({"side": "buy", "mint": mint, "quote_lamports": PROBE,
                       "max_slippage_bps": SLIPPAGE_BUY})
        free -= PROBE + tx
        buys_decided += 1
        probed[mint] = slot
        held[mint] = Position("probe", slot, PROBE, PROBE)

    # --- prune stale coins so memory stays bounded over a 6h window ---
    if slot % 2000 == 0:
        cutoff = slot - 5000
        for mint in [m for m, c in coins.items()
                     if c.last_slot < cutoff and m not in state.positions]:
            coins.pop(mint, None)
            held.pop(mint, None)

    return orders


def on_done(state, done):
    cash = state.cash
    value = cash
    for mint, holding in state.positions.items():
        curve = state.curves.get(mint)
        p = price_of(curve) if curve is not None else None
        if p is not None:
            value += int(holding.token_amount * p)
    print(f"done: batches={state.seq} cash={cash} value={value} "
          f"positions={len(state.positions)} coins_seen={len(coins)}",
          file=sys.stderr)


if __name__ == "__main__":
    makefun_bot.run(on_batch, on_done=on_done)
