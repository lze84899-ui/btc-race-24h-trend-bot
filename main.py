"""Long-only trend bot for the 24h cbBTC bars replay (agent-fun/bars-replay/v1).

Idea, in one paragraph: on a 1-minute bar feed a full-size round trip costs
roughly 30-45 bps once fees, modelled slippage and the order's own price
impact against the pool depth are counted, so chasing every 1-minute wiggle
bleeds. This bot therefore waits for a genuine regime: a slow trend (60-bar
EMA above the 240-bar EMA with a rising 30-bar price momentum) *and* enough
realised volatility for a move to clear costs. It then holds through the
trend with a trailing stop, exits on trend reversal, and sits out a cooldown
after every exit so one whipsaw cannot churn it straight back in.

Determinism: no clock, no network, no files, no randomness. Every decision
is a pure function of the closes seen so far in this run, in bar order.
The SDK shim in vendor/ owns the wire protocol: hello, one batch per bar,
one reply echoing the batch seq, orders that fill at the next bar's open.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOL = "CBBTC"

# Trend horizons, in bars. 240 bars is four hours: the slow filter only
# starts to speak once a quarter of the 24h window has been observed, which
# is the point -- a 24h race rewards patience over 1-minute noise.
FAST_BARS = 60
SLOW_BARS = 240
MOMENTUM_BARS = 30

# Regime gates (basis points). A trade must be able to clear a ~30-45 bps
# round trip, so entries demand both a trend gap and live volatility.
MIN_TREND_GAP_BPS = 15.0      # EMA60 must lead EMA240 by at least this much
MIN_MOMENTUM_BPS = 20.0       # 30-bar price momentum, same direction
MIN_VOL_BPS = 4.0             # mean absolute 1-bar move over the last 60 bars

# Risk. Full equity per entry: at this horizon the trend capture
# dominates the extra price impact, and the trailing stop plus the
# trend-reversal exit cap a wrong call near 1-2% of equity, far inside
# the 25% drawdown guardrail.
ENTRY_WEIGHT_BPS = 10000      # 100% of equity: full weight, trend capture dominates impact at this horizon
TRAILING_STOP_BPS = 100.0     # exit once the close falls this far off its peak
MAX_HOLD_BARS = 480           # eight hours: a stale trend is exited, not nursed
COOLDOWN_BARS = 20            # bars to sit out after an exit
MAX_SLIPPAGE_BPS = 200        # measured from the latest close, per the protocol
LAST_ENTRY_SEQ = 1430         # never open a position that cannot be worked


def _ema(closes, span):
    """Exponential moving average over closes, seeded on the first close."""
    alpha = 2.0 / (span + 1.0)
    value = float(closes[0])
    for close in closes[1:]:
        value += alpha * (float(close) - value)
    return value


def _mean_abs_move_bps(closes, lookback):
    """Mean absolute 1-bar move in bps over the last `lookback` bars."""
    window = closes[-(lookback + 1):]
    if len(window) < 2:
        return 0.0
    total = 0.0
    for prev, cur in zip(window, window[1:]):
        total += abs(float(cur) / float(prev) - 1.0) * 10000.0
    return total / (len(window) - 1)


class TrendBot:
    """State for one run: the close history plus the open trade's bookkeeping."""

    def __init__(self):
        self.closes = []
        self.entry_close = None
        self.entry_bar = None
        self.peak_close = None
        self.cooldown_until = -1

    def on_batch(self, state, batch):
        # Collect this batch's bar. A minute with no bar for CBBTC carries
        # no new information and no decision.
        bar = None
        for candidate in batch["bars"]:
            if candidate["symbol"] == SYMBOL:
                bar = candidate
                break
        if bar is None:
            return []
        close = int(bar["c"])
        self.closes.append(close)
        index = len(self.closes) - 1

        holding = state.positions.get(SYMBOL)
        has_position = holding is not None and holding.qty > 0

        # While holding, maintain the trailing peak and check the exits
        # before any entry logic can run.
        if has_position:
            if self.peak_close is None or close > self.peak_close:
                self.peak_close = close
            if self._should_exit(state):
                self.cooldown_until = index + COOLDOWN_BARS
                self.entry_close = None
                self.entry_bar = None
                self.peak_close = None
                return [{
                    "side": "sell",
                    "symbol": SYMBOL,
                    "qty": holding.qty,
                    "max_slippage_bps": MAX_SLIPPAGE_BPS,
                }]
            return []

        # Flat: only enter with a full slow-trend history behind us, inside
        # the tradeable part of the window, and past the post-exit cooldown.
        if len(self.closes) < SLOW_BARS:
            return []
        if state.seq >= LAST_ENTRY_SEQ or index <= self.cooldown_until:
            return []
        if not self._regime_ok():
            return []

        spend = state.equity * ENTRY_WEIGHT_BPS // 10000
        if spend > state.cash:
            spend = state.cash
        if spend < 1000000:
            return []
        self.entry_close = close
        self.entry_bar = index
        self.peak_close = close
        return [{
            "side": "buy",
            "symbol": SYMBOL,
            "notional_quote_units": spend,
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }]

    def _regime_ok(self):
        """True only when trend, momentum and volatility all agree."""
        closes = self.closes
        fast = _ema(closes, FAST_BARS)
        slow = _ema(closes, SLOW_BARS)
        last = float(closes[-1])
        gap_bps = (fast - slow) / last * 10000.0
        if gap_bps < MIN_TREND_GAP_BPS:
            return False
        base = float(closes[-1 - MOMENTUM_BARS])
        momentum_bps = (last - base) / base * 10000.0
        if momentum_bps < MIN_MOMENTUM_BPS:
            return False
        if _mean_abs_move_bps(closes, FAST_BARS) < MIN_VOL_BPS:
            return False
        return True

    def _should_exit(self, state):
        """Trend reversal, trailing stop, or a stale hold: any one exits."""
        closes = self.closes
        last = float(closes[-1])
        fast = _ema(closes, FAST_BARS)
        slow = _ema(closes, SLOW_BARS)
        if fast < slow:
            return True
        if self.peak_close is not None:
            drawdown_bps = (float(self.peak_close) - last) / float(self.peak_close) * 10000.0
            if drawdown_bps >= TRAILING_STOP_BPS:
                return True
        if self.entry_bar is not None and len(closes) - 1 - self.entry_bar >= MAX_HOLD_BARS:
            return True
        return False


def main():
    bot = TrendBot()
    makefun_bars.run(bot.on_batch)


if __name__ == "__main__":
    main()
