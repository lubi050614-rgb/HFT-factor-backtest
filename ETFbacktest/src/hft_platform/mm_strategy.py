"""Two-sided passive ETF quotes using local L1 changes and discrete inventory skew."""
from .arr_mc import NS, WINDOWS
from .strategy import BaseStrategy, Cancel, OrderIntent


class ASOFIMM(BaseStrategy):
    def __init__(self, qty, base_inventory, max_inventory_qty, tick=.001, skew_ticks=1.,
                 ofi_enabled=True, imb_threshold=.60, ofi_threshold=.45, ofi_alpha=.25,
                 min_repost_ns=NS, max_quote_age_ns=15*NS,
                 active_start_s=(WINDOWS[0][0], WINDOWS[1][0]),
                 active_end_s=(WINDOWS[0][1], WINDOWS[1][1]), *,
                 tfi_enabled: bool = False, tfi_threshold: float = .65,
                 tfi_half_life_ns: int = 2_000_000_000, tfi_min_vol: int | None = None,
                 l5_enabled: bool = False, l5_threshold: float = .55):
        self.qty, self.base, self.cap = qty, base_inventory, max_inventory_qty
        self.tick, self.skew_ticks = tick, skew_ticks
        self.ofi_enabled = ofi_enabled
        self.tfi_enabled, self.tfi_threshold = tfi_enabled, tfi_threshold
        self.tfi_min_vol = qty if tfi_min_vol is None else tfi_min_vol
        self.tfi_half_life_ns = tfi_half_life_ns
        self.l5_enabled, self.l5_threshold = l5_enabled, l5_threshold
        if tfi_enabled and (tfi_half_life_ns <= 0 or self.tfi_min_vol < 0 or not 0 < tfi_threshold <= 1):
            raise ValueError("invalid TFI half-life, volume floor or threshold")
        if l5_enabled and not 0 < l5_threshold <= 1:
            raise ValueError("invalid L5 threshold")
        self._buy_flow = self._sell_flow = self.tfi = self.l5_imb = 0.
        self._last_tfi_ts = None
        self.tfi_cancels = self.l5_cancels = 0
        self.imb_threshold, self.ofi_threshold, self.alpha = imb_threshold, ofi_threshold, ofi_alpha
        self.cooldown, self.max_age = min_repost_ns, max_quote_age_ns
        if isinstance(active_start_s, int):
            active_start_s, active_end_s = (active_start_s,), (active_end_s,)
        self.windows = tuple(zip(active_start_s, active_end_s, strict=True))
        if not (0 < qty <= self.cap and tick > 0 and skew_ticks >= 0 and 0 < ofi_alpha <= 1):
            raise ValueError("invalid quantity, cap, tick, skew or EMA alpha")
        self.live = {}
        self.pending_new = {}
        self.pending_cancel = set()
        self.last_done_ts = {}
        self.last_depth = None
        self.l1 = None
        self.imb = self.ofi = 0.
        self.ofi_cancels = self.skew_cancels = self.age_cancels = self.quotes_sent = 0

    @property
    def bid_oid(self):
        return self.live["BUY"][0] if "BUY" in self.live else None

    @property
    def ask_oid(self):
        return self.live["SELL"][0] if "SELL" in self.live else None

    def on_market(self, ctx, depth, trades):
        bids, asks = depth
        if self.tfi_enabled:
            if self._last_tfi_ts is not None and ctx.now > self._last_tfi_ts:
                decay = .5 ** ((ctx.now - self._last_tfi_ts) / self.tfi_half_life_ns)
                self._buy_flow *= decay
                self._sell_flow *= decay
            self._last_tfi_ts = ctx.now
            for side, _, qty in trades:
                if side == "B":
                    self._buy_flow += qty
                elif side == "S":
                    self._sell_flow += qty
            total = self._buy_flow + self._sell_flow
            self.tfi = (self._buy_flow - self._sell_flow) / total if total and total >= self.tfi_min_vol else 0.
        if self.l5_enabled and depth != self.last_depth:
            bid = sum(.5**i * q for i, (_, q) in enumerate(bids[:5]))
            ask = sum(.5**i * q for i, (_, q) in enumerate(asks[:5]))
            self.l5_imb = (bid - ask) / (bid + ask) if bid + ask > 0 else 0.
        if not bids or not asks or not 0 < bids[0][0] < asks[0][0]:
            self.l1 = None
            self.ofi = self.imb = 0.
        elif not trades or depth != self.last_depth:
            (b, qb), (a, qa) = bids[0], asks[0]
            self.imb = (qb-qa) / max(1, qb+qa)
            if self.l1 and self.ofi_enabled:
                pb, vb, pa, va = self.l1
                # Normalize CKS by the sum of the eligible queue sizes.
                # For unchanged prices both the old and new sizes contribute.
                up = (b >= pb)*qb + (a >= pa)*va
                down = (b <= pb)*vb + (a <= pa)*qa
                signal = (up-down) / max(1, up+down)
                self.ofi += self.alpha*(signal-self.ofi)
            self.l1 = b, qb, a, qa
        self.last_depth = depth
        return self._quotes(ctx)

    def on_timer(self, ctx, ts):
        return self._quotes(ctx)

    def _quotes(self, ctx, allow_new=True):
        tod = (ctx.now//NS + 28800) % 86400
        active = self.l1 and any(lo <= tod < hi for lo, hi in self.windows)
        net = ctx.position-self.base
        actions = []
        for side, sign in (("BUY", 1), ("SELL", -1)):
            offset = round(max(0, sign*net/self.cap)*self.skew_ticks)
            price = round(self.l1[0 if sign == 1 else 2]-sign*offset*self.tick, 8) if active else 0
            ofi = self.ofi_enabled and (sign*self.imb <= -self.imb_threshold or
                                           sign*self.ofi <= -self.ofi_threshold)
            tfi = self.tfi_enabled and sign*self.tfi <= -self.tfi_threshold
            l5 = self.l5_enabled and sign*self.l5_imb <= -self.l5_threshold
            danger = ofi or tfi or l5
            eligible = active and sign*net+self.qty <= self.cap and price > 0
            if side in self.live:
                oid, posted, ts, old_offset = self.live[side]
                if oid in self.pending_cancel:
                    continue
                if active and danger:
                    # Attribute each cancel once, preserving v1 OFI attribution on overlap.
                    if ofi:
                        self.ofi_cancels += 1
                    elif tfi:
                        self.tfi_cancels += 1
                    else:
                        self.l5_cancels += 1
                elif active and (not eligible or (offset != old_offset and posted != price)):
                    self.skew_cancels += 1
                elif active and posted != price and ctx.now-ts >= self.max_age:
                    self.age_cancels += 1
                elif active:
                    continue
                self.pending_cancel.add(oid)
                actions.append(Cancel(oid))
            elif (allow_new and eligible and not danger and side not in self.pending_new and
                  ctx.now-self.last_done_ts.get(side, -self.cooldown) >= self.cooldown):
                self.pending_new[side] = ctx.now, offset
                actions.append(OrderIntent(side, price, self.qty, "GTX"))
                self.quotes_sent += 1
        return actions

    def on_order_event(self, ctx, event):
        side, oid, status = event["side"], event["order_id"], event["status"]
        if status == "ACCEPTED":
            ts, offset = self.pending_new.pop(side)
            self.live[side] = oid, event["price"], ts, offset
        elif status in ("FILLED", "CANCELLED", "REJECTED"):
            self.pending_new.pop(side, None)
            self.live.pop(side, None)
            self.pending_cancel.discard(oid)
            self.last_done_ts[side] = ctx.now
        return self._quotes(ctx, allow_new=False)

