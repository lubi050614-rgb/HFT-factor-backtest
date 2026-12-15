"""P0-1 development checks. Preserve the original panel, audit and account files."""

import csv
from dataclasses import replace
from datetime import date
from decimal import Decimal as D
import json
from pathlib import Path
from unittest.mock import patch

from arbbench import grid, panel_run
from arbbench.panel import BT, ETF, META, OUT, PCF, STORE, prepare_basket_day
from arbbench.protocol import CONFIGS, PANEL, guard, record, sha
from hft_platform.arb import CreationRedemptionEngine, FeeSchedule, MultiAssetPortfolio, load_pcf, runner


def rows(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as stream:
        data = list(csv.DictReader(stream))
    guard("panel", [r["day"] for r in data])
    return data


def replay(day):
    """Rebuild under a separate path. Only the daily PCF schema should have changed."""
    record("cash_replay", "panel", [day])
    root = STORE / "p0_1" / ETF / day
    checked = json.loads((STORE / ETF / day / "checked.json").read_text())
    files = ("basket_quotes.parquet", "etf_order.parquet", "etf_trade.parquet")
    if not all((root / f).is_file() for f in (*files, "pcf.json", "manifest.json")):
        prepare_basket_day(ETF, day, BT / day[:6], PCF, META, STORE / "p0_1")
    for name in (*files, "manifest.json"):
        if sha(root / name) != checked["hashes"][name]:
            raise ValueError(f"Changed input on {day}: {name}")
    pcf = read_pcf(day)
    if json.loads((root / "pcf.json").read_text(encoding="utf8")) != pcf.to_dict():
        raise ValueError("PCF cache differs from original source")
    cfg = panel_run.config(day)
    cfg.data.basket_dir_template = str(root)
    cfg.strategy.params.update(min_premium_bps=1, min_discount_bps=1)
    tape = runner.load_basket_events(root, pcf, etf_mode=cfg.data.etf_mode,
                                     feed_latency_ns=cfg.data.feed_latency_ns)
    signals, _ = grid.Scan(**cfg.strategy.params).scan(tape, pcf, cfg.execution)
    result = {}
    for policy, level in (("original", 1), ("original10", 10)):
        cfg.strategy.params.update(min_premium_bps=level, min_discount_bps=level)
        st = panel_run.Routed("original", **cfg.strategy.params)
        st.candidates = signals

        def capture(base, output, tables, summary):
            data = grid.capture(st, tables, summary)
            assert summary["unannounced_components"] == summary["cr_count"]
            assert all(r["cash_component_pnl"] == 0 for r in data["rounds"])
            return data

        with patch.object(runner, "load_basket_events", return_value=tape), \
             patch.object(runner, "ArbSession", panel_run.PanelReplay), \
             patch.object(runner, "load_arb_strategy", return_value=st), patch.object(runner, "_save", capture):
            data = runner._run(CONFIGS, cfg)
        grid.write(root / (policy + ".json"), data)
        old = json.loads((STORE / "accounts" / day / (policy + ".json")).read_text())
        summary = data["summary"]
        previous = old["summary"]
        baseline = next(r for r in rows("accounts.csv") if r["day"] == day and r["policy"] == policy)
        keys = ("start_ts", "direction", "cr_status", "cr_reason", "first_filled", "etf_filled")
        def paths(account):
            return [tuple(r[k] for k in keys) for r in account["rounds"]]
        result[policy] = dict(orders=summary["orders"], accepted=summary["cr_count"],
                              rejected=summary["cr_rejected"], old_book=previous["net_pnl"],
                              old_path_estimate=D(baseline["at_est"]), new_book=summary["net_pnl"],
                              same_round_keys=paths(old) == paths(data), available=summary["available_cash"],
                              unannounced=summary["unannounced_components"],
                              reconciliation_diff=summary["reconciliation_diff"])
        print(day, policy, result[policy], flush=True)
    return result


def read_pcf(day):
    guard("panel", [day])
    return load_pcf(ETF, day, PCF / "etf_cash_components_2026.parquet",
                    PCF / "etf_components_2026.parquet", META / "instrument_stock_2026.parquet")


def verify():
    record("cash_ledger_check", "panel", PANEL, usage="post-trade only")
    links = rows("cash_alignment.csv")
    accounts = rows("accounts.csv")
    cr = CreationRedemptionEngine()
    results = []
    for link in links:
        day = link["day"]
        today = read_pcf(day)
        assert (today.est_cash_component, today.actual_cash_component) == (D(link["est"]), D(link["same_row"]))
        if not link["publication"]:
            assert not link["aligned"] and day == "20260914"
            continue
        published = read_pcf(date.fromisoformat(link["publication"]).strftime("%Y%m%d"))
        assert published.pre_date == today.trade_date
        assert published.actual_cash_component == D(link["aligned"])
        assert published.nav_per_basket == D(link["closing_basket"]) + published.actual_cash_component
        today = replace(today,components=tuple(c for c in today.components if c.substitute_flag.name!="MUST"))
        group = [r for r in accounts if r["day"] == day and r["policy"] in panel_run.RULES]
        assert sorted(r["policy"] for r in group) == sorted(panel_run.RULES)
        for row in group:
            # Replay only the component ledger. Hold all other historical flows fixed.
            p = MultiAssetPortfolio(10**9)
            creates, redeems = int(row["creates"]), int(row["redeems"])
            for c in today.components:
                p.seed_position(c.symbol, c.shares * creates)
            p.seed_position(ETF, today.unit_shares * redeems)
            for action, count in ((cr.create, creates), (cr.redeem, redeems)):
                for i in range(count):
                    assert action(p, today, 1, {}, i, FeeSchedule()).status == "ACCEPTED"
            assert len(p.pending_settlements) == creates + redeems
            estimate = (redeems - creates) * today.est_cash_component
            assert p.pending_net_value() == estimate
            before = p.cash_available
            cr.apply_pcf(p, published)
            assert p.cash_available == before
            correction = p.pending_net_value() - estimate
            assert D(row["at_est"]) + correction == D(row["aligned_pnl"])
            p.check_invariants()
            results.append(dict(day=day, policy=row["policy"], obligations=p.cr_count,
                                correction=correction, restated=D(row["aligned_pnl"])))
    assert len(results) == 150
    return dict(nav_matches=len(results) // len(panel_run.RULES), fixed_accounts=len(results),
                obligations=sum(r["obligations"] for r in results),
                restated={k: sum(r["restated"] for r in results if r["policy"] == k) for k in panel_run.RULES})


if __name__ == "__main__":
    checks = verify()
    print(checks, flush=True)
    checks["replays"] = {day: replay(day) for day in ("20260615", "20260901")}
    grid.write(Path(__file__).with_name("cash_results_current.json"), checks)
