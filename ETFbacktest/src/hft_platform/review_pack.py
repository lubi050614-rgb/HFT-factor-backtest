"""Build a source-backed review of the frozen SZSE research sleeve."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

REPORTS = ("arr_screen", "fast_tier", "l3_universe_25etf", "mm_v2_ablation", "mm_l3_stress")
TITLES = ("Executive Verdict & Locked Production Candidate", "Data Version & Reconciliation Gate",
          "Explicit Assumptions & Known Boundaries", "Four-Tier Funnel Comparison",
          "Stress & Sensitivity Boundaries", "U1–U9 Unknowns Status Table", "Pre-Live Sign-Off Checklist")


def dataset(split_root, audit_cache):
    paths = sorted(split_root.glob("*/????????/manifest.json"))
    folders = sorted(p for p in split_root.glob("*/????????") if p.is_dir() and p.name.isdigit())
    symbols = {p.parent.name for p in folders}
    dates = {p.name for p in folders}
    verified, manifests, audits = set(), {}, {}
    digest = hashlib.sha256()
    for path in paths:
        raw = path.read_bytes()
        m = json.loads(raw)
        symbol, date = path.parent.parent.name, path.parent.name
        key = symbol+"/"+date
        manifests[key] = m
        digest.update(key.encode()+hashlib.sha256(raw).digest())
        if m.get("status") != "ok" or not m.get("reconciliation", {}).get("verified"):
            continue
        verified.add((symbol,date))
        if audit_cache is not None and audit_cache.is_dir():
            from .data import load_day
            folder = path.parent.resolve()
            cfg = dict(instrument=symbol, exchange="SZSE", raw_path_template=str(folder),
                       cache_dir=str(audit_cache.resolve()), feed_latency_ns=1_000_000, price_special_orders=True)
            _, stats = load_day(cfg, folder, date, fifo=True)
            a = stats["fifo_audit"]
            audits[key] = dict(continuous=a["continuous"], aligned=a.get("final_aligned", 0),
                               confirmed_later=a.get("final_confirmed_later", 0), data_hash=stats["data_hash"])
            del _, stats
    clean = sorted(d for d in dates if all((s,d) in verified for s in symbols))
    denominator = sum(a["continuous"] for a in audits.values())
    reproduced = sum(a["aligned"]+a["confirmed_later"] for a in audits.values())
    return dict(status="present" if paths else "missing", version=digest.hexdigest() if paths else None,
                months=sorted({d[:6] for d in dates}), symbols=sorted(symbols), observed_dates=sorted(dates),
                clean=clean, dropped=sorted(dates-set(clean)), verified_symbol_days=len(verified),
                manifests=manifests, u1=dict(days=len(audits), continuous=denominator, reproduced=reproduced,
                                             fraction=reproduced/denominator if denominator else None, daily=audits))


def fmt(n):
    return f"{n:,.2f}" if isinstance(n, (int,float)) else "missing"


def render_lines(lines):
    rendered = []
    previous = None
    for line in lines:
        kind = "table" if line.startswith("|") else "list" if line.startswith("- [") else "paragraph"
        if rendered and (kind != previous or kind == "paragraph"):
            rendered.append("")
        rendered.append(line)
        previous = kind
    return "\n".join(rendered)


def build_review_pack(outputs_dir=Path("outputs"), split_root=Path("data/etf_split"), output_dir=None,
                      *, audit_cache=None):
    outputs_dir, split_root = Path(outputs_dir), Path(split_root)
    dest = Path(output_dir) if output_dir is not None else outputs_dir/"human_review_pack"
    data = dataset(split_root, Path(audit_cache) if audit_cache else None)
    sources, reports = {}, {}
    for name in REPORTS:
        path = outputs_dir/(name+"_report.json")
        if path.exists():
            raw = path.read_bytes()
            reports[name] = json.loads(raw)
            sources[name] = dict(file=path.name, status="present", sha256=hashlib.sha256(raw).hexdigest())
        else:
            reports[name] = {}
            sources[name] = dict(file=path.name, status="missing")
    arr, fast, scan, ablation, stress = (reports[n] for n in REPORTS)
    candidate = ablation.get("variants", {}).get("v2_l5", {})
    members = candidate.get("sleeves", {}).get("Top-8", [])
    u1 = data["u1"]
    exact = bool(u1["days"] and u1["days"] == data["verified_symbol_days"] and u1["fraction"] == 1)
    unknowns = {
        "U1": ("Resolved on audited SZSE sample" if exact else "Full exact reproduction unverified",
               "Type 0 limit, type 1 counterparty best, U own best. See snapshot counts above."),
        "U2": ("Open within timestamp", "Natural sequence and post-burst depth define replay. Physical cross-table arrival order remains unobserved."),
        "U3": ("Reconciled offline on audited sample" if exact else "Full gate unverified",
               "Audit checks cumulative volume and ten levels, allowing later boundary confirmation. Strategy sees only delivered L3 events."),
        "U4": ("Open", "Feed, entry and response delays require local timestamps and broker acknowledgements."),
        "U5": ("Scoped workaround", "Key exchange_order_id by symbol and day. Global trade_id uniqueness remains unverified."),
        "U6": ("Excluded", "IOPV, quote-side flags, trade_flag and index fields lack usable signals."),
        "U7": ("Open, bypassed", "Vendor aggregate depth semantics remain unverified. Depth comes from the reconstructed book."),
        "U8": ("Open outside sample", "SZSE evidence only. Share and CNY units are inferred. Reconcile each new venue and feed."),
        "U9": ("Open, auctions excluded", "Strategy and active-side interpretation cover continuous trading only."),
    }
    verdict = ["Stage 7 live-fill calibration is pending. Real-capital approval remains open.",
               "Frozen candidate: v2_l5 Top-8. Sleeve membership: "+(", ".join(members) or "missing")+".",
               "Holdout dates: "+(", ".join(ablation.get("holdout", [])) or "missing")+".",
               "|Profile|Net holdout CNY at 0.6 bps|Annualized daily Sharpe|", "|---|---:|---:|"]
    for profile in ("L2_base", "L4_slow"):
        row = candidate.get(profile, {}).get("Top-8", {}).get("fees", {}).get("0.6", {})
        verdict.append(f"|{profile}|{fmt(row.get('pnl'))}|{fmt(row.get('sharpe'))}|")
    gate = ["Manifest set SHA-256: "+(data["version"] or "missing")]
    if data["status"] == "present":
        gate += [f"{', '.join(data['months'])}: {len(data['observed_dates'])} observed dates, {len(data['clean'])} clean across all symbols, {len(data['dropped'])} dropped. {data['verified_symbol_days']} verified symbol-days.",
                 "Dropped from the common raw-feed sample: "+(", ".join(data["dropped"]) or "none")]
    else:
        gate.append("Dataset manifests missing.")
    gate.append(f"U1 ten-level and volume reproduction: {u1['reproduced']:,}/{u1['continuous']:,} continuous snapshots ({u1['fraction']:.4%}) across {u1['days']} symbol-days."
                if u1["continuous"] else "U1 snapshot reproduction counters missing.")
    assumptions = ["Source timestamps have 10 ms granularity. Sub-bin latency results depend on event ordering.",
                   "Institutional commission is modeled at 0.6 bps per side and discounted MM at 0.2 bps. Verify account terms.",
                   "T+0 simulation starts with base inventory. Strategy PnL excludes its price change.",
                   "Historical depth is fixed. Simulated orders generate no market-impact feedback."]
    for profile, delays in stress.get("profiles_feed_entry_resp_ns", {}).items():
        assumptions.append(f"{profile} assumed feed/entry/response: "+"/".join(f"{x/1e6:g}" for x in delays)+" ms.")
    coarse = arr.get("coarse", {})
    funnel = [f"ARR observed {len(coarse['symbols']) if 'symbols' in coarse else 'missing'} ETFs and selected {len(coarse['selected']) if 'selected' in coarse else 'missing'} for screening.",
              "Fast-tier evidence covers passive interval buys. Event-driven market makers require robust replay."]
    for mode in ("price_only", "queue_aware"):
        m = fast.get("modes", {}).get(mode, {})
        cuts = m.get("cutoffs", {})
        if not m:
            funnel.append(f"{mode} benchmark missing.")
            continue
        recall = [cuts.get(k, {}).get("recall") for k in ("3", "5")]
        recalls = " / ".join(f"{v:.0%}" if v is not None else "missing" for v in recall)
        funnel.append(f"{mode}: fast/FIFO shares {fmt(m.get('qty_ratio'))}×. Top-3 / top-5 recall {recalls}.")
    funnel += [fast.get("recommendation", "Stage 6 recommendation missing."),
               f"L3 robust scan: {len(scan['daily']) if 'daily' in scan else 'missing'} ETFs. Train-ranked v2_l5 Top-8 sleeve goes to Stage 7 live-fill calibration."]
    sensitivity = ["Stress sample: frozen AS+OFI portfolio holdout. The candidate has separate L2 and L4 evidence above.",
                   "Inspect the latency cliff around and beyond 10 ms entry. Changes across profiles can be nonmonotonic.",
                   "|Profile / quote CNY|Mean daily net CNY (0.6 bps)|Quotes above 5% of BBO|",
                   "|---|---:|---:|"]
    matrix = stress.get("summary", {}).get("portfolio", {}).get("test", {})
    for name, row in matrix.items():
        sensitivity.append(f"|{name}|{fmt(row.get('fees', {}).get('0.6', {}).get('mean_daily_pnl'))}|{fmt(row.get('quotes_over_5pct_bbo'))}%|")
    if not matrix:
        sensitivity.append("|missing|missing|missing|")
    for fee, row in matrix.get("L2_base/20000", {}).get("fees", {}).items():
        sensitivity.append(f"L2 at CNY 20,000, {fee} bps per side: {fmt(row.get('mean_daily_pnl'))} mean daily CNY.")
    checklist = ["Capture synchronized market receipt, submission, ack, cancel and fill timestamps.",
                 "Compare shadow/live fill rates, partial quantities and queue wait distributions with historical FIFO.",
                 "Confirm account fee tiers, ETF eligibility, base inventory, settlement and borrow constraints.",
                 "Set quote and inventory limits against measured BBO participation. Test stale-feed pulls and kill switch.",
                 "Reproduce the frozen sleeve on fresh out-of-sample days and reconcile broker positions, cash and fees.",
                 "Record strategy, risk and operations sign-off before allocating capital."]
    contents = (verdict, gate, assumptions, funnel, sensitivity,
                ["|Item|Status|Boundary|", "|---|---|---|", *[f"|{k}|{a}|{b}|" for k,(a,b) in unknowns.items()]],
                ["- [ ] "+s for s in checklist])
    sections = dict(zip(TITLES, contents))
    md = "# Human review pack\n\n"+"\n\n".join(
        f"## {i}. {title}\n\n"+render_lines(lines) for i,(title,lines) in enumerate(sections.items(), 1))+"\n"
    pack = dict(sections=sections, unknowns=unknowns, sources=sources, reports=reports,
                dataset=data, summary_sha256=hashlib.sha256(md.encode()).hexdigest())
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/"pack"
        stage.mkdir()
        (stage/"REVIEW_SUMMARY.md").write_bytes(md.encode())
        (stage/"review_pack.json").write_bytes(json.dumps(pack, indent=2, allow_nan=False).encode())
        if not dest.exists():
            stage.rename(dest)
        else:
            # Publish complete files, with the JSON manifest as the commit record.
            for name in ("REVIEW_SUMMARY.md", "review_pack.json"):
                (stage/name).replace(dest/name)
    return pack

