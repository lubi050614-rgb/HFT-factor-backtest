"""Publish the human review pack from local research evidence."""
import argparse
from pathlib import Path

from hft_platform.review_pack import build_review_pack


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    p.add_argument("--split-root", type=Path, default=Path("data/etf_split"))
    p.add_argument("--audit-cache", type=Path, default=Path(".cache/l3_universe_days"))
    p.add_argument("--output-dir", type=Path)
    args = p.parse_args()
    pack = build_review_pack(args.outputs_dir, args.split_root, args.output_dir, audit_cache=args.audit_cache)
    print(args.output_dir or args.outputs_dir/"human_review_pack", pack["dataset"]["verified_symbol_days"],
          "verified symbol-days")


if __name__ == "__main__":
    main()

