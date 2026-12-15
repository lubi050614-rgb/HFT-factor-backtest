import argparse

from .runner import run


def main():
    parser = argparse.ArgumentParser(prog="hft-bt")
    parser.add_argument("command",choices=["run", "arb"])
    parser.add_argument("--config",required=True)
    args = parser.parse_args()
    if args.command == "arb":
        from .arb.runner import run_arb
        print(run_arb(args.config))
    else:
        print(run(args.config))


if __name__ == "__main__":
    main()
