import argparse

from .runner import run


def main():
    parser = argparse.ArgumentParser(prog="hft-bt")
    parser.add_argument("command",choices=["run"])
    parser.add_argument("--config",required=True)
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
