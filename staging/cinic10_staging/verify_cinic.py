#!/usr/bin/env python3
import argparse
from pathlib import Path

from cinic_common import verify_cinic_layout, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = verify_cinic_layout(args.data_dir)
    write_json(args.output, report)
    print(report)


if __name__ == "__main__":
    main()
