import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sq_drl.data.nasa_power import build_nasa_power_dataset, find_nasa_power_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--raw-solar-csv", default=None)
    parser.add_argument("--real-load-csv", default=None, help="Unused for NASA POWER solar data; kept for CLI compatibility.")
    parser.add_argument("--output", default=None, help="Unused; NASA POWER outputs are standardized under data/processed and data/splits.")
    parser.add_argument("--profile", default=None, help="Reserved for future load-profile selection.")
    parser.add_argument("--seed", type=int, default=None, help="Reserved for future load-profile seeding.")
    args = parser.parse_args()

    raw = args.raw_solar_csv or find_nasa_power_csv()
    splits = build_nasa_power_dataset(raw)
    for name, df in splits.items():
        print(f"{name}: {len(df)} rows")


if __name__ == "__main__":
    main()
