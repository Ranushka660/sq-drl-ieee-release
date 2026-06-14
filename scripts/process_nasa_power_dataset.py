from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sq_drl.data.nasa_power import build_nasa_power_dataset, find_nasa_power_csv


def update_config(config_path: str | Path) -> None:
    path = Path(config_path)
    config = json.loads(path.read_text(encoding="utf-8"))
    config["data"] = {
        "source": "NASA POWER",
        "raw_power_csv": "data/raw/data.csv",
        "processed_csv": "data/splits/train.csv",
        "load_source": "Representative Residential Demand Profile",
        "split_files": {
            "train": "data/splits/train.csv",
            "validation": "data/splits/validation.csv",
            "test": "data/splits/test.csv",
        },
        "split": {
            "train": [[0, 26304]],
            "validation": [[0, 8760]],
            "test": [[0, 8784]],
        },
        "variable_mapping": {
            "ALLSKY_SFC_SW_DWN": "ghi",
            "ALLSKY_SFC_SW_DNI": "dni",
            "ALLSKY_SFC_SW_DIFF": "dhi",
            "T2M": "air_temperature",
            "RH2M": "relative_humidity",
            "PS": "surface_pressure",
            "WS10M": "wind_speed",
            "SZA": "solar_zenith_angle",
        },
    }
    config["evaluation"]["horizons_hours"] = {
        "72h": 72,
        "30d": 720,
        "90d": 2160,
        "180d": 4320,
        "full_year": 8784,
    }
    config["evaluation"]["window_size"] = 720
    config["evaluation"]["window_label"] = "NASA POWER configurable long-horizon closed-loop windows"
    config["evaluation"]["window_starts"] = [0, 720, 1440, 2160, 2880, 3600, 4320, 5040, 5760, 6480, 7200, 7920]
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=None)
    parser.add_argument("--config", default="configs/default.json")
    args = parser.parse_args()
    raw = Path(args.raw) if args.raw else find_nasa_power_csv()
    splits = build_nasa_power_dataset(raw)
    update_config(args.config)
    print(f"Processed NASA POWER file: {raw}")
    for name, frame in splits.items():
        print(f"{name}: {len(frame)} rows, {frame['timestamp'].min()} to {frame['timestamp'].max()}")


if __name__ == "__main__":
    main()
