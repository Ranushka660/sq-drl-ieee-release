from __future__ import annotations

import calendar
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sq_drl.data import ceb_tou_price, representative_residential_load_profile
from sq_drl.data.demand_profile import PROFILE_NAME


RAW_COLUMNS = [
    "YEAR",
    "MO",
    "DY",
    "HR",
    "ALLSKY_SFC_SW_DWN",
    "ALLSKY_SFC_SW_DNI",
    "ALLSKY_SFC_SW_DIFF",
    "T2M",
    "RH2M",
    "PS",
    "WS10M",
    "T2MDEW",
    "SZA",
]

NASA_TO_INTERNAL = {
    "ALLSKY_SFC_SW_DWN": "ghi",
    "ALLSKY_SFC_SW_DNI": "dni",
    "ALLSKY_SFC_SW_DIFF": "dhi",
    "T2M": "air_temperature",
    "RH2M": "relative_humidity",
    "PS": "surface_pressure",
    "WS10M": "wind_speed",
    "SZA": "solar_zenith_angle",
}

IRRADIANCE_UNITS = {
    "ALLSKY_SFC_SW_DWN": "Wh/m^2 per hour",
    "ALLSKY_SFC_SW_DNI": "Wh/m^2 per hour",
    "ALLSKY_SFC_SW_DIFF": "Wh/m^2 per hour",
}

EXPECTED_LATITUDE = 6.9271
EXPECTED_LONGITUDE = 79.8612
START = "2016-01-01 00:00:00"
END = "2020-12-31 23:00:00"
PV_CAPACITY_KW = 5.0
MISSING_SENTINEL = -999


def find_nasa_power_csv(raw_dir: str | Path = "data/raw") -> Path:
    candidates = []
    for path in Path(raw_dir).glob("*.csv"):
        head = path.read_text(encoding="utf-8", errors="replace")[:500]
        if "NASA/POWER" in head or "ALLSKY_SFC_SW_DWN" in head:
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError(f"No NASA POWER CSV found in {raw_dir}")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def read_header(path: str | Path) -> tuple[list[str], int]:
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    header_end = None
    for idx, line in enumerate(lines):
        if line.strip() == "-END HEADER-":
            header_end = idx
            break
    if header_end is None:
        return [], 0
    return lines[: header_end + 1], header_end + 1


def parse_metadata(header_lines: list[str]) -> dict:
    text = "\n".join(header_lines)
    lat_lon = re.search(r"Latitude\s+([-0-9.]+)\s+Longitude\s+([-0-9.]+)", text)
    dates = re.search(r"Dates \(month/day/year\):\s+([0-9/]+)\s+through\s+([0-9/]+)\s+in\s+([A-Z]+)", text)
    params = {}
    for line in header_lines:
        for key in RAW_COLUMNS[4:]:
            if line.strip().startswith(key):
                params[key] = line.strip()
    return {
        "latitude": float(lat_lon.group(1)) if lat_lon else None,
        "longitude": float(lat_lon.group(2)) if lat_lon else None,
        "start_date": dates.group(1) if dates else None,
        "end_date": dates.group(2) if dates else None,
        "time_standard": dates.group(3) if dates else None,
        "parameter_descriptions": params,
    }


def read_nasa_power_csv(path: str | Path | None = None) -> tuple[dict, pd.DataFrame]:
    path = Path(path) if path else find_nasa_power_csv()
    header, skiprows = read_header(path)
    metadata = parse_metadata(header)
    df = pd.read_csv(path, skiprows=skiprows)
    df = df.replace(MISSING_SENTINEL, np.nan)
    df["timestamp"] = pd.to_datetime(
        {
            "year": df["YEAR"],
            "month": df["MO"],
            "day": df["DY"],
            "hour": df["HR"],
        }
    )
    return metadata, df


def expected_records() -> int:
    return sum((366 if calendar.isleap(y) else 365) * 24 for y in range(2016, 2021))


def validate_nasa_power(path: str | Path | None = None) -> tuple[dict, pd.DataFrame]:
    metadata, df = read_nasa_power_csv(path)
    expected_index = pd.date_range(START, END, freq="h")
    timestamps = pd.DatetimeIndex(df["timestamp"])
    missing_ts = expected_index.difference(timestamps)
    duplicate_count = int(df["timestamp"].duplicated().sum())
    missing_counts = df.isna().sum()
    numeric_cols = [c for c in RAW_COLUMNS[4:] if c in df.columns]
    invalid = {
        "irradiance_negative": int(((df[["ALLSKY_SFC_SW_DWN", "ALLSKY_SFC_SW_DNI", "ALLSKY_SFC_SW_DIFF"]] < 0).sum()).sum()),
        "relative_humidity_out_of_range": int(((df["RH2M"] < 0) | (df["RH2M"] > 100)).sum()),
        "surface_pressure_nonpositive": int((df["PS"] <= 0).sum()),
        "wind_speed_negative": int((df["WS10M"] < 0).sum()),
        "solar_zenith_out_of_range": int(((df["SZA"] < 0) | (df["SZA"] > 180)).sum()),
    }
    checks = {
        "coordinates_match": bool(
            metadata["latitude"] is not None
            and abs(metadata["latitude"] - EXPECTED_LATITUDE) < 1e-4
            and abs(metadata["longitude"] - EXPECTED_LONGITUDE) < 1e-4
        ),
        "date_range_match": bool(df["timestamp"].min() == pd.Timestamp(START) and df["timestamp"].max() == pd.Timestamp(END)),
        "hourly_continuity": len(missing_ts) == 0,
        "expected_row_count": len(df) == expected_records(),
        "leap_years_present": {2016, 2020}.issubset(set(df["YEAR"].unique())),
        "no_missing_values": int(missing_counts.sum()) == 0,
        "no_duplicate_timestamps": duplicate_count == 0,
        "no_invalid_values": sum(invalid.values()) == 0,
        "timezone_consistent": metadata.get("time_standard") == "LST",
    }
    summary = {
        "metadata": metadata,
        "checks": checks,
        "records": int(len(df)),
        "expected_records": expected_records(),
        "start": str(df["timestamp"].min()),
        "end": str(df["timestamp"].max()),
        "missing_timestamp_count": int(len(missing_ts)),
        "duplicate_timestamp_count": duplicate_count,
        "missing_counts": missing_counts.to_dict(),
        "invalid_counts": invalid,
        "min_max": df[numeric_cols].agg(["min", "max"]).T,
    }
    return summary, df


def estimate_pv_generation_kw(ghi_wh_m2: pd.Series, capacity_kw: float = PV_CAPACITY_KW) -> pd.Series:
    # NASA hourly irradiance is Wh/m^2 for each hour, numerically equivalent to
    # average W/m^2 over that hour. A 5 kW system at 1000 W/m^2 yields 5 kW.
    return (capacity_kw * ghi_wh_m2.clip(lower=0) / 1000.0).clip(lower=0.0, upper=capacity_kw)


def standardized_dataset(path: str | Path | None = None, load_profile: str = "default", seed: int = 42) -> pd.DataFrame:
    _, raw = read_nasa_power_csv(path)
    out = pd.DataFrame(
        {
            "timestamp": raw["timestamp"],
            "year": raw["YEAR"],
            "month": raw["MO"],
            "day": raw["DY"],
            "hour": raw["HR"],
            "ghi": raw["ALLSKY_SFC_SW_DWN"],
            "dni": raw["ALLSKY_SFC_SW_DNI"],
            "dhi": raw["ALLSKY_SFC_SW_DIFF"],
            "air_temperature": raw["T2M"],
            "relative_humidity": raw["RH2M"],
            "surface_pressure": raw["PS"],
            "wind_speed": raw["WS10M"],
            "dew_point": raw["T2MDEW"],
            "solar_zenith_angle": raw["SZA"],
        }
    )
    out["pv_generation_kw"] = estimate_pv_generation_kw(out["ghi"])
    out["solar_kw"] = out["pv_generation_kw"]
    out["load_kw"] = representative_residential_load_profile(out["timestamp"], profile=load_profile, seed=seed)
    out["price_per_kwh"] = out["hour"].apply(ceb_tou_price)
    out["solar_source"] = "NASA_POWER"
    out["load_source"] = PROFILE_NAME
    out["load_profile"] = "nominal"
    return out.sort_values("timestamp").reset_index(drop=True)


def build_nasa_power_dataset(raw_path: str | Path | None = None) -> dict[str, pd.DataFrame]:
    summary, _ = validate_nasa_power(raw_path)
    df = standardized_dataset(raw_path)
    processed_dir = Path("data/processed/nasa_power")
    split_dir = Path("data/splits")
    processed_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)
    for year, frame in df.groupby("year"):
        frame.to_csv(processed_dir / f"nasa_power_colombo_{year}.csv", index=False)
    splits = {
        "train": df[df["year"].between(2016, 2018)].copy(),
        "validation": df[df["year"] == 2019].copy(),
        "test": df[df["year"] == 2020].copy(),
    }
    seen: set[str] = set()
    for name, frame in splits.items():
        timestamps = set(frame["timestamp"].astype(str))
        overlap = seen.intersection(timestamps)
        if overlap:
            raise ValueError(f"Timestamp leakage in split {name}: {len(overlap)}")
        seen.update(timestamps)
        frame.to_csv(split_dir / f"{name}.csv", index=False)
    df.to_csv("data/processed/nasa_power_colombo_2016_2020.csv", index=False)
    write_validation_report(summary)
    write_units_report()
    write_pv_report(df)
    write_split_report(splits)
    write_dataset_summary(df, splits)
    write_figures(df)
    return splits


def write_validation_report(summary: dict, out_path: str | Path = "reports/nasa_power_validation_report.md") -> None:
    lines = [
        "# NASA POWER Dataset Validation Report",
        "",
        "## Metadata",
        "",
        f"- Latitude: {summary['metadata'].get('latitude')}",
        f"- Longitude: {summary['metadata'].get('longitude')}",
        f"- Date range header: {summary['metadata'].get('start_date')} to {summary['metadata'].get('end_date')}",
        f"- Time standard: {summary['metadata'].get('time_standard')}",
        "",
        "## Validation Summary",
        "",
    ]
    for key, value in summary["checks"].items():
        lines.append(f"- {key}: {value}")
    lines += [
        "",
        "## Counts",
        "",
        f"- Records: {summary['records']}",
        f"- Expected records: {summary['expected_records']}",
        f"- Missing timestamps: {summary['missing_timestamp_count']}",
        f"- Duplicate timestamps: {summary['duplicate_timestamp_count']}",
        f"- Start timestamp: {summary['start']}",
        f"- End timestamp: {summary['end']}",
        "",
        "## Missing Values",
        "",
    ]
    for key, value in summary["missing_counts"].items():
        if value:
            lines.append(f"- {key}: {value}")
    if not any(summary["missing_counts"].values()):
        lines.append("- None")
    lines += ["", "## Invalid Values", ""]
    for key, value in summary["invalid_counts"].items():
        lines.append(f"- {key}: {value}")
    lines += ["", "## Min/Max Values", "", summary["min_max"].round(4).to_markdown(), ""]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")


def write_units_report(out_path: str | Path = "reports/dataset_units_report.md") -> None:
    lines = [
        "# Dataset Units Report",
        "",
        "| NASA POWER variable | Internal variable | Unit in source | Conversion |",
        "|---|---|---|---|",
        "| ALLSKY_SFC_SW_DWN | GHI / `ghi` | Wh/m^2 per hour | No unit conversion for hourly PV average; divide by 1000 for kW per kW capacity. |",
        "| ALLSKY_SFC_SW_DNI | DNI / `dni` | Wh/m^2 per hour | Stored directly. |",
        "| ALLSKY_SFC_SW_DIFF | DHI / `dhi` | Wh/m^2 per hour | Stored directly. |",
        "| T2M | Temperature / `air_temperature` | C | Stored directly. |",
        "| RH2M | RelativeHumidity / `relative_humidity` | % | Stored directly. |",
        "| PS | Pressure / `surface_pressure` | kPa | Stored directly. |",
        "| WS10M | WindSpeed / `wind_speed` | m/s | Stored directly. |",
        "| SZA | SolarZenithAngle / `solar_zenith_angle` | degrees | Stored directly. |",
        "",
        "NASA POWER hourly irradiance is reported as Wh/m^2 for each hour. For hourly simulation, this is treated as hourly insolation. The PV estimate uses `pv_generation_kw = 5 * ALLSKY_SFC_SW_DWN / 1000`, clipped to [0, 5].",
    ]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_pv_report(df: pd.DataFrame, out_path: str | Path = "reports/pv_generation_report.md") -> None:
    annual = df.groupby("year")["pv_generation_kw"].sum()
    lines = [
        "# PV Generation Report",
        "",
        "- Source irradiance: NASA POWER `ALLSKY_SFC_SW_DWN`.",
        "- Source unit: Wh/m^2 per hour.",
        "- PV capacity: 5 kW.",
        "- Formula: `pv_generation_kw = clip(5 * ALLSKY_SFC_SW_DWN / 1000, 0, 5)`.",
        "- This is a transparent EMS benchmark approximation, not a full PV/inverter performance model.",
        "",
        "## Annual PV Generation",
        "",
        annual.round(3).to_markdown(),
        "",
    ]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")


def write_split_report(splits: dict[str, pd.DataFrame], out_path: str | Path = "reports/split_report.md") -> None:
    years = {"train": "2016-2018", "validation": "2019", "test": "2020"}
    lines = ["# NASA POWER Split Report", "", "| Split | Years | Records | Start | End |", "|---|---|---:|---|---|"]
    all_ts: set[str] = set()
    leakage = False
    for name, frame in splits.items():
        timestamps = set(frame["timestamp"].astype(str))
        leakage = leakage or bool(all_ts.intersection(timestamps))
        all_ts.update(timestamps)
        lines.append(f"| {name} | {years[name]} | {len(frame)} | {frame['timestamp'].min()} | {frame['timestamp'].max()} |")
    lines += ["", f"- Split leakage detected: {leakage}", "- Split method: chronological year-disjoint split."]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_figures(df: pd.DataFrame, out_dir: str | Path = "results/figures") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    annual = df.groupby("year")["pv_generation_kw"].sum()
    ax = annual.plot(kind="bar", figsize=(7, 4), color="#2b6cb0")
    ax.set_ylabel("Annual PV generation (kWh)")
    ax.set_xlabel("Year")
    ax.figure.tight_layout()
    ax.figure.savefig(out / "nasa_power_yearly_pv_generation.png", dpi=300)
    plt.close(ax.figure)
    monthly = df.groupby(["month", "year"])["pv_generation_kw"].sum().unstack("year")
    ax = monthly.plot(figsize=(8, 4), linewidth=1.8)
    ax.set_ylabel("Monthly PV generation (kWh)")
    ax.set_xlabel("Month")
    ax.figure.tight_layout()
    ax.figure.savefig(out / "nasa_power_monthly_generation_comparison.png", dpi=300)
    plt.close(ax.figure)


def write_dataset_summary(df: pd.DataFrame, splits: dict[str, pd.DataFrame], out_path: str | Path = "reports/nasa_power_dataset_summary.md") -> None:
    yearly = df.groupby("year").agg(
        records=("timestamp", "count"),
        ghi_mean=("ghi", "mean"),
        ghi_max=("ghi", "max"),
        pv_generation_kwh=("pv_generation_kw", "sum"),
        temperature_mean=("air_temperature", "mean"),
        wind_speed_mean=("wind_speed", "mean"),
    )
    monthly = df.groupby(["year", "month"]).agg(
        ghi_mean=("ghi", "mean"),
        pv_generation_kwh=("pv_generation_kw", "sum"),
    )
    split_stats = pd.DataFrame(
        {
            name: {
                "records": len(frame),
                "start": str(frame["timestamp"].min()),
                "end": str(frame["timestamp"].max()),
                "pv_generation_kwh": frame["pv_generation_kw"].sum(),
                "ghi_mean": frame["ghi"].mean(),
            }
            for name, frame in splits.items()
        }
    ).T
    lines = [
        "# NASA POWER Dataset Summary",
        "",
        "## Yearly Statistics",
        "",
        yearly.round(3).to_markdown(),
        "",
        "## Monthly Statistics",
        "",
        monthly.round(3).to_markdown(),
        "",
        "## Train/Validation/Test Distributions",
        "",
        split_stats.to_markdown(),
        "",
    ]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")
