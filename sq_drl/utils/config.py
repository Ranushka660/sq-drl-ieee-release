from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


DEFAULT_CONFIG_PATH = Path("configs/default.json")


def _deep_update(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_update(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_config_with_overrides(
    base_path: str | Path | None = None, overrides_path: str | Path | None = None
) -> dict[str, Any]:
    config = load_config(base_path)
    if overrides_path:
        with Path(overrides_path).open("r", encoding="utf-8") as f:
            overrides = json.load(f)
        config = _deep_update(config, overrides)
    return config


def save_config_snapshot(config: dict[str, Any], out_path: str | Path) -> None:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, sort_keys=True)

