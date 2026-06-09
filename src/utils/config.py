from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - exercised only in minimal envs
        return _load_simple_yaml(path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def _parse_scalar(text: str) -> Any:
    text = text.strip()
    if text == "":
        return {}
    if text.lower() in {"true", "false"}:
        return text.lower() == "true"
    if text.lower() in {"null", "none"}:
        return None
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item.strip()) for item in inner.split(",")]
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        return text[1:-1]
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def _load_simple_yaml(path: Path) -> dict[str, Any]:
    """Tiny fallback parser for the simple release YAML files.

    It supports nested mappings by indentation and inline scalar/list values.
    For full YAML syntax, install PyYAML.
    """

    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        if ":" not in line:
            raise ValueError(f"Unsupported YAML line in {path}: {raw_line}")
        key, value = line.strip().split(":", 1)
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        parsed = _parse_scalar(value)
        parent[key] = parsed
        if isinstance(parsed, dict):
            stack.append((indent, parsed))
    return root


def deep_update(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def set_by_dotted_key(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    node = config
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise ValueError(f"Cannot set nested override through non-dict key: {dotted_key}")
    node[parts[-1]] = value


def parse_override_value(raw: str) -> Any:
    text = raw.strip()
    if text.lower() in {"true", "false"}:
        return text.lower() == "true"
    if text.lower() in {"none", "null"}:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    out = copy.deepcopy(config)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got {item!r}")
        key, raw = item.split("=", 1)
        set_by_dotted_key(out, key, parse_override_value(raw))
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    data = _load_yaml(path)
    base_name = data.pop("base", None)
    if base_name:
        base = load_config(path.parent / base_name)
        data = deep_update(base, data)
    return data


def load_variant(path: str | Path, variant: str) -> dict[str, Any]:
    variants = _load_yaml(Path(path))
    if variant not in variants:
        raise KeyError(f"Unknown variant {variant!r}. Available: {sorted(variants)}")
    flat = variants[variant] or {}
    out: dict[str, Any] = {}
    for key, value in flat.items():
        set_by_dotted_key(out, key, value)
    return out


def resolve_config(
    config_path: str | Path,
    variant: str | None = None,
    experiment: str | None = None,
    sensor_set: str | None = None,
    placement_mode: str | None = None,
    split: str | None = None,
    seed: int | None = None,
    overrides: list[str] | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    if variant:
        config = deep_update(config, load_variant(Path(config_path).parent / "variants.yaml", variant))
        config["variant"] = variant
    if experiment:
        config["experiment"] = experiment
    if sensor_set:
        config["sensor_set"] = sensor_set
    if placement_mode:
        config["placement_mode"] = placement_mode
        config.setdefault("placement", {})["mode"] = placement_mode
    if split:
        config["split"] = split
    if seed is not None:
        config["seed"] = int(seed)
    if overrides:
        config = apply_overrides(config, overrides)
    return config


def output_dir(config: dict[str, Any]) -> Path:
    root = Path(config.get("paths", {}).get("output_root", "outputs"))
    return (
        root
        / str(config.get("experiment", "main_mocap"))
        / str(config.get("dataset", "dip"))
        / str(config.get("variant", "full"))
        / str(config.get("sensor_set", "six"))
        / str(config.get("placement_mode", "known"))
        / f"seed_{int(config.get('seed', 0))}"
    )


def write_resolved_config(config: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import yaml

        text = yaml.safe_dump(config, sort_keys=False)
    except ImportError:
        text = json.dumps(config, indent=2)
    (out_dir / "config_resolved.yaml").write_text(text, encoding="utf-8")
