# -*- coding: utf-8 -*-
"""
read_input.py

Parse a simple key=value input.txt for Volterra experiments.

Supported:
  - Comments: lines starting with #, or trailing comments after #
  - Separators: key = value  OR  key: value
  - Types: int, float, bool, None, string
  - Lists: [a, b, c]  or  a, b, c

Example:
  scheme = central
  task = run           # run | plot | conv_space | conv_time | conv_space_time | all | all_convergence
  nx = 32
  ny = 32
  p = 1
  T = 0.1
  nt = 700
  k_save = 700
  force = false
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


_BOOL_TRUE = {"1", "true", "yes", "y", "on"}
_BOOL_FALSE = {"0", "false", "no", "n", "off", ""}

def _strip_comment(s: str) -> str:
    # remove inline comment (# ...)
    if "#" in s:
        s = s.split("#", 1)[0]
    return s.strip()

def _split_kv(line: str) -> Optional[tuple[str, str]]:
    if "=" in line:
        k, v = line.split("=", 1)
    elif ":" in line:
        k, v = line.split(":", 1)
    else:
        return None
    return k.strip(), v.strip()

def _parse_scalar(v: str) -> Any:
    if v is None:
        return None
    v = v.strip()
    if not v:
        return ""
    # strip quotes
    if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
        return v[1:-1]

    low = v.lower()
    if low in {"none", "null"}:
        return None
    if low in _BOOL_TRUE:
        return True
    if low in _BOOL_FALSE:
        return False

    # int / float
    try:
        if any(c in v for c in [".", "e", "E"]):
            return float(v)
        return int(v)
    except Exception:
        return v  # fallback: string

def _parse_value(v: str) -> Any:
    v = v.strip()
    if not v:
        return ""
    # list in [ ... ]
    if v.startswith("[") and v.endswith("]"):
        inner = v[1:-1].strip()
        if not inner:
            return []
        parts = [p.strip() for p in inner.split(",")]
        return [_parse_scalar(p) for p in parts]
    # comma-separated list (no brackets)
    if "," in v:
        parts = [p.strip() for p in v.split(",")]
        # if it's likely a list (more than one item)
        if len(parts) >= 2:
            return [_parse_scalar(p) for p in parts]
    return _parse_scalar(v)

def read_kv_file(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"input file not found: {path}")

    out: Dict[str, Any] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = _strip_comment(raw)
        if not line:
            continue
        kv = _split_kv(line)
        if kv is None:
            continue
        k, v = kv
        out[k] = _parse_value(v)
    return out


@dataclass
class Config:
    data: Dict[str, Any]

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def get_int(self, key: str, default: int) -> int:
        v = self.data.get(key, default)
        try:
            return int(v)
        except Exception:
            return default

    def get_float(self, key: str, default: float) -> float:
        v = self.data.get(key, default)
        try:
            return float(v)
        except Exception:
            return default

    def get_bool(self, key: str, default: bool = False) -> bool:
        v = self.data.get(key, default)
        if isinstance(v, bool):
            return v
        if v is None:
            return default
        s = str(v).strip().lower()
        if s in _BOOL_TRUE:
            return True
        if s in _BOOL_FALSE:
            return False
        return default

    def get_list(self, key: str, default: List[Any] | None = None) -> List[Any]:
        if default is None:
            default = []
        v = self.data.get(key, default)
        if isinstance(v, list):
            return v
        if v is None:
            return default
        return [v]

def read_config(path: str | Path = "input.txt") -> Config:
    p = Path(path).resolve()
    return Config(read_kv_file(p))
