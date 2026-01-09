# -*- coding: utf-8 -*-
"""pde_loader.py

Purpose
-------
Allow selecting different Volterra examples (exp0001/exp0002/exp0003/...) via
`input.txt` or command line, without hard-coding a specific PDE import.

Supported example spec
----------------------
Recommended (explicit):
  fealpy.model.volterra.exp0002_exact:ExactIsotropicViscoelastic2D

Shorthand (auto-prefix `fealpy.model.volterra.`):
  exp0002_exact:ExactIsotropicViscoelastic2D

Module-only (only works when the module has exactly one suitable PDE class):
  fealpy.model.volterra.exp0002_exact
  exp0002_exact

When module-only spec matches multiple candidate PDE classes, we raise a clear
error listing candidates, so the user can specify `:ClassName`.
"""

from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple


DEFAULT_PREFIX = "fealpy.model.volterra."


@dataclass(frozen=True)
class ExampleSpec:
    module: str
    cls: Optional[str] = None

    @property
    def as_text(self) -> str:
        return f"{self.module}:{self.cls}" if self.cls else self.module


def _normalize_module_name(mod: str) -> str:
    mod = (mod or "").strip()
    if not mod:
        raise ValueError("Empty example module")
    # allow shorthand like "exp0002_exact" => prefix to fealpy.model.volterra
    if "." not in mod:
        return DEFAULT_PREFIX + mod
    # allow shorthand like "volterra.exp0002_exact"
    if mod.startswith("volterra."):
        return "fealpy.model." + mod
    return mod


def parse_example_spec(example: str) -> ExampleSpec:
    """Parse `--example` string into (module, class?)."""
    raw = (example or "").strip()
    if not raw:
        raise ValueError("example spec is empty")

    if ":" in raw:
        mod, cls = raw.split(":", 1)
        mod = _normalize_module_name(mod)
        cls = cls.strip() or None
        return ExampleSpec(mod, cls)
    # module-only
    return ExampleSpec(_normalize_module_name(raw), None)


def _is_candidate_pde_class(cls: type) -> bool:
    """Heuristic: must satisfy the interface required by our solvers."""
    required = [
        "domain",
        "A4",
        "B4",
        "source",
        "dirichlet",
        "initial_displacement",
        "initial_velocity",
        "initial_accelerate",
    ]
    return all(hasattr(cls, a) for a in required)


def list_pde_candidates(module_name: str) -> List[str]:
    mod = importlib.import_module(module_name)
    cands: List[str] = []
    for name, obj in inspect.getmembers(mod, inspect.isclass):
        # only classes defined in this module
        if obj.__module__ != mod.__name__:
            continue
        if _is_candidate_pde_class(obj):
            cands.append(name)
    return sorted(set(cands))


def load_pde(example: str) -> Any:
    """Load PDE instance from example spec."""
    spec = parse_example_spec(example)
    mod = importlib.import_module(spec.module)

    if spec.cls:
        if not hasattr(mod, spec.cls):
            # give candidate hints
            cands = list_pde_candidates(spec.module)
            hint = f" Candidates: {', '.join(cands)}" if cands else ""
            raise AttributeError(f"Module '{spec.module}' has no class '{spec.cls}'.{hint}")
        PDE = getattr(mod, spec.cls)
        return PDE()

    # module-only: try auto-pick
    cands = list_pde_candidates(spec.module)
    if len(cands) == 1:
        PDE = getattr(mod, cands[0])
        return PDE()

    # small extra heuristic: prefer Exact* if module name suggests exact
    if "exact" in spec.module.lower():
        exact = [c for c in cands if c.lower().startswith("exact") or "exact" in c.lower()]
        if len(exact) == 1:
            PDE = getattr(mod, exact[0])
            return PDE()

    if not cands:
        raise ValueError(
            f"Cannot find a suitable PDE class in module '{spec.module}'. "
            f"Please specify explicitly as 'module:ClassName'."
        )

    raise ValueError(
        "Ambiguous example module-only spec. Please specify as 'module:ClassName'. "
        f"Module '{spec.module}' has candidates: {', '.join(cands)}"
    )
