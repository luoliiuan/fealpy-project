# -*- coding: utf-8 -*-
"""
build_save_file.py

Centralize:
  - RUN_NAME building from PDE module path
  - project root locating
  - results directory layout (mesh-isolated, to avoid mixing Triangle/Quadrangle outputs):

        <PROJECT_ROOT>/results/<RUN_NAME>/<scheme>/<MeshName>/
            data/
            figure/
            convergence_space/
            convergence_time/
            convergence_space_time/

  - file naming for npz/vtu with automatic mesh class name
  - save tag: _save{k_save}of{nt} (k_save=None => nt)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union, Any

from fealpy.backend import backend_manager as bm
from fealpy.mesh.vtkCellTypes import (
    VTK_TRIANGLE, VTK_QUAD, VTK_TETRA, VTK_HEXAHEDRON, VTK_WEDGE, VTK_PYRAMID
)

# ============================================================
# Naming utilities
# ============================================================

def _cap_first(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def get_exp_tag(pde: Any, default: str = "exp0000") -> str:
    """Extract 'exp0002' from module path like 'fealpy.model.volterra.exp0002_exact'."""
    mod = pde.__class__.__module__
    m = re.search(r"exp\d{4}", mod)
    return m.group(0) if m else default


def get_pkg_tag(pde: Any, default: str = "volterra") -> str:
    """
    Get the package segment right before exp0002_xxx:
      fealpy.model.volterra.exp0002_exact -> 'volterra'
    """
    mod = pde.__class__.__module__
    parts = mod.split(".")
    exp_i = None
    for i, tok in enumerate(parts):
        if re.fullmatch(r"exp\d{4}.*", tok) or re.fullmatch(r"exp\d{4}", tok):
            exp_i = i
            break
    if exp_i is None:
        return default
    return parts[exp_i - 1] if exp_i - 1 >= 0 else default


def fmt_float_for_name(x: float) -> str:
    """Stable float formatting for file names."""
    return f"{x:.12g}"


def build_run_name(pde: Any) -> str:
    """RUN_NAME = <Pkg><Exp><ExampleName>, e.g. VolterraExp0002ExactIsotropicViscoelastic2D."""
    example = type(pde).__name__
    exp_tag = _cap_first(get_exp_tag(pde))
    pkg_tag = _cap_first(get_pkg_tag(pde))
    return f"{pkg_tag}{exp_tag}{example}"


# ============================================================
# Project root & directory layout
# ============================================================

def get_project_root(this_file: Union[str, Path], parents_up: int = 2) -> Path:
    """
    Default layout: current script under <PROJECT_ROOT>/example/volterra/xxx.py
    then project root is parents[2].
    """
    p = Path(this_file).resolve()
    return p.parents[parents_up]


@dataclass(frozen=True)
class SaveDirs:
    project_root: Path
    run_name: str
    scheme: str
    base_dir: Path               # .../results/<RUN_NAME>/<scheme>
    mesh_name: Optional[str]     # e.g. "TriangleMesh" (None => legacy)
    mesh_dir: Path               # .../<scheme>/<mesh_name> (or base_dir if mesh_name is None)
    data_dir: Path               # .../<mesh_name>/data
    figure_dir: Path             # .../<mesh_name>/figure
    conv_space_dir: Path         # .../<mesh_name>/convergence_space
    conv_time_dir: Path          # .../<mesh_name>/convergence_time
    conv_space_time_dir: Path    # .../<mesh_name>/convergence_space_time


def mesh_class_name(mesh_or_cls: Any) -> str:
    """
    Accept either:
      - mesh instance: TriangleMesh(...)
      - mesh class: TriangleMesh / QuadrangleMesh
    Return "TriangleMesh" / "QuadrangleMesh" / ...
    """
    if hasattr(mesh_or_cls, "__name__"):  # class
        return str(mesh_or_cls.__name__)
    return type(mesh_or_cls).__name__


def make_save_dirs(
    project_root: Path,
    run_name: str,
    scheme: str,
    mesh_or_cls: Optional[Any] = None,
) -> SaveDirs:
    """
    Create and return standard directories.

    Mesh-isolated layout (recommended; mesh_or_cls provided):
      <PROJECT_ROOT>/results/<RUN_NAME>/<scheme>/<MeshName>/{data,figure,convergence_*}

    If mesh_or_cls is None, uses a legacy layout without MeshName subdir.
    """
    scheme = str(scheme).strip().lower()
    base = project_root / "results" / run_name / scheme

    mesh_name: Optional[str] = None
    if mesh_or_cls is not None:
        mesh_name = mesh_class_name(mesh_or_cls)

    mesh_dir = base / mesh_name if mesh_name else base
    data_dir = mesh_dir / "data"
    fig_dir = mesh_dir / "figure"
    conv_space = mesh_dir / "convergence_space"
    conv_time = mesh_dir / "convergence_time"
    conv_space_time = mesh_dir / "convergence_space_time"

    for d in (data_dir, fig_dir, conv_space, conv_time, conv_space_time):
        d.mkdir(parents=True, exist_ok=True)

    return SaveDirs(
        project_root=project_root,
        run_name=run_name,
        scheme=scheme,
        base_dir=base,
        mesh_name=mesh_name,
        mesh_dir=mesh_dir,
        data_dir=data_dir,
        figure_dir=fig_dir,
        conv_space_dir=conv_space,
        conv_time_dir=conv_time,
        conv_space_time_dir=conv_space_time,
    )


def resolve_k_save(nt: int, k_save: Optional[int]) -> int:
    """k_save=None => nt"""
    k = nt if k_save is None else int(k_save)
    if k < 0 or k > nt:
        raise ValueError(f"k_save must be in [0, nt], but got k_save={k}, nt={nt}")
    return k


def save_tag(nt: int, k_save: Optional[int]) -> str:
    """Return suffix like '_save500of500'."""
    k = resolve_k_save(nt, k_save)
    return f"_save{k}of{nt}"


# ============================================================
# File naming: npz / vtu
# ============================================================

def npz_filename(
    run_name: str,
    mesh_name: str,
    nx: int,
    ny: int,
    p: int,
    T: float,
    nt: int,
    k_save: Optional[int],
) -> str:
    T_str = fmt_float_for_name(T)
    tag = save_tag(nt, k_save)
    return f"{run_name}_{mesh_name}_nx{nx}_ny{ny}_p{p}_FinalT{T_str}_nt{nt}{tag}.npz"


def vtu_filename(
    run_name: str,
    mesh_name: str,
    nx: int,
    ny: int,
    p: int,
    T: float,
    nt: int,
    k_save: Optional[int],
) -> str:
    T_str = fmt_float_for_name(T)
    tag = save_tag(nt, k_save)
    return f"{run_name}_{mesh_name}_nx{nx}_ny{ny}_p{p}_FinalT{T_str}_nt{nt}{tag}.vtu"


def make_npz_path(
    data_dir: Path,
    run_name: str,
    mesh_or_cls: Any,
    nx: int,
    ny: int,
    p: int,
    T: float,
    nt: int,
    k_save: Optional[int],
) -> Path:
    mesh_name = mesh_class_name(mesh_or_cls)
    return data_dir / npz_filename(run_name, mesh_name, nx, ny, p, T, nt, k_save)


def make_vtu_path(
    data_dir: Path,
    run_name: str,
    mesh_or_cls: Any,
    nx: int,
    ny: int,
    p: int,
    T: float,
    nt: int,
    k_save: Optional[int],
) -> Path:
    mesh_name = mesh_class_name(mesh_or_cls)
    return data_dir / vtu_filename(run_name, mesh_name, nx, ny, p, T, nt, k_save)


# ============================================================
# Figure subdir inferred from npz path
# ============================================================

def figure_subdir_from_npz(npz_path: Path) -> Path:
    """
    Convention:
      .../<scheme>/<MeshName>/data/file.npz  -> .../<scheme>/<MeshName>/figure/file/
    """
    return npz_path.parent.parent / "figure" / npz_path.stem


# ===========================================================
# VTK cell type inference
# ===========================================================

def infer_vtk_celltype(node: Any, cell: Any):
    """
    Return per-cell VTK cell type array (length = NC).
    """
    dim = int(node.shape[1])
    nv = int(cell.shape[1])
    NC = int(cell.shape[0])

    if dim == 2:
        if nv == 3:
            ct = VTK_TRIANGLE
        elif nv == 4:
            ct = VTK_QUAD
        else:
            raise ValueError(f"Unsupported 2D cell with {nv} vertices.")
    elif dim == 3:
        if nv == 4:
            ct = VTK_TETRA
        elif nv == 8:
            ct = VTK_HEXAHEDRON
        elif nv == 6:
            ct = VTK_WEDGE
        elif nv == 5:
            ct = VTK_PYRAMID
        else:
            raise ValueError(f"Unsupported 3D cell with {nv} vertices.")
    else:
        raise ValueError(f"Unsupported node dimension: {dim}")

    return bm.full(NC, ct, dtype=bm.int32)
