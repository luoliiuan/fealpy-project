# -*- coding: utf-8 -*-
"""
plot.py

Robust plotting for saved Volterra experiments (*.npz).

Key features (v2.1):
- Works for both TriangleMesh and QuadrangleMesh results WITHOUT constructing FEALPy mesh objects
  (avoids MeshDS.local_face mismatch errors).
- For plotting, any quad cells are internally split into triangles (triangulation),
  so all scalar plots share a single, stable Matplotlib path.
- Tries to import PDE class (from npz metadata) to compute exact solution / nodal errors.
  If unavailable, it will still plot uh and cell_L2_error safely.

Directory layout supported (new):
  .../results/<RUN_NAME>/<scheme>/<MeshName>/{data,figure}/...
Where scheme is "central" or "backward".

Usage:
  1) Auto-scan results:
     python plot.py

  2) Plot a specific npz:
     python plot.py "D:/.../results/<RUN_NAME>/backward/QuadrangleMesh/data/xxx.npz"
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import matplotlib.tri as mtri
from mpl_toolkits.axes_grid1 import make_axes_locatable


# ===================== User config =====================
# If set (non-empty), plot ONLY this npz file (can still be overridden by CLI argument).
NPZ_FILE = ""  # e.g. r"D:\\...\\your_file.npz"
# Whether to draw a faint mesh as background on scalar/quiver plots
SHOW_MESH_BACKGROUND = True
MESH_LINEWIDTH = 0.35
MESH_ALPHA = 0.25
MESH_COLOR = "k"  # or "0.3" for gray

# Read env override (set by main.py): PLOT_SHOW_MESH_BACKGROUND=0/1
_env_show = os.getenv('PLOT_SHOW_MESH_BACKGROUND', '').strip().lower()
if _env_show in {'0', 'false', 'no', 'off'}:
    SHOW_MESH_BACKGROUND = False
elif _env_show in {'1', 'true', 'yes', 'on'}:
    SHOW_MESH_BACKGROUND = True
# ======================================================


# ---- import build_save_file helper (v2 preferred) ----
import build_save_file as bsf

# FEALPy backend only (no FEALPy mesh usage here)
try:
    from fealpy.backend import backend_manager as bm
except Exception:
    bm = None  # exact-solution part will be disabled


# ============================================================
# Helpers
# ============================================================

def _as_str(x) -> str:
    """Convert np/bm saved scalars to python str safely."""
    if x is None:
        return ""
    try:
        if hasattr(x, "item"):
            x = x.item()
    except Exception:
        pass
    return str(x)


def _as_int(x, default: int = 0) -> int:
    try:
        if hasattr(x, "item"):
            x = x.item()
        return int(x)
    except Exception:
        return default


def _as_float(x, default: float = 0.0) -> float:
    try:
        if hasattr(x, "item"):
            x = x.item()
        return float(x)
    except Exception:
        return default


def _as_bool(x, default: bool = False) -> bool:
    try:
        if hasattr(x, "item"):
            x = x.item()
    except Exception:
        pass
    if isinstance(x, bool):
        return x
    if x is None:
        return default
    s = str(x).strip().lower()
    if s in {"1", "true", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "no", "n", "off", ""}:
        return False
    try:
        return bool(int(s))
    except Exception:
        return default


def infer_scheme_from_path(npz_path: Path) -> str:
    parts = [p.lower() for p in npz_path.parts]
    if "central" in parts:
        return "central"
    if "backward" in parts:
        return "backward"
    # fallback to npz metadata if exists
    try:
        data = np.load(npz_path, allow_pickle=True)
        if "scheme" in data:
            return _as_str(data["scheme"]).lower()
    except Exception:
        pass
    return "unknown"


def figure_dir_from_npz(npz_path: Path) -> Path:
    """Use build_save_file if possible; else fallback to sibling 'figure' folder."""
    try:
        return Path(bsf.figure_subdir_from_npz(npz_path))
    except Exception:
        # .../<MeshName>/data/file.npz -> .../<MeshName>/figure/<stem>/
        return npz_path.parent.parent / "figure" / npz_path.stem


def save_fig(fig, out_dir: Path, name: str, dpi: int = 220) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / name
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


def split_cells_to_triangles(cell: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert cell connectivity to triangles.

    Returns:
      tri: (NT,3) triangle connectivity
      tri2cell: (NT,) mapping from each triangle to original cell index
    Supports:
      - (NC,3) triangles
      - (NC,4) quads (split into 2 triangles)
      - VTK legacy-like: (NC, 1+NV) where first col is NV (3 or 4)
    """
    cell = np.asarray(cell)
    if cell.ndim != 2:
        raise ValueError(f"cell must be 2D, got {cell.ndim}D")

    # VTK legacy format: [nv, v0, v1, v2(,v3)]
    if cell.shape[1] >= 4 and np.all(np.isin(cell[:, 0], [3, 4])):
        nv = cell[:, 0]
        if np.all(nv == 3):
            tri = cell[:, 1:4].astype(np.int64, copy=False)
            tri2cell = np.arange(tri.shape[0], dtype=np.int64)
            return tri, tri2cell
        if np.all(nv == 4):
            quad = cell[:, 1:5].astype(np.int64, copy=False)
            c0 = quad[:, [0, 1, 2]]
            c1 = quad[:, [0, 2, 3]]
            tri = np.vstack([c0, c1])
            tri2cell = np.repeat(np.arange(quad.shape[0], dtype=np.int64), 2)
            return tri, tri2cell
        # mixed nv
        tris = []
        t2c = []
        for i in range(cell.shape[0]):
            if nv[i] == 3:
                tris.append(cell[i, 1:4])
                t2c.append(i)
            elif nv[i] == 4:
                q = cell[i, 1:5]
                tris.append(q[[0, 1, 2]])
                t2c.append(i)
                tris.append(q[[0, 2, 3]])
                t2c.append(i)
        tri = np.asarray(tris, dtype=np.int64)
        tri2cell = np.asarray(t2c, dtype=np.int64)
        return tri, tri2cell

    # Standard triangle / quad
    if cell.shape[1] == 3:
        tri = cell.astype(np.int64, copy=False)
        tri2cell = np.arange(cell.shape[0], dtype=np.int64)
        return tri, tri2cell

    if cell.shape[1] == 4:
        quad = cell.astype(np.int64, copy=False)
        c0 = quad[:, [0, 1, 2]]
        c1 = quad[:, [0, 2, 3]]
        tri = np.vstack([c0, c1])
        tri2cell = np.repeat(np.arange(quad.shape[0], dtype=np.int64), 2)
        return tri, tri2cell

    raise ValueError(f"Unsupported cell shape: {cell.shape}")


def compute_edges_from_cells(cell: np.ndarray) -> np.ndarray:
    """Compute unique edges (NE,2) from triangle/quad cells (standard, not legacy)."""
    cell = np.asarray(cell, dtype=np.int64)
    if cell.ndim != 2:
        raise ValueError("cell must be 2D")
    edges = []
    if cell.shape[1] == 3:
        a, b, c = cell[:, 0], cell[:, 1], cell[:, 2]
        edges.append(np.stack([a, b], axis=1))
        edges.append(np.stack([b, c], axis=1))
        edges.append(np.stack([c, a], axis=1))
    elif cell.shape[1] == 4:
        a, b, c, d = cell[:, 0], cell[:, 1], cell[:, 2], cell[:, 3]
        edges.append(np.stack([a, b], axis=1))
        edges.append(np.stack([b, c], axis=1))
        edges.append(np.stack([c, d], axis=1))
        edges.append(np.stack([d, a], axis=1))
    else:
        # Try legacy
        if cell.shape[1] >= 4 and np.all(np.isin(cell[:, 0], [3, 4])):
            # strip leading nv and recurse
            nv = cell[:, 0]
            if np.all(nv == 3):
                return compute_edges_from_cells(cell[:, 1:4])
            if np.all(nv == 4):
                return compute_edges_from_cells(cell[:, 1:5])
        raise ValueError(f"Unsupported cell shape for edge computation: {cell.shape}")

    E = np.vstack(edges)
    E = np.sort(E, axis=1)
    E = np.unique(E, axis=0)
    return E



def add_mesh_background(ax, node: np.ndarray, cell: np.ndarray,
                        color: str = MESH_COLOR,
                        lw: float = MESH_LINEWIDTH,
                        alpha: float = MESH_ALPHA,
                        zorder: int = 3) -> None:
    """Draw faint mesh edges as background (tri -> triangle edges; quad -> quad edges, no diagonals)."""
    if not SHOW_MESH_BACKGROUND:
        return
    try:
        edge = compute_edges_from_cells(cell)
        segs = np.stack([node[edge[:, 0]], node[edge[:, 1]]], axis=1)  # (NE,2,2)
        lc = LineCollection(segs, linewidths=lw, colors=color, alpha=alpha, zorder=zorder)
        ax.add_collection(lc)
    except Exception:
        # Never fail the whole figure because of mesh overlay
        return


def draw_mesh_with_indices(ax, node: np.ndarray, cell: np.ndarray, edge: Optional[np.ndarray] = None):
    """Draw mesh edges and annotate node/cell/edge indices."""
    node = np.asarray(node, dtype=float)

    # edges
    if edge is None:
        edge = compute_edges_from_cells(cell)
    else:
        edge = np.asarray(edge, dtype=np.int64)
        if edge.ndim != 2 or edge.shape[1] != 2:
            edge = compute_edges_from_cells(cell)

    segs = np.stack([node[edge[:, 0]], node[edge[:, 1]]], axis=1)  # (NE,2,2)
    lc = LineCollection(segs, linewidths=0.8)
    ax.add_collection(lc)

    ax.scatter(node[:, 0], node[:, 1], s=8)

    # node indices
    for i, (x, y) in enumerate(node):
        ax.text(x, y, str(i), fontsize=7, ha="center", va="center")

    # cell indices at centroid
    cell = np.asarray(cell, dtype=np.int64)
    # handle legacy by stripping
    if cell.shape[1] >= 4 and np.all(np.isin(cell[:, 0], [3, 4])):
        nv = cell[:, 0]
        # compute centroids per row using nv
        for ci in range(cell.shape[0]):
            idx = cell[ci, 1:1 + nv[ci]]
            ctr = node[idx].mean(axis=0)
            ax.text(ctr[0], ctr[1], f"C{ci}", fontsize=7, color="tab:blue", ha="center", va="center")
    else:
        for ci in range(cell.shape[0]):
            idx = cell[ci]
            ctr = node[idx].mean(axis=0)
            ax.text(ctr[0], ctr[1], f"C{ci}", fontsize=7, color="tab:blue", ha="center", va="center")

    # edge indices at midpoints
    mids = (node[edge[:, 0]] + node[edge[:, 1]]) / 2.0
    for ei, (mx, my) in enumerate(mids):
        ax.text(mx, my, f"E{ei}", fontsize=7, color="tab:red", ha="center", va="center")

    ax.set_aspect("equal")
    ax.set_title("Mesh with node/cell/edge indices")


def try_build_exact_solution(npz: Dict[str, np.ndarray], node: np.ndarray) -> Optional[np.ndarray]:
    """Try to compute exact solution at nodes using metadata saved in npz."""
    if bm is None:
        return None

    # Respect solver flags (some examples have no exact solution)
    if ("has_exact" in npz) and (not _as_bool(npz.get("has_exact"), True)):
        return None
    if ("exact_ok" in npz) and (not _as_bool(npz.get("exact_ok"), True)):
        return None

    # 1) Prefer explicit (module, class) saved by solver scripts (most robust)
    example_module = _as_str(npz.get("example_module", ""))
    example_class = _as_str(npz.get("example_class", ""))
    t_save = _as_float(npz.get("t_save", 0.0), 0.0)
    if example_module and example_class:
        try:
            import importlib
            mod = importlib.import_module(example_module)
            if hasattr(mod, example_class):
                PDE = getattr(mod, example_class)
                pde = PDE()
                if hasattr(pde, "exact_solution"):
                    U_ex = pde.exact_solution(bm.array(node, dtype=float), t_save)
                    return bm.to_numpy(U_ex)
        except Exception:
            pass

    pkg_tag = _as_str(npz.get("pkg_tag", "volterra"))
    exp_tag = _as_str(npz.get("exp_tag", "exp0000"))
    cls_name = _as_str(npz.get("example_name", ""))

    # 2) Fallback: infer module candidates using (pkg_tag, exp_tag)

    if not cls_name:
        return None

    import importlib

    module_candidates = [
        f"fealpy.model.{pkg_tag}.{exp_tag}_exact",
        f"fealpy.model.{pkg_tag}.{exp_tag}",
        f"fealpy.model.{pkg_tag}.{exp_tag}_pde",
    ]

    for mod_name in module_candidates:
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, cls_name):
                PDE = getattr(mod, cls_name)
                pde = PDE()
                U_ex = pde.exact_solution(bm.array(node, dtype=float), t_save)
                return bm.to_numpy(U_ex)
        except Exception:
            continue

    return None


def plot_quiver(node: np.ndarray, U: np.ndarray, title: str, cell: np.ndarray | None = None):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12)
    if cell is not None:
        add_mesh_background(ax, node, cell, zorder=1)
    ax.quiver(node[:, 0], node[:, 1], U[:, 0], U[:, 1], angles="xy", scale_units="xy", scale=None, width=0.003)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return fig


def plot_nodal_scalar(node: np.ndarray, tri: np.ndarray, val: np.ndarray, title: str, cell: np.ndarray | None = None, cmap: str | None = None):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12)
    triang = mtri.Triangulation(node[:, 0], node[:, 1], tri)
    tpc = ax.tripcolor(triang, val, shading="gouraud", cmap=cmap)
    if cell is not None:
        add_mesh_background(ax, node, cell, zorder=3)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.08)  # size=宽度, pad=间距
    fig.colorbar(tpc, cax=cax)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return fig



def plot_cell_scalar_adaptive(node: np.ndarray,
                              cell: np.ndarray,
                              cell_val: np.ndarray,
                              title: str):
    """
    Plot piecewise-constant cell data.
    - triangle mesh: use Triangulation + tripcolor(shading="flat")
    - quad mesh: use PolyCollection on quad patches (NO triangulation, so no diagonals)
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12)

    cell = np.asarray(cell, dtype=np.int64)
    cell_val = np.asarray(cell_val, dtype=float).reshape(-1)
    if cell_val.size != cell.shape[0]:
        raise ValueError(f"cell_val length {cell_val.size} != number of cells {cell.shape[0]}")

    nv = cell.shape[1]

    if nv == 3:
        triang = mtri.Triangulation(node[:, 0], node[:, 1], cell)
        # tripcolor expects facecolors length == ntri
        tpc = ax.tripcolor(triang, facecolors=cell_val, shading="flat")
        add_mesh_background(ax, node, cell, zorder=3)

    elif nv == 4:
        # Pure quad patches, no diagonals
        from matplotlib.collections import PolyCollection
        polys = node[cell]  # (NC,4,2)
        pc = PolyCollection(polys, array=cell_val, edgecolors='none', cmap="magma")
        ax.add_collection(pc)
        # Set limits so autoscale works with collections
        ax.autoscale_view()
        add_mesh_background(ax, node, cell, zorder=3)
        tpc = pc  # for colorbar

    else:
        # Fallback: triangulate polygons by fan triangulation (for safety)
        tri, tri2cell = split_cells_to_triangles(cell)
        tri_val = cell_val[tri2cell]
        triang = mtri.Triangulation(node[:, 0], node[:, 1], tri)
        tpc = ax.tripcolor(triang, facecolors=tri_val, shading="flat")
        add_mesh_background(ax, node, cell, zorder=3)

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.08)  # size=宽度, pad=间距
    fig.colorbar(tpc, cax=cax)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return fig

# ============================================================
# Main per-npz processing
# ============================================================

def process_one_npz(npz_path: Path) -> None:
    data = np.load(npz_path, allow_pickle=True)

    scheme = infer_scheme_from_path(npz_path)
    fig_dir = figure_dir_from_npz(npz_path)

    node = np.asarray(data["node"], dtype=float)
    cell = np.asarray(data["cell"], dtype=np.int64)

    edge = None
    if "edge" in data:
        try:
            edge = np.asarray(data["edge"], dtype=np.int64)
            if edge.ndim != 2 or edge.shape[1] != 2:
                edge = None
        except Exception:
            edge = None

    # U_node saved by solver
    U = np.asarray(data["U_node"], dtype=float)
    if U.ndim != 2 or U.shape[1] != 2:
        raise ValueError(f"U_node must be (NN,2), got {U.shape}")

    tri, tri2cell = split_cells_to_triangles(cell)

    # suffix for naming
    nt = _as_int(data.get("nt", 0), 0)
    k_save = _as_int(data.get("k_save", 0), 0)
    suffix = f"_save{k_save}of{nt}" if nt > 0 else ""

    # (0) mesh index plot (pure matplotlib)
    fig, ax = plt.subplots(figsize=(7, 7))
    draw_mesh_with_indices(ax, node, cell, edge=edge)
    save_fig(fig, fig_dir, f"mesh_index{suffix}_{scheme}.png")

    # (1) uh vector
    fig = plot_quiver(node, U, title=rf"$\boldsymbol{{u}}_h(\boldsymbol{{x}},t),\ t={_as_float(data.get('t_save', 0.0)):.6g},\ (FEM+{scheme})$", cell=cell)
    save_fig(fig, fig_dir, f"uh_vector{suffix}_{scheme}.png")

    # (2) |uh|
    umag = np.sqrt((U**2).sum(axis=1))
    fig = plot_nodal_scalar(node, tri, umag, title=rf"$|\boldsymbol{{u}}_h(\boldsymbol{{x}},t)|,\ t={_as_float(data.get('t_save', 0.0)):.6g},\ (FEM+{scheme})$", cell=cell, cmap="coolwarm")
    save_fig(fig, fig_dir, f"uh{suffix}_{scheme}.png")

    # (3) uh components
    for comp in (0, 1):
        fig = plot_nodal_scalar(node, tri, U[:, comp], title=rf"$u_{{h,{comp+1}}}(\boldsymbol{{x}},t),\ t={_as_float(data.get('t_save', 0.0)):.6g},\ (FEM+{scheme})$", cell=cell, cmap="coolwarm")
        save_fig(fig, fig_dir, f"uh_{comp+1}{suffix}_{scheme}.png")

    # (4) exact solution if possible
    U_ex = try_build_exact_solution(dict(data), node)
    if U_ex is not None and U_ex.shape == U.shape:
        fig = plot_quiver(
            node, U_ex,
            title=rf"$\boldsymbol{{u}}_{{\mathrm{{ex}}}}(\boldsymbol{{x}},t),\ t={_as_float(data.get('t_save', 0.0)):.6g},\ (FEM+{scheme})$",
            cell=cell
        )
        save_fig(fig, fig_dir, f"uex_vector{suffix}_{scheme}.png")

        uex_mag = np.sqrt((U_ex**2).sum(axis=1))
        fig = plot_nodal_scalar(
            node, tri, uex_mag,
            title=rf"$|\boldsymbol{{u}}_{{\mathrm{{ex}}}}(\boldsymbol{{x}},t)|,\ t={_as_float(data.get('t_save', 0.0)):.6g},\ (FEM+{scheme})$",
            cell=cell
        )
        save_fig(fig, fig_dir, f"uex{suffix}_{scheme}.png")

        for comp in (0, 1):
            fig = plot_nodal_scalar(
                node, tri, U_ex[:, comp],
                title=rf"$u_{{\mathrm{{ex}},{comp+1}}}(\boldsymbol{{x}},t),\ t={_as_float(data.get('t_save', 0.0)):.6g},\ (FEM+{scheme})$",
                cell=cell
            )
            save_fig(fig, fig_dir, f"uex_{comp+1}{suffix}_{scheme}.png")

        # (5) error fields at nodes
        E = U - U_ex
        emag = np.sqrt((E**2).sum(axis=1))
        L2 = _as_float(data.get("L2_error", np.nan), np.nan)
        title = rf"$|\boldsymbol{{u}}_h-\boldsymbol{{u}}_{{\mathrm{{ex}}}}|,\ t={_as_float(data.get('t_save', 0.0)):.6g},\ \|e\|_{{L^2(\Omega)}}={L2:.3e},\ (FEM+{scheme})$"
        fig = plot_nodal_scalar(node, tri, emag, title=title, cell=cell, cmap="magma")
        save_fig(fig, fig_dir, f"err{suffix}_{scheme}.png")

        for comp in (0, 1):
            fig = plot_nodal_scalar(
                node, tri, E[:, comp],
                title=rf"$|\boldsymbol{{u}}_{{h,{comp+1}}}-\boldsymbol{{u}}_{{\mathrm{{ex}},{comp+1}}}|,\ t={_as_float(data.get('t_save', 0.0)):.6g},\ \|e\|_{{L^2(\Omega)}}={L2:.3e},\ (FEM+{scheme})$",
                cell=cell, cmap="magma"
            )
            save_fig(fig, fig_dir, f"err_{comp+1}{suffix}_{scheme}.png")

        # (6) cell_L2_error as cell plot  —— 放到这个 if 里面！
        if "cell_L2_error" in data:
            cell_err = np.asarray(data["cell_L2_error"], dtype=float).reshape(-1)
            if np.isfinite(cell_err).any():
                # 注意：这里 comp/L2 在这个 if 里一定存在，不会 NameError
                fig = plot_cell_scalar_adaptive(
                    node, cell, cell_err,
                    title=rf"$\mathrm{{Cell\text{{-}}wise}} |\boldsymbol{{u}}_{{h,{comp+1}}}-\boldsymbol{{u}}_{{\mathrm{{ex}},{comp+1}}}|,\ t={_as_float(data.get('t_save', 0.0)):.6g},\ \|e\|_{{L^2(\Omega)}}={L2:.3e},\ (FEM+{scheme})$"
                )
                save_fig(fig, fig_dir, f"cell_L2_err{suffix}_{scheme}.png")
            else:
                print(f"[SKIP] cell_L2_error is all NaN/Inf: {npz_path}")


    # (6) cell_L2_error as cell plot
    if "cell_L2_error" in data:
        cell_err = np.asarray(data["cell_L2_error"], dtype=float).reshape(-1)
        if np.isfinite(cell_err).any():
            fig = plot_cell_scalar_adaptive(node, cell, cell_err, title=rf"$\mathrm{{Cell\text{{-}}wise}} |\boldsymbol{{u}}_{{h,{comp+1}}}-\boldsymbol{{u}}_{{\mathrm{{ex}},{comp+1}}}|,\ t={_as_float(data.get('t_save', 0.0)):.6g},\ \|e\|_{{L^2(\Omega)}}={L2:.3e},\ (FEM+{scheme})$")
            save_fig(fig, fig_dir, f"cell_L2_err{suffix}_{scheme}.png")
        else:
            print(f"[SKIP] cell_L2_error is all NaN/Inf: {npz_path}")


def scan_npz_files(results_root: Path) -> list[Path]:
    patterns = [
        "*/central/*/data/*.npz",
        "*/backward/*/data/*.npz",
        # compatible with older layouts (if any)
        "central/*/data/*.npz",
        "backward/*/data/*.npz",
    ]
    files = []
    for pat in patterns:
        files.extend(results_root.glob(pat))
    # unique & sorted
    uniq = sorted({p.resolve() for p in files})
    return uniq


def main():
    # Resolve project root: .../fealpy_develop/example/volterra/plot_v2.py -> parents[2]
    this_file = Path(__file__).resolve()
    results_root = this_file.parents[1] / "results"

    npz_arg = ""
    if len(sys.argv) >= 2 and sys.argv[1].strip():
        npz_arg = sys.argv[1].strip()
    elif isinstance(NPZ_FILE, str) and NPZ_FILE.strip():
        npz_arg = NPZ_FILE.strip()

    if npz_arg:
        npz_list = [Path(npz_arg).resolve()]
    else:
        npz_list = scan_npz_files(results_root)

    print(f"[INFO] Found {len(npz_list)} npz file(s).")

    for npz_path in npz_list:
        try:
            process_one_npz(npz_path)
            print(f"[OK] {npz_path}")
        except Exception as e:
            print(f"[FAIL] {npz_path}")
            print(f"  -> {type(e).__name__}: {e}")
            # debug
            try:
                d = np.load(npz_path, allow_pickle=True)
                node = d["node"]
                cell = d["cell"]
                print(f"  [DEBUG] node.shape={node.shape}, cell.shape={cell.shape}, cell.dtype={cell.dtype}")
            except Exception:
                pass
            tb = traceback.format_exc().splitlines()
            print("  [TRACEBACK]")
            for line in tb[-10:]:
                print("   ", line)


if __name__ == "__main__":
    main()
