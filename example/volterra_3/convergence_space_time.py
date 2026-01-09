# -*- coding: utf-8 -*-
"""
convergence_space_time.py

Space-time convergence test (refine h and dt together):
  nx = nx0 * 2^k, ny = nx
  nt = nt0 * 2^k

Order is computed w.r.t refinement factor 2:
  order_k = log(E_{k-1}/E_k) / log(2)

Output:
  results/<RUN_NAME>/<scheme>/<MeshName>/convergence_space_time/*.txt
"""

import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from pde_loader import load_pde

import build_save_file as bsf


def select_mesh(mesh_arg: str, scheme: str):
    """
    mesh_arg: auto|tri|quad|TriangleMesh|QuadrangleMesh
    auto: central->TriangleMesh, backward->QuadrangleMesh
    """
    s = str(mesh_arg).strip().lower()
    if s in {"", "auto"}:
        s = "tri" if scheme.lower() == "bdf2" else "quad"
    if s in {"tri", "triangle", "trianglemesh"}:
        from fealpy.mesh import TriangleMesh as Mesh
        return Mesh
    if s in {"quad", "quadrangle", "quadranglemesh"}:
        from fealpy.mesh import QuadrangleMesh as Mesh
        return Mesh
    raise ValueError(f"Unknown --mesh={mesh_arg}. Use auto/tri/quad or TriangleMesh/QuadrangleMesh.")



def run_solver(
    solver_script: Path,
    *,
    example: str,
    nx: int,
    ny: int,
    p: int,
    T: float,
    nt: int,
    k_save: int,
    force: bool,
    mesh: str,
    exact: str,
) -> None:
    cmd = [
        sys.executable, str(solver_script),
        "--example", str(example),
        "--nx", str(nx),
        "--ny", str(ny),
        "--p",  str(p),
        "--mesh", str(mesh),
        "--exact", str(exact),
        "--T",  str(T),
        "--nt", str(nt),
        "--k_save", str(k_save),
    ]
    if force:
        cmd.append("--force")
    print(f"\n[SOLVE] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def load_L2_from_npz(npz_path: Path, expected_mesh: str) -> float:
    data = np.load(npz_path, allow_pickle=True)
    mesh_name_in_file = str(data.get("mesh_name", ""))
    if mesh_name_in_file and (mesh_name_in_file != expected_mesh):
        raise RuntimeError(f"[MESH MISMATCH] expected '{expected_mesh}', got '{mesh_name_in_file}'. file={npz_path}")
    L2 = float(data.get("L2_error", float("nan")))
    if not np.isfinite(L2):
        raise RuntimeError(f"L2_error is missing/NaN in npz (likely no exact solution). file={npz_path}")
    return L2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", type=str, default="bdf2", choices=["bdf2", "backward"])
    parser.add_argument("--mesh", type=str, default="auto", help="tri|quad|TriangleMesh|QuadrangleMesh|auto (auto follows scheme default)")
    parser.add_argument(
        "--example",
        type=str,
        default="fealpy.model.volterra_2.exp0002_exact:ExactIsotropicViscoelastic2D",
        help="Example spec, e.g. exp0002_exact:ExactIsotropicViscoelastic2D",
    )
    parser.add_argument("--nx0", type=int, default=2)
    parser.add_argument("--nt0", type=int, default=20)
    parser.add_argument("--levels", type=int, default=6)
    parser.add_argument("--p", type=int, default=1)
    parser.add_argument("--T", type=float, default=0.1)
    parser.add_argument("--force", action="store_true", default=False)
    parser.add_argument("--exact", type=str, default="auto", choices=["auto", "yes", "no"],
                        help="Whether exact-solution error is available. Convergence tables require exact=yes/auto with a PDE that provides exact_solution.")
    args = parser.parse_args()

    exact_mode = str(getattr(args, "exact", "auto")).strip().lower()
    if exact_mode == "no":
        print("[SKIP] --exact=no => convergence tables are disabled (no L2 error to compute).")
        return

    scheme = args.scheme
    Mesh = select_mesh(args.mesh, scheme)

    example = str(args.example)

    nx0 = int(args.nx0)
    nt0 = int(args.nt0)
    levels = int(args.levels)
    p = int(args.p)
    T = float(args.T)
    force = bool(args.force)

    pde = load_pde(example)
    if exact_mode in {"auto", "yes"} and not hasattr(pde, "exact_solution"):
        raise RuntimeError("This PDE does not provide exact_solution, so L2 convergence cannot be computed. Set task=run/plot, or implement a reference-solution convergence mode.")
    PROJECT_ROOT = bsf.get_project_root(__file__, parents_up=1)
    RUN_NAME = bsf.build_run_name(pde)

    dirs = bsf.make_save_dirs(PROJECT_ROOT, RUN_NAME, scheme=scheme, mesh_or_cls=Mesh)
    DATA_DIR = dirs.data_dir
    OUT_DIR = dirs.conv_space_time_dir

    solver_script = Path(__file__).with_name(f"T4_{scheme}.py")
    expected_mesh = bsf.mesh_class_name(Mesh)
    box = np.array(pde.domain(), dtype=float)

    hs, dts, L2s, fnames = [], [], [], []

    for k in range(levels):
        nx = nx0 * (2 ** k)
        ny = nx
        nt = nt0 * (2 ** k)
        k_save = nt
        dt = T / nt
        h = (box[1] - box[0]) / nx

        hs.append(h)
        dts.append(dt)

        npz_path = bsf.make_npz_path(DATA_DIR, RUN_NAME, Mesh, nx, ny, p, T, nt, k_save)
        if force or (not npz_path.exists()):
            run_solver(
                solver_script,
                example=example,
                nx=nx,
                ny=ny,
                p=p,
                T=T,
                nt=nt,
                k_save=k_save,
                force=force,
                mesh=expected_mesh,
                exact=exact_mode,
            )

        if not npz_path.exists():
            raise FileNotFoundError(f"[NPZ MISSING] {npz_path}")

        L2 = load_L2_from_npz(npz_path, expected_mesh)
        L2s.append(L2)
        fnames.append(npz_path.name)

        print(f"[DATA] mesh={expected_mesh}, nx={nx:6d}, nt={nt:6d}, h={h:.6e}, dt={dt:.6e}, L2={L2:.6e}, file={npz_path.name}")

    orders = ["--"]
    for i in range(1, len(L2s)):
        if L2s[i] == 0 or L2s[i - 1] == 0:
            orders.append("--")
            continue
        # refinement factor is 2 simultaneously in space and time
        rate = math.log(L2s[i - 1] / L2s[i]) / math.log(2.0)
        orders.append(f"{rate:.6f}")

    T_str = bsf.fmt_float_for_name(T)
    out_name = f"{RUN_NAME}_{scheme}_{expected_mesh}_space_time_nx0{nx0}_nt0{nt0}_p{p}_FinalT{T_str}_levels{levels}.txt"
    out_path = OUT_DIR / out_name

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# RUN_NAME = {RUN_NAME}\n")
        f.write(f"# scheme   = {scheme}\n")
        f.write(f"# mesh     = {expected_mesh}\n")
        f.write(f"# nx0      = {nx0}\n")
        f.write(f"# nt0      = {nt0}\n")
        f.write(f"# p        = {p}\n")
        f.write(f"# T        = {T}\n")
        f.write(f"# levels   = {levels}\n\n")
        f.write(f"{'h':>12s} {'dt':>12s} {'L2':>18s} {'order':>12s} {'npz':>s}\n")
        f.write("-" * 110 + "\n")
        for i in range(len(L2s)):
            f.write(f"{hs[i]:12.6e} {dts[i]:12.6e} {L2s[i]:18.6e} {orders[i]:>12s} {fnames[i]}\n")

    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
