# -*- coding: utf-8 -*-
"""
main.py

One entry point to run:
  - single solve (T4_bdf2.py / T4_backward.py)
  - convergence tables (space / time / space-time)
  - plotting

All settings are read from input.txt via read_input.py.

Usage:
  python main.py               # reads ./input.txt
  python main.py --input my_input.txt
  python main.py --task run    # override task from file
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

from read_input import read_config


def _as_list_schemes(x: Any) -> List[str]:
    if x is None:
        return ["bdf2"]
    if isinstance(x, list):
        vals = [str(v).strip().lower() for v in x]
    else:
        s = str(x).strip().lower()
        if s in {"both", "all"}:
            # 需求：支持backward和bdf2两种格式
            vals = ["bdf2", "backward"]
        else:
            # allow "bdf2, backward"
            vals = [p.strip().lower() for p in s.split(",") if p.strip()]
    # sanitize：过滤合法格式，保留backward、bdf2
    out = []
    for v in vals:
        # 核心：添加bdf2到合法格式列表，保留backward
        if v in {"bdf2", "backward"} and v not in out:
            out.append(v)
    return out or ["bdf2"]


def _run_py(script_dir: Path, script_name: str, args: List[str]) -> None:
    script = script_dir / script_name
    if not script.exists():
        raise FileNotFoundError(f"missing script: {script}")
    cmd = [sys.executable, str(script)] + args
    print("\n[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(script_dir))


def _solver_script(scheme: str) -> str:
     # 核心：新增bdf2格式的脚本映射，保留backward的原有映射
    #if scheme == "bdf2":
     #   return "T4_bdf2.py"  # 对应你的BDF2版本脚本（由T4_backward.py修改而来）
    #elif scheme == "backward":
     #   return "T4_backward.py"  # 保留原有backward格式的脚本
    return f"T4_{scheme}.py"


def _select_mesh(mesh_arg: str, scheme: str) -> str:
    """
    mesh_arg supports: auto | tri | quad | TriangleMesh | QuadrangleMesh
    auto follows original defaults:
      backward -> QuadrangleMesh
      bdf2     -> QuadrangleMesh（与backward一致）
    Returns canonical name: TriangleMesh or QuadrangleMesh
    """
    s = str(mesh_arg or "").strip().lower()
    if s in {"", "auto"}:
        # 核心：bdf2与backward默认均使用quad（四边形网格）
        s = "tri" if scheme == "bdf2" else "quad"
    if s in {"tri", "triangle", "trianglemesh"}:
        return "TriangleMesh"
    if s in {"quad", "quadrangle", "quadranglemesh"}:
        return "QuadrangleMesh"
    raise ValueError(f"Unknown mesh='{mesh_arg}'. Use auto/tri/quad or TriangleMesh/QuadrangleMesh.")



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, default="input.txt")
    ap.add_argument("--task", type=str, default="", help="override task in input.txt")
    args = ap.parse_args()

    script_dir = Path(__file__).resolve().parent
    cfg = read_config(script_dir / args.input)

    task = (args.task.strip().lower() if args.task.strip() else str(cfg.get("task", "all")).strip().lower())
    schemes = _as_list_schemes(cfg.get("scheme", "bdf2"))

    # common solver params
    example = str(cfg.get("example", "fealpy.model.volterra_2.exp0001:IsotropicViscoelastic2D") or "").strip()
    exact_mode = str(cfg.get("exact", "auto") or "auto").strip().lower()
    if exact_mode not in {"auto","yes","no"}:
        exact_mode = "auto"
    nx = cfg.get_int("nx", 32)
    ny = cfg.get_int("ny", nx)
    p = cfg.get_int("p", 1)
    T = cfg.get_float("T", 2)
    nt = cfg.get_int("nt", 100)
    k_save = cfg.get("k_save", cfg.get("save_k", None))  # allow both
    force = cfg.get_bool("force", False)

    # convergence params
    nx0 = cfg.get_int("nx0", 2)
    num_mesh_size = cfg.get_int("num_mesh_size", 6)

    nt0 = cfg.get_int("nt0", 20)
    num_time_size = cfg.get_int("num_time_size", 6)

    levels = cfg.get_int("levels", 6)

    # plot params
    plot_npz = str(cfg.get("plot_npz", "") or "").strip()
    plot_show_mesh = cfg.get_bool("plot_show_mesh_background", True)

    # mesh config (decoupled from scheme)
    mesh_global = str(cfg.get("mesh", "auto")).strip()

    print("[CONFIG]")
    print(f"  task    = {task}")
    print(f"  scheme  = {schemes}")
    print(f"  mesh    = {mesh_global}")
    print(f"  example = {example}")
    print(f"  exact   = {exact_mode}")
    print(f"  nx,ny,p = {nx},{ny},{p}")
    print(f"  T,nt    = {T},{nt}")
    print(f"  k_save  = {k_save}")
    print(f"  force   = {force}")

    do_run = task in {"run", "all"}
    do_plot = task in {"plot", "all"}
    do_cs = task in {"conv_space", "all_convergence", "all"}
    do_ct = task in {"conv_time", "all_convergence", "all"}
    do_cst = task in {"conv_space_time", "all_convergence", "all"}

    for scheme in schemes:
        mesh_name = _select_mesh(mesh_global, scheme)
        print(f"\n[SCHEME] {scheme}  (mesh={mesh_name})")

        # 1) run solver once
        if do_run:
            args_list = [
                "--example", example,
                "--nx", str(nx),
                "--ny", str(ny),
                "--p", str(p),
                "--mesh", mesh_name,
                "--exact", exact_mode,
                "--T", str(T),
                "--nt", str(nt),
            ]
            if k_save is not None and str(k_save).lower() not in {"none", ""}:
                args_list += ["--k_save", str(k_save)]
            if force:
                args_list += ["--force"]
            _run_py(script_dir, _solver_script(scheme), args_list)

        # 2) convergence tables
        if do_cs:
            args_list = [
                "--scheme", scheme,
                "--mesh", mesh_name,
                "--example", example,
                "--exact", exact_mode,
                "--nx0", str(nx0),
                "--num_mesh_size", str(num_mesh_size),
                "--p", str(p),
                "--T", str(T),
                "--nt", str(nt),
            ]
            if force:
                args_list += ["--force"]
            _run_py(script_dir, "convergence_space.py", args_list)

        if do_ct:
            args_list = [
                "--scheme", scheme,
                "--mesh", mesh_name,
                "--example", example,
                "--exact", exact_mode,
                "--nx", str(nx),
                "--ny", str(ny),
                "--p", str(p),
                "--T", str(T),
                "--nt0", str(nt0),
                "--num_time_size", str(num_time_size),
            ]
            if force:
                args_list += ["--force"]
            _run_py(script_dir, "convergence_time.py", args_list)

        if do_cst:
            args_list = [
                "--scheme", scheme,
                "--mesh", mesh_name,
                "--example", example,
                "--exact", exact_mode,
                "--nx0", str(nx0),
                "--nt0", str(nt0),
                "--levels", str(levels),
                "--p", str(p),
                "--T", str(T),
            ]
            if force:
                args_list += ["--force"]
            _run_py(script_dir, "convergence_space_time.py", args_list)

    # 3) plot (after all schemes)
    if do_plot:
        # Let plot.py read SHOW_MESH_BACKGROUND by env var or CLI? We'll set env var.
        env = dict(**os.environ)
        env["PLOT_SHOW_MESH_BACKGROUND"] = "1" if plot_show_mesh else "0"

        plot_script = script_dir / "plot.py"
        cmd = [sys.executable, str(plot_script)]
        if plot_npz:
            cmd.append(plot_npz)

        print("\n[RUN]", " ".join(cmd))
        subprocess.run(cmd, check=True, cwd=str(script_dir), env=env)


if __name__ == "__main__":
    main()
