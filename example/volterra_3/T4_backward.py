# -*- coding: utf-8 -*-
"""
ExactIsotropicViscoelastic2D
2D isotropic viscoelastic Volterra problem (exact solution available).

This script is responsible for:
  1) solving the problem (time marching),
  2) saving one snapshot (k_save) into an .npz file,
  3) exporting one .vtu file for ParaView.

Outputs are saved to:
  fealpy_develop/results/{RUN_NAME}/data/
"""
import argparse
from pathlib import Path
import numpy as np
from fealpy.backend import backend_manager as bm
from fealpy.mesh import TriangleMesh as TriMesh, QuadrangleMesh as QuadMesh
from fealpy.functionspace import LagrangeFESpace, TensorFunctionSpace
from fealpy.fem import (BilinearForm, LinearForm,
                        ScalarDiffusionIntegrator, ScalarMassIntegrator, ScalarSourceIntegrator,
                        DirichletBC)
from fealpy.old.timeintegratoralg import UniformTimeLine
from fealpy.solver import gmres

from fealpy.volterra_1.integral_coeficient import make_T4_coef
from fealpy.volterra_1.modified_simpson_backward import ModifiedSimpsonBackward3Level

from pde_loader import load_pde

import build_save_file as bsf

# 临时添加打印代码，查看回溯结果
import pathlib
# 打印当前脚本的绝对路径
print(f"当前脚本路径：{pathlib.Path(__file__).resolve()}")
# 打印不同 parents_up 对应的回溯结果
for up in [0,1,2,3]:
    root = bsf.get_project_root(__file__, parents_up=up)
    print(f"parents_up={up} 对应的根目录：{root}")

# ============================================================
# 参数
# ============================================================

parser = argparse.ArgumentParser()
parser.add_argument("--nx", type=int, default=10)
parser.add_argument("--ny", type=int, default=10)
parser.add_argument("--p", type=int, default=1)
parser.add_argument("--mesh", type=str, default="auto", help="TriangleMesh|QuadrangleMesh|tri|quad|auto (default auto => QuadrangleMesh for backward)")
parser.add_argument(
    "--example",
    type=str,
    default="fealpy.model.volterra.exp0002_exact:ExactIsotropicViscoelastic2D_FirstOrder",
    help=(
        "Volterra example spec. Examples: 'exp0002_exact:ExactIsotropicViscoelastic2D_FirstOrder' "
        "or full 'fealpy.model.volterra.exp0002_exact:ExactIsotropicViscoelastic2D_FirstOrder'."
    ),
)
parser.add_argument("--T", type=float, default=10)
parser.add_argument("--nt", type=int, default=500)
parser.add_argument("--k_save", type=int, default=None, help="save step index k in [0, nt]. Default: nt")
parser.add_argument(
    "--exact",
    type=str,
    default="auto",
    choices=["auto", "yes", "no"],
    help="Whether to compute exact-solution based errors. auto: use pde.exact_solution if available; yes: force; no: skip.",
)
parser.add_argument("--force", action="store_true", help="Recompute even if output npz exists.")
args = parser.parse_args()

nx = int(args.nx)
ny = int(args.ny)
p = int(args.p)
T = float(args.T)
nt = int(args.nt)
mesh_opt = str(getattr(args, "mesh", "auto")).strip().lower()
if mesh_opt in {"", "auto"}:
    Mesh = QuadMesh
elif mesh_opt in {"tri", "triangle", "trianglemesh"}:
    Mesh = TriMesh
elif mesh_opt in {"quad", "quadrangle", "quadranglemesh"}:
    Mesh = QuadMesh
else:
    raise ValueError(f"Unknown --mesh={mesh_opt}. Use auto/tri/quad or TriangleMesh/QuadrangleMesh.")
k_save = bsf.resolve_k_save(nt, args.k_save)

# ============================================================
# PDE / mesh / RUN_NAME / output dirs
# ============================================================

pde = load_pde(args.example)
mesh = Mesh.from_box(box=pde.domain(), nx=nx, ny=ny)

PROJECT_ROOT = bsf.get_project_root(__file__, parents_up=1)
RUN_NAME = bsf.build_run_name(pde)
dirs = bsf.make_save_dirs(PROJECT_ROOT, RUN_NAME, scheme="backward", mesh_or_cls=mesh)
DATA_ROOT = dirs.data_dir
mesh_name = bsf.mesh_class_name(mesh)

# filenames with automatic mesh name + save tag
npz_path = bsf.make_npz_path(DATA_ROOT, RUN_NAME, mesh, nx, ny, p, T, nt, k_save)
vtu_path = bsf.make_vtu_path(DATA_ROOT, RUN_NAME, mesh, nx, ny, p, T, nt, k_save)

T_str = bsf.fmt_float_for_name(T)
save_suffix = bsf.save_tag(nt, k_save)

# ============================================================
# 运算与储存数据
# ============================================================
if (not getattr(args, "force", False)) and npz_path.exists():
    print(f"[Skip] Found existing npz: {npz_path}")
else:
    # ============================================================
    # 空间
    # ============================================================

    scalar_space = LagrangeFESpace(mesh, p=p)
    space = TensorFunctionSpace(scalar_space, shape=(-1, 2))

    # ============================================================
    # 时间剖分
    # ============================================================

    timeline = UniformTimeLine(0.0, T, nt)
    dt = timeline.dt
    t_save = k_save * dt

    # ============================================================
    # 左侧矩阵： (1/dt) M + K_A
    # ============================================================

    M_form = BilinearForm(space)
    M_form.add_integrator(ScalarMassIntegrator())
    M = M_form.assembly()

    A4 = pde.A4(0.0)
    A4_pre = make_T4_coef(GD=pde.GD, d=pde.d, T4_fun=A4, tlag=0.0)

    KA_form = BilinearForm(space)
    KA_form.add_integrator(ScalarDiffusionIntegrator(A4_pre))
    K_A = KA_form.assembly()

    L = (1.0 / dt) * M + K_A

    # ============================================================
    # 初始条件
    # ============================================================

    # 1. 仅需初始位移场 U0（一阶格式不依赖初始速度 V0，无需插值初始速度）
    uh0 = space.interpolate(pde.initial_displacement)
    U0 = uh0.array.copy()

    # 2. 历史记录列表仅初始化一个元素（当前时间步的前一步结果，一阶格式仅需追溯单步历史）
    # 取消 U1 的推导（U1 = U0 + dt * V0 是二阶格式的初始推进，一阶格式无需此步骤）
    Uh_hist = [U0] # 仅保存初始位移，后续时间步直接在该列表后追加当前步结果

    # ============================================================
    # 时间权重
    # ============================================================

    omega = ModifiedSimpsonBackward3Level(tau=dt, N=nt).time_weights_all()

    # ============================================================
    # 时间推进
    # ============================================================

    KB_cache = {}
    for k in range(1, nt + 1):
        t_n = k * dt

        # 右端：质量项 （一阶时间推进格式修改版）
        U_nm1 = Uh_hist[k - 1] # 一阶格式仅依赖前一步位移 U_{n-1}
        
        rhs = (1.0 / dt) * (M @ U_nm1)  # 匹配左侧矩阵 (1/dt)M，删除二阶格式残留项

        # 记忆项：R_B^(n) = sum_{m=0}^{n-1} omega_{n,m} K_B(t_n - t_m) U^m
        R_B_n = bm.zeros_like(U0)
        for m in range(0, k):
            w_nm = float(omega[k, m])
            if w_nm == 0.0:
                continue

            lag = k - m  # integer lag
            if lag not in KB_cache:
                tlag = lag * dt
                B4_t = pde.B4(tlag)
                B4_pre = make_T4_coef(GD=pde.GD, d=pde.d, T4_fun=B4_t, tlag=tlag)
                KB_form = BilinearForm(space)
                KB_form.add_integrator(ScalarDiffusionIntegrator(B4_pre))
                KB_cache[lag] = KB_form.assembly()

            K_B = KB_cache[lag]
            R_B_n += w_nm * (K_B @ Uh_hist[m])

        rhs += R_B_n

        # 载荷项
        def source_tn(x):
            return pde.source(x, t_n)
        source_tn.coordtype = "cartesian"

        lform = LinearForm(space)
        lform.add_integrator(ScalarSourceIntegrator(source=source_tn))
        rhs += lform.assembly()

        # Dirichlet 边界
        def gd_tn(x):
            return pde.dirichlet(x, t_n)
        gd_tn.coordtype = "cartesian"

        A = L.copy()
        b = rhs.copy()
        A, b = DirichletBC(space, gd=gd_tn).apply(A, b)

        # 求解线性系统
        U_n, info = gmres(A, b)
        Uh_hist.append(U_n)

    # ============================================================
    # 取保存时刻的数值解
    # ============================================================

    U_save = Uh_hist[k_save]
    uh = space.function()
    uh.array[:] = U_save
    # ============================================================
    # Exact-solution error (optional)
    # ============================================================

    exact_mode = str(getattr(args, "exact", "auto")).strip().lower()
    want_exact = (exact_mode != "no")
    has_exact_attr = hasattr(pde, "exact_solution")

    exact_ok = False
    L2_error = float("nan")
    cell_L2_error = None

    if want_exact and (exact_mode == "yes" or has_exact_attr):
        try:
            def exact_ts(x):
                return pde.exact_solution(x, t_save)
            exact_ts.coordtype = "cartesian"

            def uh_bcs(bcs):
                return uh.value(bcs)
            uh_bcs.coordtype = "barycentric"

            # L2 error at t_save
            L2_error = mesh.error(exact_ts, uh_bcs, q=5, power=2, celltype=False)
            cell_L2_error = mesh.error(exact_ts, uh_bcs, q=5, power=2, celltype=True)
            cell_L2_error = bm.to_numpy(cell_L2_error)
            exact_ok = True
        except Exception as e:
            exact_ok = False
            print(f"[WARN] Exact-solution error computation failed: {type(e).__name__}: {e}")
    else:
        if exact_mode == "yes" and (not has_exact_attr):
            print("[WARN] --exact yes but pde has no exact_solution; skip error.")

    # ============================================================
    # 保存 npz：用于 Plot.py / Convergence.py
    # ============================================================

    node = mesh.entity("node")
    cell = mesh.entity("cell")
    edge = mesh.entity("edge")

    U_vec = bm.to_numpy(U_save)
    NN = mesh.number_of_nodes()
    U_node = U_vec[:2 * NN].reshape(NN, 2)

    celltype = bsf.infer_vtk_celltype(node, cell)
    celltype = bm.to_numpy(celltype)

    has_exact = bool(want_exact and has_exact_attr)

    np.savez(
        npz_path,
        # identifiers
        run_name=np.array(RUN_NAME),
        scheme=np.array("backward"),
        mesh_name=np.array(mesh_name),
        save_suffix=np.array(save_suffix),
        celltype=celltype,
        exact_mode=np.array(exact_mode),
        has_exact=np.array(has_exact, dtype=bool),
        exact_ok=np.array(exact_ok, dtype=bool),


        # pde tags (optional but useful)
        example_spec=np.array(str(args.example)),
        example_module=np.array(pde.__class__.__module__),
        example_class=np.array(type(pde).__name__),
        example_name=np.array(type(pde).__name__),
        exp_tag=np.array(bsf.get_exp_tag(pde)),
        pkg_tag=np.array(bsf.get_pkg_tag(pde)),

        # params
        box=np.array(pde.domain(), dtype=float),
        nx=np.array(nx, dtype=int),
        ny=np.array(ny, dtype=int),
        p=np.array(p, dtype=int),
        T=np.array(T, dtype=float),
        nt=np.array(nt, dtype=int),
        dt=np.array(dt, dtype=float),
        k_save=np.array(k_save, dtype=int),
        t_save=np.array(t_save, dtype=float),

        # mesh topology
        node=np.array(node, dtype=float),
        cell=np.array(cell, dtype=int),
        edge=np.array(edge, dtype=int),

        # data
        U_node=np.array(U_node, dtype=float),
        L2_error=np.array(float(L2_error), dtype=float),
        cell_L2_error=np.array(cell_L2_error if cell_L2_error is not None else np.full(mesh.number_of_cells(), np.nan), dtype=float),
    )

    print(
        f"[Error] L2 error at saved time: {float(L2_error):.6e} "
        f"(k={k_save}of{nt}, t={t_save:.6g}, nx={nx}, ny={ny}, p={p}, T={T_str}, nt={nt})"
    )
    print(f"[NPZ] Saved npz: {npz_path}")

    # ============================================================
    # 导出 VTK：只导出保存时刻的数据
    # ============================================================

    # umag = bm.sqrt((U_node**2).sum(axis=1))

    # if p == 1:
    #     mesh.nodedata["u"] = U_node
    #     mesh.nodedata["u1"] = U_node[:, 0]
    #     mesh.nodedata["u2"] = U_node[:, 1]
    #     mesh.nodedata["|u|"] = umag

    # qf_cell = mesh.quadrature_formula(2, "cell")
    # bcs2, ws2 = qf_cell.get_quadrature_points_and_weights()
    # u_cq = uh.value(bcs2)  # (NC, Q, 2)
    # w = ws2 / bm.sum(ws2)
    # u_cell = bm.einsum("q, cqk -> ck", w, u_cq)
    # u_cell_np = bm.to_numpy(u_cell)

    # mesh.celldata["u_cell"] = u_cell_np
    # mesh.celldata["|u|_cell"] = bm.sqrt((u_cell_np**2).sum(axis=1))
    # mesh.celldata["cell_L2err"] = cell_L2_error

    # mesh.to_vtk(str(vtu_path))
    # print(f"[VTK] Saved vtu: {vtu_path}")
