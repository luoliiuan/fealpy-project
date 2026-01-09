# -*- coding: utf-8 -*-
"""
ExactIsotropicViscoelastic2D (Central-type scheme)
2D isotropic viscoelastic Volterra problem (exact solution available).

This script is responsible for:
  1) solving the problem with a central-type time discretization,
  2) saving one snapshot (k_save) into an .npz file,
  3) exporting one .vtu file for ParaView.

Outputs are saved to:
  fealpy_develop/results/central/{RUN_NAME}/data/
"""
import argparse
import numpy as np

from fealpy.backend import backend_manager as bm
from fealpy.mesh import TriangleMesh as TriMesh, QuadrangleMesh as QuadMesh
from fealpy.functionspace import LagrangeFESpace, TensorFunctionSpace
from fealpy.fem import (
    BilinearForm, LinearForm,
    ScalarDiffusionIntegrator, ScalarMassIntegrator, ScalarSourceIntegrator,
    DirichletBC
)
from fealpy.old.timeintegratoralg import UniformTimeLine
from fealpy.solver import gmres

from fealpy.volterra_1.integral_coeficient import make_T4_coef
from fealpy.volterra_1.modified_simpson_BDF2 import ModifiedSimpsonBackward2Level

from pde_loader import load_pde

import build_save_file as bsf

# ============================================================
# 参数
# ============================================================

parser = argparse.ArgumentParser()
parser.add_argument("--nx", type=int, default=10)
parser.add_argument("--ny", type=int, default=10)
parser.add_argument("--p", type=int, default=1)
parser.add_argument("--mesh", type=str, default="auto", help="TriangleMesh|QuadrangleMesh|tri|quad|auto (default auto => QuadrangleMesh for BDF2)")
parser.add_argument(
    "--example",
    type=str,
    default="fealpy.model.volterra_2.exp0002_exact:ExactIsotropicViscoelastic2D",
    help=(
        "Volterra example spec. Examples: 'exp0002_exact:ExactIsotropicViscoelastic2D' "
        "or full 'fealpy.model.volterra_2.exp0002_exact:ExactIsotropicViscoelastic2D'."
    ),
)
parser.add_argument("--T", type=float, default=10.0)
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
    Mesh = TriMesh
elif mesh_opt in {"tri", "triangle", "trianglemesh"}:
    Mesh = TriMesh
elif mesh_opt in {"quad", "quadrangle", "quadranglemesh"}:
    Mesh = QuadMesh
else:
    raise ValueError(f"Unknown --mesh={mesh_opt}. Use auto/tri/quad or TriangleMesh/QuadrangleMesh.")

# k_save=None -> k_save=nt
k_save = bsf.resolve_k_save(nt, args.k_save)

# ============================================================
# PDE / RUN_NAME / output dirs & filenames
# ============================================================

pde = load_pde(args.example)
mesh = Mesh.from_box(box=pde.domain(), nx=nx, ny=ny)

PROJECT_ROOT = bsf.get_project_root(__file__, parents_up=1)
RUN_NAME = bsf.build_run_name(pde)
dirs = bsf.make_save_dirs(PROJECT_ROOT, RUN_NAME, scheme="bdf2", mesh_or_cls=mesh)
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
    # FE space
    # ===========================================================
    
    scalar_space = LagrangeFESpace(mesh, p=p)
    space = TensorFunctionSpace(scalar_space, shape=(-1, 2))

    # ============================================================
    # Time line
    # ============================================================

    timeline = UniformTimeLine(0.0, T, nt)
    dt = float(timeline.dt)
    t_save = k_save * dt

    # ============================================================
    # Assemble matrices: Mass M and stiffness K_A (BDF2 格式适配)
    #
    # Central-type scheme (solving for U^{n+1} at each step):
    #   ((3/2dt) M +  K_A) U^{n} = RHS(t_n, U^{n-1}, U^{n-2}, history)
    # 注：左侧矩阵适配 ModifiedSimpsonBackward2Level 两阶向后权重，保持二阶精度
    # ============================================================

    M_form = BilinearForm(space)
    M_form.add_integrator(ScalarMassIntegrator())
    M = M_form.assembly()

    A4 = pde.A4(0.0)
    A4_pre = make_T4_coef(GD=pde.GD, d=pde.d, T4_fun=A4, tlag=0.0)

    KA_form = BilinearForm(space)
    KA_form.add_integrator(ScalarDiffusionIntegrator(A4_pre))
    K_A = KA_form.assembly()

    L = (3.0 / 2.0*dt) * M +  K_A

    # ============================================================
    # Initial conditions （BDF2需前两步初始值，保留原逻辑）S
    #
    # We keep both U^0 and U^1. 
    #   U_h^1 = a_h + dt * b_h + (dt^2/2) * (∂_t^2 u)_h(·,0).
    # ============================================================
    
    uh0 = space.interpolate(pde.initial_displacement)
    U0 = uh0.array.copy()

    uhv0 = space.interpolate(pde.initial_velocity)
    V0 = uhv0.array.copy()

    acc0 = space.interpolate(pde.initial_accelerate)
    Acc0 = acc0.array.copy()

    U1 = U0 + dt * V0 + 0.5 * (dt ** 2) * Acc0
    Uh_hist = [U0, U1]  # Uh_hist[k] stores U^k

    # ============================================================
    # Time weights for for BDF2 (适配 ModifiedSimpsonBackward2Level 两阶权重)
    # ============================================================

    # 替换为两阶向后权重类，保持tau和nt参数不变，可选指定atol
    omega = ModifiedSimpsonBackward2Level(tau=dt, N=nt, atol=1.0e-12)
    

    # ============================================================
    # Time marching:
    # for n = 1,2,...,nt-1 solve for U^n (依赖U^{n-1}, U^{n-2}).
    #
    # Dirichlet boundary is enforced at time t_{n+1}, since U^{n+1} is unknown.
    # ============================================================

    KB_cache = {}  # 缓存整数lag，适配两阶向后权重的整数时间滞后量
    # BDF2需从n=2开始（依赖前两步U1, U0），循环终止为nt
    for n in range(2, nt + 1):
        t_n = n * dt # 当前步时间
        t_nm1 = (n - 1) * dt  # 前一步时间，适配两阶权重的区间拆分

        # 提取前两步历史值（匹配图片版BDF2：3U^n - 4U^{n-1} + U^{n-2}）
        U_nm1 = Uh_hist[ - 1]  # U^{n-1}
        U_nm2 = Uh_hist[ - 2]  # U^{n-2}

        # ============================================================
        # 右端项：匹配BDF2格式（图片版），重构质量项
        # 对应BDF2一阶导数离散：(3/(2dt))U^n = (4/(2dt))U^{n-1} - (1/(2dt))U^{n-2}
        # 因此质量项右端为：(4/(2dt))M@U^{n-1} - (1/(2dt))M@U^{n-2}
        # ============================================================
        rhs = (4.0 / (2.0 * dt)) * (M @ U_nm1) - (1.0 / (2.0 * dt)) * (M @ U_nm2)

        # ============================================================
        # 记忆项：适配 ModifiedSimpsonBackward2Level 两阶权重
        # R_B^(n) = sum_{m=0}^{n-1} omega_{n,m} K_B(t_n - t_m) U^m
        # 关键：omega[n, m]已自动完成非均匀→均匀网格映射，直接使用即可
        # ============================================================

        
        R_B_n = bm.zeros_like(U0)

        # —— 每个时间层 n 单独取权重（关键）——
        w = omega.time_weights(n)
        for m in range(0, n): # 仅遍历历史步m < n（omega[n, m]下三角非零）
             w_nm = float(w[m])
        if w_nm == 0.0:
            continue # 跳过零权重，提升计算效率

            # 两阶向后权重为整数时间滞后量（lag = n - m），无半整数逻辑
        lag = n - m
        if lag <= 0:
                continue

            # 缓存K_B矩阵（整数lag，复用已组装矩阵，避免重复计算）
        if lag not in KB_cache:
                tlag = lag * dt  # 时间滞后量 = 滞后步数 * 基础时间步
                B4_t = pde.B4(tlag)  # 获取粘弹性本构关系在tlag处的系数
                B4_pre = make_T4_coef(GD=pde.GD, d=pde.d, T4_fun=B4_t, tlag=tlag)
                KB_form = BilinearForm(space)
                KB_form.add_integrator(ScalarDiffusionIntegrator(B4_pre))
                KB_cache[lag] = KB_form.assembly()

                K_B = KB_cache[lag]
            # 直接使用均匀网格历史步U^m，权重omega[n, m]已适配非均匀积分
                R_B_n += w_nm * (K_B @ Uh_hist[m])
        
            # ============================================================
            # Recent history correction (必须补！)
            # Level 1 / Level 2: left rectangle + trapezoid
            # ============================================================

        if n >= 1:
            # 左矩形：[t_{n-1}, t_n]
             R_B_n += dt * (K_B @ Uh_hist[n-1])

        if n >= 2:
            # 梯形：补偿 [t_{n-2}, t_{n-1}]
             R_B_n += 0.5 * dt * (K_B @ Uh_hist[n-2])


        rhs += R_B_n

        # ============================================================
        # 载荷项：当前步t_n（适配两阶权重的积分区间，保持BDF2格式一致性）
        # ============================================================
        def source_tn(x):
            return pde.source(x, t_n)
        source_tn.coordtype = "cartesian"

        lform = LinearForm(space)
        lform.add_integrator(ScalarSourceIntegrator(source=source_tn))
        rhs += lform.assembly()

        # ============================================================
        # Dirichlet边界条件：当前步t_n（BDF2当前步为U^n，适配两阶权重逻辑）
        # ============================================================
        def gd_tn(x):
            return pde.dirichlet(x, t_n)
        gd_tn.coordtype = "cartesian"

        A = L.copy()
        b = rhs.copy()
        A, b = DirichletBC(space, gd=gd_tn).apply(A, b)

    # ============================================================
    # 求解线性系统，得到BDF2格式的当前步U^n（适配两阶权重的结果）
    # ============================================================
        U_n, info = gmres(A, b)
        Uh_hist.append(U_n)

    # ============================================================
    # Extract solution at save time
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
            L2_error = mesh.error(exact_ts, uh_bcs, q=10, power=2, celltype=False)
            cell_L2_error = mesh.error(exact_ts, uh_bcs, q=10, power=2, celltype=True)
            cell_L2_error = bm.to_numpy(cell_L2_error)
            exact_ok = True
        except Exception as e:
            exact_ok = False
            print(f"[WARN] Exact-solution error computation failed: {type(e).__name__}: {e}")
    else:
        if exact_mode == "yes" and (not has_exact_attr):
            print("[WARN] --exact yes but pde has no exact_solution; skip error.")

# ============================================================
    # Save .npz for Plot.py / Convergence.py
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
        scheme=np.array("bdf2"),
        mesh_name=np.array(mesh_name),
        save_suffix=np.array(save_suffix),
        celltype=celltype,
        exact_mode=np.array(exact_mode),
        has_exact=np.array(has_exact, dtype=bool),
        exact_ok=np.array(exact_ok, dtype=bool),

        # 新增：记录两阶权重的关键参数，便于后续分析
        weight_m=np.array(omega.m, dtype=int),  # 缩放参数m
        weight_tau=np.array(omega.tau, dtype=float),  # 基础时间步tau1
        weight_atol=np.array(omega.atol, dtype=float),  # 映射容差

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

    if exact_ok:
        print(
            f"[ERROR] L2 error at saved time (BDF2 + ModifiedSimpsonBackward2Level): {float(L2_error):.6e} "
            f"(k={k_save}of{nt}, t={t_save:.6g}, nx={nx}, ny={ny}, p={p}, T={T_str}, nt={nt}, weight_m={omega.m})"
        )
    else:
        print(
            f"[INFO] Exact error skipped/failed (BDF2 + ModifiedSimpsonBackward2Level, exact_mode={exact_mode}, has_exact_attr={has_exact_attr}). "
            f"Saved snapshot only: (k={k_save}of{nt}, t={t_save:.6g}, nx={nx}, ny={ny}, p={p}, T={T_str}, nt={nt}, weight_m={omega.m})"
        )
    print(f"[NPZ] Saved npz: {npz_path}")

    # ============================================================
    # Export VTK (only the saved snapshot)
    # ============================================================

    # umag = np.sqrt((U_node**2).sum(axis=1))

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
    # mesh.celldata["|u|_cell"] = np.sqrt((u_cell_np**2).sum(axis=1))
    # mesh.celldata["cell_L2err"] = cell_L2_error

    # mesh.to_vtk(str(vtu_path))
    # print(f"[VTK] Saved vtu: {vtu_path}")
