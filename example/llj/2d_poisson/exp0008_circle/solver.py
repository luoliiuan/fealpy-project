# solver.py
import numpy as np
from fealpy.backend import backend_manager as bm
from fealpy.functionspace import LagrangeFESpace, TensorFunctionSpace
from fealpy.fem import BilinearForm, LinearForm, DirichletBC, ScalarDiffusionIntegrator, ScalarSourceIntegrator
from fealpy.solver import cg
from fealpy.functional import integral

def init_pde_and_mesh(exp_class, h, radius):
    """初始化PDE和圆域网格"""
    pde = exp_class(h=h, radius=radius)
    mesh = pde.init_mesh('tri')
    print(f"\n😉[Circle Mesh] NN={mesh.number_of_nodes()}, NE={mesh.number_of_edges()}, NC={mesh.number_of_cells()}")
    return pde, mesh

def init_function_space(mesh, p_order):
    """初始化矢量有限元空间"""
    scalar_space = LagrangeFESpace(mesh, p=p_order)
    space = TensorFunctionSpace(scalar_space, shape=(-1, 2))
    uh = space.function()
    
    # 打印空间信息
    print("\n😉The information about $u_h$:", uh)
    print("uh的展平数值：", uh.array)
    U = uh.array.reshape(-1, 2)
    print("节点数×分量数：", U.shape)
    print("每个节点的初始值（全0）：\n", U)
    
    return scalar_space, space, uh

def assemble_system(space, pde, q_order):
    """装配刚度矩阵和右端向量"""
    # 装配刚度矩阵A
    aform = BilinearForm(space)
    aform.add_integrator(ScalarDiffusionIntegrator(q=q_order))
    A = aform.assembly()
    print("\n 😉Matrix A shape:", A.shape)
    
    # 装配右端向量F
    lform = LinearForm(space)
    lform.add_integrator(ScalarSourceIntegrator(source=pde.source, q=q_order))
    F = lform.assembly()
    print("\n Matrix F shape:", F.shape)
    
    # 调试信息（可选）
    print_debug_info(mesh=space.mesh, space=space, pde=pde, q_order=q_order)
    
    return A, F

def print_debug_info(mesh, space, pde, q_order):
    """打印调试信息（可选）"""
    # 1. 准备求积点
    qf = mesh.quadrature_formula(q_order, etype='cell')
    bcs, ws = qf.get_quadrature_points_and_weights()
    NC = mesh.number_of_cells()
    index = np.arange(NC, dtype=mesh.itype)
    
    # 2. 打印基函数信息
    phi = space.basis(bcs, index=index)
    gphi = space.grad_basis(bcs, index=index, variable='x')
    print("\n 😉phi.shape =", phi.shape)
    print("\n 😉gphi.shape =", gphi.shape)
    
    # 3. 打印cell 0基函数值
    phi_cell0 = phi[0]
    print("\n 😉Basis on cell 0 at all quad points (Q, I, 2):")
    print(bm.to_numpy(phi_cell0)[:2])
    
    # 4. 打印源项值
    ps = mesh.bc_to_point(bcs, index=index)
    fval = pde.source(ps)
    print("\n😉f(ps) shape =", fval.shape)
    print("\n😉 f on cell 0 at all quad points (Q, 2):", bm.to_numpy(fval[0]))
    
    # 5. 打印局部右端向量
    lform = LinearForm(space)
    lform.add_integrator(ScalarSourceIntegrator(source=pde.source, q=q_order))
    for local_rhs, e2dofs_tuple in lform.assembly_local_iterative():
        print("\n===============cell 0 的信息===============")
        print("\n😉 local_rhs shape:", local_rhs.shape)
        print("\n😉 cell_to_dof shape:", e2dofs_tuple[0].shape)
        print("\n😉=== cell 0 local RHS (before global assembly) ===")
        print(bm.to_numpy(local_rhs[0]))
        cell0_gdofs = e2dofs_tuple[0][0]
        print("\n😉=== cell 0 global dof indices ===")
        print(bm.to_numpy(cell0_gdofs))
        break

def solve_pde(space, uh, A, F, pde):
    """应用边界条件并求解"""
    # 应用Dirichlet边界条件（圆域）
    A, F = DirichletBC(space, gd=pde.dirichlet, threshold=pde.is_dirichlet_boundary).apply(A, F)
    uh[:] = cg(A, F)
    print("\n😉uh shape =", uh.shape)
    
    # 整理结果
    sgdof = space.scalar_space.number_of_global_dofs()
    U = bm.reshape(uh, (sgdof, space.dof_numel))
    U_np = np.asarray(U)
    
    print(f"\n[DOF] 标量自由度数 sgdof={sgdof}")
    print(f"第一分量前5个值：\n{U_np[:5, 0]}")
    print(f"第二分量前5个值：\n{U_np[:5, 1]}")
    
    return U_np

def calculate_l2_error(mesh, uh, pde, q_order):
    """计算L2误差"""
    qf = mesh.quadrature_formula(q_order, 'cell')
    bcs, ws = qf.get_quadrature_points_and_weights()
    x = mesh.bc_to_point(bcs)
    ue = pde.solution(x)
    uhv = uh.value(bcs)
    
    diff2 = bm.sum((uhv - ue)**2, axis=-1)
    cm = mesh.entity_measure('cell')
    l2 = bm.sqrt(integral(diff2, ws, cm))
    print(f"\n[Info] L2 error ≈ {float(l2):.6e}")
    
    return float(l2)