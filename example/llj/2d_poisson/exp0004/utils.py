# utils.py
import numpy as np
from fealpy.backend import backend_manager as bm
from fealpy.functional import integral

def lshape_dirichlet_threshold(points):
    """L形域Dirichlet边界判断函数"""
    x, y = points[..., 0], points[..., 1]
    atol = 1e-12  # 绝对误差容限
    on_boundary = (
        (bm.abs(x - 1.) < atol) | (bm.abs(x + 1.) < atol) |
        (bm.abs(y - 1.) < atol) | (bm.abs(y + 1.) < atol) |
        ((bm.abs(x - 0.) < atol) & (y < 0)) |
        ((bm.abs(y - 0.) < atol) & (x > 0))
    )
    return on_boundary

def calculate_errors(mesh, uh, pde, q):
    """计算L2误差和H1半范数误差"""
    qf = mesh.quadrature_formula(q, 'cell')
    bcs, ws = qf.get_quadrature_points_and_weights()
    x = mesh.bc_to_point(bcs)
    
    # L2误差
    ue = pde.solution(x)
    uhv = uh.value(bcs)
    diff2 = (uhv - ue)**2
    cm = mesh.entity_measure('cell')
    l2 = bm.sqrt(integral(diff2, ws, cm))
    
    # H1半范数误差
    grad_ue = pde.gradient(x)
    grad_uhv = uh.grad_value(bcs)
    grad_diff2 = bm.sum((grad_uhv - grad_ue)**2, axis=-1)
    h1_semi = bm.sqrt(integral(grad_diff2, ws, cm))
    
    return float(l2), float(h1_semi)

def solve_poisson(mesh, pde, p, q, threshold_func):
    """封装Poisson方程装配与求解逻辑"""
    from fealpy.functionspace import LagrangeFESpace
    from fealpy.fem import BilinearForm, LinearForm, DirichletBC, ScalarDiffusionIntegrator, ScalarSourceIntegrator
    from fealpy.solver import cg
    
    # 函数空间
    space = LagrangeFESpace(mesh, p=p)
    uh = space.function()
    
    # 装配矩阵和向量
    aform = BilinearForm(space)
    aform.add_integrator(ScalarDiffusionIntegrator(q=q))
    A = aform.assembly()
    
    lform = LinearForm(space)
    lform.add_integrator(ScalarSourceIntegrator(source=pde.source, q=q))
    F = lform.assembly()
    
    # 应用Dirichlet边界
    dbc = DirichletBC(
        space=space,
        gd=pde.dirichlet,
        threshold=threshold_func,
        method='interp'
    )
    A, F = dbc.apply(A, F)
    uh[:] = cg(A, F)
    
    return space, uh