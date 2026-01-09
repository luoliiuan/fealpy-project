# convergence.py
import numpy as np
from fealpy.backend import backend_manager as bm
from fealpy.functionspace import LagrangeFESpace, TensorFunctionSpace
from fealpy.fem import BilinearForm, LinearForm, DirichletBC, ScalarDiffusionIntegrator, ScalarSourceIntegrator
from fealpy.solver import cg
from fealpy.functional import integral

def run_convergence_analysis(exp_class, config):
    """运行收敛性分析"""
    h_list = config['h_list']
    p_order = config['p_order']
    q_order = config['q_order']
    radius = config['radius']
    
    errors = []
    hs = []
    dofs = []
    
    print("\n📊 Accuracy Table (Vector Poisson, Circle Domain, L2 norm)")
    print("-" * 80)
    print(f"{'h':>10} {'DOF':>10} {'L2 error':>18} {'rate':>10}")
    print("-" * 80)
    
    for h_i in h_list:
        # 初始化PDE和网格
        pde_i = exp_class(h=h_i, radius=radius)
        mesh_i = pde_i.init_mesh('tri')
        
        # 初始化空间
        scalar_space_i = LagrangeFESpace(mesh_i, p=p_order)
        space_i = TensorFunctionSpace(scalar_space_i, shape=(-1, 2))
        uh_i = space_i.function()
        
        # 装配
        aform_i = BilinearForm(space_i)
        aform_i.add_integrator(ScalarDiffusionIntegrator(q=q_order))
        A_i = aform_i.assembly()
        
        lform_i = LinearForm(space_i)
        lform_i.add_integrator(ScalarSourceIntegrator(source=pde_i.source, q=q_order))
        F_i = lform_i.assembly()
        
        # 边界条件+求解
        A_i, F_i = DirichletBC(space_i, gd=pde_i.dirichlet, threshold=pde_i.is_dirichlet_boundary).apply(A_i, F_i)
        uh_i[:] = cg(A_i, F_i)
        
        # 计算L2误差
        qf_i = mesh_i.quadrature_formula(q_order, 'cell')
        bcs_i, ws_i = qf_i.get_quadrature_points_and_weights()
        x_i = mesh_i.bc_to_point(bcs_i)
        ue_i = pde_i.solution(x_i)
        uhv_i = uh_i.value(bcs_i)
        
        diff2_i = bm.sum((uhv_i - ue_i)**2, axis=-1)
        cm_i = mesh_i.entity_measure('cell')
        l2_i = bm.sqrt(integral(diff2_i, ws_i, cm_i))
        
        # 存储结果
        dof_i = space_i.number_of_global_dofs()
        hs.append(h_i)
        errors.append(float(l2_i))
        dofs.append(dof_i)
    
    # 打印收敛性表格
    for i in range(len(h_list)):
        if i == 0:
            rate = "---"
        else:
            rate = np.log(errors[i-1] / errors[i]) / np.log(hs[i-1] / hs[i])
            rate = f"{rate:.4f}"
        
        print(f"{hs[i]:10.4f} {dofs[i]:10d} "
              f"{errors[i]:18.6e} {rate:>10}")
    
    print("-" * 80)
    print("✅ Accuracy table finished\n")
    
    return hs, errors, dofs