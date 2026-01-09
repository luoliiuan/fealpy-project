# main.py
import numpy as np
from fealpy.model.poisson.exp0004 import Exp0004
from fealpy.mesher.lshape_mesher import LshapeMesher
from fealpy.mesh import TriangleMesh

# 导入自定义模块
import config
import utils
import visualization

# main.py 开头（import 之后）
import utils

# 调试：打印utils模块路径，确认导入的是正确的文件
print("utils模块路径：", utils.__file__)
# 调试：列出utils模块中的所有函数，确认solve_poisson存在
print("utils模块中的函数：", [func for func in dir(utils) if callable(getattr(utils, func))])

def main():
    # ===== 1. 初始化PDE和L形网格 =====
    pde = Exp0004()
    mesher = LshapeMesher()
    
    # 生成L形网格
    mesh = mesher.init_mesh(
        big_box=config.BIG_BOX,
        small_box=config.SMALL_BOX,
        nx=config.NX, ny=config.NY
    )
    
    # 打印网格信息
    NN = mesh.number_of_nodes()
    NE = mesh.number_of_edges()
    NC = mesh.number_of_cells()
    print(f"\n😉[L-shape Mesh (Official)] NN={NN}, NE={NE}, NC={NC}")

    # ===== 2. 求解Poisson方程 =====
    space, uh = utils.solve_poisson(
        mesh=mesh,
        pde=pde,
        p=config.P,
        q=config.Q,
        threshold_func=utils.lshape_dirichlet_threshold
    )
    
    # 打印解的信息
    print("\n😉The information about $u_h$:", uh)
    print("uh的数值数组形状：", uh.shape)
    print("uh初始值：", uh.array)
    print("自由度总数：", space.number_of_global_dofs())

    # ===== 3. 调试信息（可选）=====
    qf = mesh.quadrature_formula(config.Q, etype='cell')
    bcs, ws = qf.get_quadrature_points_and_weights()
    NC = mesh.number_of_cells()
    index = np.arange(NC, dtype=mesh.itype)
    
    # 基函数信息
    phi = space.basis(bcs, index=index)
    gphi = space.grad_basis(bcs, index=index, variable='x')
    print("\n 😉phi.shape =", phi.shape)
    print("\n 😉gphi.shape =", gphi.shape)
    
    # cell 0 基函数值
    phi_cell0 = phi[0]
    print("\n 😉Basis on cell 0 at all quad points (Q, I):")
    print(np.asarray(phi_cell0)[:2])
    
    # 源项值
    ps = mesh.bc_to_point(bcs, index=index)
    fval = pde.source(ps)
    print("\n😉f(ps) shape =", fval.shape)
    print("\n😉 f on cell 0 at all quad points (Q,):", np.asarray(fval[0]))

    # ===== 4. 整理求解结果 =====
    gdof = space.number_of_global_dofs()
    U = np.asarray(uh).reshape(gdof)
    print(f"\n[DOF] 标量自由度数 gdof={gdof}")
    print(f"数值解前5个值：\n{U[:5]}")

    # ===== 5. 误差计算 =====
    l2_error, h1_semi_error = utils.calculate_errors(mesh, uh, pde, config.Q)
    print(f"\n[Info] L2 error ≈ {l2_error:.6e}")
    print(f"[Info] H1 semi-norm error ≈ {h1_semi_error:.6e}")

    # ===== 6. 可视化 =====
    if config.SHOW_MESH_WITH_IDS:
        visualization.plot_mesh_with_ids(mesh, config.NX, config.NY, config.P)
    
    if config.SHOW_SCALAR_CONTOUR:
        visualization.plot_scalar_contour(mesh, U, config.NX, config.NY, config.P)
    
    if config.SHOW_SCALAR_FILL:
        visualization.plot_scalar_fill(mesh, U, config.NX, config.NY, config.P)
    
    if config.SHOW_GRADIENT_QUIVER:
        visualization.plot_gradient_quiver(mesh, uh, config.NX, config.NY, config.P)
    
    if config.EXPORT_VTU:
        visualization.export_vtu(mesh, uh, U, config.NX, config.NY, config.P)

    # ===== 7. 收敛性分析 =====
    print("\n📊 Accuracy Table (Scalar Poisson, L2 norm)")
    print("-" * 70)
    print(f"{'nx':>4} {'ny':>4} {'DOF':>8} {'h':>10} {'L2 error':>15} {'rate':>8}")
    print("-" * 70)

    errors = []
    hs = []
    dofs = []

    for nx_i in config.NX_LIST:
        ny_i = nx_i
        # 生成网格
        mesh_i = TriangleMesh.from_box(box=config.BIG_BOX, nx=nx_i, ny=ny_i)
        # 求解
        space_i, uh_i = utils.solve_poisson(
            mesh=mesh_i,
            pde=pde,
            p=config.P,
            q=config.Q,
            threshold_func=utils.lshape_dirichlet_threshold
        )
        # 计算误差
        l2_i, _ = utils.calculate_errors(mesh_i, uh_i, pde, config.Q)
        # 存储数据
        h_i = 2.0 / nx_i
        dof_i = space_i.number_of_global_dofs()
        hs.append(h_i)
        errors.append(l2_i)
        dofs.append(dof_i)

    # 打印收敛性表格
    for i in range(len(config.NX_LIST)):
        if i == 0:
            rate = "---"
        else:
            rate = np.log(errors[i-1] / errors[i]) / np.log(hs[i-1] / hs[i])
            rate = f"{rate:.4f}"
        
        print(f"{config.NX_LIST[i]:4d} {config.NX_LIST[i]:4d} "
              f"{dofs[i]:8d} {hs[i]:10.4f} "
              f"{errors[i]:15.6e} {rate:>8}")

    print("-" * 70)
    print("\n✅ 所有计算和绘图完成！")

if __name__ == "__main__":
    main()