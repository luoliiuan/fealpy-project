import os
import sys

# 1. 强制设置工作目录为 main.py 所在目录
main_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(main_dir)

# 2. 强制添加 fealpy 根目录到 sys.path（替换为你的实际路径）
FEALPY_ROOT = "/home/llj/projects/fealpy_src"
sys.path.insert(0, os.path.abspath(FEALPY_ROOT))

# 3. 验证环境（可选，调试用）
print("=== 运行环境验证 ===")
print(f"工作目录: {os.getcwd()}")
print(f"Python 解释器: {sys.executable}")
print(f"fealpy 路径: {FEALPY_ROOT}")
print(f"sys.path 前3项: {sys.path[:3]}")


import numpy as np
import matplotlib.pyplot as plt

from fealpy.backend import backend_manager as bm
from fealpy.mesh import TriangleMesh
from fealpy.functionspace import LagrangeFESpace, TensorFunctionSpace
from fealpy.fem import (
    BilinearForm, LinearForm,
    DirichletBC,
    ScalarDiffusionIntegrator,
    ScalarSourceIntegrator
)
from fealpy.solver import cg
from fealpy.functional import integral
# 替换为你的实际导入路径（确保Exp0013能正常导入）
from llj.poisson_cases import Exp0013  
# 统一导入 HalfEdgeMesh2d（避免类名不一致）
from fealpy.mesh import HalfEdgeMesh2d  


# =====================================================
# 新增：手动计算单元重心（替代未实现的 entity_barycenter）
# =====================================================
def compute_cell_barycenter(mesh):
    """
    手动计算三角形网格的单元重心
    Args:
        mesh: HalfEdgeMesh2d/TriangleMesh 对象
    Returns:
        bc: (NC, 2) 数组，单元重心坐标
    """
    node = mesh.entity('node')       # 节点坐标 (NN, 2)
    cell = mesh.entity('cell')       # 单元-节点索引 (NC, 3)
    # 三角形单元重心 = 三个顶点坐标的平均值
    bc = np.mean(node[cell], axis=1) 
    return bc

# =====================================================
# 参数设置
# =====================================================
bm.set_backend('numpy')

nx, ny = 8, 8
p = 1
q = 2

SHOW_MESH = True
SHOW_SOLUTION = True


# =====================================================
# PDE 初始化（L形区域）
# =====================================================
print("初始化L形区域PDE模型...")
pde = Exp0013()


# =====================================================
# 网格生成：Triangle → 裁剪 → HalfEdgeMesh2d（核心修复）
# =====================================================
# 1. 先生成外包络盒的三角网格
print("正在生成初始矩形网格...")
tri = TriangleMesh.from_box(
    box=pde.domain(),  # L形外包络盒 [0,1]×[0,1]
    nx=nx,
    ny=ny
)

# 2. 关键修复：TriangleMesh 没有 submesh 方法！必须先转 HalfEdgeMesh2d 再裁剪
print("转换为HalfEdgeMesh2d并裁剪L形区域...")
mesh = HalfEdgeMesh2d.from_mesh(tri)  # 先转半边网格
# 手动计算单元重心（替代未实现的 entity_barycenter）
def compute_cell_barycenter(mesh):
    node = mesh.entity('node')       # 节点坐标 (NN, 2)
    cell = mesh.entity('cell')       # 单元-节点索引 (NC, 3)
    bc = np.mean(node[cell], axis=1) # 三角形重心 = 三个顶点平均值
    return bc

bc = compute_cell_barycenter(mesh)   # 替换原 entity_barycenter 调用
mask = pde.is_in_domain(bc)          # 判断是否在L形区域内
mesh = mesh.submesh(mask)             # 裁剪（仅HalfEdgeMesh2d支持submesh）

# 输出网格信息
print(f"[Mesh] 节点数={mesh.number_of_nodes()}, "
      f"边数={mesh.number_of_edges()}, "
      f"单元数={mesh.number_of_cells()}")


# =====================================================
# 有限元空间（向量）
# =====================================================
print("正在创建有限元空间...")
scalar_space = LagrangeFESpace(mesh, p=p)
space = TensorFunctionSpace(scalar_space, shape=(-1, 2))  # 2D向量空间
uh = space.function()


# =====================================================
# 装配刚度矩阵 & 载荷向量
# =====================================================
print("正在装配刚度矩阵和载荷向量...")
# 装配刚度矩阵（扩散项）
aform = BilinearForm(space)
aform.add_integrator(ScalarDiffusionIntegrator(q=q))
A = aform.assembly()

# 装配载荷向量（源项）
lform = LinearForm(space)
lform.add_integrator(ScalarSourceIntegrator(source=pde.source, q=q))
F = lform.assembly()


# =====================================================
# 施加Dirichlet边界条件 & 求解
# =====================================================
print("施加Dirichlet边界条件并求解...")
A, F = DirichletBC(space, gd=pde.dirichlet).apply(A, F)
uh[:] = cg(A, F)  # 共轭梯度法求解


# =====================================================
# L2 误差计算
# =====================================================
print("正在计算L2误差...")
qf = mesh.quadrature_formula(q, 'cell')
bcs, ws = qf.get_quadrature_points_and_weights()

# 积分点坐标、精确解、数值解
x = mesh.bc_to_point(bcs)
ue = pde.solution(x)
uhv = uh.value(bcs)

# 计算L2误差
diff2 = bm.sum((uhv - ue)**2, axis=-1)
cm = mesh.entity_measure('cell')  # 单元面积
l2 = bm.sqrt(integral(diff2, ws, cm))
print(f"[L2 error] {float(l2):.6e}")


# =====================================================
# 可视化（增强L形区域标识）
# =====================================================
node = mesh.entity('node')
cell = mesh.entity('cell')

if SHOW_MESH:
    fig, ax = plt.subplots(figsize=(8, 8))
    # 绘制L形网格
    for c in cell:
        pts = node[c]
        pts = np.vstack([pts, pts[0]])
        ax.plot(pts[:, 0], pts[:, 1], 'k-', lw=0.5)
    # 标记L形区域轮廓
    ax.plot([0, 1, 1, 0.5, 0.5, 0, 0], 
            [0, 0, 0.5, 0.5, 1, 1, 0], 'r--', lw=2, alpha=0.7, label='L形轮廓')
    ax.set_aspect('equal')
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.1, 1.1)
    ax.set_title("HalfEdgeMesh2d on L-shaped Domain")
    ax.legend()
    plt.show()

if SHOW_SOLUTION:
    from matplotlib.collections import PolyCollection

    # 计算解的模
    U = uh.array.reshape(-1, 2)
    umag = np.sqrt((U**2).sum(axis=1))

    # 绘制单元颜色映射
    polygons = [node[c] for c in cell]
    values = umag[cell].mean(axis=1)  # 单元平均模值

    fig, ax = plt.subplots(figsize=(10, 8))
    pc = PolyCollection(
        polygons,
        array=values,
        cmap='viridis',
        edgecolors='k',
        linewidths=0.1,
        alpha=0.8
    )
    ax.add_collection(pc)
    ax.set_aspect('equal')
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.1, 1.1)
    fig.colorbar(pc, ax=ax, label='|u| (解的模)')
    ax.set_title("‖u‖ on L-shaped Domain")
    plt.show()


# =====================================================
# 精度收敛表（修复网格生成逻辑）
# =====================================================
print("\n📊 Accuracy Table (L2 norm)")
print("-" * 70)
print(f"{'nx':>6} {'DOF':>8} {'h':>10} {'L2 error':>15} {'rate':>8}")
print("-" * 70)

nx_list = [8, 16, 32, 64]
errors = []
hs = []
dofs = []

for nx_i in nx_list:
    print(f"\n正在计算 nx={nx_i}...")
    
    # 修复：统一用 HalfEdgeMesh2d 裁剪（避免TriangleMesh调用submesh）
    tri_i = TriangleMesh.from_box(
        box=pde.domain(),
        nx=nx_i,
        ny=nx_i
    )
    mesh_i = HalfEdgeMesh2d.from_mesh(tri_i)  # 先转半边网格
    # 精度表循环内的修复

    
    
    mesh_i = HalfEdgeMesh2d.from_mesh(tri_i)  
    
    # 替换 entity_barycenter 调用
    bc_i = compute_cell_barycenter(mesh_i)  # ✅ 这里也要改
   

    mask_i = pde.is_in_domain(bc_i)
    mesh_i = mesh_i.submesh(mask_i)           # 裁剪

    # 有限元空间
    scalar_space_i = LagrangeFESpace(mesh_i, p=p)
    space_i = TensorFunctionSpace(scalar_space_i, shape=(-1, 2))
    uh_i = space_i.function()

    # 装配求解
    aform_i = BilinearForm(space_i)
    aform_i.add_integrator(ScalarDiffusionIntegrator(q=q))
    A_i = aform_i.assembly()

    lform_i = LinearForm(space_i)
    lform_i.add_integrator(ScalarSourceIntegrator(source=pde.source, q=q))
    F_i = lform_i.assembly()

    A_i, F_i = DirichletBC(space_i, gd=pde.dirichlet).apply(A_i, F_i)
    uh_i[:] = cg(A_i, F_i)

    # 计算L2误差
    qf_i = mesh_i.quadrature_formula(q, 'cell')
    bcs_i, ws_i = qf_i.get_quadrature_points_and_weights()
    x_i = mesh_i.bc_to_point(bcs_i)

    ue_i = pde.solution(x_i)
    uhv_i = uh_i.value(bcs_i)
    diff2_i = bm.sum((uhv_i - ue_i)**2, axis=-1)
    cm_i = mesh_i.entity_measure('cell')

    l2_i = bm.sqrt(integral(diff2_i, ws_i, cm_i))

    # 记录结果
    errors.append(float(l2_i))
    hs.append(1.0 / nx_i)
    dofs.append(space_i.number_of_global_dofs())

# 打印收敛表
for i in range(len(nx_list)):
    if i == 0:
        rate = "---"
    else:
        # 计算收敛阶
        rate = np.log(errors[i-1]/errors[i]) / np.log(hs[i-1]/hs[i])
        rate = f"{rate:.4f}"
    print(f"{nx_list[i]:6d} {dofs[i]:8d} {hs[i]:10.4f} "
          f"{errors[i]:15.6e} {rate:>8}")

print("-" * 70)
print("✅ 计算完成！")