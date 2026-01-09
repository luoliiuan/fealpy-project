import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from fealpy.backend import backend_manager as bm
from fealpy.model.poisson.exp0008 import Exp0008
from fealpy.mesh import TriangleMesh
from fealpy.functionspace import LagrangeFESpace, TensorFunctionSpace
from fealpy.fem import BilinearForm, LinearForm, DirichletBC, ScalarDiffusionIntegrator, ScalarSourceIntegrator
from fealpy.solver import cg
from fealpy.functional import integral
from fealpy.plotting import get_ploter, show_index

# ===== 可调参数 =====
bm.set_backend('numpy')   # 可选：'numpy' / 'torch' / 'jax'
nx, ny = 4, 4             # 每方向单元数（三角网会是 2*nx*ny 个单元）
p = 1                     # Lagrange 阶数（p=1 时 DOF=节点）
q = 2                     # 积分阶数

# 绘图控制（建议一次只开启1-2个）
SHOW_MESH_WITH_IDS = True       # 画网格 + 节点/单元/边编号
SHOW_VECTOR_QUIVER = True       # 画矢量场箭头（节点）
SHOW_MAGNITUDE_FILL = True      # 画 |u| 连续着色
SHOW_COMPONENT_FILL = True      # 分别画 u1 / u2 连续着色
EXPORT_VTU = False               # 导出到 .vtu（ParaView）


# ===== PDE 与三角网格 =====
pde = Exp0008()
mesh = TriangleMesh.from_box(box=pde.domain(), nx=nx, ny=ny)  # 三角网
NN = mesh.number_of_nodes()
NE = mesh.number_of_edges()
NC = mesh.number_of_cells()
print(f"\n😉[Mesh] NN={NN}, NE={NE}, NC={NC}")


# ===== 向量空间（分量在最后一维） =====
scalar_space = LagrangeFESpace(mesh, p=p)
space = TensorFunctionSpace(scalar_space, shape=(-1, 2))  # 2 分量
uh = space.function()
print("\n😉The information about $u_h$:", uh)
# 查看uh的数值数组（展平形式）
print("uh的展平数值：", uh.array)  # 输出 (18,) 的全0数组
# 重塑为“节点数×分量数”
U = uh.array.reshape(-1, 2)
print("节点数×分量数：", U.shape)  # 输出 (9, 2)（9个节点，每个2个分量）
print("每个节点的初始值（全0）：\n", U)


# ===== 装配与求解 =====
aform = BilinearForm(space)
aform.add_integrator(ScalarDiffusionIntegrator(q=q))
A = aform.assembly()
print("\n 😉Matrix A shape:", A.shape)

lform = LinearForm(space)
lform.add_integrator(ScalarSourceIntegrator(source=pde.source, q=q))
F = lform.assembly()
print("\n Matrix F shape:", F.shape)


# ===== 调试信息（可选）=====
# -------- 1. 准备求积点（重心坐标） --------
qf = mesh.quadrature_formula(q, etype='cell')  # 1. 创建积分公式对象
bcs, ws = qf.get_quadrature_points_and_weights()   # 2. 获取积分点（重心坐标）和权重
NC = mesh.number_of_cells()  # 3. 获取单元总数
index = np.arange(NC, dtype=mesh.itype)  # 4. 生成单元索引数组

# -------- 2. 打印向量基函数 φ 在 cell 0 上的值 --------
phi = space.basis(bcs, index=index)    # 一般形状 (NC, Q, I, 2)  phi[0, 1, 2, 0] → 「第 0 个单元」的「第 1 个积分点」上的「第 2 个局部矢量基函数」的「x 分量值」
gphi= space.grad_basis(bcs, index=index, variable='x')  # (NC, Q, I, 2, 2) gphi[5, 1, 3, 1, 0] → 「第 5 个单元」的「第 1 个积分点」上的「第 3 个局部矢量基函数」的「y 分量」对「x 坐标」的导数；
print("\n 😉phi.shape =", phi.shape)
print("\n 😉gphi.shape =", gphi.shape)

# cell 0，所有求积点、所有基函数
phi_cell0 = phi[0]                     # (Q, I, 2)
gphi_cell0= gphi[0]                    # (Q, I, 2, 2)
print("\n 😉Basis on cell 0 at all quad points (Q, I, 2):")
print(bm.to_numpy(phi_cell0)[:2])  # 只打印前2个积分点

# -------- 3. 打印 f=(f1,f2) 在 cell 0 的所有积分点数值 --------
ps = mesh.bc_to_point(bcs, index=index)    # (NC, Q, 2) 物理坐标点
fval = pde.source(ps)                      # (NC, Q, 2)
print("\n😉f(ps) shape =", fval.shape)
print("\n😉 f on cell 0 at all quad points (Q, 2):", bm.to_numpy(fval[0]))

#-------- 4. 打印 cell 0 的局部右端向量 --------
for local_rhs, e2dofs_tuple in lform.assembly_local_iterative():
    print("\n===============cell 0 的信息===============")
    print("\n😉 local_rhs shape:", local_rhs.shape)
    print("\n😉 cell_to_dof shape:", e2dofs_tuple[0].shape)

    # 只看这个 batch 里的第 0 个 cell
    print("\n😉=== cell 0 local RHS (before global assembly) ===")
    print(bm.to_numpy(local_rhs[0]))

    cell0_gdofs = e2dofs_tuple[0][0]
    print("\n😉=== cell 0 global dof indices ===")
    print(bm.to_numpy(cell0_gdofs))
    break

# ===== 应用边界条件并求解 =====
A, F = DirichletBC(space, gd=pde.dirichlet).apply(A, F)  # 1. 应用Dirichlet边界条件
uh[:] = cg(A, F)  # 2. 求解线性方程组 A·uh = F
print("\n😉uh shape =", uh.shape)  # 3. 打印解的形状

# ===== 整理求解结果 =====
sgdof = scalar_space.number_of_global_dofs()  # 4. 获取标量空间全局自由度总数
U = bm.reshape(uh, (sgdof, space.dof_numel))  # 5. 重塑为“节点×分量”结构
U_np = np.asarray(U)  # 6. 转换为numpy数组（方便后续处理/绘图）

print(f"\n[DOF] 标量自由度数 sgdof={sgdof}")  # 7. 打印标量自由度数量
print(f"第一分量前5个值：\n{U_np[:5, 0]}")  # 8. 打印第一分量（x方向）前5个节点值
print(f"第二分量前5个值：\n{U_np[:5, 1]}")  # 9. 打印第二分量（y方向）前5个节点值

# ===== L2 误差计算 =====
qf = mesh.quadrature_formula(q, 'cell') # 1. 创建单元积分公式（q阶高斯积分）
bcs, ws = qf.get_quadrature_points_and_weights()  # 2. 获取积分点（重心坐标）和权重
x = mesh.bc_to_point(bcs)                # (NC, Q, 2) # 3. 重心坐标转物理坐标（x,y）
ue = pde.solution(x)                     # (NC, Q, 2) # 4. 计算精确解在积分点上的值
uhv = uh.value(bcs)                      # (NC, Q, 2)  # 5. 计算数值解在积分点上的值
diff2 = bm.sum((uhv - ue)**2, axis=-1)   # (NC, Q)  # 6. 计算每个积分点的误差平方和
cm = mesh.entity_measure('cell')         # (NC,) # 7. 获取每个单元的面积
l2 = bm.sqrt(integral(diff2, ws, cm)) # 8. 数值积分计算L2误差
print(f"\n[Info] L2 error ≈ {float(l2):.6e}") # 9. 打印L2误差（科学计数法）

# ===== 可视化（基于 Matplotlib）=====
node = mesh.entity('node')   # (NN, 2)
cell = mesh.entity('cell')   # (NC, 3)
edge = mesh.entity('edge')   # (NE, 2)

plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 100
plt.rcParams['figure.figsize'] = (8, 6)

# （1）网格 + 节点/单元/边编号
if SHOW_MESH_WITH_IDS:
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # 绘制网格
    tri = mtri.Triangulation(node[:, 0], node[:, 1], cell)
    ax.triplot(tri, color='gray', lw=1.0, alpha=0.8)
    
    # 节点编号（黑色）
    for i, (x, y) in enumerate(node):
        ax.text(x, y, f'{i}', fontsize=9, ha='center', va='center', color='black', weight='bold')
    
    # 单元编号（红色，重心位置）
    cell_centers = np.mean(node[cell], axis=1)
    for i, (x, y) in enumerate(cell_centers):
        ax.text(x, y, f'{i}', fontsize=8, ha='center', va='center', color='red')
    
    # 边编号（绿色，中点位置）
    edge_mid = np.mean(node[edge], axis=1)
    for i, (x, y) in enumerate(edge_mid):
        ax.text(x, y, f'{i}', fontsize=7, ha='center', va='center', color='green', alpha=0.8)
    
    ax.set_aspect('equal')
    ax.set_title(f"Triangle Mesh (nx={nx}, ny={ny})\nNodes(black), Cells(red), Edges(green)", fontsize=12)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    plt.tight_layout()
    plt.savefig('mesh_with_ids.png', bbox_inches='tight', dpi=150)
    plt.show()

# （2）矢量箭头图（节点）
if SHOW_VECTOR_QUIVER:
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # 绘制网格背景
    tri = mtri.Triangulation(node[:, 0], node[:, 1], cell)
    ax.triplot(tri, color='lightgray', lw=0.5, alpha=0.5)
    
    # 绘制矢量箭头
    quiver = ax.quiver(node[:, 0], node[:, 1], U_np[:, 0], U_np[:, 1],
                       angles='xy', scale_units='xy', scale=1.0, width=0.004,
                       cmap='viridis', color='blue', alpha=0.8)
    
    # 添加颜色条（基于矢量大小）
    umag = np.sqrt(U_np[:, 0]**2 + U_np[:, 1]**2)
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=umag.min(), vmax=umag.max()))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label('|u| (magnitude)', fontsize=10)
    
    ax.set_aspect('equal')
    ax.set_title(f"Vector Field u at Nodes (p={p})", fontsize=12)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    plt.tight_layout()
    plt.savefig('vector_quiver.png', bbox_inches='tight', dpi=150)
    plt.show()

# （3）|u| 连续着色图
if SHOW_MAGNITUDE_FILL:
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # 计算矢量大小
    umag = np.sqrt(U_np[:, 0]**2 + U_np[:, 1]**2)
    
    # 绘制连续着色
    tri = mtri.Triangulation(node[:, 0], node[:, 1], cell)
    tpc = ax.tripcolor(tri, umag, shading='gouraud', cmap='viridis', alpha=0.9)
    
    # 绘制网格轮廓
    ax.triplot(tri, color='black', lw=0.3, alpha=0.5)
    
    # 添加颜色条
    cbar = plt.colorbar(tpc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label('|u| (magnitude)', fontsize=10)
    
    ax.set_aspect('equal')
    ax.set_title(f"Magnitude of u (|u|) - Continuous Coloring", fontsize=12)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    plt.tight_layout()
    plt.savefig('magnitude_fill.png', bbox_inches='tight', dpi=150)
    plt.show()

# （4）分量连续着色图
if SHOW_COMPONENT_FILL:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    tri = mtri.Triangulation(node[:, 0], node[:, 1], cell)
    
    # 第一分量 u1
    tpc1 = ax1.tripcolor(tri, U_np[:, 0], shading='gouraud', cmap='coolwarm', alpha=0.9)
    ax1.triplot(tri, color='black', lw=0.3, alpha=0.5)
    ax1.set_aspect('equal')
    ax1.set_title(f"u₁ Component", fontsize=12)
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    cbar1 = plt.colorbar(tpc1, ax=ax1, fraction=0.046, pad=0.03)
    cbar1.set_label('u₁ value', fontsize=10)
    
    # 第二分量 u2
    tpc2 = ax2.tripcolor(tri, U_np[:, 1], shading='gouraud', cmap='coolwarm', alpha=0.9)
    ax2.triplot(tri, color='black', lw=0.3, alpha=0.5)
    ax2.set_aspect('equal')
    ax2.set_title(f"u₂ Component", fontsize=12)
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    cbar2 = plt.colorbar(tpc2, ax=ax2, fraction=0.046, pad=0.03)
    cbar2.set_label('u₂ value', fontsize=10)
    
    plt.suptitle(f"Components of u (p={p})", fontsize=14)
    plt.tight_layout()
    plt.savefig('component_fill.png', bbox_inches='tight', dpi=150)
    plt.show()

# ===== 导出到 VTK（VTU）=====
if EXPORT_VTU:
    # a) 节点向量（p=1 时等价于节点值）
    if p == 1:
        mesh.nodedata['u']  = U_np                         # 向量 (NN,2)
        mesh.nodedata['u1'] = U_np[:, 0]                   # 第1分量 (NN,)
        mesh.nodedata['u2'] = U_np[:, 1]                   # 第2分量 (NN,)
        mesh.nodedata['|u|'] = np.sqrt((U_np**2).sum(axis=1))

    # b) 单元中心向量（任意 p 通用）
    qf_cell = mesh.quadrature_formula(2, 'cell')
    bcs2, ws2 = qf_cell.get_quadrature_points_and_weights()
    u_cq = uh.value(bcs2)                                  # (NC, Q, 2)
    w = ws2 / bm.sum(ws2)                                  # (Q,)
    u_cell = bm.einsum('q, cqk -> ck', w, u_cq)            # (NC, 2)
    u_cell = np.asarray(u_cell)

    mesh.celldata['u_cell']   = u_cell
    mesh.celldata['|u|_cell'] = np.sqrt((u_cell**2).sum(axis=1))

    out = f"exp0008_tri_nx{nx}_ny{ny}_p{p}.vtu"
    mesh.to_vtk(out)
    print(f"[VTK] 写入完成: {out}")

print("\n✅ 所有绘图完成！")

# =====================================================
# ===== Accuracy Table (L2 error & convergence rate) ===
# =====================================================

print("\n📊 Accuracy Table (Vector Poisson, L2 norm)")
print("-" * 70)
print(f"{'nx':>4} {'ny':>4} {'DOF':>8} {'h':>10} {'L2 error':>15} {'rate':>8}")
print("-" * 70)

nx_list = [2,4, 8, 16, 32,64,128]     # 可自行调整
errors = []
hs = []
dofs = []

for nx_i in nx_list:
    ny_i = nx_i

    # ---- mesh & space ----
    mesh_i = TriangleMesh.from_box(box=pde.domain(), nx=nx_i, ny=ny_i)
    scalar_space_i = LagrangeFESpace(mesh_i, p=p)
    space_i = TensorFunctionSpace(scalar_space_i, shape=(-1, 2))
    uh_i = space_i.function()

    # ---- assemble ----
    aform_i = BilinearForm(space_i)
    aform_i.add_integrator(ScalarDiffusionIntegrator(q=q))
    A_i = aform_i.assembly()

    lform_i = LinearForm(space_i)
    lform_i.add_integrator(ScalarSourceIntegrator(source=pde.source, q=q))
    F_i = lform_i.assembly()

    # ---- Dirichlet + solve ----
    A_i, F_i = DirichletBC(space_i, gd=pde.dirichlet).apply(A_i, F_i)
    uh_i[:] = cg(A_i, F_i)

    # ---- L2 error ----
    qf_i = mesh_i.quadrature_formula(q, 'cell')
    bcs_i, ws_i = qf_i.get_quadrature_points_and_weights()
    x_i = mesh_i.bc_to_point(bcs_i)

    ue_i = pde.solution(x_i)        # (NC, Q, 2)
    uhv_i = uh_i.value(bcs_i)       # (NC, Q, 2)

    diff2_i = bm.sum((uhv_i - ue_i)**2, axis=-1)
    cm_i = mesh_i.entity_measure('cell')
    l2_i = bm.sqrt(integral(diff2_i, ws_i, cm_i))

    # ---- store ----
    h_i = 1.0 / nx_i
    dof_i = space_i.number_of_global_dofs()

    hs.append(h_i)
    errors.append(float(l2_i))
    dofs.append(dof_i)

# ---- print table with rate ----
for i in range(len(nx_list)):
    if i == 0:
        rate = "---"
    else:
        rate = np.log(errors[i-1] / errors[i]) / np.log(hs[i-1] / hs[i])
        rate = f"{rate:.4f}"

    print(f"{nx_list[i]:4d} {nx_list[i]:4d} "
          f"{dofs[i]:8d} {hs[i]:10.4f} "
          f"{errors[i]:15.6e} {rate:>8}")

print("-" * 70)
print("✅ Accuracy table finished\n")
