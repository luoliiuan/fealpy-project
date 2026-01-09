import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from fealpy.backend import backend_manager as bm
# 导入你修改后的圆域算例（路径根据实际情况调整）
from llj.poisson_cases import Exp0014 
from fealpy.mesh import TriangleMesh, QuadrangleMesh
from fealpy.functionspace import LagrangeFESpace, TensorFunctionSpace
from fealpy.fem import BilinearForm, LinearForm, DirichletBC, ScalarDiffusionIntegrator, ScalarSourceIntegrator
from fealpy.solver import cg
from fealpy.functional import integral




# ===== 可调参数 =====
bm.set_backend('numpy')   # 可选：'numpy' / 'torch' / 'jax'
#h_mesh = 0.2             # 圆域网格特征长度（越小网格越密）
p = 1                     # Lagrange 阶数（p=1 时 DOF=节点）
q = 2                     # 积分阶数
radius = 1.0              # 圆域半径

# 绘图控制（建议一次只开启1-2个）
SHOW_MESH_WITH_IDS = True       # 画网格 + 节点/单元/边编号
SHOW_VECTOR_QUIVER = True       # 画矢量场箭头（节点）
SHOW_MAGNITUDE_FILL = True      # 画 |u| 连续着色
SHOW_COMPONENT_FILL = True      # 分别画 u1 / u2 连续着色
EXPORT_VTU = False               # 导出到 .vtu（ParaView）

# 读取 gmsh 网格
msh = meshio.read("mesh/circle_hybrid.msh", file_format="gmsh")
node = msh.points[:, :2]  # 提取2D节点坐标

# 提取四边形/三角形单元（兼容新旧版meshio）
quad_cell = np.array([], dtype=np.int32)
tri_cell = np.array([], dtype=np.int32)
if hasattr(msh, 'cells_dict'):
    quad_cell = msh.cells_dict.get("quad", np.array([])).astype(np.int32)
    tri_cell = msh.cells_dict.get("triangle", np.array([])).astype(np.int32)
else:
    for cell in msh.cells:
        if cell.type == "quad":
            quad_cell = cell.data.astype(np.int32)
        elif cell.type == "triangle":
            tri_cell = cell.data.astype(np.int32)

 # 生成原生FEALPy网格对象（关键：避免自定义类）
    quad_mesh = QuadrangleMesh(node, quad_cell) if len(quad_cell) > 0 else None
    tri_mesh = TriangleMesh(node, tri_cell) if len(tri_cell) > 0 else None
    return node, quad_mesh, tri_mesh

# 读取网格
node, quad_mesh, tri_mesh = read_hybrid_mesh("mesh/circle_hybrid.msh")
print(f"✅ 网格读取完成：")
print(f"节点数：{len(node)}")
print(f"四边形单元数：{quad_mesh.number_of_cells() if quad_mesh else 0}")
print(f"三角形单元数：{tri_mesh.number_of_cells() if tri_mesh else 0}")




# ===== PDE 与圆域三角网格 =====
pde = Exp0014()  # 初始化圆域PDE


# ===== 3. 分别求解四边形/三角形网格 =====
# 存储求解结果（节点×2分量）
U_np = np.zeros((len(node), 2))

# 3.1 求解四边形网格（若有）
if quad_mesh is not None:
    scalar_space_quad = LagrangeFESpace(quad_mesh, p=P_ORDER)
    space_quad = TensorFunctionSpace(scalar_space_quad, shape=(-1, 2))
    uh_quad = space_quad.function()
    
    # 装配矩阵
    aform_quad = BilinearForm(space_quad)
    aform_quad.add_integrator(ScalarDiffusionIntegrator(q=Q_ORDER))
    A_quad = aform_quad.assembly()
    
    lform_quad = LinearForm(space_quad)
    lform_quad.add_integrator(ScalarSourceIntegrator(source=pde.source, q=Q_ORDER))
    F_quad = lform_quad.assembly()
    
    # 边界条件+求解
    A_quad, F_quad = DirichletBC(space_quad, gd=pde.dirichlet).apply(A_quad, F_quad)
    uh_quad[:] = cg(A_quad, F_quad)
    
    # 整理结果（节点×分量）
    U_quad = bm.reshape(uh_quad, (scalar_space_quad.number_of_global_dofs(), 2))
    U_np += np.asarray(U_quad)
    print(f"\n📌 四边形网格求解完成")

# 3.2 求解三角形网格（若有）
if tri_mesh is not None:
    scalar_space_tri = LagrangeFESpace(tri_mesh, p=P_ORDER)
    space_tri = TensorFunctionSpace(scalar_space_tri, shape=(-1, 2))
    uh_tri = space_tri.function()
    
    # 装配矩阵
    aform_tri = BilinearForm(space_tri)
    aform_tri.add_integrator(ScalarDiffusionIntegrator(q=Q_ORDER))
    A_tri = aform_tri.assembly()
    
    lform_tri = LinearForm(space_tri)
    lform_tri.add_integrator(ScalarSourceIntegrator(source=pde.source, q=Q_ORDER))
    F_tri = lform_tri.assembly()
    
    # 边界条件+求解
    A_tri, F_tri = DirichletBC(space_tri, gd=pde.dirichlet).apply(A_tri, F_tri)
    uh_tri[:] = cg(A_tri, F_tri)
    
    # 整理结果（节点×分量）
    U_tri = bm.reshape(uh_tri, (scalar_space_tri.number_of_global_dofs(), 2))
    U_np += np.asarray(U_tri)
    print(f"\n📌 三角形网格求解完成")

# 3.3 结果平均（共享节点）
if quad_mesh is not None and tri_mesh is not None:
    U_np /= 2

# ===== 4. L2误差计算（基于三角形网格）=====
if tri_mesh is not None:
    qf = tri_mesh.quadrature_formula(Q_ORDER, 'cell')
    bcs, ws = qf.get_quadrature_points_and_weights()
    x = tri_mesh.bc_to_point(bcs)
    ue = pde.solution(x)
    
    # 计算数值解在积分点的值（复用三角形网格空间）
    scalar_space = LagrangeFESpace(tri_mesh, p=P_ORDER)
    space = TensorFunctionSpace(scalar_space, shape=(-1, 2))
    uh = space.function()
    uh.array[:] = U_np.flatten()  # 赋值合并后的结果
    uhv = uh.value(bcs)
    
    # 计算L2误差
    diff2 = bm.sum((uhv - ue)**2, axis=-1)
    cm = tri_mesh.entity_measure('cell')
    l2_error = bm.sqrt(integral(diff2, ws, cm))
    print(f"\n📊 L2误差：{float(l2_error):.6e}")

# ===== 5. 可视化（合并网格绘图）=====
def merge_mesh_for_plot(node, quad_mesh, tri_mesh):
    """合并四边形+三角形网格用于绘图（四边形拆分为三角形）"""
    tri_cell = tri_mesh.entity('cell') if tri_mesh else np.array([])
    if quad_mesh:
        quad_cell = quad_mesh.entity('cell')
        # 四边形拆分为两个三角形（0,1,2）和（0,2,3）
        quad_split = np.vstack([quad_cell[:, [0,1,2]], quad_cell[:, [0,2,3]]])
        tri_cell = np.vstack([tri_cell, quad_split]) if len(tri_cell) > 0 else quad_split
    return tri_cell

# 合并网格用于绘图
cell = merge_mesh_for_plot(node, quad_mesh, tri_mesh)
plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 150
plt.rcParams['figure.figsize'] = (10, 8)

# 5.1 网格可视化
if SHOW_MESH and len(cell) > 0:
    fig, ax = plt.subplots(figsize=(8, 8))
    tri = mtri.Triangulation(node[:, 0], node[:, 1], cell)
    ax.triplot(tri, color='gray', lw=0.8, alpha=0.8)
    ax.set_aspect('equal')
    ax.set_title(f"Mixed Mesh (Quad+Tri) - Total Cells: {len(cell)}", fontsize=12)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    plt.tight_layout()
    plt.savefig('mixed_mesh.png', bbox_inches='tight')
    plt.show()

# 5.2 矢量场箭头图
if SHOW_VECTOR and len(node) > 0:
    fig, ax = plt.subplots(figsize=(8, 6))
    if len(cell) > 0:
        tri = mtri.Triangulation(node[:, 0], node[:, 1], cell)
        ax.triplot(tri, color='lightgray', lw=0.3, alpha=0.5)
    
    # 绘制矢量箭头
    quiver = ax.quiver(node[:, 0], node[:, 1], U_np[:, 0], U_np[:, 1],
                       angles='xy', scale_units='xy', scale=1.0, width=0.004,
                       cmap='viridis', alpha=0.8)
    # 颜色条（基于矢量大小）
    umag = np.sqrt(U_np[:, 0]**2 + U_np[:, 1]**2)
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=umag.min(), vmax=umag.max()))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label('|u| (Magnitude)', fontsize=10)
    
    ax.set_aspect('equal')
    ax.set_title('Vector Field (Mixed Mesh)', fontsize=12)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    plt.tight_layout()
    plt.savefig('vector_field.png', bbox_inches='tight')
    plt.show()

# 5.3 矢量大小着色图
if SHOW_MAGNITUDE and len(cell) > 0:
    fig, ax = plt.subplots(figsize=(8, 6))
    umag = np.sqrt(U_np[:, 0]**2 + U_np[:, 1]**2)
    tri = mtri.Triangulation(node[:, 0], node[:, 1], cell)
    tpc = ax.tripcolor(tri, umag, shading='gouraud', cmap='viridis', alpha=0.9)
    ax.triplot(tri, color='black', lw=0.3, alpha=0.5)
    
    cbar = plt.colorbar(tpc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label('|u| (Magnitude)', fontsize=10)
    ax.set_aspect('equal')
    ax.set_title('Magnitude of Vector Field (Mixed Mesh)', fontsize=12)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    plt.tight_layout()
    plt.savefig('magnitude.png', bbox_inches='tight')
    plt.show()

# 5.4 分量着色图
if SHOW_COMPONENT and len(cell) > 0:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    tri = mtri.Triangulation(node[:, 0], node[:, 1], cell)
    
    # 第一分量u1
    tpc1 = ax1.tripcolor(tri, U_np[:, 0], shading='gouraud', cmap='coolwarm', alpha=0.9)
    ax1.triplot(tri, color='black', lw=0.3, alpha=0.5)
    ax1.set_aspect('equal')
    ax1.set_title('u₁ Component', fontsize=12)
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    cbar1 = plt.colorbar(tpc1, ax=ax1, fraction=0.046, pad=0.03)
    cbar1.set_label('u₁ Value', fontsize=10)
    
    # 第二分量u2
    tpc2 = ax2.tripcolor(tri, U_np[:, 1], shading='gouraud', cmap='coolwarm', alpha=0.9)
    ax2.triplot(tri, color='black', lw=0.3, alpha=0.5)
    ax2.set_aspect('equal')
    ax2.set_title('u₂ Component', fontsize=12)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    cbar2 = plt.colorbar(tpc2, ax=ax2, fraction=0.046, pad=0.03)
    cbar2.set_label('u₂ Value', fontsize=10)
    
    plt.suptitle('Vector Components (Mixed Mesh)', fontsize=14)
    plt.tight_layout()
    plt.savefig('components.png', bbox_inches='tight')
    plt.show()

print("\n🎉 所有计算和可视化完成！")