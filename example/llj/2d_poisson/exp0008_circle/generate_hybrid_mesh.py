import gmsh
import numpy as np
import meshio
import os
from fealpy.mesh import QuadrangleMesh, TriangleMesh

# ===== 1. 初始化Gmsh（适配4.15.0版本）=====
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 1)  # 显示日志
gmsh.model.add("circle_hybrid")

# ===== 2. 定义几何参数 =====
radius = 1.0          # 外圆半径
inner_radius = 0.85   # 内圆半径
mesh_size = 0.1       # 网格尺寸

# ===== 3. 拆分圆为4个1/4圆弧（避开π限制）=====
# 3.1 定义点：圆心+4个象限点
gmsh.model.geo.addPoint(0, 0, 0, mesh_size, 1)    # 圆心
# 外圆点：右(2)、上(3)、左(4)、下(5)
gmsh.model.geo.addPoint(radius, 0, 0, mesh_size, 2)
gmsh.model.geo.addPoint(0, radius, 0, mesh_size, 3)
gmsh.model.geo.addPoint(-radius, 0, 0, mesh_size, 4)
gmsh.model.geo.addPoint(0, -radius, 0, mesh_size, 5)
# 内圆点：右(6)、上(7)、左(8)、下(9)
gmsh.model.geo.addPoint(inner_radius, 0, 0, mesh_size, 6)
gmsh.model.geo.addPoint(0, inner_radius, 0, mesh_size, 7)
gmsh.model.geo.addPoint(-inner_radius, 0, 0, mesh_size, 8)
gmsh.model.geo.addPoint(0, -inner_radius, 0, mesh_size, 9)

# 3.2 定义外圆4个1/4圆弧
gmsh.model.geo.addCircleArc(2, 1, 3, 1)  # 右→上（ID=1）
gmsh.model.geo.addCircleArc(3, 1, 4, 2)  # 上→左（ID=2）
gmsh.model.geo.addCircleArc(4, 1, 5, 3)  # 左→下（ID=3）
gmsh.model.geo.addCircleArc(5, 1, 2, 4)  # 下→右（ID=4）

# 3.3 定义内圆4个1/4圆弧
gmsh.model.geo.addCircleArc(6, 1, 7, 5)  # 右→上（ID=5）
gmsh.model.geo.addCircleArc(7, 1, 8, 6)  # 上→左（ID=6）
gmsh.model.geo.addCircleArc(8, 1, 9, 7)  # 左→下（ID=7）
gmsh.model.geo.addCircleArc(9, 1, 6, 8)  # 下→右（ID=8）

# 3.4 定义曲线环
gmsh.model.geo.addCurveLoop([1,2,3,4], 1)    # 外圆曲线环（ID=1）
gmsh.model.geo.addCurveLoop([5,6,7,8], 2)    # 内圆曲线环（ID=2）

# 3.5 定义平面曲面
gmsh.model.geo.addPlaneSurface([1, -2], 1)   # 外环曲面（ID=1）→ 四边形
gmsh.model.geo.addPlaneSurface([2], 2)       # 内环曲面（ID=2）→ 三角形

# 3.6 同步几何
gmsh.model.geo.synchronize()

# ===== 4. 设置混合网格规则 =====
gmsh.model.mesh.setRecombine(2, 1)  # 外环曲面强制四边形

# ===== 5. 生成网格并保存 =====
gmsh.model.mesh.generate(2)
if not os.path.exists("mesh"):
    os.makedirs("mesh")
# 关键：保存为Gmsh 2.2格式（兼容低版本meshio）
gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
gmsh.write("mesh/circle_hybrid.msh")
gmsh.finalize()

# ===== 6. 读取网格（兼容所有meshio版本，移除gmsh_version参数）=====
# 修复：删除gmsh_version参数，meshio会自动识别
msh = meshio.read("mesh/circle_hybrid.msh")

# 6.1 提取节点和单元（过滤空值）
node = msh.points[:, :2]  # 仅保留2D坐标（z轴=0）
quad_cell = np.array([], dtype=np.int32)
tri_cell = np.array([], dtype=np.int32)

# 兼容不同meshio版本的cells_dict格式
if hasattr(msh, 'cells_dict'):
    # 新版meshio（>=4.0）
    quad_cell = msh.cells_dict.get("quad", np.array([])).astype(np.int32)
    tri_cell = msh.cells_dict.get("triangle", np.array([])).astype(np.int32)
else:
    # 旧版meshio（<4.0）
    for cell in msh.cells:
        if cell.type == "quad":
            quad_cell = cell.data.astype(np.int32)
        elif cell.type == "triangle":
            tri_cell = cell.data.astype(np.int32)

# 校验单元有效性
assert len(quad_cell) > 0, "未生成四边形单元！请检查Gmsh语法"
assert len(tri_cell) > 0, "未生成三角形单元！请检查Gmsh语法"

# ===== 7. 封装混合网格（FEALPy兼容）=====
class MixedMesh:
    def __init__(self, node, quad_cell, tri_cell):
        self.node = node
        self.quad_cell = quad_cell
        self.tri_cell = tri_cell
        self.GD = 2
        self.TD = 2

    def number_of_nodes(self):
        return len(self.node)
    
    def number_of_cells(self):
        return len(self.quad_cell) + len(self.tri_cell)
    
    def entity(self, etype='cell', index=None):
        if etype == 'node':
            return self.node if index is None else self.node[index]
        elif etype == 'cell':
            # 合并单元用于绘图（四边形拆分为两个三角形）
            quad_split = np.vstack([self.quad_cell[:, [0,1,2]], self.quad_cell[:, [0,2,3]]])
            all_cell = np.vstack([self.tri_cell, quad_split])
            return all_cell if index is None else all_cell[index]
        elif etype == 'edge':
            tri_mesh = TriangleMesh(self.node, self.tri_cell)
            return tri_mesh.entity('edge')
        return None
    
    def entity_measure(self, etype='cell'):
        # 分别计算四边形/三角形单元面积
        quad_mesh = QuadrangleMesh(self.node, self.quad_cell)
        tri_mesh = TriangleMesh(self.node, self.tri_cell)
        return np.hstack([quad_mesh.entity_measure('cell'), tri_mesh.entity_measure('cell')])
    
    def bc_to_point(self, bcs, index=None):
        tri_mesh = TriangleMesh(self.node, self.tri_cell)
        return tri_mesh.bc_to_point(bcs, index)
    
    def quadrature_formula(self, q, etype='cell'):
        tri_mesh = TriangleMesh(self.node, self.tri_cell)
        return tri_mesh.quadrature_formula(q, etype)

# 初始化混合网格
mixed_mesh = MixedMesh(node, quad_cell, tri_cell)

# ===== 8. 打印网格信息（验证）=====
print(f"✅ Gmsh Python API混合网格生成成功！")
print(f"📌 总节点数：{mixed_mesh.number_of_nodes()}")
print(f"📌 四边形单元数：{len(quad_cell)}")
print(f"📌 三角形单元数：{len(tri_cell)}")
print(f"📌 总单元数：{mixed_mesh.number_of_cells()}")