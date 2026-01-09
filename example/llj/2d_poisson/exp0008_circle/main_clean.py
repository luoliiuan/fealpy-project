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


import os, sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import meshio

from fealpy.backend import backend_manager as bm
from fealpy.mesh import TriangleMesh
from fealpy.functionspace import LagrangeFESpace, TensorFunctionSpace
from fealpy.fem import BilinearForm, LinearForm, DirichletBC
from fealpy.fem import ScalarDiffusionIntegrator, ScalarSourceIntegrator
from fealpy.solver import cg
from fealpy.functional import integral

from llj.poisson_cases import Exp0014

bm.set_backend('numpy')

# === 1. 读 gmsh 网格（混合 → 自动三角化）===
# 1. 读 gmsh
msh = meshio.read("mesh/circle_hybrid.msh")

# 2. 转成 MEDIT 格式（临时文件）
meshio.write("mesh/tmp.mesh", msh, file_format="medit")

# 3. fealpy 从 MEDIT 读取
mesh = TriangleMesh.from_medit("mesh/tmp.mesh")

print(f"Mesh: NN={mesh.number_of_nodes()}, NC={mesh.number_of_cells()}")

# === 2. PDE ===
pde = Exp0014()
pde.mesh = mesh

# === 3. FEM space ===
p = 1
q = 2
scalar_space = LagrangeFESpace(mesh, p=p)
space = TensorFunctionSpace(scalar_space, shape=(-1, 2))
uh = space.function()

# === 4. Assemble ===
aform = BilinearForm(space)
aform.add_integrator(ScalarDiffusionIntegrator(q=q))
A = aform.assembly()

lform = LinearForm(space)
lform.add_integrator(ScalarSourceIntegrator(source=pde.source, q=q))
F = lform.assembly()

A, F = DirichletBC(space, gd=pde.dirichlet).apply(A, F)
uh[:] = cg(A, F)

# === 5. 可视化 ===
node = mesh.entity('node')
cell = mesh.entity('cell')

tri = mtri.Triangulation(node[:,0], node[:,1], cell)
U = uh.array.reshape(-1, 2)

plt.figure(figsize=(6,6))
plt.triplot(tri, lw=0.5)
plt.quiver(node[:,0], node[:,1], U[:,0], U[:,1])
plt.gca().set_aspect('equal')
plt.title("Vector Poisson on Gmsh Mesh")
plt.show()
