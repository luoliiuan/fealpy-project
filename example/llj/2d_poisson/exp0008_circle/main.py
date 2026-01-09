# main.py
import gmsh
gmsh.option.setNumber("General.Terminal", 0)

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
from llj.poisson_cases import Exp0014
import config
import solver
import visualization
import convergence

def main():
    # 1. 初始化PDE和网格
    pde, mesh = solver.init_pde_and_mesh(Exp0014, config.H_MESH, config.RADIUS)
    
    # 2. 初始化有限元空间
    scalar_space, space, uh = solver.init_function_space(mesh, config.P_ORDER)
    
    # 3. 装配系统矩阵和右端向量
    A, F = solver.assemble_system(space, pde, config.Q_ORDER)
    
    # 4. 求解PDE
    U_np = solver.solve_pde(space, uh, A, F, pde)
    
    # 5. 计算L2误差
    solver.calculate_l2_error(mesh, uh, pde, config.Q_ORDER)
    
    # 6. 可视化
    visualization.run_visualization(mesh, U_np, uh, {
        'PLOT_CONFIG': config.PLOT_CONFIG,
        'PLOT_STYLE': config.PLOT_STYLE,
        'H_MESH': config.H_MESH,
        'P_ORDER': config.P_ORDER,
        'RADIUS': config.RADIUS
    })
    
    # 7. 收敛性分析
    convergence.run_convergence_analysis(Exp0014, config.CONVERGENCE_CONFIG)

if __name__ == "__main__":
    main()