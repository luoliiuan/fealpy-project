# config.py
import numpy as np
import os
from fealpy.backend import backend_manager as bm

# ===== 全局配置 =====
# 后端设置
BM_BACKEND = 'numpy'   # 可选：'numpy' / 'torch' / 'jax'

# 网格与PDE参数
H_MESH = 0.2          # 圆域网格特征长度
P_ORDER = 1           # Lagrange有限元阶数
Q_ORDER = 2           # 积分阶数
RADIUS = 1.0          # 圆域半径

# 结果保存路径（自动创建）
RESULT_DIR = 'results'  # 图片/VTU保存的文件夹名
os.makedirs(RESULT_DIR, exist_ok=True)  # 确保文件夹存在

# 绘图控制（True/False 开关）
PLOT_CONFIG = {
    'SHOW_MESH_WITH_IDS': True,
    'SHOW_VECTOR_QUIVER': True,
    'SHOW_MAGNITUDE_FILL': True,
    'SHOW_COMPONENT_FILL': True,
    'EXPORT_VTU': False
}

# 收敛性分析参数
CONVERGENCE_CONFIG = {
    'h_list': [0.4, 0.2, 0.1, 0.05, 0.025, 0.0125],  # 网格特征长度列表
    'p_order': P_ORDER,
    'q_order': Q_ORDER,
    'radius': RADIUS
}

# 绘图样式配置
PLOT_STYLE = {
    'font_size': 10,
    'dpi': 100,
    'figsize_mesh': (8, 8),
    'figsize_quiver': (8, 8),
    'figsize_magnitude': (8, 8),
    'figsize_component': (14, 7),
    'result_dir': RESULT_DIR  # 传递结果文件夹路径
}

# 初始化后端
bm.set_backend(BM_BACKEND)