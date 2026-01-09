# config.py
from fealpy.backend import backend_manager as bm

# ===== 基础配置 =====
bm.set_backend('numpy')   # 可选：'numpy' / 'torch' / 'jax'
NX, NY = 2, 2             # 每方向单元数
P = 1                     # Lagrange 阶数
Q = 2                     # 积分阶数

# ===== L形网格参数（新增/补全这部分）=====
BIG_BOX = [-1, 1, -1, 1]    # 外框
SMALL_BOX = [0, 1, 0, 1]    # 缺口区域（官方默认）
# SMALL_BOX = [0, 1, -1, 0]  # 可选：缺右下角的L形

# ===== 绘图控制（建议一次只开启1-2个）=====
SHOW_MESH_WITH_IDS = True       # 画网格 + 节点/单元/边编号
SHOW_SCALAR_CONTOUR = True      # 标量等值线
SHOW_SCALAR_FILL = True         # 标量连续着色
SHOW_GRADIENT_QUIVER = True     # 梯度矢量箭头
EXPORT_VTU = False               # 导出VTU文件

# ===== 收敛性分析参数 =====
NX_LIST = [2, 4, 8, 16, 32]  # 剖分份数列表