# 测试代码（放在llj文件夹下，和Exp0008同目录）
from exp0014 import Exp0014  # 导入修改后的算例
from fealpy.backend import backend_manager as bm


# 初始化算例
exp = Exp0014(h=0.1, radius=1.0)
# 生成圆域网格
mesh = exp.init_mesh('tri')
# 打印网格基本信息
print("网格顶点数：", mesh.number_of_nodes())
print("网格单元数：", mesh.number_of_cells())
# 验证边界判断
p = bm.array([[1.0, 0.0], [0.5, 0.5]])
print("边界判断结果：", exp.is_dirichlet_boundary(p))  # 应输出 [True, False]