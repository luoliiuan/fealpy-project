# test_poisson.py
import sys
print("Python 路径:", sys.path)

# 测试能否导入 poisson 模块
try:
    from fealpy.model.poisson import __file__ as poisson_file
    print(f"✅ poisson 模块位置: {poisson_file}")
except ImportError as e:
    print(f"❌ 无法导入 poisson 模块: {e}")

# 测试能否导入 DATA_TABLE
try:
    from fealpy.model.poisson import DATA_TABLE
    print(f"✅ DATA_TABLE: {DATA_TABLE}")
    print(f"exp0013 是否在表中: {13 in DATA_TABLE}")
except ImportError as e:
    print(f"❌ 无法导入 DATA_TABLE: {e}")

# 测试直接导入 exp0013
try:
    from fealpy.model.poisson.exp0013 import Exp0013
    print("✅ 成功导入 Exp0013")
    print(f"Exp0013 类: {Exp0013}")
except ImportError as e:
    print(f"❌ 无法导入 Exp0013: {e}")