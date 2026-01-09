from typing import Optional, Sequence
from fealpy.decorator import cartesian
from fealpy.backend import backend_manager as bm
from fealpy.typing import TensorLike
from fealpy.mesher.circle_mesher import CircleMesher  # 保留原导入

class Exp0014(CircleMesher):
    """
    2D Vector Poisson problem (圆域版本):
        -Δu = f,  in Ω = 自定义半径圆域（圆心(0,0)）
         u = g,   on ∂Ω（圆的边界）
    """
    def __init__(self, h: float = 0.1, radius: float = 1.0):
        """
        初始化圆域算例（核心：不给父类传vertices，绕开 == None 判断）
        Parameters:
            h: 网格单元特征长度
            radius: 圆域半径（默认单位圆）
        """
        # 1. 只传h，不传vertices → 父类自动生成单位圆顶点（规避判断bug）
        super().__init__(h=h)  
        
        # 2. 手动修改顶点为自定义半径
        self.radius = radius
        self.vertices = self.vertices * radius  # 单位圆 → 自定义半径圆
        
        # 3. 记录圆心
        self.center = (0.0, 0.0)

    def geo_dimension(self) -> int:
        return 2

    def domain(self) -> Sequence[float]:
        """返回圆域的包围盒"""
        r = self.radius
        return [-r, r, -r, r]

    # 关键修复：封装init_mesh，适配variantmethod的调用规则
    def init_mesh(self, mesh_type: str = 'tri'):
        """
        封装父类的init_mesh，支持传参指定网格类型
        mesh_type: 'unit_tri'/'tri'/'quad'
        """
        # 先获取父类注册的variantmethod方法
        variant_func = super().init_mesh
        # 根据类型调用对应注册的方法（无参数调用）
        if mesh_type == 'unit_tri':
            return variant_func()  # 对应@variantmethod('unit_tri')
        elif mesh_type == 'tri':
            # 切换到'tri'分支（variantmethod通过注册名匹配，无需传参）
            variant_func._type = 'tri'  # 手动指定variantmethod的类型
            return variant_func()       # 对应@init_mesh.register('tri')
        elif mesh_type == 'quad':
            variant_func._type = 'quad' # 切换到'quad'分支
            return variant_func()       # 对应@init_mesh.register('quad')
        else:
            raise ValueError(f"不支持的网格类型：{mesh_type}，可选：unit_tri/tri/quad")

    @cartesian
    def solution(self, p: TensorLike) -> TensorLike:
        """计算精确解 u = (u₁, u₂)"""
        x, y = p[..., 0], p[..., 1]
        pi = bm.pi
        u1 = bm.sin(pi * x) * bm.sin(pi * y)
        u2 = bm.cos(pi * x) * bm.cos(pi * y)
        return bm.stack([u1, u2], axis=-1)

    @cartesian
    def gradient(self, p: TensorLike) -> TensorLike:
        """计算解的梯度 ∇u"""
        x, y = p[..., 0], p[..., 1]
        pi = bm.pi
        du1_dx = pi * bm.cos(pi * x) * bm.sin(pi * y)
        du1_dy = pi * bm.sin(pi * x) * bm.cos(pi * y)
        du2_dx = -pi * bm.sin(pi * x) * bm.cos(pi * y)
        du2_dy = -pi * bm.cos(pi * x) * bm.sin(pi * y)
        return bm.stack([
            bm.stack([du1_dx, du1_dy], axis=-1),
            bm.stack([du2_dx, du2_dy], axis=-1),
        ], axis=-2)

    @cartesian
    def source(self, p: TensorLike) -> TensorLike:
        """计算源项 f = (f₁, f₂)"""
        x, y = p[..., 0], p[..., 1]
        pi = bm.pi
        f1 = 2 * pi**2 * bm.sin(pi * x) * bm.sin(pi * y)
        f2 = 2 * pi**2 * bm.cos(pi * x) * bm.cos(pi * y)
        return bm.stack([f1, f2], axis=-1)

    @cartesian
    def dirichlet(self, p: TensorLike) -> TensorLike:
        """Dirichlet边界条件 u = g"""
        return self.solution(p)

    @cartesian
    def is_dirichlet_boundary(self, p: TensorLike) -> TensorLike:
        """判断点是否在圆的边界上"""
        x, y = p[..., 0], p[..., 1]
        cx, cy = self.center
        dist = bm.sqrt((x - cx)**2 + (y - cy)**2)
        atol = 1e-12 + self.h * 1e-1  # 容差适配网格尺寸
        return bm.abs(dist - self.radius) < atol