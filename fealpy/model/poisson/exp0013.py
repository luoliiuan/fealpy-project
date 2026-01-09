from typing import Optional, Sequence
from ...decorator import cartesian
from ...backend import backend_manager as bm
from ...typing import TensorLike
from ...mesher import LshapeMesher  # 替换BoxMesher2d为LshapeMesher


class Exp0013(LshapeMesher):
    """
    2D Vector Poisson problem:

        -Δu = f,  in Ω (L形区域：[0,1]² 挖去右上角 [0.5,1]×[0.5,1] 的正方形)
         u = g,   on ∂Ω

    With manufactured solution:
        u₁(x, y) = sin(πx) sin(πy)
        u₂(x, y) = cos(πx) cos(πy)

    The corresponding source term is:
        f₁(x, y) = 2π² sin(πx) sin(πy)
        f₂(x, y) = 2π² cos(πx) cos(πy)

    Non-homogeneous Dirichlet boundary conditions are applied on all edges.
    """

    def __init__(self):
        # 初始化L形网格：定义基础范围+缺口尺寸（默认缺口为[0.5,1]×[0.5,1]）
        self.lshape_kwargs = {
            "xmin": 0.0, "xmax": 1.0,  # 整体x范围
            "ymin": 0.0, "ymax": 1.0,  # 整体y范围
            "notch_xmin": 0.5, "notch_xmax": 1.0,  # 缺口x范围
            "notch_ymin": 0.5, "notch_ymax": 1.0   # 缺口y范围
        }
        super().__init__(**self.lshape_kwargs)
        # 保留domain兼容属性（可选，用于适配原有逻辑）
        self.box = [0.0, 1.0, 0.0, 1.0]

    def geo_dimension(self) -> int:
        """Return the geometric dimension of the domain."""
        return 2

    def domain(self) -> Sequence[float]:
        """Return the computational domain (L形的外包络盒)."""
        return self.box

    @cartesian
    def solution(self, p: TensorLike) -> TensorLike:
        """Compute exact solution u = (u₁, u₂)."""
        x, y = p[..., 0], p[..., 1]
        pi = bm.pi
        u1 = bm.sin(pi * x) * bm.sin(pi * y)
        u2 = bm.cos(pi * x) * bm.cos(pi * y)
        return bm.stack([u1, u2], axis=-1)

    @cartesian
    def gradient(self, p: TensorLike) -> TensorLike:
        """Compute gradient of solution ∇u: shape (..., 2, 2)."""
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
        """Compute source term f = (f₁, f₂)."""
        x, y = p[..., 0], p[..., 1]
        pi = bm.pi
        f1 = 2 * pi**2 * bm.sin(pi * x) * bm.sin(pi * y)
        f2 = 2 * pi**2 * bm.cos(pi * x) * bm.cos(pi * y)
        return bm.stack([f1, f2], axis=-1)

    @cartesian
    def dirichlet(self, p: TensorLike) -> TensorLike:
        """Dirichlet boundary condition u = g."""
        return self.solution(p)

    @cartesian
    def is_dirichlet_boundary(self, p: TensorLike) -> TensorLike:
        """Check if point is on L形区域的所有边界（外包络盒+缺口内边界）."""
        x, y = p[..., 0], p[..., 1]
        atol = 1e-12  # Absolute tolerance
        
        # 1. 外包络盒的外边界（原正方形边界）
        outer_boundary = (bm.abs(x - 0.0) < atol) | (bm.abs(x - 1.0) < atol) | \
                         (bm.abs(y - 0.0) < atol) | (bm.abs(y - 1.0) < atol)
        
        # 2. L形缺口的内边界（[0.5,1]×[0.5,1]的边界，且在L形区域内）
        in_notch_x_range = (x >= 0.5 - atol) & (x <= 1.0 + atol)
        in_notch_y_range = (y >= 0.5 - atol) & (y <= 1.0 + atol)
        
        notch_left = (bm.abs(x - 0.5) < atol) & in_notch_y_range  # 缺口左边界x=0.5
        notch_bottom = (bm.abs(y - 0.5) < atol) & in_notch_x_range  # 缺口下边界y=0.5
        
        # 总边界：外边界 + 缺口内边界
        return outer_boundary | notch_left | notch_bottom