import numpy as np

class Exp0013:
    """
    2D Vector Poisson problem on L-shaped domain.
    """

    def __init__(self):
        self.dim = 2

        # 外包矩形
        self.xmin, self.xmax = 0.0, 1.0
        self.ymin, self.ymax = 0.0, 1.0

        # 缺口区域 [0.5,1] × [0.5,1]
        self.notch_xmin, self.notch_xmax = 0.5, 1.0
        self.notch_ymin, self.notch_ymax = 0.5, 1.0

        self.box = [self.xmin, self.xmax, self.ymin, self.ymax]

    # ===============================
    # 基本接口
    # ===============================
    def geo_dimension(self):
        return self.dim

    def domain(self):
        return self.box

    # ===============================
    # 精确解 & 方程
    # ===============================
    def solution(self, p):
        x, y = p[..., 0], p[..., 1]
        pi = np.pi
        u1 = np.sin(pi * x) * np.sin(pi * y)
        u2 = np.cos(pi * x) * np.cos(pi * y)
        return np.stack([u1, u2], axis=-1)

    def source(self, p):
        x, y = p[..., 0], p[..., 1]
        pi = np.pi
        f1 = 2 * pi**2 * np.sin(pi * x) * np.sin(pi * y)
        f2 = 2 * pi**2 * np.cos(pi * x) * np.cos(pi * y)
        return np.stack([f1, f2], axis=-1)

    def dirichlet(self, p):
        return self.solution(p)

    # ===============================
    # L 形区域判定（关键）
    # ===============================
    def is_in_domain(self, p):
        x, y = p[..., 0], p[..., 1]

        in_box = (
            (x >= self.xmin) & (x <= self.xmax) &
            (y >= self.ymin) & (y <= self.ymax)
        )

        in_notch = (
            (x >= self.notch_xmin) & (x <= self.notch_xmax) &
            (y >= self.notch_ymin) & (y <= self.notch_ymax)
        )

        return in_box & (~in_notch)

    def is_dirichlet_boundary(self, p):
        x, y = p[..., 0], p[..., 1]
        atol = 1e-12

        outer = (
            (np.abs(x - self.xmin) < atol) |
            (np.abs(x - self.xmax) < atol) |
            (np.abs(y - self.ymin) < atol) |
            (np.abs(y - self.ymax) < atol)
        )

        notch_left = (
            (np.abs(x - self.notch_xmin) < atol) &
            (y >= self.notch_ymin - atol)
        )

        notch_bottom = (
            (np.abs(y - self.notch_ymin) < atol) &
            (x >= self.notch_xmin - atol)
        )

        return outer | notch_left | notch_bottom
