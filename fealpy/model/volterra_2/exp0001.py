from typing import Sequence

from fealpy.backend import backend_manager as bm
from fealpy.backend import TensorLike
from fealpy.mesher import BoxMesher2d
from fealpy.decorator import cartesian


class IsotropicViscoelastic2D(BoxMesher2d):
    r"""
    各向同性粘弹性 2D 准静态模型（一阶时间），Prony 系列松弛模量。

    PDE：
         ∂_{t} u - 1/2 ∇·[ L(x,0):(∇u + ∇u^T) ]
        = f(x,t) - 1/2 ∇·∫_0^t ∂_s L(x,t-s):(∇u + ∇u^T) ds  in Ω × (0,T],
        u(x,t) = 0         on ∂Ω × (0,T],
        u(x,0) = a(x)      in Ω,
        ∂_t u(x,0) = b(x)  in Ω,

    这里：
    - u: Ω → ℝ^2 为位移；
    - L(t) = 2 μ(t) I^{dev} + 3 κ(t) I^{vol} 为各向同性 4 阶松弛张量；
    - μ(t), κ(t) 由 Prony 系列给出;
     - 无惯性项（ρ ∂_{tt}u 被忽略）.

    本类只提供材料参数、L(t) 及其导数、初值和边界条件。
    """

    def __init__(
        self,
        box: Sequence[float] = (0.0, 1.0, 0.0, 1.0),
        *,
        E_inf: float = 0.9233,
        E_1: float = 0.3636,
        E_2: float = 0.3402,
        g_1: float = 196.2432,
        g_2: float = 389.7191,
        nu: float = 0.25,
        T: float = 1.0,
    ) -> None:
        super().__init__(box=box)

        # 空间与向量维数：2D 位移
        self.GD: int = 2
        self.d: int = 2

        # 物理参数
        
        self.T: float = T

        # 材料参数
        self.nu: float = nu
        self.E_inf: float = E_inf
        self.E_1: float = E_1
        self.E_2: float = E_2
        self.g_1: float = g_1
        self.g_2: float = g_2

        # 预先算好 μ∞, μ_r, κ∞, κ_r
        self._mu_inf = self.E_inf / (2.0 * (1.0 + self.nu))
        self._mu = bm.asarray([
            self.E_1 / (2.0 * (1.0 + self.nu)),
            self.E_2 / (2.0 * (1.0 + self.nu)),
        ])  # shape (2,)

        self._kappa_inf = self.E_inf / (3.0 * (1.0 - 2.0 * self.nu))
        self._kappa = bm.asarray([
            self.E_1 / (3.0 * (1.0 - 2.0 * self.nu)),
            self.E_2 / (3.0 * (1.0 - 2.0 * self.nu)),
        ])  # shape (2,)

        self._g = bm.asarray([self.g_1, self.g_2])  # 松弛时间 g_r

    # ------------------------------------------------------------------
    # 松弛模量 μ(t), κ(t) 以及它们的时间导数
    # ------------------------------------------------------------------
    def mu(self, t: float) -> TensorLike:
        """剪切松弛模量 μ(t)。"""
        t = bm.asarray(t, dtype=float)
        # 注意：t 可以是标量或数组，这里写成向量化形式
        return self._mu_inf + bm.sum(self._mu * bm.exp(-t[..., None] / self._g), axis=-1)

    def kappa(self, t: float) -> TensorLike:
        """体积松弛模量 κ(t)。"""
        t = bm.asarray(t, dtype=float)
        return self._kappa_inf + bm.sum(self._kappa * bm.exp(-t[..., None] / self._g), axis=-1)

    def mu_prime(self, t: float) -> TensorLike:
        r"""μ'(t) = dμ/dt，用于记忆核中的 ∂_t L(t)。"""
        t = bm.asarray(t, dtype=float)
        return bm.sum(
            self._mu * (-1.0 / self._g) * bm.exp(-t[..., None] / self._g),
            axis=-1,
        )

    def kappa_prime(self, t: float) -> TensorLike:
        r"""κ'(t) = dκ/dt。"""
        t = bm.asarray(t, dtype=float)
        return bm.sum(
            self._kappa * (-1.0 / self._g) * bm.exp(-t[..., None] / self._g),
            axis=-1,
        )

    # ------------------------------------------------------------------
    # 各向同性 4 阶张量 L(t) = 2 μ I^{dev} + 3 κ I^{vol}.
    # ------------------------------------------------------------------
    def _I_vol(self) -> TensorLike:
        """各向同性体积投影 I^{vol}_{ijkl} = 1/3 δ_{ij} δ_{kl}。"""
        GD = self.GD
        I = bm.eye(GD)                  # (GD, GD)
        Iij = I[:, :, None, None]       # (GD, GD, 1, 1)
        Ikl = I[None, None, :, :]       # (1, 1, GD, GD)
        return (1.0 / 3.0) * Iij * Ikl  # (GD, GD, GD, GD)

    def _I_dev(self) -> TensorLike:
        r"""偏应力投影 I^{dev}_{ijkl}."""
        GD = self.GD
        I = bm.eye(GD)  # (GD, GD)

        # δ_{ik} δ_{jl}
        Iik_jl = I[:, None, :, None] * I[None, :, None, :]
        # δ_{il} δ_{jk}
        Iil_jk = I[:, None, None, :] * I[None, :, :, None]
        I_sym = 0.5 * (Iik_jl + Iil_jk)

        I_vol = self._I_vol()
        return I_sym - I_vol

    def L4(self, t: float) -> TensorLike:
        r"""
        返回 L(t) 的 4 阶各向同性张量，shape = (GD, GD, GD, GD)。
        L(t) = 2 μ(t) I^{dev} + 3 κ(t) I^{vol}.
        """
        mu_t = self.mu(t)        # 可以是标量或数组
        kappa_t = self.kappa(t)

        I_dev = self._I_dev()    # (GD,GD,GD,GD)
        I_vol = self._I_vol()

        # 允许 t 是标量：此时 mu_t, kappa_t 也是标量
        # 如果以后让 t 是数组，也可以用[..., None,None,None,None] broadcast
        return 2.0 * mu_t * I_dev + 3.0 * kappa_t * I_vol

    def dL4_dt(self, t: float) -> TensorLike:
        r"""
        L'(t) = 2 μ'(t) I^{dev} + 3 κ'(t) I^{vol}.

        注意：你的 Volterra 核里用的是 ∂_s L(x, t-s)，
        如果定义 tlag = t - s，则 ∂_s L(t-s) = -L'(tlag)。
        这里先给 L'(t)，具体加不加负号在构造 B4 的时候选。
        """
        mu_t = self.mu_prime(t)
        kappa_t = self.kappa_prime(t)

        I_dev = self._I_dev()
        I_vol = self._I_vol()
        return 2.0 * mu_t * I_dev + 3.0 * kappa_t * I_vol

    def A4(self, tlag: float) -> TensorLike:
        r"""A(t) = L(t)
        A4(tlag) = (2L_{klij}(tlag))/2.
        各向同性情形下 L_{ijkl}=L_{klij}=L_{lkij}，
        所以 L_sym(tlag) = 2L(tlag)/2。
        """
        A4 = self.L4(tlag)
        return A4 

    def B4(self, tlag: float) -> TensorLike:
        r"""B(t) = -∂_t L(t)
        对应记忆核中的 (2L_{klij})/2 对 tlag 的导数。
        各向同性下仍然是 2L'(tlag)/2。
        """
        dL = self.dL4_dt(tlag)
        return -2.0 * dL 

    # ------------------------------------------------------------------
    # 初始位移、初始速度、体力载荷和边界条件
    # ------------------------------------------------------------------
    @cartesian
    def initial_displacement(self, p: TensorLike) -> TensorLike:
        r"""
        初始位移 a(x) = (0, 0)。
        """
        x = p[..., 0]
        y = p[..., 1]
        zeros = bm.zeros_like(x)
        return bm.stack([zeros, zeros], axis=-1)  # (..., 2)

    
    @cartesian
    def initial_velocity(self, p: TensorLike) -> TensorLike:
        r"""
        初始速度 b(x) = (0, 0)。
        """
        x = p[..., 0]
        zeros = bm.zeros_like(x)
        return bm.stack([zeros, zeros], axis=-1)
    

    @cartesian
    def source(self, p: TensorLike, t: float) -> TensorLike:
        r"""
        体力载荷 f(x,t) = (10, 0)，source(x,t) = (10, 0)。
        """
        x = p[..., 0]
        ones = bm.ones_like(x)
        f1 =  ones * -5.0
        f2 = bm.zeros_like(x) 
        return bm.stack([f1, f2], axis=-1)

    @cartesian
    def dirichlet(self, p: TensorLike, t: float) -> TensorLike:
        r"""
        齐次 Dirichlet 边界：u = 0。
        """
        x = p[..., 0]
        zeros = bm.zeros_like(x)
        return bm.stack([zeros, zeros], axis=-1)

    @cartesian
    def is_dirichlet_boundary(self, p: TensorLike) -> TensorLike:
        r"""
        整个 ∂Ω 都是 Dirichlet 边界。
        """
        x = p[..., 0]
        y = p[..., 1]
        xmin, xmax, ymin, ymax = self.box
        eps = 1e-12
        flag = (bm.abs(x - xmin) < eps) | (bm.abs(x - xmax) < eps) \
               | (bm.abs(y - ymin) < eps) | (bm.abs(y - ymax) < eps)
        return flag
