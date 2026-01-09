from typing import Sequence

from fealpy.backend import backend_manager as bm
from fealpy.backend import TensorLike
from fealpy.mesher import BoxMesher2d
from fealpy.decorator import cartesian


class ExactIsotropicViscoelastic2D(BoxMesher2d):
    r"""
    各向同性粘弹性 2D 准静态模型（一阶时间），Prony 系列松弛模量，并给出一个具有精确解的测试算例。

    PDE：
         ∂_{t} u
        - 1/2 ∇·[ L(0):(∇u + ∇u^T) ]
        = f(x,t)- 1/2 ∇·∫_0^t ∂_s L(t-s):(∇u + ∇u^T) ds   in Ω × (0,T],
        u(x,t) = 0         on ∂Ω × (0,T],
        u(x,0) = a(x)      in Ω,
        ∂_t u(x,0) = b(x)  in Ω.
        

    这里：
    - u: Ω → ℝ^2 为位移；
    - L(t) = 2 μ(t) I^{dev} + 3 κ(t) I^{vol} 为各向同性 4 阶松弛张量；
    - μ(t), κ(t) 由 Prony 系列给出；
    - 本文件中构造的精确解为
        u_ex(x,t) = ψ(t) ζ(x) (1,1)^T,
        ψ(t) = 1 - e^{-t},
        ζ(x_1,x_2) = sin(π x_1) sin(π x_2),
      其对应的初值和体力项 f(x,t) 由解析计算给出。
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

        # 松弛时间 g_r（ μ 和 κ 共享同一组 g_r）
        self._g = bm.asarray([self.g_1, self.g_2])

        # 一个 π 和 π^2 常数（方便下面使用）
        self._pi = bm.asarray(3.141592653589793, dtype=float)
        self._pi2 = self._pi * self._pi

    # ------------------------------------------------------------------
    # 松弛模量 μ(t), κ(t) 以及它们的时间导数
    # ------------------------------------------------------------------
    def mu(self, t: float) -> TensorLike:
        """剪切松弛模量 μ(t)。"""
        t = bm.asarray(t, dtype=float)
        return self._mu_inf + bm.sum(self._mu * bm.exp(-t[..., None] / self._g), axis=-1)

    def kappa(self, t: float) -> TensorLike:
        """体积松弛模量 κ(t)。"""
        t = bm.asarray(t, dtype=float)
        return self._kappa_inf + bm.sum(self._kappa * bm.exp(-t[..., None] / self._g), axis=-1)

    def mu_prime(self, t: float) -> TensorLike:
        r"""μ'(t) = dμ/dt。"""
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
        r"""偏应力投影 I^{dev}_{ijkl}。"""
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
        mu_t = self.mu(t)
        kappa_t = self.kappa(t)

        I_dev = self._I_dev()
        I_vol = self._I_vol()

        return 2.0 * mu_t * I_dev + 3.0 * kappa_t * I_vol

    def dL4_dt(self, t: float) -> TensorLike:
        r"""
        L'(t) = 2 μ'(t) I^{dev} + 3 κ'(t) I^{vol}.

        注意：Volterra 核里用的是 ∂_s L(t-s)，
        若令 tlag = t - s，则 ∂_s L(t-s) = -L'(tlag)。
        这里先给 L'(t)，具体加不加负号在 B4 中处理。
        """
        mu_t = self.mu_prime(t)
        kappa_t = self.kappa_prime(t)

        I_dev = self._I_dev()
        I_vol = self._I_vol()
        return 2.0 * mu_t * I_dev + 3.0 * kappa_t * I_vol


    #------------------------------------------------------------------
    # 空间算子核（一阶模型：不再除以 rho）
    # ------------------------------------------------------------------
    def A4(self, tlag: float) -> TensorLike:
        r"""
        A4(tlag) = L(tlag).

        对应我们在推导中使用的
        A_{ijkl}(t) = (L_{ijkl}(t) + L_{ijlk}(t))/(2)，
        对各向同性材料可化简为 L(t) 的形式。
        """
        A4 = self.L4(tlag)
        return A4 

    def B4(self, tlag: float) -> TensorLike:
        r"""
        对应记忆核中的张量系数，和 ∂_s L(t-s) 相关。

        这里给出的是
            B4(tlag) ≈ -2 L'(tlag),
        具体系数与符号应与时间离散实现保持一致。
        """
        dL = self.dL4_dt(tlag)
        return -2.0 * dL 

    # ------------------------------------------------------------------
    # 精确解及其时间导数（用于验证）
    # ------------------------------------------------------------------
    @cartesian
    def exact_solution(self, p: TensorLike, t: float) -> TensorLike:
        r"""
        精确解：
            u_ex(x,t) = ψ(t) ζ(x) (1,1)^T,
            ψ(t) = 1 - e^{-t},
            ζ(x_1,x_2) = sin(π x_1) sin(π x_2).
        """
        t = bm.asarray(t, dtype=float)
        x = p[..., 0]
        y = p[..., 1]

        zeta = bm.sin(self._pi * x) * bm.sin(self._pi * y)
        psi = 1.0 - bm.exp(-t)

        val = psi * zeta    # 可以广播到空间维度
        return bm.stack([val, val], axis=-1)

    @cartesian
    def exact_solution_t(self, p: TensorLike, t: float) -> TensorLike:
        r"""
        精确解的一阶时间导数：
            ∂_t u_ex = ψ'(t) ζ (1,1)^T,
            ψ'(t) = e^{-t}.
        """
        t = bm.asarray(t, dtype=float)
        x = p[..., 0]
        y = p[..., 1]

        zeta = bm.sin(self._pi * x) * bm.sin(self._pi * y)
        psi_t = bm.exp(-t)

        val = psi_t * zeta
        return bm.stack([val, val], axis=-1)

   

    # ------------------------------------------------------------------
    # 初始位移、初始速度、体力载荷（与精确解匹配）
    # ------------------------------------------------------------------
    @cartesian
    def initial_displacement(self, p: TensorLike) -> TensorLike:
        r"""
        初始位移 a(x) = u_ex(x,0) = 0.
        """
        x = p[..., 0]
        zeros = bm.zeros_like(x)
        return bm.stack([zeros, zeros], axis=-1)

    @cartesian
    def initial_velocity(self, p: TensorLike) -> TensorLike:
        r"""
        初始速度 b(x) = ∂_t u_ex(x,0)
                      = ζ(x) (1,1)^T,
        其中 ζ(x_1,x_2) = sin(π x_1) sin(π x_2)。
        """
        x = p[..., 0]
        y = p[..., 1]

        zeta = bm.sin(self._pi * x) * bm.sin(self._pi * y)
        return bm.stack([zeta, zeta], axis=-1)
    
    @cartesian
    def initial_accelerate(self, p: TensorLike) -> TensorLike:
        r"""
        加速度 ∂_{tt} u_ex(x,0).
        """
        x = p[..., 0]

        zeros = bm.zeros_like(x)
        return bm.stack([zeros, zeros], axis=-1)

    @cartesian
    def source(self, p: TensorLike, t: float) -> TensorLike:
        r"""
        体力载荷项对应的右端：
            
            - 1/2 ∇·[L(0):(∇u + ∇u^T)]
            + 1/2 ∫_0^t ∇·[∂_s L(t-s):(∇u + ∇u^T)] ds = f(x,t),

        本方法返回的是 f(x,t)，即前面推导中的 f：
            ( f)_1 = ( f)_2 = mass + elastic + memory,
        其中 mass = -e^{-t} ζ(x)，后两项由 μ(t), κ(t), μ_r, κ_r 以及 g_r 的显式表达给出。
        """
        t = bm.asarray(t, dtype=float)

        x = p[..., 0]
        y = p[..., 1]

        # 空间基函数 ζ(x) 和 cos(πx_1)cos(πx_2)
        zeta = bm.sin(self._pi * x) * bm.sin(self._pi * y)
        cxy = bm.cos(self._pi * x) * bm.cos(self._pi * y)

        psi = 1.0 - bm.exp(-t)      # ψ(t)
        exp_t = bm.exp(-t)          # e^{-t}

        # 质量项：∂_{tt} u_ex = -e^{-t} ζ (1,1)^T
        mass = -exp_t * zeta        # 对每个分量相同

        # μ(0), κ(0)
        mu0 = self.mu(0.0)          # 可能是标量或 shape (1,)
        kappa0 = self.kappa(0.0)
        lam0 = kappa0 - (2.0 / 3.0) * mu0  # λ(0) = κ(0) - 2/3 μ(0)

        # “弹性”部分（A(0) 对应的项，已经在推导中写成 ∇·[A(0):∇u] 的形式）
        # 这里直接使用你最后的组合：
        # π^2ψ(t)[μ(0)[-3ζ + coscos] + (κ(0) - 2/3 μ(0))[-ζ + coscos]]
        elastic = self._pi2 * psi *(
            mu0 * (-3.0 * zeta + cxy)
            +lam0 * (-zeta + cxy)
        ) 

        # 记忆项的显式表达：
        # 先构造 φ_r(t) = 1 + (g_r e^{-t/g_r} - e^{-t}) / (1 - g_r)
        g = self._g          # (R,)
        mu_r = self._mu      # (R,)
        kappa_r = self._kappa

        phi = 1.0 + (g * bm.exp(-t[..., None] / g) - exp_t[..., None]) / (1.0 - g)

        # Σ μ_r φ_r(t) 和 Σ κ_r φ_r(t)
        S_mu = bm.sum(mu_r * phi, axis=-1)      # shape 与 t 一致
        S_kappa = bm.sum(kappa_r * phi, axis=-1)

        # 记忆项（对应你最后一行的两个和式）
        memory = -self._pi2*(
            -S_mu * (-3.0 * zeta + cxy)
            +(-S_kappa + (2.0 / 3.0) * S_mu) * (-zeta + cxy)
        ) 

        val = mass - elastic + memory
        return bm.stack([val, val], axis=-1)

    # ------------------------------------------------------------------
    # 边界条件：整个边界为齐次 Dirichlet，与精确解一致
    # ------------------------------------------------------------------
    @cartesian
    def dirichlet(self, p: TensorLike, t: float) -> TensorLike:
        r"""
        齐次 Dirichlet 边界：u = 0。
        （精确解在 [0,1]^2 的边界上确实为 0）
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
