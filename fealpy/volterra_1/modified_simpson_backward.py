from math import floor

from ..backend import backend_manager as bm
from ..typing import TensorLike

class ModifiedSimpsonBackward3Level:
    r"""Three-level time-convolution weights based on a modified
    Simpson–trapezoid–rectangle rule.

    A single scaling parameter
        c = floor(tau^{-1/4})
    is introduced, and the three time steps are

        tau1 = tau, left-rectangle rule,
        tau2 = c^2 * tau, composite trapezoidal rule,
        tau3 = c^3 * tau, composite Simpson rule.
    """



    def __init__(self, tau: float, N: int, *, atol: float = 1.0e-12) -> None:
        r"""
        Parameters
        ----------
        tau : float
            Base time step :math:`\tau = \tau_1`.
        N : int
            Number of time steps. The time grid is :math:`t_n = n\tau` for
            :math:`n = 0,\dots,N`.
        atol : float, optional
            Tolerance for mapping non-uniform nodes :math:`\bar t_k` back to the
            uniform grid :math:`t_m = m\tau`.
        """
        if tau <= 0.0:
            raise ValueError("tau must be positive.")
        if N <= 0:
            raise ValueError("N must be a positive integer.")

        self.tau = float(tau)
        self.N = int(N)
        self.atol = float(atol)
        self.c = self._compute_c(self.tau)

        # lazy storage for the full weight matrix omega_{n,m}
        self._omega: TensorLike | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def time_weights_all(self) -> TensorLike:
        r"""Return the full lower-triangular weight matrix.

        Returns
        -------
        omega : TensorLike
            A 2D tensor of shape ``(N+1, N+1)`` with
            :math:`\omega_{n,m}` stored in ``omega[n, m]`` for ``0 <= m < n``.
            Entries with ``m >= n`` are zero.
        """
        if self._omega is None:
            self._omega = self._build_omega()
        return self._omega

    def time_weights(self, n: int) -> TensorLike:
        r"""Return the weights :math:`\{\omega_{n,m}\}_{m=0}^{n-1}` for a fixed time level.

        Parameters
        ----------
        n : int
            Time level index with ``1 <= n <= N``.

        Returns
        -------
        w : TensorLike
            1D tensor of length ``n`` containing
            :math:`\omega_{n,0},\dots,\omega_{n,n-1}`.
        """
        if not (1 <= n <= self.N):
            raise ValueError(f"n must be in [1, {self.N}], got n={n}")
        omega = self.omega_matrix()
        return omega[n, :n]  

    __call__ = time_weights

    # ------------------------------------------------------------------
    # Internal 
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_c(tau: float) -> int:
        """Compute c = floor(tau^{-1/4}), with a safeguard c >= 1."""
        c = int(floor(tau ** (-0.25)))
        return max(c, 1)

    def _build_nodes_for_level(self, n: int):
        """Construct non-uniform quadrature nodes {bar_t_k} on [0, t_n].

        Returns
        -------
        bar_t : list[float]
            Nodes bar_t[k], k=0,...,m1n, with bar_t[m1n] = t_n.
         m3n, m2n, m1n : int
            Indices separating the three levels.
        tau1, tau2, tau3 : float
            Step sizes on the three levels.
        """
        tau1 = self.tau
        c = self.c
        tau2 = c * c * tau1 # c^2 * tau
        tau3 = c * tau2  # c^3 * tau
        

        tn = n * tau1
        atol = self.atol

        # -------------------------
        # Level 3: step tau3, composite Simpson on [0, t_n)
        # -------------------------
        if tau3 <= 0.0:
            raise RuntimeError("tau3 must be positive. Check tau and c.")

        # largest m such that m*tau3 < t_n (ignore parity first)
        m3_max = int((tn - atol) / tau3)
        if m3_max < 0:
            m3n = 0
        else:
            m3n = m3_max if (m3_max % 2 == 0) else m3_max - 1
            if m3n < 0:
                m3n = 0
        # bar_t_k = k * tau3, k=0,...,m3n
        bar_t = [k * tau3 for k in range(m3n + 1)]

        # -------------------------
        # Level 2: step tau2, composite trapezoid on [bar_t[m3n], t_n)
        # -------------------------
        t3_start = bar_t[m3n]
        L2 = tn - t3_start
        if L2 > atol:
            k2_max = int((L2 - atol) / tau2)
        else:
            k2_max = 0

        for k in range(1, k2_max + 1):
            bar_t.append(t3_start + k * tau2)

        m2n = m3n + k2_max

        

        # -------------------------
        # Level 1: step tau1, left rectangle on [bar_t[m2n], t_n]
        # -------------------------
        t2_start = bar_t[m2n]
        L1 = tn - t2_start
        if L1 > atol:
            k1_max = int((L1 - atol) / tau1)
        else:
            k1_max = 0

        for k in range(1, k1_max + 1):
            bar_t.append(t2_start + k * tau1)

        # Ensure last node is exactly t_n
        if abs(bar_t[-1] - tn) > atol:
            bar_t.append(tn)
        else:
            bar_t[-1] = tn

        m1n = len(bar_t) - 1
        return bar_t,  m3n, m2n, m1n, tau1, tau2, tau3

    @staticmethod
    def _compute_alpha_for_level(
        bar_t,
        m3n: int, m2n: int, m1n: int,
        tau1: float, tau2: float, tau3: float, 
    ):
        """Compute intermediate quadrature weights alpha_k at nodes bar_t[k]."""
        n_bar = m1n + 1
        alpha = [0.0] * n_bar

        # -------------------------
        # Level 3: composite Simpson on [0, bar_t[m3n]]
        # -------------------------
        num_S = m3n // 2
        for j in range(1, num_S + 1):
            k0 = 2 * j - 2
            k1 = 2 * j - 1
            k2 = 2 * j
            alpha[k0] += tau3 / 3.0
            alpha[k1] += 4.0 * tau3 / 3.0
            alpha[k2] += tau3 / 3.0

        # -------------------------
        # Level 2: composite trapezoid with step tau2
        # -------------------------
        for m in range(m3n + 1, m2n + 1):
            alpha[m - 1] += tau2 / 2.0
            alpha[m] += tau2 / 2.0

        
        # -------------------------
        # Level 1: left rectangle with step tau1
        # -------------------------
        for m in range(m2n, m1n):
            alpha[m] += tau1

        return alpha

    def _build_omega(self) -> TensorLike:
        """Assemble the full weight matrix omega_{n,m}."""
        N = self.N
        tau1 = self.tau
        atol = self.atol

        omega = bm.zeros((N + 1, N + 1), dtype=bm.float64)

        for n in range(1, N + 1):
            # 1) 构造 [0, t_n] 上的非均匀节点 bar_t_k
            bar_t, m3n, m2n, m1n, tau1, tau2, tau3 = \
                self._build_nodes_for_level(n)

            # 2) 计算局部权重 alpha_k（对应 g(bar_t_k)）
            alpha = self._compute_alpha_for_level(
                bar_t,  m3n, m2n, m1n, tau1, tau2, tau3
            )

            # 3) 把 bar_t_k = m_k * tau1 映射回均匀网格索引 m_k
            #    然后累加到 omega[n, m_k]
            for k in range(m1n):  # k = m1n 对应 t_n，不需要权重
                tk = bar_t[k]
                m_real = tk / tau1
                m_idx = int(round(m_real))
                if abs(m_idx - m_real) > 10 * atol:
                    raise RuntimeError(
                        f"bar_t[{k}] = {tk} is not an integer multiple "
                        f"of tau = {tau1}."
                    )
                if 0 <= m_idx < n:
                    omega[n, m_idx] = omega[n, m_idx] + alpha[k]

        return omega
