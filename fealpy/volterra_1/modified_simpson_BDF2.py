from math import floor

from ..backend import backend_manager as bm
from ..typing import TensorLike

import warnings

class ModifiedSimpsonBackward2Level:
    r"""Two-level time-convolution weights based on a modified
    Simpson–trapezoid–rectangle rule.

    A single scaling parameter
        m = floor(tau^{-1/42})
    is introduced, and the three time steps are

        tau1 = tau, left-rectangle rule, composite trapezoidal rule,
        tau2 = m * tau, composite Simpson rule.
        
    The integration on [0, t_n] is split as
        [0, bar_t_{j_n}]      : composite Simpson with step tau2,
        [bar_t_{j_n}, t_{n-1}]: composite trapezoidal with step tau,
        [t_{n-1}, t_n]        : left rectangle.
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
        self.m = self._compute_m(self.tau)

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
        warnings.warn(
        "time_weights_all() is not recommended for BDF2 + Volterra. "
        "Use time_weights(n) instead.",
        RuntimeWarning
         )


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
        omega = self.time_weights_all()
        w = omega[n, :n].copy()

    # -------- 新增：截断最近的权重 --------
    # 最近 L 个时间层不用 Simpson
        L = max(2, int(self.m))   # 至少覆盖 BDF2 的历史

        for k in range(n - L, n):
         if k >= 0:
          w[k] = 0.0

        return w 

    __call__ = time_weights

    # ------------------------------------------------------------------
    # Internal 
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_m(tau: float) -> int:
        """Compute m = floor(tau^{-1/2}), with a safeguard m >= 1."""
        m = int(floor(tau ** (-0.5)))
        return max(m, 1)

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
        m = self.m
        tau2 = m * tau1 
        
        

        tn = n * tau1
        atol = self.atol

        # -------------------------
        # Level 3: step tau2, composite Simpson on [0, bar_t_{j_n})
        # -------------------------
        if tau2 <= 0.0:
            raise RuntimeError("tau2 must be positive. Check tau and m.")

        # Require bar_t_{j_n} < t_{n-1}
        m2_max = int((tn - tau1 - atol) / tau2)
        if m2_max < 0:
            m2n = 0
        else:
            m2n = m2_max if (m2_max % 2 == 0) else m2_max - 1
            if m2n < 0:
                m2n = 0
        # bar_t_k = k * tau2, k=0,...,m3n
        bar_t = [k * tau2 for k in range(m2n + 1)]

        # -------------------------
        # Level 2: step tau2, composite trapezoid on [bar_t_{j_n}, t_{n-1}]
        # -------------------------
        t2_start = bar_t[m2n]
        L = (tn - tau1) - t2_start
        if L > atol:
            k1_max = int((L - atol) / tau1)
        else:
            k1_max = 0

        for k in range(1, k1_max + 1):
            bar_t.append(t2_start + k * tau1)

       

        

        

        # Ensure last node is exactly t_n
        if abs(bar_t[-1] - (tn - tau1)) > atol:
            bar_t.append(tn - tau1)
        else:
            bar_t[-1] = tn

        m1n = len(bar_t) - 1
        return bar_t,   m2n, m1n, tau1, tau2

    @staticmethod
    def _compute_alpha_for_level(
        bar_t,
        m2n: int, m1n: int,
        tau1: float, tau2: float, 
    ):
        """Compute intermediate quadrature weights alpha_k at nodes bar_t[k]."""
        n_bar = m1n + 1
        alpha = [0.0] * n_bar

        # -------------------------
        # Level 3: composite Simpson on [0, bar_t_{j_n}]
        # -------------------------
        num_S = m2n // 2
        for j in range(1, num_S + 1):
            k0 = 2 * j - 2
            k1 = 2 * j - 1
            k2 = 2 * j
            alpha[k0] += tau2 / 3.0
            alpha[k1] += 4.0 * tau2 / 3.0
            alpha[k2] += tau2 / 3.0

        # -------------------------
        # Level 2: composite trapezoid with step tau on [bar_t_{j_n}, t_{n-1}]
        # -------------------------
        for m in range(m2n + 1, m1n + 1):
            alpha[m - 1] += tau1 / 2.0
            alpha[m] += tau1 / 2.0

        
        # -------------------------
        # Level 1: left rectangle with step tau1 on [t_{n-1}, t_n]
        # -------------------------
        
        alpha[m1n - 1] += tau1

        return alpha

    def _build_omega(self) -> TensorLike:
        """Assemble the full weight matrix omega_{n,m}."""
        N = self.N
        tau1 = self.tau
        atol = self.atol

        omega = bm.zeros((N + 1, N + 1), dtype=bm.float64)

        for n in range(1, N + 1):
            # 1) 构造 [0, t_n] 上的非均匀节点 bar_t_k
            bar_t,  m2n, m1n, tau1, tau2 = \
                self._build_nodes_for_level(n)

            # 2) 计算局部权重 alpha_k（对应 g(bar_t_k)）
            alpha = self._compute_alpha_for_level(
                bar_t,   m2n, m1n, tau1, tau2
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
