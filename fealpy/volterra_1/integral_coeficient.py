from __future__ import annotations

from typing import Callable, Optional

from fealpy.backend import backend_manager as bm
from fealpy.backend import TensorLike
from fealpy.typing import CoefLike
from fealpy.mesh.mesh_base import HomogeneousMesh
from fealpy.functionspace.space import FunctionSpace as _FS
from fealpy.functional import bilinear_integral
from fealpy.utils import process_coef_func
from fealpy.fem.integrator import LinearInt, OpInt, CellInt, enable_cache
from fealpy.decorator.variantmethod import variantmethod


class TensorCoefficient:
    r"""
    Helper 类：把三种高阶核 T4, T3, T2 做维度压缩，变成 FEALPy 可用的 coef 函数。

    参数
    ----
    GD : int
        空间维度（梯度维度），例如二维问题 GD=2。
    d : int
        向量未知量的维度，例如位移场 (u_1, ..., u_d)。
    T4_fun : callable 或 Tensor, optional
        若为 callable，要求签名为 ``T4_fun(ps, tlag)`` ，其中

            * ``ps``: 物理积分点，形状 (C, Q, GD)
            * ``tlag``: 时间滞后 t_n - t_m

        返回尾部形状为 (GD, d, GD, d) 或 (C, Q, GD, d, GD, d) 的张量。
        若传入的是一个张量（非 callable），则视为“与时间和空间无关”的常数张量，
        其形状必须是 (GD, d, GD, d)。
    T3_fun : callable 或 Tensor, optional
        类似 T4_fun，只是张量阶数为 3，尾部形状为 (GD, d, d) 或 (C, Q, GD, d, d)。
    T2_fun : callable 或 Tensor, optional
        质量/零阶项核，尾部形状为 (d, d) 或 (C, Q, d, d)。

    说明
    ----
    - 所有 coef 函数都会被标记为 ``coordtype = "cartesian"`` ，
      这样 ``process_coef_func`` 会将物理坐标(ps)传入。
    - 内部会自动做广播，将 T4/T3/T2 统一扩展到 (C, Q, ...) 形式，
      其中 C 为单元数，Q 为单元上的积分点数。
    """

    def __init__(
        self,
        GD: int,
        d: int,
        T4_fun: Optional[Callable[[TensorLike, float], TensorLike]] = None,
        T3_fun: Optional[Callable[[TensorLike, float], TensorLike]] = None,
        T2_fun: Optional[Callable[[TensorLike, float], TensorLike]] = None,
    ) -> None:
        self.GD = GD
        self.d = d

        # 允许传入“真正的函数”或“常数张量”两种形式
        self.T4_fun = self._wrap_as_callable(T4_fun)
        self.T3_fun = self._wrap_as_callable(T3_fun)
        self.T2_fun = self._wrap_as_callable(T2_fun)

    # ------------------------------------------------------------------
    # 内部工具：把可能是张量的 T*_fun 包装成 callable(ps, tlag)
    # ------------------------------------------------------------------
    def _wrap_as_callable(
        self,
        maybe_fun: Optional[Callable[[TensorLike, float], TensorLike] | TensorLike],
    ) -> Optional[Callable[[TensorLike, float], TensorLike]]:
        if maybe_fun is None:
            return None

        if callable(maybe_fun):
            # 用户自己传进来的函数，直接用
            return maybe_fun  # type: ignore[return-value]

        # 否则视作常数张量：与 ps, tlag 都无关
        const_val = bm.asarray(maybe_fun)

        def _const_fun(ps: TensorLike, tlag: float) -> TensorLike:  # noqa: ARG001
            return const_val

        return _const_fun

    # ------------------------------------------------------------------
    # 内部工具：把核值广播到 (C, Q, ...) 上
    # ------------------------------------------------------------------
    def _broadcast_to_cells_q(
        self,
        val: TensorLike,
        ps: TensorLike,
        tail_ndim: int,
    ) -> TensorLike:
        r"""
        把 val 广播成与 ps 匹配的 (C, Q, *tail_shape)。

        参数
        ----
        val
            T*_fun 返回的原始张量，最后 ``tail_ndim`` 个维度是张量指标。
        ps
            物理积分点，形状为 (C, Q, GD)。
        tail_ndim
            val 尾部张量指标的维度个数。

        返回
        ----
        TensorLike
            形状为 (C, Q, *tail_shape) 的张量。
        """
        val = bm.asarray(val)
        ps = bm.asarray(ps)
        if ps.ndim != 3:
            raise ValueError(
                f"ps must have shape (C, Q, GD), got {ps.shape!r}"
            )
        cnum, qnum, _gd = ps.shape

        if val.ndim == tail_ndim:
            # 纯张量，不含 C, Q
            tail_shape = val.shape
            val = bm.broadcast_to(val, (cnum, qnum) + tail_shape)
        elif val.ndim == tail_ndim + 1 and val.shape[0] == qnum:
            # (Q, *tail) -> (C, Q, *tail)
            tail_shape = val.shape[1:]
            val = bm.broadcast_to(val, (cnum, qnum) + tail_shape)
        elif val.ndim == tail_ndim + 2 and val.shape[0] == cnum and val.shape[1] == qnum:
            # 已经是 (C, Q, *tail)
            pass
        else:
            raise ValueError(
                f"Cannot broadcast kernel value with shape {val.shape!r} "
                f"to match ps.shape={ps.shape!r} (tail_ndim={tail_ndim})."
            )
        return val

    # ------------------------------------------------------------------
    # 对外接口：给定时间滞后 tlag，构造 T4/T3/T2 对应的 coef 函数
    # ------------------------------------------------------------------
    def make_T4_coef(self, tlag: float) -> Callable[[TensorLike], TensorLike]:
        r"""
        构造 T4 的 coef 函数，用在 ScalarDiffusionIntegrator 等上。

        返回的 callable 接受物理积分点 ps (C, Q, GD)，
        输出形状 (C, Q, d*GD, d*GD)，即一个“矩阵系数”形式。

        具体步骤：
        - 用户提供的 T4_fun 返回 (GD, d, GD, d) 或 (C, Q, GD, d, GD, d)
        - 通过 _broadcast_to_cells_q 扩展到 (C, Q, GD, d, GD, d)
        - 重排为 (C, Q, d, GD, d, GD)
        - 再把 (d,GD) 和 (d,GD) 各自展平为 d*GD，得到 (C, Q, d*GD, d*GD)
        """
        if self.T4_fun is None:
            raise ValueError("T4_fun is not provided for TensorCoefficient.")

        GD, d = self.GD, self.d
        T4_fun = self.T4_fun

        def coef(ps: TensorLike) -> TensorLike:
            # ps: (C, Q, GD)
            ps_arr = bm.asarray(ps)
            cnum, qnum, _ = ps_arr.shape

            raw = T4_fun(ps_arr, tlag)
            # 广播到 (C, Q, GD, d, GD, d) = (C, Q, z, a, y, b)
            raw = self._broadcast_to_cells_q(raw, ps_arr, tail_ndim=4)

            if raw.shape[-4:] != (GD, d, GD, d):
                raise ValueError(
                    "T4_fun must return tensor with trailing shape "
                    f"(GD, d, GD, d) = ({GD}, {d}, {GD}, {d}), "
                    f"got trailing shape {raw.shape[-4:]!r}."
                )

            # 当前 raw: (C, Q, z, a, y, b)
            # 重排成 (C, Q, a, z, b, y) = (C, Q, d, GD, d, GD)
            raw = bm.transpose(raw, (0, 1, 3, 2, 5, 4))

            # 再把 (a, z) 和 (b, y) 各自展平到一个维度：
            # (C, Q, d, GD, d, GD) -> (C, Q, d*GD, d*GD)
            raw = bm.reshape(raw, (cnum, qnum, d * GD, d * GD))
            return raw

        coef.coordtype = "cartesian"  # type: ignore[attr-defined]
        return coef

    def make_T3_coef(self, tlag: float) -> Callable[[TensorLike], TensorLike]:
        r"""
        构造 T3 的 coef 函数，对应混合型项 (T3 : ∇u, v)。

        返回的 callable 接受 ps (C, Q, GD)，
        输出形状 (C, Q, d*GD, d)，矩阵第一维索引 (a,z) 展平，
        第二维为向量分量索引 b。

        具体步骤：
        - T3_fun 返回 (GD, d, d) 或 (C, Q, GD, d, d)
        - 广播到 (C, Q, GD, d, d) = (C, Q, z, a, b)
        - 重排为 (C, Q, a, z, b) = (C, Q, d, GD, d)
        - 展平 (a,z) -> d*GD，得到 (C, Q, d*GD, d)
        """
        if self.T3_fun is None:
            raise ValueError("T3_fun is not provided for TensorCoefficient.")

        GD, d = self.GD, self.d
        T3_fun = self.T3_fun

        def coef(ps: TensorLike) -> TensorLike:
            ps_arr = bm.asarray(ps)
            cnum, qnum, _ = ps_arr.shape

            raw = T3_fun(ps_arr, tlag)
            # 广播到 (C, Q, GD, d, d) = (C, Q, z, a, b)
            raw = self._broadcast_to_cells_q(raw, ps_arr, tail_ndim=3)

            if raw.shape[-3:] != (GD, d, d):
                raise ValueError(
                    "T3_fun must return tensor with trailing shape "
                    f"(GD, d, d) = ({GD}, {d}, {d}), got {raw.shape[-3:]!r}."
                )

            # (C, Q, z, a, b) -> (C, Q, a, z, b) = (C, Q, d, GD, d)
            raw = bm.transpose(raw, (0, 1, 3, 2, 4))

            # (C, Q, d, GD, d) -> (C, Q, d*GD, d)
            raw = bm.reshape(raw, (cnum, qnum, d * GD, d))
            return raw

        coef.coordtype = "cartesian"  # type: ignore[attr-defined]
        return coef

    def make_T2_coef(self, tlag: float) -> Callable[[TensorLike], TensorLike]:
        r"""
        构造 T2 的 coef 函数，对应质量型项 (T2 u, v)。

        返回的 callable 接受 ps (C, Q, GD)，
        输出形状 (C, Q, d, d) 的矩阵系数。

        具体步骤：
        - T2_fun 返回 (d, d) 或 (C, Q, d, d)
        - 广播到 (C, Q, d, d)
        """
        if self.T2_fun is None:
            raise ValueError("T2_fun is not provided for TensorCoefficient.")

        d = self.d
        T2_fun = self.T2_fun

        def coef(ps: TensorLike) -> TensorLike:
            ps_arr = bm.asarray(ps)

            raw = T2_fun(ps_arr, tlag)
            # 广播到 (C, Q, d, d)
            raw = self._broadcast_to_cells_q(raw, ps_arr, tail_ndim=2)

            if raw.shape[-2:] != (d, d):
                raise ValueError(
                    "T2_fun must return tensor with trailing shape "
                    f"(d, d) = ({d}, {d}), got {raw.shape[-2:]!r}."
                )

            return raw

        coef.coordtype = "cartesian"  # type: ignore[attr-defined]
        return coef


# ----------------------------------------------------------------------
# 顶层 helper 函数：方便旧代码直接调用
# ----------------------------------------------------------------------
def make_T4_coef(GD: int, d: int, T4_fun, tlag: float):
    r"""
    兼容旧代码的简单包装：

        coef = make_T4_coef(GD, d, T4_fun, tlag)

    等价于：

        tc = TensorCoefficient(GD, d, T4_fun=T4_fun)
        coef = tc.make_T4_coef(tlag)
    """
    tc = TensorCoefficient(GD, d, T4_fun=T4_fun)
    return tc.make_T4_coef(tlag)


def make_T3_coef(GD: int, d: int, T3_fun, tlag: float):
    r"""
    同上，为 T3 提供一个顶层包装函数。
    """
    tc = TensorCoefficient(GD, d, T3_fun=T3_fun)
    return tc.make_T3_coef(tlag)


def make_T2_coef(GD: int, d: int, T2_fun, tlag: float):
    r"""
    同上，为 T2 提供一个顶层包装函数。
    """
    tc = TensorCoefficient(GD, d, T2_fun=T2_fun)
    return tc.make_T2_coef(tlag)
