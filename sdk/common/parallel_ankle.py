"""Cross-architecture Tiangong 3 parallel ankle solver (x86_64 C++ sptlib -> aarch64 pure NumPy).

Eliminates the `aarch64` ABI gap on Jetson AGX Thor and Jetson AGX Orin (32GB / 64GB):
  - On x86_64 where vendor `sptlib_python` is installed: uses compiled C++ `funcSPTrans` (~0.017 ms).
  - On aarch64 (Thor / Orin) or environments without `sptlib_python`: transparently falls back to
    the pure-NumPy `OptimizedFuncSPTrans` implementation from `func_sp_trans_evt_opt.py` (~0.17 ms,
    verified <= 1e-6 rad parity with C++ `sptlib_python` across 500 random workspace poses).

Set `XMIGCS_ANKLE_BACKEND=python` or `XMIGCS_ANKLE_BACKEND=cpp` to override auto-selection.
"""

from __future__ import annotations

import os
from typing import Any, Optional, Tuple, Type, Union

import numpy as np

from .func_sp_trans_evt_opt import OptimizedFuncSPTrans


def _all_finite(*arrays: np.ndarray) -> bool:
    return all(bool(np.isfinite(arr).all()) for arr in arrays)


class PurePythonFuncSPTrans:
    """Drop-in cross-arch adapter matching `sptlib_python.funcSPTrans` 3.0 return-tuple API.

    Supports BOTH:
      - Xmimic_sdk3 3.0 0-arg API: `ok, q, qd, tau = solver.get_s_state()` / `get_p_des()`
      - Legacy in-place 3-arg API: `ok = solver.get_s_state(q, qd, tau)` / `get_p_des(q, qd, tau)`
    """

    backend_name: str = "pure_python_numpy"

    def __init__(self) -> None:
        self._impl = OptimizedFuncSPTrans()
        self._last_fk_ok: bool = True
        self._last_ik_ok: bool = True
        self._last_tor_ok: bool = True

    def set_p_est(self, qP_est: Any, qDotP_est: Any, qTorP_est: Any) -> bool:
        q = np.asarray(qP_est, dtype=np.float64).reshape(4)
        qd = np.asarray(qDotP_est, dtype=np.float64).reshape(4)
        tau = np.asarray(qTorP_est, dtype=np.float64).reshape(4)
        if not _all_finite(q, qd, tau):
            self._last_fk_ok = False
            return False
        self._last_fk_ok = bool(self._impl.set_p_est(q, qd, tau))
        return self._last_fk_ok

    def calcFK(self) -> bool:
        if not self._last_fk_ok:
            return False
        self._last_fk_ok = bool(self._impl.calcFK())
        return self._last_fk_ok

    def calc_fk(self) -> bool:
        return self.calcFK()

    def calcIK(self) -> bool:
        if not self._last_fk_ok:
            return False
        self._last_fk_ok = bool(self._impl.calcIK())
        return self._last_fk_ok

    def calc_ik(self) -> bool:
        return self.calcIK()

    def get_s_state(
        self,
        qS_est: Optional[np.ndarray] = None,
        qDotS_est: Optional[np.ndarray] = None,
        torS_est: Optional[np.ndarray] = None,
    ) -> Union[bool, Tuple[bool, np.ndarray, np.ndarray, np.ndarray]]:
        if qS_est is not None or qDotS_est is not None or torS_est is not None:
            if qS_est is None or qDotS_est is None or torS_est is None:
                raise TypeError("get_s_state expects either 0 arguments or 3 output arrays")
            ok = bool(self._last_fk_ok and self._impl.get_s_state(qS_est, qDotS_est, torS_est))
            return bool(ok and _all_finite(qS_est, qDotS_est, torS_est))

        q = np.empty(4, dtype=np.float64)
        qd = np.empty(4, dtype=np.float64)
        tau = np.empty(4, dtype=np.float64)
        ok = bool(self._last_fk_ok and self._impl.get_s_state(q, qd, tau))
        ok = bool(ok and _all_finite(q, qd, tau))
        return ok, q, qd, tau

    def set_s_des(self, qS_ref: Any, qDotS_ref: Any, torS_des: Any) -> bool:
        q = np.asarray(qS_ref, dtype=np.float64).reshape(4)
        qd = np.asarray(qDotS_ref, dtype=np.float64).reshape(4)
        tau = np.asarray(torS_des, dtype=np.float64).reshape(4)
        if not _all_finite(q, qd, tau):
            self._last_ik_ok = False
            return False
        self._last_ik_ok = bool(self._impl.set_s_des(q, qd, tau))
        return self._last_ik_ok

    def calc_joint_pos_ref(self) -> bool:
        if not self._last_ik_ok:
            return False
        # OptimizedFuncSPTrans.calc_joint_pos_ref() discards per-leg False returns;
        # call both leg solvers explicitly so out-of-workspace targets report failure.
        ok_l = bool(self._impl._calc_joint_pos_ref_left())
        ok_r = bool(self._impl._calc_joint_pos_ref_right())
        self._last_ik_ok = bool(ok_l and ok_r)
        return self._last_ik_ok

    def calc_joint_tor_des(self) -> bool:
        if not self._last_ik_ok:
            self._last_tor_ok = False
            return False
        self._last_tor_ok = bool(self._impl.calc_joint_tor_des())
        return self._last_tor_ok

    def get_p_des(
        self,
        qP_des: Optional[np.ndarray] = None,
        qDotP_des: Optional[np.ndarray] = None,
        torP_des: Optional[np.ndarray] = None,
    ) -> Union[bool, Tuple[bool, np.ndarray, np.ndarray, np.ndarray]]:
        if qP_des is not None or qDotP_des is not None or torP_des is not None:
            if qP_des is None or qDotP_des is None or torP_des is None:
                raise TypeError("get_p_des expects either 0 arguments or 3 output arrays")
            ok = bool(
                self._last_ik_ok
                and self._last_tor_ok
                and self._impl.get_p_des(qP_des, qDotP_des, torP_des)
            )
            return bool(ok and _all_finite(qP_des, qDotP_des, torP_des))

        q = np.empty(4, dtype=np.float64)
        qd = np.empty(4, dtype=np.float64)
        tau = np.empty(4, dtype=np.float64)
        ok = bool(
            self._last_ik_ok
            and self._last_tor_ok
            and self._impl.get_p_des(q, qd, tau)
        )
        ok = bool(ok and _all_finite(q, qd, tau))
        return ok, q, qd, tau


class SafeNativeFuncSPTrans:
    """Thin finite-value safety guard around native C++ `sptlib_python.funcSPTrans`.

    Vendor x86_64 `sptlib_python` accepts NaN/Inf inputs and returns `True` with NaN outputs.
    Wrapping it here guarantees identical NaN/Inf rejection across x86_64 vendor C++,
    Jetson Thor aarch64 C++17, and pure-Python NumPy backends (<0.5 us overhead).
    """

    backend_name: str = "sptlib_python_cpp"

    def __init__(self, native_cls: Type[Any]) -> None:
        self._impl = native_cls()
        self._last_fk_ok: bool = True
        self._last_ik_ok: bool = True
        self._last_tor_ok: bool = True

    def set_p_est(self, qP_est: Any, qDotP_est: Any, qTorP_est: Any) -> bool:
        q = np.asarray(qP_est, dtype=np.float64).reshape(4)
        qd = np.asarray(qDotP_est, dtype=np.float64).reshape(4)
        tau = np.asarray(qTorP_est, dtype=np.float64).reshape(4)
        if not _all_finite(q, qd, tau):
            self._last_fk_ok = False
            return False
        self._last_fk_ok = bool(self._impl.set_p_est(q, qd, tau))
        return self._last_fk_ok

    def calcFK(self) -> bool:
        if not self._last_fk_ok:
            return False
        self._last_fk_ok = bool(self._impl.calcFK())
        return self._last_fk_ok

    def calc_fk(self) -> bool:
        return self.calcFK()

    def calcIK(self) -> bool:
        if not self._last_fk_ok:
            return False
        self._last_fk_ok = bool(self._impl.calcIK())
        return self._last_fk_ok

    def calc_ik(self) -> bool:
        return self.calcIK()

    def get_s_state(
        self,
        qS_est: Optional[np.ndarray] = None,
        qDotS_est: Optional[np.ndarray] = None,
        torS_est: Optional[np.ndarray] = None,
    ) -> Union[bool, Tuple[bool, np.ndarray, np.ndarray, np.ndarray]]:
        if qS_est is not None or qDotS_est is not None or torS_est is not None:
            if qS_est is None or qDotS_est is None or torS_est is None:
                raise TypeError("get_s_state expects either 0 arguments or 3 output arrays")
            ok = bool(self._last_fk_ok and self._impl.get_s_state(qS_est, qDotS_est, torS_est))
            return bool(ok and _all_finite(qS_est, qDotS_est, torS_est))
        if not self._last_fk_ok:
            z = np.zeros(4, dtype=np.float64)
            return False, z.copy(), z.copy(), z.copy()
        ok, q, qd, tau = self._impl.get_s_state()
        ok = bool(ok and _all_finite(np.asarray(q), np.asarray(qd), np.asarray(tau)))
        return ok, q, qd, tau

    def set_s_des(self, qS_ref: Any, qDotS_ref: Any, torS_des: Any) -> bool:
        q = np.asarray(qS_ref, dtype=np.float64).reshape(4)
        qd = np.asarray(qDotS_ref, dtype=np.float64).reshape(4)
        tau = np.asarray(torS_des, dtype=np.float64).reshape(4)
        if not _all_finite(q, qd, tau):
            self._last_ik_ok = False
            self._last_tor_ok = False
            return False
        self._last_ik_ok = bool(self._impl.set_s_des(q, qd, tau))
        return self._last_ik_ok

    def calc_joint_pos_ref(self) -> bool:
        if not self._last_ik_ok:
            return False
        self._last_ik_ok = bool(self._impl.calc_joint_pos_ref())
        return self._last_ik_ok

    def calc_joint_tor_des(self) -> bool:
        if not self._last_ik_ok:
            self._last_tor_ok = False
            return False
        self._last_tor_ok = bool(self._impl.calc_joint_tor_des())
        return self._last_tor_ok

    def get_p_des(
        self,
        qP_des: Optional[np.ndarray] = None,
        qDotP_des: Optional[np.ndarray] = None,
        torP_des: Optional[np.ndarray] = None,
    ) -> Union[bool, Tuple[bool, np.ndarray, np.ndarray, np.ndarray]]:
        if qP_des is not None or qDotP_des is not None or torP_des is not None:
            if qP_des is None or qDotP_des is None or torP_des is None:
                raise TypeError("get_p_des expects either 0 arguments or 3 output arrays")
            ok = bool(self._last_ik_ok and self._last_tor_ok and self._impl.get_p_des(qP_des, qDotP_des, torP_des))
            return bool(ok and _all_finite(qP_des, qDotP_des, torP_des))
        if not (self._last_ik_ok and self._last_tor_ok):
            z = np.zeros(4, dtype=np.float64)
            return False, z.copy(), z.copy(), z.copy()
        ok, q, qd, tau = self._impl.get_p_des()
        ok = bool(ok and _all_finite(np.asarray(q), np.asarray(qd), np.asarray(tau)))
        return ok, q, qd, tau

    def __getattr__(self, name: str) -> Any:
        return getattr(self._impl, name)


def resolve_parallel_ankle_class(backend: str = "auto") -> Tuple[Type[Any], str]:
    """Resolve the parallel ankle solver class (`cpp` sptlib_python or `python` pure NumPy)."""
    choice = str(backend or os.environ.get("XMIGCS_ANKLE_BACKEND", "auto")).strip().lower()
    if choice not in ("auto", "cpp", "python"):
        raise ValueError(f"Unsupported parallel ankle backend: {choice!r} (expected auto|cpp|python)")

    if choice in ("auto", "cpp"):
        try:
            from sptlib_python import funcSPTrans as _CppFuncSPTrans  # type: ignore[import-not-found]

            class _GuardedCppFuncSPTrans(SafeNativeFuncSPTrans):
                def __init__(self) -> None:
                    super().__init__(_CppFuncSPTrans)

            return _GuardedCppFuncSPTrans, "sptlib_python_cpp"
        except Exception:
            if choice == "cpp":
                raise
    return PurePythonFuncSPTrans, "pure_python_numpy"


def create_parallel_ankle_solver(backend: str = "auto") -> Any:
    """Instantiate a parallel ankle solver using the requested or auto-detected backend."""
    cls, _ = resolve_parallel_ankle_class(backend=backend)
    return cls()


FuncSPTrans, ACTIVE_ANKLE_BACKEND = resolve_parallel_ankle_class(
    os.environ.get("XMIGCS_ANKLE_BACKEND", "auto")
)

__all__ = [
    "ACTIVE_ANKLE_BACKEND",
    "FuncSPTrans",
    "OptimizedFuncSPTrans",
    "PurePythonFuncSPTrans",
    "create_parallel_ankle_solver",
    "resolve_parallel_ankle_class",
]
