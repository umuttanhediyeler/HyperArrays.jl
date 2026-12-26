"""
HyperArrays.jl ince Python ctypes koprusu.
"""
import ctypes
from ctypes import c_int32, c_int64, c_double, POINTER, byref

_c_double_p = POINTER(c_double)


class HyperArraysLib:
    def __init__(self, lib_path: str):
        self.lib = ctypes.CDLL(lib_path)

        self.lib.ha_create_fredholm_1d.argtypes = [c_int64, c_double, c_double, c_int32]
        self.lib.ha_create_fredholm_1d.restype = c_int64

        self.lib.ha_create_rbf_nd.argtypes = [_c_double_p, c_int64, c_int64, c_double, c_double, c_double]
        self.lib.ha_create_rbf_nd.restype = c_int64

        self.lib.ha_matvec.argtypes = [c_int64, _c_double_p, _c_double_p, c_int64, c_int64]
        self.lib.ha_matvec.restype = c_int32

        self.lib.ha_adjoint_matvec.argtypes = [c_int64, _c_double_p, _c_double_p, c_int64, c_int64]
        self.lib.ha_adjoint_matvec.restype = c_int32

        self.lib.ha_solve_certified.argtypes = [
            c_int64, _c_double_p, _c_double_p, c_int64, c_double,
            POINTER(c_double), POINTER(c_int32)
        ]
        self.lib.ha_solve_certified.restype = c_int32

        self.lib.ha_get_stats.argtypes = [c_int64, POINTER(c_int64), POINTER(c_double), POINTER(c_int32)]
        self.lib.ha_get_stats.restype = c_int32

        self.lib.ha_free.argtypes = [c_int64]
        self.lib.ha_free.restype = c_int32


class HyperMatrixHandle:
    def __init__(self, api: HyperArraysLib, handle: int, shape: tuple):
        if handle == 0:
            raise RuntimeError("HyperArrays handle olusturulamadi")
        self._api = api
        self._handle = handle
        self.shape = shape

    @classmethod
    def fredholm_1d(cls, api: HyperArraysLib, n: int, domain_len: float = 200.0,
                    tol: float = 1e-7, layout_code: int = 0):
        h = api.lib.ha_create_fredholm_1d(n, domain_len, tol, layout_code)
        return cls(api, h, (n, n))

    def matvec(self, x):
        import numpy as np
        x_arr = np.ascontiguousarray(x, dtype=np.float64)
        y_arr = np.empty(self.shape[0], dtype=np.float64)
        rc = self._api.lib.ha_matvec(
            self._handle,
            x_arr.ctypes.data_as(_c_double_p),
            y_arr.ctypes.data_as(_c_double_p),
            self.shape[1], self.shape[0],
        )
        if rc != 0:
            raise RuntimeError(f"ha_matvec failed with code {rc}")
        return y_arr

    def solve_certified(self, b, max_res: float = 1e-7):
        import numpy as np
        b_arr = np.ascontiguousarray(b, dtype=np.float64)
        x_arr = np.empty(self.shape[0], dtype=np.float64)
        out_res = c_double(0.0)
        out_iters = c_int32(0)
        rc = self._api.lib.ha_solve_certified(
            self._handle,
            b_arr.ctypes.data_as(_c_double_p),
            x_arr.ctypes.data_as(_c_double_p),
            self.shape[0], max_res, byref(out_res), byref(out_iters),
        )
        return x_arr, {"passed": rc == 0, "residual": out_res.value, "iterations": out_iters.value}

    def stats(self):
        b = c_int64(0)
        e = c_double(0.0)
        l = c_int32(0)
        self._api.lib.ha_get_stats(self._handle, byref(b), byref(e), byref(l))
        return {"arena_bytes": b.value, "rel_err_bound": e.value, "layout_tag": l.value}

    def close(self):
        if self._handle != 0:
            self._api.lib.ha_free(self._handle)
            self._handle = 0

    def __del__(self):
        self.close()
