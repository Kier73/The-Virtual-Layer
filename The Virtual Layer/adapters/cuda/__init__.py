r"""Optional `nvcc` CUDA 12.4 Kernel Substrate (`adapters/cuda`).

Compiles `vl_cuda_kernels.cu` into `target/cuda/vl_cuda.{dll,so}` when `nvcc` + a host CUDA GPU
are present, exposing zero-copy `numpy.ndarray` bindings for:
  1. `cuda_tiled_matmul_f32` (`16x16` shared-memory tiled SGEMM)
  2. `cuda_rms_norm_f32` (FP64-accumulated parallel row RMSNorm)
  3. `cuda_online_flash_reduce_f32` (tile-streamed associative Online Flash-Stream Monoid)
Gracefully reports `available = False` on CPU-only / non-CUDA hosts.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

_ADAPTER_DIR = Path(__file__).resolve().parent
_WORKSPACE_ROOT = _ADAPTER_DIR.parents[1]
_CU_SRC = _ADAPTER_DIR / "vl_cuda_kernels.cu"
_BUILD_DIR = _WORKSPACE_ROOT / "target" / "cuda"


def _find_vcvars64() -> Path | None:
    candidates = [
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def _ensure_cuda_cdll() -> ctypes.CDLL | None:
    lib_name = "vl_cuda.dll" if sys.platform == "win32" else "libvl_cuda.so"
    out_lib = _BUILD_DIR / lib_name

    # Add CUDA runtime bin directory on Windows so cudart64_*.dll resolves cleanly
    nvcc_exe = shutil.which("nvcc")
    if nvcc_exe is None and sys.platform == "win32":
        default_nvcc = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe")
        if default_nvcc.is_file():
            nvcc_exe = str(default_nvcc)

    if nvcc_exe and sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        bin_dir = Path(nvcc_exe).resolve().parent
        if bin_dir.is_dir():
            try:
                os.add_dll_directory(str(bin_dir))
            except OSError:
                pass

    need_build = not out_lib.is_file() or out_lib.stat().st_mtime < _CU_SRC.stat().st_mtime
    if need_build:
        if not nvcc_exe:
            return None
        _BUILD_DIR.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            vcvars = _find_vcvars64()
            if vcvars is not None and shutil.which("cl") is None:
                bat_file = _BUILD_DIR / "build_vl_cuda.bat"
                bat_file.write_text(
                    f'@echo off\r\ncall "{vcvars}" >nul 2>&1\r\n'
                    f'"{nvcc_exe}" --allow-unsupported-compiler -O3 --shared "{_CU_SRC}" -o "{out_lib}"\r\n',
                    encoding="utf-8",
                )
                res = subprocess.run(
                    [str(bat_file)], check=False, capture_output=True, text=True, timeout=90, cwd=str(_BUILD_DIR)
                )
            else:
                res = subprocess.run(
                    [nvcc_exe, "--allow-unsupported-compiler", "-O3", "--shared", str(_CU_SRC), "-o", str(out_lib)],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=90,
                    cwd=str(_BUILD_DIR),
                )
        else:
            res = subprocess.run(
                [nvcc_exe, "--allow-unsupported-compiler", "-O3", "--shared", "-Xcompiler", "-fPIC", str(_CU_SRC), "-o", str(out_lib)],
                check=False,
                capture_output=True,
                text=True,
                timeout=90,
                cwd=str(_BUILD_DIR),
            )
        if res.returncode != 0 or not out_lib.is_file():
            return None

    try:
        return ctypes.CDLL(str(out_lib))
    except OSError:
        return None


class CudaKernelBridge:
    """Zero-copy raw-pointer wrapper for `vl_cuda` GPU kernels."""

    def __init__(self) -> None:
        self._lib = _ensure_cuda_cdll()
        self._device_info: dict[str, Any] = {"available": False}
        if self._lib is not None:
            self._bind(self._lib)
            self._device_info = self._query_device()

    @staticmethod
    def _bind(lib: ctypes.CDLL) -> None:
        lib.vl_cuda_device_info.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.vl_cuda_device_info.restype = ctypes.c_int32

        lib.vl_cuda_tiled_matmul_f32.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.vl_cuda_tiled_matmul_f32.restype = ctypes.c_int32

        lib.vl_cuda_rms_norm_f32.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p,
        ]
        lib.vl_cuda_rms_norm_f32.restype = ctypes.c_int32

        lib.vl_cuda_online_flash_reduce_f32.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.vl_cuda_online_flash_reduce_f32.restype = ctypes.c_int32

        lib.vl_cuda_release_arena.argtypes = []
        lib.vl_cuda_release_arena.restype = ctypes.c_int32

        lib.vl_cuda_stream_pool_size.argtypes = []
        lib.vl_cuda_stream_pool_size.restype = ctypes.c_int32

        if hasattr(lib, "vl_cuda_weight_upload_f32"):
            lib.vl_cuda_weight_upload_f32.argtypes = [
                ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.vl_cuda_weight_upload_f32.restype = ctypes.c_int32

            lib.vl_cuda_weight_upload_i8.argtypes = [
                ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.vl_cuda_weight_upload_i8.restype = ctypes.c_int32

            lib.vl_cuda_weight_free.argtypes = [ctypes.c_uint64]
            lib.vl_cuda_weight_free.restype = ctypes.c_int32

            lib.vl_cuda_weight_free_all.argtypes = []
            lib.vl_cuda_weight_free_all.restype = ctypes.c_int32

            lib.vl_cuda_linear_resident.argtypes = [
                ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.vl_cuda_linear_resident.restype = ctypes.c_int32

    def _query_device(self) -> dict[str, Any]:
        assert self._lib is not None
        name_buf = ctypes.create_string_buffer(128)
        maj = ctypes.c_int32(0)
        min_v = ctypes.c_int32(0)
        vram = ctypes.c_size_t(0)
        cnt = self._lib.vl_cuda_device_info(
            name_buf, 128, ctypes.byref(maj), ctypes.byref(min_v), ctypes.byref(vram)
        )
        if cnt <= 0:
            return {"available": False}
        pool_sz = int(self._lib.vl_cuda_stream_pool_size())
        return {
            "available": True,
            "compute_capability": f"{maj.value}.{min_v.value}",
            "device_count": int(cnt),
            "device_name": name_buf.value.decode("utf-8", errors="replace"),
            "stream_pool_size": pool_sz,
            "vram_mib": int(vram.value // (1024 * 1024)),
        }

    @property
    def available(self) -> bool:
        return bool(self._device_info.get("available", False))

    @property
    def device_info(self) -> dict[str, Any]:
        return dict(self._device_info)

    def tiled_matmul_f32(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if not self.available or self._lib is None:
            raise RuntimeError("CUDA GPU substrate unavailable.")
        a_arr = np.ascontiguousarray(a, dtype=np.float32)
        b_arr = np.ascontiguousarray(b, dtype=np.float32)
        if a_arr.ndim != 2 or b_arr.ndim != 2 or a_arr.shape[1] != b_arr.shape[0]:
            raise ValueError("Invalid matrix shapes for tiled_matmul_f32.")
        m, k = int(a_arr.shape[0]), int(a_arr.shape[1])
        n = int(b_arr.shape[1])
        if m == 0 or k == 0 or n == 0:
            raise ValueError("Zero-sized matrix dimension rejected in tiled_matmul_f32.")
        out = np.empty((m, n), dtype=np.float32)
        rc = self._lib.vl_cuda_tiled_matmul_f32(m, k, n, a_arr.ctypes.data, b_arr.ctypes.data, out.ctypes.data)
        if rc != 0:
            raise ValueError(f"vl_cuda_tiled_matmul_f32 failed (rc={rc}).")
        return out

    def rms_norm_f32(self, x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        if not self.available or self._lib is None:
            raise RuntimeError("CUDA GPU substrate unavailable.")
        x_arr = np.ascontiguousarray(x, dtype=np.float32)
        w_arr = np.ascontiguousarray(weight, dtype=np.float32)
        if x_arr.ndim < 1 or x_arr.size == 0 or int(x_arr.shape[-1]) == 0:
            raise ValueError("x must be >=1D non-empty float32 array in cuda rms_norm_f32.")
        cols = int(x_arr.shape[-1])
        rows = int(x_arr.size // cols)
        if w_arr.ndim != 1 or int(w_arr.shape[0]) != cols:
            raise ValueError("Weight length mismatch in cuda rms_norm_f32.")
        out = np.empty_like(x_arr)
        rc = self._lib.vl_cuda_rms_norm_f32(rows, cols, x_arr.ctypes.data, w_arr.ctypes.data, eps, out.ctypes.data)
        if rc != 0:
            raise ValueError(f"vl_cuda_rms_norm_f32 failed (rc={rc}).")
        return out

    def online_flash_reduce_f32(self, scores: np.ndarray, values: np.ndarray) -> np.ndarray:
        if not self.available or self._lib is None:
            raise RuntimeError("CUDA GPU substrate unavailable.")
        sc_arr = np.ascontiguousarray(scores, dtype=np.float32)
        v_arr = np.ascontiguousarray(values, dtype=np.float32)
        if sc_arr.ndim != 2 or v_arr.ndim != 2 or sc_arr.shape[1] != v_arr.shape[0]:
            raise ValueError("Invalid shapes for online_flash_reduce_f32.")
        q, k_len = int(sc_arr.shape[0]), int(sc_arr.shape[1])
        d_dim = int(v_arr.shape[1])
        if q == 0 or k_len == 0 or d_dim == 0:
            raise ValueError("Zero-sized dimension rejected in online_flash_reduce_f32.")
        out = np.empty((q, d_dim), dtype=np.float32)
        rc = self._lib.vl_cuda_online_flash_reduce_f32(
            q, k_len, d_dim, sc_arr.ctypes.data, v_arr.ctypes.data, out.ctypes.data
        )
        if rc != 0:
            raise ValueError(f"vl_cuda_online_flash_reduce_f32 failed (rc={rc}).")
        return out

    def release_arena(self) -> None:
        if self.available and self._lib is not None:
            rc = self._lib.vl_cuda_release_arena()
            if rc != 0:
                raise RuntimeError(f"vl_cuda_release_arena failed (rc={rc}).")

    @property
    def supports_resident_weights(self) -> bool:
        return bool(self.available and self._lib is not None and hasattr(self._lib, "vl_cuda_weight_upload_f32"))

    def upload_weight_f32(self, weight_nk: np.ndarray) -> tuple[int, int, int]:
        """Upload `[N, K]` float32 weight matrix once into RTX VRAM. Returns `(handle, N, K)`."""
        if not self.supports_resident_weights or self._lib is None:
            raise RuntimeError("CUDA resident weight substrate unavailable.")
        w_arr = np.ascontiguousarray(weight_nk, dtype=np.float32)
        if w_arr.ndim != 2 or w_arr.shape[0] == 0 or w_arr.shape[1] == 0:
            raise ValueError("weight_nk must be non-empty 2D float32 array [N, K].")
        n_out, k_in = int(w_arr.shape[0]), int(w_arr.shape[1])
        h = ctypes.c_uint64(0)
        rc = self._lib.vl_cuda_weight_upload_f32(n_out, k_in, w_arr.ctypes.data, ctypes.byref(h))
        if rc != 0:
            raise ValueError(f"vl_cuda_weight_upload_f32 failed (rc={rc}).")
        return int(h.value), n_out, k_in

    def upload_weight_i8(self, weight_nk: np.ndarray) -> tuple[int, int, int, float, np.ndarray]:
        """Per-row symmetric INT8 quantize `[N, K]` weight and upload into VRAM.
        Returns `(handle, N, K, frobenius_quant_err, per_row_l2_err)` for exact ErrorEnclosureCertificate bounds!
        """
        if not self.supports_resident_weights or self._lib is None:
            raise RuntimeError("CUDA resident weight substrate unavailable.")
        w_arr = np.ascontiguousarray(weight_nk, dtype=np.float32)
        if w_arr.ndim != 2 or w_arr.shape[0] == 0 or w_arr.shape[1] == 0:
            raise ValueError("weight_nk must be non-empty 2D float32 array [N, K].")
        if not np.isfinite(w_arr).all():
            raise ValueError("Non-finite weight in upload_weight_i8.")
        n_out, k_in = int(w_arr.shape[0]), int(w_arr.shape[1])
        max_abs = np.max(np.abs(w_arr), axis=1).astype(np.float32)
        scales = np.where(max_abs > 0.0, max_abs / np.float32(127.0), np.float32(1.0)).astype(np.float32)
        q_i8 = np.clip(np.rint(w_arr / scales[:, None]), -127, 127).astype(np.int8)
        w_deq = q_i8.astype(np.float64) * scales[:, None].astype(np.float64)
        diff = w_arr.astype(np.float64) - w_deq
        row_l2_err = np.linalg.norm(diff, axis=1)
        frob_err = float(np.linalg.norm(row_l2_err))
        q_c = np.ascontiguousarray(q_i8, dtype=np.int8)
        s_c = np.ascontiguousarray(scales, dtype=np.float32)
        h = ctypes.c_uint64(0)
        rc = self._lib.vl_cuda_weight_upload_i8(n_out, k_in, q_c.ctypes.data, s_c.ctypes.data, ctypes.byref(h))
        if rc != 0:
            raise ValueError(f"vl_cuda_weight_upload_i8 failed (rc={rc}).")
        return int(h.value), n_out, k_in, frob_err, row_l2_err

    def linear_resident(self, handle: int, n_out: int, x_mk: np.ndarray) -> np.ndarray:
        """Compute `Y[M, N] = X[M, K] @ W[N, K]^T` using VRAM-resident weight handle `handle`."""
        if not self.supports_resident_weights or self._lib is None:
            raise RuntimeError("CUDA resident weight substrate unavailable.")
        x_arr = np.ascontiguousarray(x_mk, dtype=np.float32)
        if x_arr.ndim != 2 or x_arr.shape[0] == 0 or x_arr.shape[1] == 0 or int(n_out) <= 0:
            raise ValueError("x_mk must be non-empty 2D float32 array [M, K] and n_out must be > 0.")
        m_rows, k_in = int(x_arr.shape[0]), int(x_arr.shape[1])
        n_dim = int(n_out)
        out = np.empty((m_rows, n_dim), dtype=np.float32)
        rc = self._lib.vl_cuda_linear_resident(
            ctypes.c_uint64(handle), m_rows, k_in, n_dim, x_arr.ctypes.data, out.ctypes.data
        )
        if rc != 0:
            raise ValueError(f"vl_cuda_linear_resident failed (rc={rc}).")
        return out

    def free_weight(self, handle: int) -> None:
        if self.supports_resident_weights and self._lib is not None:
            self._lib.vl_cuda_weight_free(ctypes.c_uint64(handle))

    def free_all_weights(self) -> None:
        if self.supports_resident_weights and self._lib is not None:
            self._lib.vl_cuda_weight_free_all()


CUDA_BRIDGE = CudaKernelBridge()
