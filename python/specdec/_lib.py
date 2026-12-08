"""Finds and loads libspecdec, and declares the C function signatures.

ctypes needs to be told each C function's argument and return types;
otherwise it guesses, and a wrong guess corrupts memory instead of raising
an error. The declarations below mirror include/specdec_c.h exactly.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # the repository root


def _candidates() -> list[Path]:
    if os.environ.get("SPECDEC_LIB"):
        return [Path(os.environ["SPECDEC_LIB"])]
    name = "libspecdec.dylib" if sys.platform == "darwin" else "libspecdec.so"
    return [ROOT / "build" / name, Path(__file__).resolve().parent / name]


def _load() -> ctypes.CDLL:
    for path in _candidates():
        if path.exists():
            return ctypes.CDLL(str(path))
    tried = ", ".join(str(p) for p in _candidates())
    raise OSError(f"libspecdec not found (tried {tried}). Build it with "
                  "`cmake -S . -B build && cmake --build build -j`, or set SPECDEC_LIB.")


class ModelInfo(ctypes.Structure):
    _fields_ = [("n_layer", ctypes.c_int), ("n_head", ctypes.c_int), ("n_embd", ctypes.c_int),
                ("vocab_size", ctypes.c_int), ("max_context", ctypes.c_int),
                ("n_params", ctypes.c_longlong), ("on_gpu", ctypes.c_int)]


class Stats(ctypes.Structure):
    _fields_ = [("drafted", ctypes.c_longlong), ("accepted", ctypes.c_longlong),
                ("target_passes", ctypes.c_longlong), ("generated", ctypes.c_longlong),
                ("draft_secs", ctypes.c_double), ("target_secs", ctypes.c_double),
                ("total_secs", ctypes.c_double)]


TOKEN_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int)
ROUND_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int)

lib = _load()
_int_p = ctypes.POINTER(ctypes.c_int)
_err = [ctypes.c_char_p, ctypes.c_size_t]

lib.sd_cuda_available.argtypes = []
lib.sd_cuda_available.restype = ctypes.c_int
lib.sd_gpu_name.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
lib.sd_gpu_name.restype = ctypes.c_int
lib.sd_model_load.argtypes = [ctypes.c_char_p, ctypes.c_int, *_err]
lib.sd_model_load.restype = ctypes.c_void_p
lib.sd_model_free.argtypes = [ctypes.c_void_p]
lib.sd_model_free.restype = None
lib.sd_model_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ModelInfo)]
lib.sd_model_get_info.restype = None
lib.sd_generate.argtypes = [ctypes.c_void_p, _int_p, ctypes.c_int, ctypes.c_int, ctypes.c_float,
                            ctypes.c_uint, ctypes.c_float, ctypes.c_int, TOKEN_FN,
                            ctypes.c_void_p, ctypes.POINTER(Stats), *_err]
lib.sd_generate.restype = ctypes.c_int
lib.sd_generate_speculative.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, _int_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_float, ctypes.c_uint, ctypes.c_float, ctypes.c_int, TOKEN_FN, ROUND_FN,
    ctypes.c_void_p, ctypes.POINTER(Stats), *_err]
lib.sd_generate_speculative.restype = ctypes.c_int
