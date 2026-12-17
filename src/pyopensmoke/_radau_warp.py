"""Optional CUDA substitution for the pivoted, column-major LU of 13- and 27-state Radau systems."""

import warnings
from functools import cache
from importlib.resources import files

import torch


@cache
def _kernel(device, dtype, n=27):
    compile_kernel = getattr(torch.cuda, "_compile_kernel", None)
    if compile_kernel is not None:
        scalar = "Z" if dtype == torch.complex128 else "double"
        defines = f"#define T {scalar}\n#define N {n}\n#define TORCH_PIVOTS 1\n#define PIVOT 0\n"
        try:
            source = files("pyopensmoke").joinpath("_radau_warp.cu").read_text(encoding="utf-8")
            with torch.cuda.device(device):
                return compile_kernel(defines + source, "dense_solve")
        except (RuntimeError, OSError, ImportError) as exc:
            warnings.warn(f"Radau CUDA 代入のコンパイルに失敗したため torch を使用します: {exc}",
                          RuntimeWarning, stacklevel=2)
    return None


def lu_solve(lu, pivots, rhs):
    batch, n = lu.shape[:2]
    if (lu.is_cuda and torch.version.cuda is not None and batch > 0 and n in (13, 27) and lu.shape[1:] == (n, n)
            and lu.dtype in (torch.float64, torch.complex128) and lu.stride() == (n * n, 1, n)
            and pivots.shape == (batch, n) and pivots.dtype == torch.int32 and pivots.is_contiguous()
            and rhs.shape == (batch, n, 1) and rhs.dtype == lu.dtype and max(rhs.stride()) < 2**31
            and pivots.device == rhs.device == lu.device
            and not (lu.requires_grad or rhs.requires_grad or lu.is_conj() or lu.is_neg()
                     or rhs.is_conj() or rhs.is_neg())):
        fn = _kernel(lu.device, lu.dtype, n)
        if fn is not None:
            out = rhs.new_empty(rhs.shape)
            with torch.cuda.device(lu.device):
                fn(grid=((batch + 3) // 4, 1, 1), block=(128, 1, 1),
                   args=[lu, pivots, rhs, out, batch, *rhs.stride()[:2]])
            return out
    from .ode import _warn_once

    _warn_once("Radau warp substitution unavailable for this input; using torch.linalg.lu_solve")
    return torch.linalg.lu_solve(lu, pivots, rhs)
