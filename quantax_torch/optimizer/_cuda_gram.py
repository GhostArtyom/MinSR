"""FP64 triangular Gram updates using native or Ozaki cuBLAS."""

import ctypes
import sys
import weakref
from functools import cache
from pathlib import Path
from threading import Lock

import torch


_PTR = ctypes.c_void_p
_INT = ctypes.c_int
_FP64_EMULATED_FIXEDPOINT_MATH = 8


class OzakiLibraryUnavailable(ValueError):
    """The shared library cannot provide the required Ozaki math mode."""


def _bind(library, name, *argtypes):
    function = getattr(library, name)
    function.argtypes = argtypes
    function.restype = _INT
    return function


def _syrk(library):
    return _bind(library, "cublasDsyrk_v2", _PTR, _INT, _INT, _INT, _INT, _PTR, _PTR, _INT, _PTR, _PTR, _INT)


def _accumulate_lower(syrk, handle, out, block):
    n, p = block.shape
    one = ctypes.c_double(1.0)
    coeff = ctypes.byref(one)
    # Row-major (N,P) is column-major (P,N); the column-major upper
    # triangle is the row-major lower triangle. Use op(A) = A^T.
    return syrk(handle, 1, 1, n, p, coeff, block.data_ptr(), p, coeff, out.data_ptr(), n)


def _release_idle_ozaki_cache(out, block):
    # cuBLAS needs driver-visible memory for its FP64 emulation workspace.
    # A 10k Gram with a wide Jacobian block slowed down below about 6 GiB free.
    if max(out.nbytes, block.nbytes) < 512 * 2**20:
        return
    headroom = 4 * (out.nbytes + block.nbytes)
    free, _ = torch.cuda.mem_get_info(out.device)
    if free >= headroom:
        return
    stats = torch.cuda.memory_stats(out.device)
    reusable = (stats.get("reserved_bytes.all.current", 0) - stats.get("allocated_bytes.all.current", 0)
                - stats.get("inactive_split_bytes.all.current", 0))
    if reusable >= min(out.nbytes, headroom - free):
        torch.cuda.empty_cache()


class OzakiGram:
    """Use a private cuBLAS handle so emulation mode is limited to Gram updates."""

    def __init__(self, library_path, device):
        self.max_columns = None
        path = Path(library_path).expanduser().resolve(strict=True)
        library = ctypes.CDLL(str(path))
        create = _bind(library, "cublasCreate_v2", ctypes.POINTER(_PTR))
        destroy = _bind(library, "cublasDestroy_v2", _PTR)
        get_version = _bind(library, "cublasGetVersion_v2", _PTR, ctypes.POINTER(_INT))
        set_mode = _bind(library, "cublasSetMathMode", _PTR, _INT)
        self._set_stream = _bind(library, "cublasSetStream_v2", _PTR, _PTR)
        self._syrk = _syrk(library)
        self._handle = _PTR()
        self._lock = Lock()
        self.path = path
        with torch.cuda.device(device):
            self.device = torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.get_device_capability(self.device) < (8, 0):
                raise ValueError("Ozaki FP64 DSYRK requires an Ampere or newer CUDA GPU.")
            self._check(create(ctypes.byref(self._handle)), "create handle")
            release = weakref.finalize(self, self._destroy, destroy, self._handle, self.device)
            release.atexit = False
            try:
                version = _INT()
                self._check(get_version(self._handle, ctypes.byref(version)), "read version")
                self.version = version.value
                if self.version < 131000:
                    raise OzakiLibraryUnavailable(
                        f"Ozaki FP64 DSYRK requires cuBLAS 13.10 or newer, got {self.version}."
                    )
                self._check(set_mode(self._handle, _FP64_EMULATED_FIXEDPOINT_MATH), "set Ozaki math mode")
            except BaseException:
                release()
                raise

    @staticmethod
    def _destroy(destroy, handle, device):
        with torch.cuda.device(device):
            destroy(handle)

    @staticmethod
    def _check(status, operation):
        if status == 3:
            raise torch.cuda.OutOfMemoryError(f"cuBLAS could not allocate memory to {operation}.")
        if status:
            raise RuntimeError(f"cuBLAS failed to {operation} (status {status}).")

    def add_lower_(self, out, block):
        if (out.device != self.device or block.device != self.device
                or out.dtype != torch.float64 or block.dtype != torch.float64
                or block.ndim != 2 or out.shape != (len(block), len(block))
                or not out.is_contiguous() or out.is_neg()):
            raise ValueError("Ozaki DSYRK requires a real FP64 Gram and Jacobian block on the handle's device.")
        if torch.is_grad_enabled() and (out.requires_grad or block.requires_grad):
            raise ValueError("Ozaki DSYRK does not support autograd through the Gram.")
        if block.shape[1] == 0:
            return
        if self.max_columns is not None and block.shape[1] > self.max_columns:
            for part in block.split(self.max_columns, dim=1):
                self.add_lower_(out, part.contiguous())
            return
        block = block.resolve_neg().contiguous()
        with self._lock, torch.cuda.device(self.device):
            if torch.are_deterministic_algorithms_enabled() or torch.cuda.is_current_stream_capturing():
                raise ValueError("Ozaki DSYRK requires eager CUDA with deterministic algorithms disabled.")
            _release_idle_ozaki_cache(out, block)
            stream = torch.cuda.current_stream()
            self._check(self._set_stream(self._handle, stream.cuda_stream), "bind stream")
            self._check(_accumulate_lower(self._syrk, self._handle, out, block), "update FP64 Gram with Ozaki DSYRK")


@cache
def _blas(version):
    if version is None or not sys.platform.startswith("linux"):
        return None
    try:
        library = ctypes.CDLL(f"libcublas.so.{version.split('.', 1)[0]}")
        return _syrk(library), _bind(library, "cublasGetPointerMode_v2", _PTR, ctypes.POINTER(_INT))
    except (OSError, AttributeError):
        return None


def add_gram_lower_(out, block):
    """Return False before writing if cuBLAS or this layout is unavailable."""
    if (out.dtype != torch.float64 or block.dtype != torch.float64
            or not out.is_cuda or out.device != block.device or block.ndim != 2
            or out.shape != (len(block), len(block)) or block.is_neg() or out.is_neg()
            or not (out.is_contiguous() and block.is_contiguous())
            or (torch.is_grad_enabled() and (out.requires_grad or block.requires_grad))
            or torch.are_deterministic_algorithms_enabled()):
        return False
    functions = _blas(torch.version.cuda)
    if functions is None:
        return False
    syrk, pointer_mode = functions
    with torch.cuda.device(out.device):
        if torch.cuda.is_current_stream_capturing():
            return False
        # PyTorch selects the handle and binds the active stream. Do not
        # change any modes on this handle shared with its other operations.
        handle = torch.cuda.current_blas_handle()
        mode = ctypes.c_int()
        if pointer_mode(handle, ctypes.byref(mode)) or mode.value != 0:
            return False
        status = _accumulate_lower(syrk, handle, out, block)
    if status:
        raise RuntimeError(f"cuBLAS FP64 Gram update failed (status {status}).")
    return True


def add_gram_tiled_(out, block, tile):
    for start in range(0, len(out), tile):
        end = min(start + tile, len(out))
        out[start:, start:end].addmm_(block[start:], block[start:end].mT)


def mirror_gram_(out, tile, lower_only):
    for start in range(0, len(out), tile):
        end = min(start + tile, len(out))
        if lower_only:
            diagonal = out[start:end, start:end]
            diagonal.copy_(diagonal.tril() + diagonal.tril(-1).mT)
        out[:start, start:end].copy_(out[start:end, :start].mT)


def time_gram_backends(out, block, tile, *, warmup=0, steps=1):
    """Return CUDA timings in milliseconds before the first accumulation."""
    timings = {}
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for backend in ("full GEMM", "tiled GEMM", "cuBLAS SYRK"):
        samples = []
        for iteration in range(warmup + steps):
            out.zero_()
            start.record()
            if backend == "full GEMM":
                out.addmm_(block, block.mT)
            elif backend == "tiled GEMM":
                add_gram_tiled_(out, block, tile)
                mirror_gram_(out, tile, False)
            else:
                if not add_gram_lower_(out, block):
                    break
                mirror_gram_(out, tile, True)
            stop.record()
            stop.synchronize()
            if iteration >= warmup:
                samples.append(start.elapsed_time(stop))
        if samples:
            timings[backend] = samples
    out.zero_()
    return timings


def tune_gram(out, block, tile):
    """Time each backend with the existing output buffer, before its first accumulation."""
    timings = {name: samples[0] for name, samples in time_gram_backends(out, block, tile).items()}
    best = min(timings, key=timings.get)
    if timings[best] >= 0.95 * timings["full GEMM"]:
        return "full GEMM"
    return best
