"""The GPU's memory outside JAX's pool, for the kernel backend's per-thread local memory.

A CUDA kernel's local memory (its per-thread frame: a reverse-mode adjoint's checkpoint buffers live there) is not
allocated from JAX's pool: the driver reserves frame bytes x every resident thread of the device (threads per SM x
SMs) from the memory JAX did not take, when the kernel is launched.  JAX preallocates XLA_PYTHON_CLIENT_MEM_FRACTION
(0.75 by default) of the device, so what is left outside its pool bounds the frame a kernel may have.

    outside_pool()  (free bytes outside JAX's pool, resident threads): a kernel's frame F fits when F x resident
                    threads <= the free bytes (_primitive._fit, which compiles the kernel and reads F from its cubin).
"""
import ctypes

import jax

_ATTR_SMS, _ATTR_THREADS_PER_SM = 16, 39   # CU_DEVICE_ATTRIBUTE_ MULTIPROCESSOR_COUNT, MAX_THREADS_PER_MULTIPROCESSOR
_LIB = []


def _cuda():
    if not _LIB:
        try:
            _LIB.append(ctypes.CDLL("libcuda.so.1"))
        except OSError:
            _LIB.append(None)
    return _LIB[0]


def outside_pool():
    """(free bytes outside JAX's pool, resident threads) of JAX's default GPU, or None (no CUDA GPU, or a driver call
    failed).  The free bytes are the driver's (cuMemGetInfo) in the device's primary context, the one XLA uses: JAX's
    preallocated pool and the local memory already reserved count as used."""
    if jax.default_backend() != "gpu":
        return None
    lib = _cuda()
    if lib is None:
        return None
    dev, ctx = ctypes.c_int(), ctypes.c_void_p()
    sms, per_sm = ctypes.c_int(), ctypes.c_int()
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    ordinal = int(getattr(jax.devices()[0], "local_hardware_id", None) or jax.devices()[0].id)
    if (lib.cuInit(0) or lib.cuDeviceGet(ctypes.byref(dev), ordinal)
            or lib.cuDeviceGetAttribute(ctypes.byref(sms), _ATTR_SMS, dev)
            or lib.cuDeviceGetAttribute(ctypes.byref(per_sm), _ATTR_THREADS_PER_SM, dev)
            or lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev)):
        return None
    try:
        if lib.cuCtxPushCurrent_v2(ctx):
            return None
        try:
            if lib.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)):
                return None
        finally:
            lib.cuCtxPopCurrent_v2(ctypes.byref(ctypes.c_void_p()))
    finally:
        lib.cuDevicePrimaryCtxRelease_v2(dev)
    return int(free.value), int(sms.value) * int(per_sm.value)
