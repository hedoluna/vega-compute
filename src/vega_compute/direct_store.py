"""Write finished rows straight to memory, without reading them into the cache.

A normal store first loads the line it overwrites. For an output larger than
the cache that load is wasted; non-temporal stores (section 2.13 of the AMD
Zen 2 optimization guide) skip it. Outputs that fit in the cache lose by it,
hence ``worthwhile``. Call ``fence`` once a thread has finished its rows.
"""

from typing import Any

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic

LANES = np.int64(8)
ALIGNMENT = np.int64(32)
# Measured on a Ryzen 7 PRO 4750U (8 MiB L3): no gain at 4 MiB, gain at 16 MiB.
MIN_BYTES = 8 << 20


def worthwhile(nbytes: int) -> bool:
    return nbytes >= MIN_BYTES


def _store8_code(typingctx, target, source):
    """Copy eight FP32 values between addresses; ``target`` is 32-byte aligned."""

    def codegen(context, builder, signature, args):
        vector = ir.VectorType(ir.FloatType(), 8).as_pointer()
        value = builder.load(builder.inttoptr(args[1], vector), align=4)
        store = builder.store(value, builder.inttoptr(args[0], vector), align=32)
        flag = builder.module.add_metadata([ir.Constant(ir.IntType(32), 1)])
        store.set_metadata("nontemporal", flag)
        return context.get_dummy_value()

    return types.void(types.int64, types.int64), codegen


def _fence_code(typingctx):
    """Make this thread's direct writes visible before it reports completion."""

    def codegen(context, builder, signature, args):
        builder.fence("seq_cst")
        return context.get_dummy_value()

    return types.void(), codegen


# Numba supplies the typing context, which type checkers cannot know.
_store8: Any = intrinsic(_store8_code)
fence: Any = intrinsic(_fence_code)


@njit(inline="never", cache=True, nogil=True)
def copy_row(target, source):
    """``target[:] = source`` for contiguous FP32 rows of equal length."""
    size = target.shape[0]
    to, start = np.int64(target.ctypes.data), np.int64(source.ctypes.data)
    j = 0
    while j < size and (to + 4 * j) % ALIGNMENT != 0:
        target[j] = source[j]
        j += 1
    while j + LANES <= size:
        _store8(to + 4 * j, start + 4 * j)
        j += LANES
    while j < size:
        target[j] = source[j]
        j += 1
