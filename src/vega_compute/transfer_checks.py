import numpy as np


def validate(n, reps):
    if not 1 <= n <= 2**24 or reps < 3:
        raise ValueError("1 to 16777216 elements and at least 3 reps are required")


def check(expected, raw):
    if memoryview(raw).nbytes != expected.nbytes or not np.array_equal(
        np.frombuffer(raw, dtype=np.uint32), expected.view(np.uint32)
    ):
        raise ArithmeticError("Incomplete transfer or altered content")
