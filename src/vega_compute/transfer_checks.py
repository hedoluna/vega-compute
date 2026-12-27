import numpy as np


def validate(n, reps):
    if not 1 <= n <= 2**24 or reps < 3:
        raise ValueError("Richiesti da 1 a 16777216 elementi e almeno 3 giri")


def check(expected, raw):
    if memoryview(raw).nbytes != expected.nbytes or not np.array_equal(
        np.frombuffer(raw, dtype=np.uint32), expected.view(np.uint32)
    ):
        raise ArithmeticError("Trasferimento incompleto o contenuto alterato")
