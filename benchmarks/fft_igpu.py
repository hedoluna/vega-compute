"""Prototype: batched Stockham radix-4 FFT in WGSL (FP32). Not part of the package.

Forward sign and 1/sqrt(N) scaling follow the reference passed on the command line
(measured, not assumed).

Run in an empty directory containing ``data/``: ``prepare``, then the Java
reference ``fft_reference/Ref.java`` against the fft library classes, then ``run``.
"""

import json
import statistics as st
import struct
import sys
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import scipy.fft
from wgpu import BufferUsage as U

from vega_compute.gpu import device

HEAD = """
struct P { quarter: u32, stride: u32, batch: u32, size: u32, sign: f32, scale: f32 }
@group(0) @binding(0) var<storage, read> x: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> y: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec2<f32>>;
@group(0) @binding(3) var<uniform> u: P;
fn mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>,
        @builtin(num_workgroups) groups: vec3<u32>) {
  let i = id.x + id.y * groups.x * 64u;
"""
RADIX4 = (
    HEAD
    + """
  if (i >= u.batch * u.size / 4u) { return; }
  let quarterN = u.size / 4u;
  let base = (i / quarterN) * u.size;
  let t = i % quarterN;
  let p = t / u.stride;
  let q = t % u.stride;
  let in0 = base + q + u.stride * p;
  let step = u.stride * u.quarter;
  let a = x[in0];
  let b = x[in0 + step];
  let c = x[in0 + 2u * step];
  let d = x[in0 + 3u * step];
  let apc = a + c;
  let amc = a - c;
  let bpd = b + d;
  let bmd = b - d;
  let j = u.sign * vec2<f32>(-bmd.y, bmd.x);
  let k = p * u.stride;
  let out = base + q + u.stride * 4u * p;
  y[out] = (apc + bpd) * u.scale;
  y[out + u.stride] = mul(w[k], amc + j) * u.scale;
  y[out + 2u * u.stride] = mul(w[2u * k], apc - bpd) * u.scale;
  y[out + 3u * u.stride] = mul(w[3u * k], amc - j) * u.scale;
}
"""
)
RADIX2 = (
    HEAD
    + """
  if (i >= u.batch * u.size / 2u) { return; }
  let halfN = u.size / 2u;
  let base = (i / halfN) * u.size;
  let q = i % halfN;
  let a = x[base + q];
  let b = x[base + q + halfN];
  y[base + q] = (a + b) * u.scale;
  y[base + q + halfN] = (a - b) * u.scale;
}
"""
)


class GpuFFT:
    def __init__(self, size, batch, sign):
        d = self.d = device()
        bytes_ = size * batch * 8
        self.bufs = [
            d.create_buffer(size=bytes_, usage=U.STORAGE | U.COPY_DST | U.COPY_SRC)
            for _ in range(2)
        ]
        table = np.exp(sign * 2j * np.pi * np.arange(size) / size).astype(np.complex64)
        w = d.create_buffer_with_data(data=table, usage=U.STORAGE)
        stages, n, s = [], size, 1
        while n >= 4:
            stages.append((RADIX4, n // 4, s, (batch * size // 4)))
            n //= 4
            s *= 4
        if n == 2:
            stages.append((RADIX2, 1, s, batch * size // 2))
        pipes = {}
        self.passes = []
        for i, (code, quarter, stride, items) in enumerate(stages):
            if code not in pipes:
                pipes[code] = d.create_compute_pipeline(
                    layout="auto",
                    compute={
                        "module": d.create_shader_module(code=code),
                        "entry_point": "main",
                    },
                )
            pipe = pipes[code]
            scale = size**-0.5 if i == len(stages) - 1 else 1.0
            params = d.create_buffer_with_data(
                data=struct.pack(
                    "<4I2f2f", quarter, stride, batch, size, sign, scale, 0, 0
                ),
                usage=U.UNIFORM,
            )
            res = [self.bufs[i % 2], self.bufs[(i + 1) % 2]]
            if code is RADIX4:
                res.append(w)
            entries = [
                {"binding": k, "resource": {"buffer": b}} for k, b in enumerate(res)
            ]
            entries.append({"binding": 3, "resource": {"buffer": params}})
            group = d.create_bind_group(
                layout=pipe.get_bind_group_layout(0), entries=entries
            )
            groups = -(-items // 64)
            gx = min(groups, 32768)
            self.passes.append((pipe, group, gx, -(-groups // gx)))
        self.result = self.bufs[len(stages) % 2]

    def upload(self, data):
        self.d.queue.write_buffer(self.bufs[0], 0, data)

    def compute(self):
        enc = self.d.create_command_encoder()
        cp = enc.begin_compute_pass()
        for pipe, group, gx, gy in self.passes:
            cp.set_pipeline(pipe)
            cp.set_bind_group(0, group)
            cp.dispatch_workgroups(gx, gy, 1)
        cp.end()
        self.d.queue.submit([enc.finish()])

    def read(self):
        data = cast(memoryview, self.d.queue.read_buffer(self.result))
        return np.frombuffer(data, np.complex64)


def median_ms(fn, reps=9):
    for _ in range(3):
        fn()
    v = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        v.append((time.perf_counter() - t) * 1000)
    return st.median(v)


def measure(n, batch, sign, one, java, peak, rng):
    data = (
        rng.uniform(-1, 1, (batch, n)) + 1j * rng.uniform(-1, 1, (batch, n))
    ).astype(np.complex64)
    data[0] = one
    fwd: Any = scipy.fft.ifft if sign > 0 else scipy.fft.fft
    exact = fwd(data.astype(np.complex128), norm="ortho", axis=-1)
    g = GpuFFT(n, batch, sign)

    def whole():
        g.upload(data)
        g.compute()
        return g.read()

    def resident():
        g.compute()
        g.d.queue.read_buffer(g.result, 0, 8)

    got = whole().reshape(batch, n)
    row = {
        "n": n,
        "batch": batch,
        "sign": sign,
        "gpu_rel_err": float(np.abs(got - exact).max() / np.abs(exact).max()),
        "gpu_vs_java": float(np.abs(got[0] - java).max() / peak),
        "scipy_rel_err": float(
            np.abs(fwd(data, norm="ortho") - exact).max() / np.abs(exact).max()
        ),
        "gpu_ms": median_ms(whole),
        "gpu_compute_only_ms": median_ms(resident),
        "scipy_1_ms": median_ms(lambda: fwd(data, norm="ortho")),
        "scipy_all_ms": median_ms(lambda: fwd(data, norm="ortho", workers=-1)),
        "numpy_ms": median_ms(
            lambda: (
                np.fft.ifft(data, norm="ortho")
                if sign > 0
                else np.fft.fft(data, norm="ortho")
            )
        ),
    }
    return row


SIZES = (1024, 4096, 16384, 65536)

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    if sys.argv[1] == "prepare":
        for n in SIZES:
            rng.uniform(-1, 1, 2 * n).astype("<f8").tofile(f"data/in_{n}.bin")
        sys.exit()
    out = []
    for n in SIZES:
        raw = np.fromfile(f"data/in_{n}.bin")
        one = raw[:n] + 1j * raw[n:]
        java = np.fromfile(f"data/java_{n}.bin").view(np.complex128)
        errs = {
            s: np.abs(
                (
                    np.fft.ifft(one, norm="ortho")
                    if s > 0
                    else np.fft.fft(one, norm="ortho")
                )
                - java
            ).max()
            for s in (1, -1)
        }
        sign = min(errs, key=lambda s: errs[s])
        assert errs[sign] < 1e-9, errs
        peak = np.abs(java).max()
        for batch in (1, 64, 1024):
            if batch * n > 1 << 22:
                continue
            row = measure(n, batch, sign, one, java, peak, rng)
            out.append(row)
            print(row, flush=True)
    Path("gpu.json").write_text(json.dumps(out, indent=1))
