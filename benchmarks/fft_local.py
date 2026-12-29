"""Prototype: FFT with large radices in workgroup memory, mapped copies. FP32.

Not part of the package. ``python benchmarks/fft_local.py out.json`` compares it
with the radix-4 shader in ``fft_igpu.py`` and SciPy, alternating the cases.
"""

import json
import statistics as st
import struct
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import scipy.fft
import wgpu
from fft_igpu import GpuFFT
from wgpu import BufferUsage as U

from vega_compute.gpu import adapter

THREADS, LDS = 256, 2048  # invocations per group; complex points in each of two arrays


@lru_cache(maxsize=1)
def device():
    return adapter().request_device_sync(
        required_limits={
            "max-compute-workgroup-storage-size": 32768,
            "max-compute-invocations-per-workgroup": THREADS,
            "max-compute-workgroup-size-x": THREADS,
        }
    )


def shader(radix, cols, sign):
    """One Stockham stage of the given radix; `cols` neighbouring columns per group."""
    stages, n, s = [], radix, 1
    while n > 1:
        r = 4 if n >= 4 else 2
        stages.append((r, n // r, s))
        n //= r
        s *= r
    src, dst, body = "A", "B", ""
    for r, quarter, s in stages:
        step = radix // r
        body += f"""
  workgroupBarrier();
  for (var t = l; t < {cols * radix // r}u; t += {THREADS}u) {{
    let c = t / {radix // r}u;
    let v = t % {radix // r}u;
    let p = v / {s}u;
    let q = v % {s}u;
    let base = c * {radix}u;
    let in0 = base + q + {s}u * p;
    let o = base + q + {s * r}u * p;
"""
        if r == 4:
            body += f"""
    let a = {src}[in0]; let b = {src}[in0 + {step}u];
    let cc = {src}[in0 + {2 * step}u]; let d = {src}[in0 + {3 * step}u];
    let apc = a + cc; let amc = a - cc; let bpd = b + d; let bmd = b - d;
    let j = {sign:.1f} * vec2<f32>(-bmd.y, bmd.x);
    let k = p * {s}u * (u.size / {radix}u);
    {dst}[o] = apc + bpd;
    {dst}[o + {s}u] = mul(w[k], amc + j);
    {dst}[o + {2 * s}u] = mul(w[2u * k], apc - bpd);
    {dst}[o + {3 * s}u] = mul(w[3u * k], amc - j);
  }}"""
        else:
            body += f"""
    let a = {src}[in0]; let b = {src}[in0 + {step}u];
    {dst}[o] = a + b;
    {dst}[o + {s}u] = mul(w[p * {s}u * (u.size / {radix}u)], a - b);
  }}"""
        src, dst = dst, src
    return f"""
struct P {{ stride: u32, batch: u32, size: u32, scale: f32 }}
@group(0) @binding(0) var<storage, read> x: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> y: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec2<f32>>;
@group(0) @binding(3) var<uniform> u: P;
var<workgroup> A: array<vec2<f32>, {cols * radix}>;
var<workgroup> B: array<vec2<f32>, {cols * radix}>;
fn mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {{
  return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}}
@compute @workgroup_size({THREADS})
fn main(@builtin(local_invocation_index) l: u32,
        @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) groups: vec3<u32>) {{
  let first = (wid.x + wid.y * groups.x) * {cols}u;
  let perT = u.size / {radix}u;           // columns in one transform
  let total = u.batch * perT;
  for (var t = l; t < {cols * radix}u; t += {THREADS}u) {{
    let col = first + t / {radix}u;
    let m = t % {radix}u;
    if (col < total) {{ A[t] = x[(col / perT) * u.size + col % perT + m * perT]; }}
  }}
{body}
  workgroupBarrier();
  for (var t = l; t < {cols * radix}u; t += {THREADS}u) {{
    let col = first + t / {radix}u;
    let k = t % {radix}u;
    if (col < total) {{
      let c = col % perT;
      let p = c / u.stride;
      let q = c % u.stride;
      let out = (col / perT) * u.size + q + u.stride * ({radix}u * p + k);
      y[out] = mul(w[p * u.stride * k], {src}[t]) * u.scale;
    }}
  }}
}}
"""


def plan(size, top):
    """Split log2(size) into the fewest radices not above `top`, evenly."""
    bits = size.bit_length() - 1
    count = -(-bits // (top.bit_length() - 1))
    return [1 << (bits // count + (i < bits % count)) for i in range(count)]


class LocalFFT:
    def __init__(self, size, batch, sign, top=1024):
        d = self.d = device()
        self.bufs = [
            d.create_buffer(
                size=size * batch * 8, usage=U.STORAGE | U.COPY_DST | U.COPY_SRC
            )
            for _ in range(2)
        ]
        w = d.create_buffer_with_data(
            data=np.exp(sign * 2j * np.pi * np.arange(size) / size).astype(
                np.complex64
            ),
            usage=U.STORAGE,
        )
        self.radices = plan(size, top)
        self.passes, s = [], 1
        for i, r in enumerate(self.radices):
            columns = batch * size // r
            cols = max(1, min(LDS // r, columns))
            module = d.create_shader_module(code=shader(r, cols, float(sign)))
            pipe = d.create_compute_pipeline(
                layout="auto", compute={"module": module, "entry_point": "main"}
            )
            scale = size**-0.5 if i == len(self.radices) - 1 else 1.0
            params = d.create_buffer_with_data(
                data=struct.pack("<3If", s, batch, size, scale), usage=U.UNIFORM
            )
            res = [self.bufs[i % 2], self.bufs[(i + 1) % 2], w, params]
            group = d.create_bind_group(
                layout=pipe.get_bind_group_layout(0),
                entries=[
                    {"binding": k, "resource": {"buffer": b}} for k, b in enumerate(res)
                ],
            )
            groups = -(-columns // cols)
            gx = min(groups, 32768)
            self.passes.append((pipe, group, gx, -(-groups // gx)))
            s *= r
        self.result = self.bufs[len(self.radices) % 2]

    upload = GpuFFT.upload
    compute = GpuFFT.compute
    read = GpuFFT.read


class Mapped:
    """Persistent staging buffers: one submit for upload copy, passes and download copy."""

    def __init__(self, engine, batch, n):
        self.g, self.d, self.shape = engine, engine.d, (batch, n)
        self.size = batch * n * 8
        self.up = self.d.create_buffer(size=self.size, usage=U.MAP_WRITE | U.COPY_SRC)
        self.down = self.d.create_buffer(size=self.size, usage=U.MAP_READ | U.COPY_DST)

    def __call__(self, data):
        self.up.map_sync(wgpu.MapMode.WRITE)
        self.up.write_mapped(data)
        self.up.unmap()
        e = self.d.create_command_encoder()
        e.copy_buffer_to_buffer(self.up, 0, self.g.bufs[0], 0, self.size)
        cp = e.begin_compute_pass()
        for pipe, group, gx, gy in self.g.passes:
            cp.set_pipeline(pipe)
            cp.set_bind_group(0, group)
            cp.dispatch_workgroups(gx, gy, 1)
        cp.end()
        e.copy_buffer_to_buffer(self.g.result, 0, self.down, 0, self.size)
        self.d.queue.submit([e.finish()])
        self.down.map_sync(wgpu.MapMode.READ)
        out = np.frombuffer(self.down.read_mapped(copy=False), np.complex64).copy()
        self.down.unmap()
        return out.reshape(self.shape)


def once(fn):
    t = time.perf_counter()
    fn()
    return (time.perf_counter() - t) * 1000


def measure(n, batch, rng):
    inputs = [
        (rng.uniform(-1, 1, (batch, n)) + 1j * rng.uniform(-1, 1, (batch, n))).astype(
            np.complex64
        )
        for _ in range(2)
    ]
    data = inputs[0]
    radix4, local = GpuFFT(n, batch, 1), LocalFFT(n, batch, 1, 256)
    m4, ml = Mapped(radix4, batch, n), Mapped(local, batch, n)
    error = 0.0
    for x in inputs + inputs:  # changing inputs: stale buffers would show
        inverse: Any = scipy.fft.ifft
        exact = inverse(x.astype(np.complex128), norm="ortho", axis=-1)
        for engine in (m4, ml):
            diff = np.abs(engine(x) - exact).max() / np.abs(exact).max()
            error = max(error, float(diff))
    if error >= 1e-6:
        raise RuntimeError(f"Wrong result at {n} x {batch}: {error}")

    def copies(engine):
        engine.upload(data)
        engine.compute()
        engine.read()

    def compute_only(engine):
        engine.compute()
        engine.d.queue.read_buffer(engine.result, 0, 8)

    cases = {
        "radix4_queue_copies": lambda: copies(radix4),
        "local_queue_copies": lambda: copies(local),
        "radix4_compute": lambda: compute_only(radix4),
        "local_compute": lambda: compute_only(local),
        "radix4_mapped": lambda: m4(data),
        "local_mapped": lambda: ml(data),
        "scipy_all": lambda: scipy.fft.ifft(data, norm="ortho", workers=-1),
        "scipy_1": lambda: scipy.fft.ifft(data, norm="ortho"),
    }
    names = list(cases)
    for name in names:
        cases[name]()
        cases[name]()
    samples = {name: [] for name in names}
    for i in range(15):
        for name in names[i % len(names) :] + names[: i % len(names)]:
            samples[name].append(once(cases[name]))
    median = {k: round(st.median(v), 2) for k, v in samples.items()}
    print(n, batch, median, f"err={error:.1e}", flush=True)
    return {"n": n, "batch": batch, "rel_err": error, "ms": samples}


if __name__ == "__main__":
    generator = np.random.default_rng(7)
    rows = [
        measure(n, batch, generator)
        for n in (1024, 4096, 16384, 65536)
        for batch in (1, 64, 1024)
        if n * batch <= 1 << 22
    ]
    Path(sys.argv[1]).write_text(json.dumps(rows))
