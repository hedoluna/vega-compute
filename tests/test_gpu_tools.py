"""Matmul kernel variants and the GPU benchmark commands, on a Vulkan adapter."""

import json
import struct
from typing import cast

import numpy as np
import pytest

from vega_compute import crossover, gpu, stencil_gpu
from vega_compute.kernel import build_matmul_wgsl


@pytest.mark.parametrize("tile", [4, 8])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize(
    ("pipelined", "double_buffer"), [(False, False), (True, False), (False, True)]
)
@pytest.mark.gpu
def test_every_matmul_variant_multiplies(tile, transposed, pipelined, double_buffer):
    from wgpu import BufferUsage as U

    device = gpu.device()
    n = 128
    rng = np.random.default_rng(8)
    a, b = (rng.standard_normal((n, n), dtype=np.float32) for _ in range(2))
    code = build_matmul_wgsl(tile, tile, 16, transposed, pipelined, double_buffer)
    module = device.create_shader_module(code=code)
    pipeline = device.create_compute_pipeline(
        layout="auto", compute={"module": module, "entry_point": "main"}
    )
    buffers = [device.create_buffer_with_data(data=x, usage=U.STORAGE) for x in (a, b)]
    out = device.create_buffer(size=a.nbytes, usage=U.STORAGE | U.COPY_SRC)
    params = device.create_buffer_with_data(
        data=struct.pack("<4I", n, 0, 0, 0), usage=U.UNIFORM
    )
    group = device.create_bind_group(
        layout=pipeline.get_bind_group_layout(0),
        entries=[
            {"binding": i, "resource": {"buffer": x, "offset": 0, "size": x.size}}
            for i, x in enumerate((*buffers, out, params))
        ],
    )
    encoder = device.create_command_encoder()
    compute = encoder.begin_compute_pass()
    compute.set_pipeline(pipeline)
    compute.set_bind_group(0, group)
    compute.dispatch_workgroups(n // (16 * tile), n // (16 * tile), 1)
    compute.end()
    device.queue.submit([encoder.finish()])
    raw = cast(memoryview, device.queue.read_buffer(out))
    got = np.frombuffer(raw, np.float32).reshape(n, n)
    np.testing.assert_allclose(got, a @ b, atol=1e-3)


@pytest.mark.gpu
def test_crossover_command_writes_measurements(tmp_path):
    pytest.importorskip("numba")
    output = tmp_path / "chain.json"
    crossover.main(
        ["--sizes", "1024", "--steps", "1", "2", "--reps", "4", "--output", str(output)]
    )
    data = json.loads(output.read_text(encoding="utf8"))
    assert set(data["sizes"]["1024"]) == {"1", "2"}
    assert "host" not in data["device"]


@pytest.mark.gpu
def test_stencil_command_writes_measurements(tmp_path):
    pytest.importorskip("numba")
    output = tmp_path / "stencil.json"
    stencil_gpu.main(
        ["--sides", "16", "--steps", "1", "2", "--reps", "5", "--output", str(output)]
    )
    data = json.loads(output.read_text(encoding="utf8"))
    assert set(data["crossover"]) == {"256"}


@pytest.mark.parametrize(
    "arguments",
    [["--reps", "1"], ["--sizes", "0"], ["--steps", "2", "1"], ["--steps", "17"]],
)
def test_crossover_rejects_bad_settings(arguments, tmp_path):
    with pytest.raises(SystemExit):
        crossover.main([*arguments, "--output", str(tmp_path / "x.json")])


@pytest.mark.parametrize(
    "arguments",
    [["--reps", "7"], ["--sides", "8", "8"], ["--steps", "2", "1"]],
)
def test_stencil_command_rejects_bad_settings(arguments, tmp_path):
    with pytest.raises(SystemExit):
        stencil_gpu.main([*arguments, "--output", str(tmp_path / "x.json")])
