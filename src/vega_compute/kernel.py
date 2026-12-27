"""Generatore del kernel matmul float32 in WGSL, parametrico.

Ogni workgroup calcola un tile di C di BM x BN (BM = 16*TM, BN = 16*TN) con 16x16 thread.
Ogni thread calcola un blocco TM x TN di C con accumulatori scalari.
I tile di A e B passano per la memoria condivisa, con caricamenti vec4 dalla memoria globale.

transposed_a=False: As[m][kv]  (vec4 lungo k), inner loop legge scalari di A.
transposed_a=True:  As[k][m4]  (vec4 lungo m), inner loop legge vec4 di A.
pipelined=False: per tile, carica -> scrive in LDS -> barriera -> calcola -> barriera.
pipelined=True:  il tile successivo viene caricato in registri mentre si calcola quello corrente;
                 la scrittura in LDS avviene dopo una barriera, con due barriere per tile.
double_buffer=True (richiede pipelined): due buffer in LDS, una sola barriera per tile.
                 Si calcola dal buffer corrente e si scrive il successivo.
"""


def build_matmul_wgsl(
    TM, TN, BK, transposed_a=False, pipelined=False, double_buffer=False
):
    assert TM % 4 == 0 and TN % 4 == 0 and BK % 4 == 0
    if double_buffer:
        pipelined = True
    BM, BN, KV = 16 * TM, 16 * TN, BK // 4
    A_TOTAL, B_TOTAL = BM * KV, BK * (BN // 4)
    QA = -(-A_TOTAL // 256)
    QB = -(-B_TOTAL // 256)
    comps = "xyzw"

    if transposed_a:
        as_type = f"array<array<vec4<f32>, {BM // 4}>, {BK}>"
    else:
        as_type = f"array<array<vec4<f32>, {KV}>, {BM}>"
    bs_type = f"array<array<vec4<f32>, {BN // 4}>, {BK}>"
    if double_buffer:
        as_decl = f"var<workgroup> As: array<{as_type}, 2>;"
        bs_decl = f"var<workgroup> Bs: array<{bs_type}, 2>;"
    else:
        as_decl = f"var<workgroup> As: {as_type};"
        bs_decl = f"var<workgroup> Bs: {bs_type};"

    out = [
        f"""
struct Dims {{ n: u32, row0: u32, p0: u32, p1: u32 }}

@group(0) @binding(0) var<storage, read> a4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> b4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> c4: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> dims: Dims;

const BM: u32 = {BM}u;
const BN: u32 = {BN}u;
const BK: u32 = {BK}u;
const KV: u32 = {KV}u;

{as_decl}
{bs_decl}

@compute @workgroup_size(16, 16)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wid: vec3<u32>) {{
    let n = dims.n;
    let tid = lid.y * 16u + lid.x;
    let by = dims.row0 + wid.y * BM;
    let bx = wid.x * BN;
    let ty = lid.y * {TM}u;
    let tx4 = lid.x * {TN // 4}u;
    let ntiles = n / BK;
"""
    ]
    for i in range(TM):
        for j in range(TN):
            out.append(f"    var acc_{i}_{j}: f32 = 0.0;")

    if pipelined:
        for q in range(QA):
            out.append(f"    var ra_{q}: vec4<f32>;")
        for q in range(QB):
            out.append(f"    var rb_{q}: vec4<f32>;")

    def buf(b):
        """Prefisso di indice per il buffer di LDS (solo con double buffering)."""
        return f"[{b}]" if double_buffer else ""

    def store_a_lines(pad, v, m, kv, b):
        if transposed_a:
            return [
                f"{pad}As{buf(b)}[{kv} * 4u + {c}u][{m} / 4u][{m} % 4u] = {v}.{comps[c]};"
                for c in range(4)
            ]
        return [f"{pad}As{buf(b)}[{m}][{kv}] = {v};"]

    def load_regs(tile_expr, indent):
        """Globale -> registri ra_q, rb_q."""
        pad = " " * indent
        lines = []
        for q in range(QA):
            lines.append(f"{pad}{{ let e = tid + {q * 256}u;")
            lines.append(f"{pad}  if (e < {A_TOTAL}u) {{")
            lines.append(f"{pad}    let m = e / KV; let kv = e % KV;")
            lines.append(
                f"{pad}    ra_{q} = a4[((by + m) * n) / 4u + ({tile_expr}) * KV + kv];"
            )
            lines.append(f"{pad}  }} }}")
        for q in range(QB):
            lines.append(f"{pad}{{ let e = tid + {q * 256}u;")
            lines.append(f"{pad}  if (e < {B_TOTAL}u) {{")
            lines.append(f"{pad}    let k = e / {BN // 4}u; let n4 = e % {BN // 4}u;")
            lines.append(
                f"{pad}    rb_{q} = b4[((({tile_expr}) * BK + k) * n) / 4u + bx / 4u + n4];"
            )
            lines.append(f"{pad}  }} }}")
        return lines

    def load_direct(tile_expr, indent, b):
        """Globale -> LDS direttamente (modalità non pipelined)."""
        pad = " " * indent
        lines = []
        for q in range(QA):
            lines.append(f"{pad}{{ let e = tid + {q * 256}u;")
            lines.append(f"{pad}  if (e < {A_TOTAL}u) {{")
            lines.append(f"{pad}    let m = e / KV; let kv = e % KV;")
            lines.append(
                f"{pad}    let v = a4[((by + m) * n) / 4u + ({tile_expr}) * KV + kv];"
            )
            lines.extend(store_a_lines(f"{pad}    ", "v", "m", "kv", b))
            lines.append(f"{pad}  }} }}")
        for q in range(QB):
            lines.append(f"{pad}{{ let e = tid + {q * 256}u;")
            lines.append(f"{pad}  if (e < {B_TOTAL}u) {{")
            lines.append(f"{pad}    let k = e / {BN // 4}u; let n4 = e % {BN // 4}u;")
            lines.append(
                f"{pad}    let v = b4[((({tile_expr}) * BK + k) * n) / 4u + bx / 4u + n4];"
            )
            lines.append(f"{pad}    Bs{buf(b)}[k][n4] = v;")
            lines.append(f"{pad}  }} }}")
        return lines

    def store_regs(indent, b):
        """Registri ra_q, rb_q -> LDS (buffer b)."""
        pad = " " * indent
        lines = []
        for q in range(QA):
            lines.append(f"{pad}{{ let e = tid + {q * 256}u;")
            lines.append(f"{pad}  if (e < {A_TOTAL}u) {{")
            lines.append(f"{pad}    let m = e / KV; let kv = e % KV;")
            lines.extend(store_a_lines(f"{pad}    ", f"ra_{q}", "m", "kv", b))
            lines.append(f"{pad}  }} }}")
        for q in range(QB):
            lines.append(f"{pad}{{ let e = tid + {q * 256}u;")
            lines.append(f"{pad}  if (e < {B_TOTAL}u) {{")
            lines.append(f"{pad}    let k = e / {BN // 4}u; let n4 = e % {BN // 4}u;")
            lines.append(f"{pad}    Bs{buf(b)}[k][n4] = rb_{q};")
            lines.append(f"{pad}  }} }}")
        return lines

    def compute_lines(indent, b):
        pad = " " * indent
        lines = []
        for kv in range(KV):
            for kc in range(4):
                k = kv * 4 + kc
                lines.append(f"{pad}{{")
                if transposed_a:
                    for g in range(TM // 4):
                        lines.append(
                            f"{pad}  let av_{g} = As{buf(b)}[{k}u][ty / 4u + {g}u];"
                        )
                    for i in range(TM):
                        lines.append(f"{pad}  let a_{i} = av_{i // 4}.{comps[i % 4]};")
                else:
                    for i in range(TM):
                        lines.append(
                            f"{pad}  let a_{i} = As{buf(b)}[ty + {i}u][{kv}u].{comps[kc]};"
                        )
                for j4 in range(TN // 4):
                    lines.append(f"{pad}  let bv_{j4} = Bs{buf(b)}[{k}u][tx4 + {j4}u];")
                for j in range(TN):
                    lines.append(f"{pad}  let b_{j} = bv_{j // 4}.{comps[j % 4]};")
                for i in range(TM):
                    for j in range(TN):
                        lines.append(
                            f"{pad}  acc_{i}_{j} = acc_{i}_{j} + a_{i} * b_{j};"
                        )
                lines.append(f"{pad}}}")
        return lines

    if double_buffer:
        # prologo: tile 0 nel buffer 0
        out.append("    {")
        out.append("        let t = 0u;")
        out.extend(load_regs("t", 8))
        out.extend(store_regs(8, 0))
        out.append("    }")
        out.append("    workgroupBarrier();")
        out.append("    for (var t: u32 = 0u; t < ntiles; t = t + 1u) {")
        out.append("        let cur = t % 2u;")
        out.append("        let nxt = 1u - cur;")
        out.append("        let tn = min(t + 1u, ntiles - 1u);")
        out.extend(load_regs("tn", 8))  # globale -> registri
        out.extend(compute_lines(8, "cur"))  # calcolo dal buffer corrente
        out.extend(store_regs(8, "nxt"))  # registri -> buffer successivo
        out.append("        workgroupBarrier();")
        out.append("    }")
    elif pipelined:
        out.append("    {")
        out.append("        let t = 0u;")
        out.extend(load_regs("t", 8))
        out.extend(store_regs(8, ""))
        out.append("    }")
        out.append("    workgroupBarrier();")
        out.append("    for (var t: u32 = 0u; t < ntiles; t = t + 1u) {")
        out.append("        let tn = min(t + 1u, ntiles - 1u);")
        out.extend(load_regs("tn", 8))
        out.extend(compute_lines(8, ""))
        out.append("        workgroupBarrier();")
        out.extend(store_regs(8, ""))
        out.append("        workgroupBarrier();")
        out.append("    }")
    else:
        out.append("    for (var t: u32 = 0u; t < ntiles; t = t + 1u) {")
        out.extend(load_direct("t", 8, ""))
        out.append("        workgroupBarrier();")
        out.extend(compute_lines(8, ""))
        out.append("        workgroupBarrier();")
        out.append("    }")

    for i in range(TM):
        for j4 in range(TN // 4):
            vals = ", ".join(f"acc_{i}_{j4 * 4 + c}" for c in range(4))
            out.append(
                f"    c4[((by + ty + {i}u) * n) / 4u + (bx + lid.x * {TN}u) / 4u + {j4}u] "
                f"= vec4<f32>({vals});"
            )
    out.append("}")
    return "\n".join(out) + "\n"
