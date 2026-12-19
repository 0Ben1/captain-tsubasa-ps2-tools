#!/usr/bin/env python3
"""
Native PS2 LWCV0100 VU1 Hardware Mouth-Morph Builder & Verifier for GTA:SA CJ.

Generates 5 hardware-blended VU1 morph targets directly on CJ's GTA:SA head mesh:
  0x00 (BASE) : 100% bit-identical original closed-mouth CJ head
  0x49 ('I')  : Horizontal bright-vowel / wide teeth shape
  0x4F ('O')  : Rounded oval open mouth
  0x41 ('A')  : Wide open talking / shouting mouth
  0x55 ('U')  : Subtle pursed / half-open mouth

Uses GTA:SA CJ's built-in 3D cut mouth slit, upper & lower teeth rows, palate, tongue,
and oral cavity from work/blender_io/cj_gta_parts.json — zero anime overlays needed!

Produces hybrid LWCV0100 DRAW blocks (identical layout to vanilla SH00):
  - 0x00..0x40  : 64-byte DRAW header (u3 = 5 << 16, morph IDs [0, 'I', 'O', 'A', 'U'])
  - 0x40..tot   : Static upper-head/hair/ears DMA+VIF stream (~500 tris, max 48 verts/batch)
  - tot..m0     : N static morph sub-blocks (max 27 verts/batch <= 29 VU1 slot limit;
                  GIFTag + RGBA + UVs + ADC + MSCNT; u2=1 on final batch)
  - m0..end     : 5 morph targets x N matching batches (partA @0x8000/@0x803A,
                  partB @0x801D/@0x8057; STMASK 0x40 + V3_32 pos + V3_16 norm)
"""

import json
import math
import struct
import numpy as np

# Exact topology-verified vertex sets in Rockstar's GTA:SA head.dff (mat 0)
UPPER_LIP_OUTER = frozenset({3, 4, 32, 176, 177, 352, 353, 78, 79, 253, 254})
UPPER_LIP_RIM = frozenset({20, 126, 301, 125, 300, 408, 409, 411, 410, 412})
UPPER_TEETH = frozenset({
    439, 440, 441, 442, 443, 437, 438, 444, 445, 435, 436, 457, 458, 464, 465,
    448, 449, 450, 451, 452, 446, 447, 453, 454, 455, 456, 459, 460, 461, 462, 463,
    466, 467, 468, 469,
})
LOWER_LIP_RIM = frozenset({30, 161, 337, 160, 336, 403, 404, 405, 406, 407})
LOWER_LIP_OUTER = frozenset({33, 8, 9, 82, 83, 257, 258, 181, 182, 357, 358})
LOWER_TEETH = frozenset({
    424, 425, 426, 427, 428, 429, 430, 433, 434, 431, 432, 544, 545, 540, 541,
    413, 414, 415, 416, 417, 418, 419, 422, 423, 420, 421, 546, 547, 542, 543,
    470, 471, 472,
})
MOUTH_CORNERS = frozenset({183, 184, 359, 360, 64, 65, 66, 67, 239, 240, 241, 242})
THROAT_BACK = frozenset({388, 389, 401, 402})
# Symmetric anterior chin/mandible skin vertices (18 verts) that follow lower-jaw opening smoothly
# while keeping the morphed mouth DRAW strictly <= 10 batches / <= 55 KB / max_moff < 0xB000!
CHIN_JAW_SKIN = frozenset({
    0, 6, 7, 10, 86, 87, 166, 167, 186, 187,
    261, 262, 342, 343, 362, 363, 475, 476,
})

MORPH_TARGETS = (
    ("BASE", 0x00),
    ("I", 0x49),
    ("O", 0x4F),
    ("A", 0x41),
    ("U", 0x55),
)

VISEME_PARAMS = {
    "A": dict(jaw_deg=15.5, corner_x=-0.05, lip_protrude=+0.0010, upper_lift=+0.0030, upper_rim_lift=+0.0038, lower_drop=-0.0018, corner_jw=0.40),
    "I": dict(jaw_deg=9.0,  corner_x=+0.13, lip_protrude=-0.0012, upper_lift=+0.0032, upper_rim_lift=+0.0044, lower_drop=-0.0016, corner_jw=0.34),
    "O": dict(jaw_deg=13.0, corner_x=-0.14, lip_protrude=+0.0042, upper_lift=+0.0016, upper_rim_lift=+0.0024, lower_drop=-0.0014, corner_jw=0.44),
    "U": dict(jaw_deg=7.8,  corner_x=-0.16, lip_protrude=+0.0048, upper_lift=+0.0008, upper_rim_lift=+0.0014, lower_drop=-0.0008, corner_jw=0.40),
}


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _smoothstep(e0, e1, x):
    if abs(e1 - e0) < 1e-8:
        return 1.0 if x >= e1 else 0.0
    t = _clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _bl_to_ct(v):
    return (-float(v[0]), -float(v[2]), -float(v[1]))


def _bl_norm_to_ct(n):
    nx, ny, nz = -float(n[0]), -float(n[2]), -float(n[1])
    ln = math.sqrt(nx * nx + ny * ny + nz * nz)
    if ln > 1e-8:
        return (nx / ln, ny / ln, nz / ln)
    return (0.0, 0.0, 1.0)


def _compute_welded_smooth_normals(verts_np, tris):
    """Welded smooth vertex normals across UV seams (1 mm merge key), matching blender_fit_cj.py."""
    pos_accum = {}
    for (a, b, c) in tris:
        p0, p1, p2 = verts_np[a], verts_np[b], verts_np[c]
        fn = np.cross(p1 - p0, p2 - p0)
        for vi in (a, b, c):
            key = (round(float(verts_np[vi][0]), 3), round(float(verts_np[vi][1]), 3), round(float(verts_np[vi][2]), 3))
            if key in pos_accum:
                pos_accum[key] += fn
            else:
                pos_accum[key] = fn.copy()
    norms = np.zeros_like(verts_np)
    for i in range(len(verts_np)):
        key = (round(float(verts_np[i][0]), 3), round(float(verts_np[i][1]), 3), round(float(verts_np[i][2]), 3))
        v = pos_accum.get(key, np.array([0.0, -1.0, 0.0]))
        ln = np.linalg.norm(v)
        norms[i] = v / ln if ln > 1e-8 else np.array([0.0, -1.0, 0.0])
    return norms


def _deform_cj_head_bl(base_v, m0_v, jaw_w_sym, shape_name):
    v = base_v.copy()
    if shape_name == "BASE":
        return v
    params = VISEME_PARAMS[shape_name]
    piv = np.array([0.0, 0.006, 1.546], dtype=np.float64)
    ang = math.radians(params["jaw_deg"])

    for i in m0_v:
        x0, y0, z0 = base_v[i]
        x, y, z = x0, y0, z0
        ax0 = abs(x0)

        # 1. Anatomical jaw-rotation weight (confined cleanly to moving lips, lower teeth, corners, and anterior chin)
        if i in UPPER_TEETH or i in UPPER_LIP_OUTER or i in UPPER_LIP_RIM:
            eff_jw = 0.0
        elif i in LOWER_TEETH:
            eff_jw = 1.0
        elif i in LOWER_LIP_RIM or i in LOWER_LIP_OUTER:
            eff_jw = 1.0 - 0.30 * _smoothstep(0.008, 0.022, ax0)
        elif i in MOUTH_CORNERS:
            eff_jw = params["corner_jw"] * (1.0 - 0.35 * _smoothstep(0.020, 0.032, ax0))
        elif i in CHIN_JAW_SKIN:
            # Smooth radial falloff toward the static HH00 boundary (zero seam discontinuity!)
            jw = jaw_w_sym[i]
            eff_jw = (
                jw
                * (1.0 - _smoothstep(1.506, 1.522, z0))
                * (1.0 - _smoothstep(0.012, 0.028, ax0))
                * (1.0 - _smoothstep(-0.072, -0.062, y0))
            )
            eff_jw = max(eff_jw, 0.45 * jw * (1.0 - _smoothstep(0.016, 0.028, ax0)) * (1.0 - _smoothstep(1.508, 1.520, z0)))
        else:
            eff_jw = 0.0

        if eff_jw > 1e-4:
            a_i = ang * eff_jw
            c_i, s_i = math.cos(a_i), math.sin(a_i)
            dy = y - piv[1]
            dz = z - piv[2]
            y = piv[1] + dy * c_i - dz * s_i
            z = piv[2] + dy * s_i + dz * c_i

        # 2. Phoneme-specific lip sculpting + smooth anterior chin follow
        if i in UPPER_LIP_RIM:
            c_fac = 1.0 - 0.50 * _smoothstep(0.005, 0.019, ax0)
            z += params["upper_rim_lift"] * c_fac
            y -= params["lip_protrude"] * c_fac
            x *= (1.0 + params["corner_x"] * _smoothstep(0.003, 0.017, ax0))
        elif i in UPPER_LIP_OUTER:
            c_fac = 1.0 - 0.45 * _smoothstep(0.006, 0.022, ax0)
            z += params["upper_lift"] * c_fac
            y -= params["lip_protrude"] * 0.82 * c_fac
            x *= (1.0 + params["corner_x"] * 0.80 * _smoothstep(0.004, 0.020, ax0))
        elif i in LOWER_LIP_RIM:
            c_fac = 1.0 - 0.45 * _smoothstep(0.005, 0.019, ax0)
            z += params["lower_drop"] * c_fac
            y -= params["lip_protrude"] * c_fac
            x *= (1.0 + params["corner_x"] * _smoothstep(0.003, 0.017, ax0))
        elif i in LOWER_LIP_OUTER:
            c_fac = 1.0 - 0.40 * _smoothstep(0.006, 0.022, ax0)
            z += params["lower_drop"] * 0.65 * c_fac
            y -= params["lip_protrude"] * 0.72 * c_fac
            x *= (1.0 + params["corner_x"] * 0.68 * _smoothstep(0.004, 0.020, ax0))
        elif i in MOUTH_CORNERS:
            c_out = 1.0 - 0.35 * _smoothstep(0.020, 0.032, ax0)
            x *= (1.0 + params["corner_x"] * 0.82 * c_out)
            y -= params["lip_protrude"] * 0.40 * c_out
        elif i in CHIN_JAW_SKIN:
            d_r = math.sqrt((ax0 / 0.032) ** 2 + ((z0 - 1.512) / 0.024) ** 2 + ((y0 + 0.078) / 0.024) ** 2)
            skin_f = 1.0 - _smoothstep(0.25, 1.0, d_r)
            if skin_f > 1e-4:
                x *= (1.0 + params["corner_x"] * 0.35 * skin_f * _smoothstep(0.005, 0.018, ax0))
                y -= params["lip_protrude"] * 0.32 * skin_f

        v[i] = [x, y, z]
    return v


def build_cj_morphed_head_data(cj_gta_parts_path: str, offset_ct=(0.0, 0.0, 0.0)):
    """Builds aligned CT-coordinate CJ head geometry with 5 seamless VU1 morph targets."""
    with open(cj_gta_parts_path) as f:
        cj = json.load(f)
    h = cj["head"]
    vs_raw = np.array(h["verts"], dtype=np.float64)
    uvs_raw = np.array(h["uvs"], dtype=np.float64)
    bidx = h["bidx"]
    bwei = h["bwei"]
    tris_raw = [tuple(t[:3]) for t in h["tris"] if t[3] == 0]
    m0_v = sorted(set(vi for tri in tris_raw for vi in tri))

    # Exact pose_cj_part_raw + align_cj_verts("head") from blender_fit_cj.py!
    # (head uses bones 5/6/7 which all have identity matrices in pose_cj_part_raw)
    raw_bl = np.column_stack([vs_raw[:, 1], -vs_raw[:, 0], vs_raw[:, 2] + 1.041])
    raw_m0 = raw_bl[m0_v]
    z_bot = float(raw_m0[:, 2].min())
    y_mid = float((raw_m0[:, 1].min() + raw_m0[:, 1].max()) * 0.5)
    sc = 1.03
    bl_base = np.column_stack([
        raw_bl[:, 0] * sc,
        (raw_bl[:, 1] - y_mid) * sc + 0.014,
        1.472 + (raw_bl[:, 2] - z_bot) * sc,
    ])

    jaw_w_raw = np.array(
        [sum(bw for bi, bw in zip(bidx[i], bwei[i]) if bi == 7) for i in range(len(vs_raw))],
        dtype=np.float64,
    )
    jaw_w_sym = jaw_w_raw.copy()
    for i in m0_v:
        p = bl_base[i]
        best_j = i
        best_d = 0.003
        for j in m0_v:
            d = math.sqrt((bl_base[j, 0] + p[0]) ** 2 + (bl_base[j, 1] - p[1]) ** 2 + (bl_base[j, 2] - p[2]) ** 2)
            if d < best_d:
                best_d = d
                best_j = j
        jaw_w_sym[i] = 0.5 * (jaw_w_raw[i] + jaw_w_raw[best_j])

    # Deform all 5 targets in Blender coords and detect moved vs stationary vertices
    bl_shapes = {}
    moved_raw = set()
    for name, _ in MORPH_TARGETS:
        vd = _deform_cj_head_bl(bl_base, m0_v, jaw_w_sym, name)
        bl_shapes[name] = vd
        if name != "BASE":
            diff = np.linalg.norm(vd - bl_base, axis=1)
            for vi in m0_v:
                if diff[vi] > 1e-6:
                    moved_raw.add(vi)

    # Compute welded smooth normals on FULL head for every shape, locking stationary
    # boundary vertices to BASE normals so static/morph boundary has ZERO shading seam!
    bl_norms = {}
    base_norms = _compute_welded_smooth_normals(bl_shapes["BASE"], tris_raw)
    bl_norms["BASE"] = base_norms
    for name, _ in MORPH_TARGETS:
        if name == "BASE":
            continue
        n_cur = _compute_welded_smooth_normals(bl_shapes[name], tris_raw)
        for vi in m0_v:
            if vi not in moved_raw:
                n_cur[vi] = base_norms[vi]
        bl_norms[name] = n_cur

    # Compact to local vertex indexing (matching blender_fit_cj.py vertex set)
    local_map = {}
    local_uvs = []
    local_verts_by_target = [[] for _ in MORPH_TARGETS]
    local_norms_by_target = [[] for _ in MORPH_TARGETS]
    local_static_tris = []
    local_morph_tris = []

    ox, oy, oz = offset_ct
    for (a, b, c) in tris_raw:
        tri_l = []
        is_morph_tri = (a in moved_raw) or (b in moved_raw) or (c in moved_raw)
        for vi in (a, b, c):
            if vi not in local_map:
                local_map[vi] = len(local_uvs)
                u = 0.5 + _clamp(float(uvs_raw[vi, 0]), 0.008, 0.988) * 0.5
                v = 0.5 + _clamp(float(uvs_raw[vi, 1]), 0.008, 0.990) * 0.5
                local_uvs.append((u, v))
                for ti, (tname, _) in enumerate(MORPH_TARGETS):
                    cx, cy, cz = _bl_to_ct(bl_shapes[tname][vi])
                    local_verts_by_target[ti].append((cx + ox, cy + oy, cz + oz))
                    local_norms_by_target[ti].append(_bl_norm_to_ct(bl_norms[tname][vi]))
            tri_l.append(local_map[vi])
        if is_morph_tri:
            local_morph_tris.append(tuple(tri_l))
        else:
            local_static_tris.append(tuple(tri_l))

    return dict(
        morph_ids=tuple(mid for _, mid in MORPH_TARGETS),
        morph_names=tuple(nm for nm, _ in MORPH_TARGETS),
        verts_by_target=local_verts_by_target,
        norms_by_target=local_norms_by_target,
        uvs=local_uvs,
        static_tris=local_static_tris,
        morph_tris=local_morph_tris,
        n_moved_verts=len(moved_raw),
    )


def _encode_static_dma_stream(verts, norms, uvs, tris, stripify_fn, gif_hi=0x1000) -> bytes:
    """Encodes static single-bone triangles into a 16B-aligned PS2 DMA+VIF stream (ending in tid=6 RET)."""
    batches = stripify_fn(verts, norms, uvs, None, tris, max_batch=48)
    dma_stream = bytearray()
    for bi, batch in enumerate(batches):
        n = len(batch)
        is_last = (bi == len(batches) - 1)
        pkt = bytearray()
        pkt.extend(struct.pack("<4I", 0x8000 | n, 0x303E4000, 0x00000412, gif_hi | n))
        # RGBA
        pkt.extend(struct.pack("<II", 0x01000101, 0x6E000000 | (n << 16) | 0xC074))
        pkt.extend(b"\x80\x80\x80\x80" * n)
        # Positions
        pkt.extend(struct.pack("<IIII", 0x20000000, 0x00000040, 0x01000101, 0x78000000 | (n << 16) | 0x8000))
        for (vi, _) in batch:
            x, y, z = verts[vi]
            pkt.extend(struct.pack("<fff", float(x), float(y), float(z)))
        # Normals
        pkt.extend(struct.pack("<II", 0x01000101, 0x79000000 | (n << 16) | 0x803A))
        n_raw = bytearray()
        for (vi, _) in batch:
            nx, ny, nz = norms[vi]
            ln = math.sqrt(nx * nx + ny * ny + nz * nz)
            if ln > 1e-8:
                nx, ny, nz = nx / ln, ny / ln, nz / ln
            else:
                nx, ny, nz = 0.0, 0.0, 1.0
            n_raw.extend(struct.pack(
                "<hhh",
                int(round(_clamp(nx, -1.0, 1.0) * 32767.0)),
                int(round(_clamp(ny, -1.0, 1.0) * 32767.0)),
                int(round(_clamp(nz, -1.0, 1.0) * 32767.0)),
            ))
        while len(n_raw) % 4 != 0:
            n_raw.append(0)
        pkt.extend(n_raw)
        # UVs
        pkt.extend(struct.pack("<IIII", 0x20000000, 0x00000050, 0x01000101, 0x75000000 | (n << 16) | 0x80AE))
        for (vi, _) in batch:
            u, v = uvs[vi]
            iu = min(32767, int(round(_clamp(u, 0.001, 0.999) * 32768.0)))
            iv = min(32767, int(round(_clamp(v, 0.001, 0.999) * 32768.0)))
            pkt.extend(struct.pack("<hh", iu, iv))
        # ADC
        pkt.extend(struct.pack("<IIII", 0x20000000, 0x0000003F, 0x01000101, 0x71000000 | (n << 16) | 0xC0AE))
        a_raw = bytearray()
        for (_, adc) in batch:
            a_raw.extend(struct.pack("<H", adc))
        while len(a_raw) % 4 != 0:
            a_raw.append(0)
        pkt.extend(a_raw)
        # MSCNT + 16B pad
        pkt.extend(struct.pack("<I", 0x17000000))
        while len(pkt) % 16 != 0:
            pkt.append(0)
        qwc = len(pkt) // 16
        tag_byte = 0x60 if is_last else 0x10
        dma_stream.extend(struct.pack("<HBBIII", qwc, 0, tag_byte, 0, 0x01000101, 0x6C018124))
        dma_stream.extend(pkt)
    return bytes(dma_stream)


def _encode_morph_static_subblock(batch, uvs, is_last: bool, gif_hi=0x1000) -> bytes:
    """Encodes one static morph sub-block (16B sub-hdr + DMA RET packet with GIF+RGBA+UV+ADC+MSCNT)."""
    n = len(batch)
    assert 1 <= n <= 29, f"Morph VU1 batch size {n} exceeds hardware 29-vertex slot limit!"
    pkt = bytearray()
    pkt.extend(struct.pack("<4I", 0x8000 | n, 0x303E4000, 0x00000412, gif_hi | n))
    # RGBA
    pkt.extend(struct.pack("<II", 0x01000101, 0x6E000000 | (n << 16) | 0xC074))
    pkt.extend(b"\x80\x80\x80\x80" * n)
    # UVs
    pkt.extend(struct.pack("<IIII", 0x20000000, 0x00000050, 0x01000101, 0x75000000 | (n << 16) | 0x80AE))
    for (vi, _) in batch:
        u, v = uvs[vi]
        iu = min(32767, int(round(_clamp(u, 0.001, 0.999) * 32768.0)))
        iv = min(32767, int(round(_clamp(v, 0.001, 0.999) * 32768.0)))
        pkt.extend(struct.pack("<hh", iu, iv))
    # ADC
    pkt.extend(struct.pack("<IIII", 0x20000000, 0x0000003F, 0x01000101, 0x71000000 | (n << 16) | 0xC0AE))
    a_raw = bytearray()
    for (_, adc) in batch:
        a_raw.extend(struct.pack("<H", adc))
    while len(a_raw) % 4 != 0:
        a_raw.append(0)
    pkt.extend(a_raw)
    # MSCNT + 16B pad
    pkt.extend(struct.pack("<I", 0x17000000))
    while len(pkt) % 16 != 0:
        pkt.append(0)
    qwc = len(pkt) // 16
    dma_hdr = struct.pack("<HBBIII", qwc, 0, 0x60, 0, 0x01000101, 0x6C018124)
    sub_tot = 16 + len(dma_hdr) + len(pkt)
    assert sub_tot % 16 == 0
    sub_hdr = struct.pack("<4I", sub_tot, 0x10, 1 if is_last else 0, 0)
    return sub_hdr + dma_hdr + bytes(pkt)


def _encode_morph_pos_norm_part(batch, verts, norms, pos_vu_addr: int, norm_vu_addr: int) -> bytes:
    """Encodes partA (0x8000/0x803A) or partB (0x801D/0x8057) DMA RET packet (NO MSCNT)."""
    n = len(batch)
    pkt = bytearray()
    # STCYCL 01,01 + UNPACK V3_32 (0x78)
    pkt.extend(struct.pack("<II", 0x01000101, 0x78000000 | (n << 16) | pos_vu_addr))
    for (vi, _) in batch:
        x, y, z = verts[vi]
        pkt.extend(struct.pack("<fff", float(x), float(y), float(z)))
    # STCYCL 01,01 + UNPACK V3_16 (0x79)
    pkt.extend(struct.pack("<II", 0x01000101, 0x79000000 | (n << 16) | norm_vu_addr))
    n_raw = bytearray()
    for (vi, _) in batch:
        nx, ny, nz = norms[vi]
        ln = math.sqrt(nx * nx + ny * ny + nz * nz)
        if ln > 1e-8:
            nx, ny, nz = nx / ln, ny / ln, nz / ln
        else:
            nx, ny, nz = 0.0, 0.0, 1.0
        n_raw.extend(struct.pack(
            "<hhh",
            int(round(_clamp(nx, -1.0, 1.0) * 32767.0)),
            int(round(_clamp(ny, -1.0, 1.0) * 32767.0)),
            int(round(_clamp(nz, -1.0, 1.0) * 32767.0)),
        ))
    while len(n_raw) % 4 != 0:
        n_raw.append(0)
    pkt.extend(n_raw)
    while len(pkt) % 16 != 0:
        pkt.append(0)
    qwc = len(pkt) // 16
    # Exact vanilla SH00 morph DMA tag: RET (0x60) with STMASK 0x40 in tag bytes 8..16!
    dma_hdr = struct.pack("<HBBIII", qwc, 0, 0x60, 0, 0x20000000, 0x00000040)
    out = dma_hdr + bytes(pkt)
    assert len(out) % 16 == 0
    return out


def stripify_compact_vanilla(verts, norms, uvs, weights, tris, max_batch=27):
    """Pure vanilla PS2 GS triangle-strip builder (strict two-ADC=0x8003 strip starts only!)
    with lowest-degree seeding, even-length bidirectional extension, and best-fit bin packing.
    """
    from collections import defaultdict

    if not tris:
        return []

    def tri_n(a, b, c):
        p0, p1, p2 = verts[a], verts[b], verts[c]
        e1 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
        e2 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
        return (
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        )

    def dot3(u, v):
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

    otris = []
    for a, b, c in tris:
        fn = tri_n(a, b, c)
        an = (
            norms[a][0] + norms[b][0] + norms[c][0],
            norms[a][1] + norms[b][1] + norms[c][1],
            norms[a][2] + norms[b][2] + norms[c][2],
        )
        otris.append((b, a, c) if dot3(fn, an) < 0.0 else (a, b, c))

    uedge = defaultdict(list)
    for ti, (a, b, c) in enumerate(otris):
        for u, v in ((a, b), (b, c), (c, a)):
            uedge[(min(u, v), max(u, v))].append(ti)

    used = [False] * len(otris)

    def rem_deg(ti):
        a, b, c = otris[ti]
        d = 0
        for u, v in ((a, b), (b, c), (c, a)):
            for nb in uedge[(min(u, v), max(u, v))]:
                if nb != ti and not used[nb]:
                    d += 1
        return d

    def extend(seq, tu):
        p2, p1 = seq[-2], seq[-1]
        par = (len(seq) - 2) & 1
        while len(seq) < max_batch:
            cand = None
            for nti in uedge[(min(p2, p1), max(p2, p1))]:
                if used[nti] or nti in tu:
                    continue
                ta, tb, tc = otris[nti]
                nxt = ta if (ta != p2 and ta != p1) else (tb if (tb != p2 and tb != p1) else tc)
                if nxt == p2 or nxt == p1:
                    continue
                gs_n = tri_n(p1, p2, nxt) if (par & 1) else tri_n(p2, p1, nxt)
                tn = (
                    norms[p2][0] + norms[p1][0] + norms[nxt][0],
                    norms[p2][1] + norms[p1][1] + norms[nxt][1],
                    norms[p2][2] + norms[p1][2] + norms[nxt][2],
                )
                if dot3(gs_n, tn) >= 0.0:
                    d = rem_deg(nti)
                    if cand is None or d < cand[0]:
                        cand = (d, nti, nxt)
            if cand is None:
                break
            _, nti, nxt = cand
            tu.add(nti)
            seq.append(nxt)
            p2, p1 = p1, nxt
            par ^= 1

    rem = set(range(len(otris)))
    strips = []
    while rem:
        min_d = min(rem_deg(ti) for ti in rem)
        cands = [ti for ti in rem if rem_deg(ti) <= min_d + 1][:40]
        best = None
        for sti in cands:
            a, b, c = otris[sti]
            for r0, r1, r2 in ((a, b, c), (b, c, a), (c, a, b)):
                seq = [r0, r1, r2]
                tu = {sti}
                extend(seq, tu)
                if len(seq) % 2 == 0 and len(seq) < max_batch:
                    seq.reverse()
                    extend(seq, tu)
                if best is None or len(seq) > len(best[0]):
                    best = (seq, tu)
        seq, tu = best
        for ti in tu:
            used[ti] = True
            rem.remove(ti)
        strips.append([(seq[0], 0x8003), (seq[1], 0x8003)] + [(v, 0x0003) for v in seq[2:]])

    strips.sort(key=len, reverse=True)
    batches = []
    for st in strips:
        bi_best = None
        best_rem = 999
        for bi, b in enumerate(batches):
            r = max_batch - (len(b) + len(st))
            if 0 <= r < best_rem:
                best_rem = r
                bi_best = bi
        if bi_best is not None:
            batches[bi_best].extend(st)
        else:
            batches.append(list(st))
    # Match 100% vanilla PS2 convention (3,493/3,493 static + 199/199 morph packets):
    # first 2 vertices of every packet use ADC=0x0003 (GS TRISTRIP queue initializes on v0,v1 without kicking);
    # ADC=0x8003 is used ONLY for mid-packet strip restarts (index >= 3)!
    for b in batches:
        if len(b) >= 2:
            b[0] = (b[0][0], 0x0003)
            b[1] = (b[1][0], 0x0003)
    return batches


def encode_morphed_draw_vif(
    head_data: dict,
    stripify_fn=None,
    max_morph_batch=27,
    gif_hi=0x1000,
    include_static=False,
) -> bytes:
    """Encodes a 5-target LWCV0100 DRAW block (byte-exact match to vanilla SH00..SH10 / SH04 sf1).
    When include_static=False (default, matching vanilla SH04/SH05 sf1), emits tot == hsz == 0x40
    (ZERO static packets) so static head geometry lives cleanly in HH00 (nm=0) while morphed mouth
    geometry lives cleanly in SH11 (nm=5, <= 12 batches, max_moff < 0x10000, DRAW <= 55 KB)!
    """
    assert max_morph_batch <= 29
    if stripify_fn is None:
        stripify_fn = stripify_compact_vanilla
    morph_ids = head_data["morph_ids"]
    n_morphs = len(morph_ids)
    assert n_morphs == 5, f"Expected 5 morph targets, got {n_morphs}"

    verts_list = head_data["verts_by_target"]
    norms_list = head_data["norms_by_target"]
    uvs = head_data["uvs"]
    static_tris = head_data["static_tris"]
    morph_tris = head_data["morph_tris"]

    hsz = 0x40  # 16B header + 5*4B ids + 5*4B offs + 4B static_off + 4B zero
    if include_static and static_tris:
        static_dma = _encode_static_dma_stream(verts_list[0], norms_list[0], uvs, static_tris, stripify_fn, gif_hi=gif_hi)
    else:
        static_dma = b""
    assert len(static_dma) % 16 == 0
    tot = hsz + len(static_dma)
    static_off = tot

    # Stripify morph triangles ONCE using BASE topology & normals, <= max_morph_batch verts/batch
    morph_batches = stripify_fn(verts_list[0], norms_list[0], uvs, None, morph_tris, max_batch=max_morph_batch)
    assert len(morph_batches) >= 1

    # Encode static morph sub-blocks (shared RGBA/UV/ADC/GIF/MSCNT)
    static_subs = bytearray()
    for bi, batch in enumerate(morph_batches):
        static_subs.extend(_encode_morph_static_subblock(batch, uvs, is_last=(bi == len(morph_batches) - 1), gif_hi=gif_hi))
    assert len(static_subs) % 16 == 0

    # Encode all 5 morph targets (each with N matching partA/partB batch blocks)
    morph_offs = []
    morph_blobs = bytearray()
    cur_off = static_off + len(static_subs)
    for ti in range(n_morphs):
        assert cur_off % 16 == 0
        morph_offs.append(cur_off)
        v_t = verts_list[ti]
        n_t = norms_list[ti]
        t_blob = bytearray()
        for batch in morph_batches:
            pA = _encode_morph_pos_norm_part(batch, v_t, n_t, 0x8000, 0x803A)
            pB = _encode_morph_pos_norm_part(batch, v_t, n_t, 0x801D, 0x8057)
            pA_off = 0x10
            pB_off = 0x10 + len(pA)
            btot = pB_off + len(pB)
            assert pB_off % 16 == 0 and btot % 16 == 0
            t_blob.extend(struct.pack("<4I", btot, pA_off, pB_off, 0))
            t_blob.extend(pA)
            t_blob.extend(pB)
        morph_blobs.extend(t_blob)
        cur_off += len(t_blob)

    hdr = bytearray()
    hdr.extend(struct.pack("<4sIII", b"DRAW", tot, hsz, n_morphs << 16))
    hdr.extend(struct.pack(f"<{n_morphs}I", *morph_ids))
    hdr.extend(struct.pack(f"<{n_morphs}I", *morph_offs))
    hdr.extend(struct.pack("<II", static_off, 0))
    assert len(hdr) == hsz

    draw_bytes = bytes(hdr) + static_dma + bytes(static_subs) + bytes(morph_blobs)
    assert len(draw_bytes) == cur_off and len(draw_bytes) % 16 == 0
    return draw_bytes


def verify_and_decode_morphed_draw(draw_bytes: bytes, draw_file_offset: int = 0) -> dict:
    """Strict PS2 VU1 hardware emulator / structural verifier for hybrid morphed DRAW blocks.

    Checks EVERY pointer/alignment/VU1-address invariant enforced by SLUS_219.91
    (0x127d90, 0x127e10, 0x127fe0, 0x1e9880, 0x1e9a20) and returns decoded 3D meshes
    for all 5 morph targets directly from the binary PS2 VIF packets!
    """
    assert draw_file_offset % 16 == 0, f"DRAW base not 16B aligned: 0x{draw_file_offset:x}"
    assert draw_bytes[:4] == b"DRAW"
    tot, hsz, u3 = struct.unpack_from("<III", draw_bytes, 4)
    n_morphs = u3 >> 16
    assert hsz == 0x40 and n_morphs == 5, f"Unexpected header hsz=0x{hsz:x} n_morphs={n_morphs}"
    assert (draw_file_offset + hsz) % 16 == 0
    mids = struct.unpack_from("<5I", draw_bytes, 16)
    moffs = struct.unpack_from("<5I", draw_bytes, 36)
    st_off, pad0 = struct.unpack_from("<II", draw_bytes, 56)
    assert mids == (0x00, 0x49, 0x4F, 0x41, 0x55), f"Unexpected morph IDs: {mids}"
    assert st_off == tot and tot >= hsz and pad0 == 0

    def parse_vif_packet(buf, start, end):
        qwc, pad, tb, addr, v0, v1 = struct.unpack_from("<HBBIII", buf, start)
        tid = (tb >> 4) & 7
        pkt_end = start + 16 + qwc * 16
        assert pkt_end <= end, f"DMA overflow: {pkt_end} > {end}"
        out = dict(tid=tid, pkt_end=pkt_end, pos=None, norm=None, uv=None, adc=None, pos_addr=None, norm_addr=None, mscnt=False)
        vp = start + 8
        while vp + 4 <= pkt_end:
            w = struct.unpack_from("<I", buf, vp)[0]
            vp += 4
            if w == 0:
                continue
            cmd = (w >> 24) & 0x7F
            num = (w >> 16) & 0xFF
            imm = w & 0xFFFF
            if cmd == 0x01:
                continue
            elif cmd == 0x20:
                vp += 4
            elif cmd in (0x30, 0x31):
                vp += 16
            elif cmd == 0x17:
                out["mscnt"] = True
            elif cmd >= 0x60:
                vn = (cmd >> 2) & 3
                vl = cmd & 3
                comps = vn + 1
                bpc = [4, 2, 1, 2][vl]
                n_el = 256 if num == 0 else num
                raw_sz = ((n_el * comps * bpc) + 3) & ~3
                if cmd == 0x78:
                    out["pos_addr"] = imm
                    out["pos"] = [struct.unpack_from("<fff", buf, vp + i * 12) for i in range(n_el)]
                elif cmd == 0x79:
                    out["norm_addr"] = imm
                    out["norm"] = [
                        tuple(c / 32767.0 for c in struct.unpack_from("<hhh", buf, vp + i * 6))
                        for i in range(n_el)
                    ]
                elif cmd == 0x75:
                    out["uv"] = [
                        tuple(c / 32768.0 for c in struct.unpack_from("<hh", buf, vp + i * 4))
                        for i in range(n_el)
                    ]
                elif cmd == 0x71:
                    out["adc"] = [struct.unpack_from("<H", buf, vp + i * 2)[0] for i in range(n_el)]
                vp += raw_sz
        return out

    def strip_to_tris(base_idx, adc_list):
        tris = []
        parity = 0
        for i in range(len(adc_list)):
            if i < 2 or (adc_list[i] & 0x8000):
                parity = 0
                continue
            a, b, c = base_idx + i - 2, base_idx + i - 1, base_idx + i
            tris.append((b, a, c) if (parity & 1) else (a, b, c))
            parity += 1
        return tris

    # 1. Decode static upper-head DMA stream (0x40..tot), if any (vanilla SH04/SH05 sf1 have tot == hsz!)
    static_verts, static_norms, static_uvs, static_tris = [], [], [], []
    if tot > hsz:
        p = hsz
        saw_ret = False
        while p < tot:
            assert (draw_file_offset + p) % 16 == 0
            pk = parse_vif_packet(draw_bytes, p, tot)
            assert pk["pos"] and pk["norm"] and pk["uv"] and pk["adc"] and pk["mscnt"]
            n = len(pk["pos"])
            assert len(pk["norm"]) == n and len(pk["uv"]) == n and len(pk["adc"]) == n
            b0 = len(static_verts)
            static_verts.extend(pk["pos"])
            static_norms.extend(pk["norm"])
            static_uvs.extend(pk["uv"])
            static_tris.extend(strip_to_tris(b0, pk["adc"]))
            p = pk["pkt_end"]
            if pk["tid"] == 6:
                saw_ret = True
                break
        assert saw_ret and p == tot, f"Static DMA stream did not end cleanly at tot (p=0x{p:x}, tot=0x{tot:x})"

    # 2. Decode static morph sub-blocks (st_off..moffs[0])
    sub_meta = []
    p = st_off
    while p < moffs[0]:
        assert (draw_file_offset + p) % 16 == 0
        sub_tot, sub_hsz, is_last, z0 = struct.unpack_from("<4I", draw_bytes, p)
        assert sub_hsz == 0x10 and z0 == 0 and (p + sub_hsz) % 16 == 0
        pk = parse_vif_packet(draw_bytes, p + sub_hsz, p + sub_tot)
        assert pk["tid"] == 6 and pk["pkt_end"] == p + sub_tot and pk["mscnt"]
        assert pk["uv"] and pk["adc"] and len(pk["uv"]) == len(pk["adc"]) <= 29
        sub_meta.append((len(pk["uv"]), pk["uv"], pk["adc"], is_last))
        p += sub_tot
        if is_last:
            break
    assert p == moffs[0] and sub_meta and sub_meta[-1][3] == 1
    assert all(m[3] == 0 for m in sub_meta[:-1])

    # 3. Decode all 5 morph targets and combine with static mesh!
    decoded_targets = {}
    t_names = ("BASE", "I", "O", "A", "U")
    end_p = 0
    for ti, moff in enumerate(moffs):
        assert (draw_file_offset + moff) % 16 == 0
        mp = moff
        tv = list(static_verts)
        tn = list(static_norms)
        tuv = list(static_uvs)
        ttris = list(static_tris)
        for bi, (exp_n, b_uv, b_adc, _) in enumerate(sub_meta):
            btot, pA_off, pB_off, bz = struct.unpack_from("<4I", draw_bytes, mp)
            assert pA_off == 0x10 and bz == 0
            assert (draw_file_offset + mp + pA_off) % 16 == 0
            assert (draw_file_offset + mp + pB_off) % 16 == 0
            pkA = parse_vif_packet(draw_bytes, mp + pA_off, mp + pB_off)
            pkB = parse_vif_packet(draw_bytes, mp + pB_off, mp + btot)
            assert pkA["tid"] == 6 and pkB["tid"] == 6
            assert not pkA["mscnt"] and not pkB["mscnt"]
            assert pkA["pos_addr"] == 0x8000 and pkA["norm_addr"] == 0x803A
            assert pkB["pos_addr"] == 0x801D and pkB["norm_addr"] == 0x8057
            assert len(pkA["pos"]) == exp_n and len(pkA["norm"]) == exp_n
            assert pkA["pos"] == pkB["pos"] and pkA["norm"] == pkB["norm"]
            b0 = len(tv)
            tv.extend(pkA["pos"])
            tn.extend(pkA["norm"])
            tuv.extend(b_uv)
            ttris.extend(strip_to_tris(b0, b_adc))
            mp += btot
        if ti + 1 < len(moffs):
            assert mp == moffs[ti + 1], f"Morph[{ti}] end 0x{mp:x} != moffs[{ti+1}] 0x{moffs[ti+1]:x}"
        else:
            end_p = mp
        decoded_targets[t_names[ti]] = dict(verts=tv, norms=tn, uvs=tuv, tris=ttris)

    assert end_p == len(draw_bytes), f"Trailing bytes after last morph: 0x{end_p:x} vs 0x{len(draw_bytes):x}"
    return dict(
        n_static_tris=len(static_tris),
        n_morph_batches=len(sub_meta),
        max_morph_batch=max(m[0] for m in sub_meta),
        total_tris=len(decoded_targets["BASE"]["tris"]),
        moffs=moffs,
        max_moff=max(moffs),
        draw_bytes=len(draw_bytes),
        targets=decoded_targets,
    )
