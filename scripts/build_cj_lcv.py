#!/usr/bin/env python3
"""
Native PS2 LWCV0100 Builder for Captain Tsubasa (SLUS_219.91 / SLPS_256.90).

Produces:
  1. work/mod_assets/ch00_00.lcv       (Match & Edit player model with exclusive CJ meshes)
  2. work/mod_assets/dm_player.lcv     (Cutscene & Special-Shot player model with exclusive CJ meshes)
  3. work/mod_assets/ed_tubasa.lcv     (Ending Tsubasa model -> CJ wearing exact ending shirt & jeans)
  4. work/mod_assets/ch00_00_2.tm2     (CLUT #7 tuned to exact CJ skin tone; CLUTs 0..6 untouched)
  5. work/mod_assets/ch00_00_9.tm2     (CJ 128x128 face+buzzcut packed cleanly into unused green quadrant)
  6. work/mod_assets/dm00_p.tm2        (Ending shirt/jeans + CJ brown skin swatch for ed_tubasa.lcv)
  7. work/mod_assets/unit_data.anm     (Records [6] & [149] -> CJ exclusive col[1]=2, HH=0, SH=11, EH=27, MH=24, CLUT=7)
  8. work/mod_assets/morph_data.anm    (Adds sh11 entry with zero anime mouth overlay)
  9. work/mod_assets/eye_data.anm      (Clears EH27 blink overlay)
 10. LZS-compressed (.lcz/.tmz/.anz) versions ready for PAC/AFS/ISO injection!
"""

import os
import sys
import json
import math
import struct
import shutil
from collections import defaultdict
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ct_tools import lzs_compress, tim2_decode, csm1_swizzle_blocks
from cj_mouth_morphs import (
    build_cj_morphed_head_data,
    encode_morphed_draw_vif,
    stripify_compact_vanilla,
    verify_and_decode_morphed_draw,
    _encode_morph_static_subblock,
    _encode_morph_pos_norm_part,
)

ROOT = os.environ.get("CAPTAIN_MOD_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.path.join(ROOT, "work")
BIO = f"{WORK}/blender_io"
OUT = f"{WORK}/mod_assets"
os.makedirs(OUT, exist_ok=True)


# ============================================================================
# 1. Exact Native PS2 VIF1 / DMA Packet Encoder for LWCV0100
# ============================================================================

# Exact 48-byte SDMA templates extracted verbatim from ch00_00.lcv!
SDMA_SKIN = bytes.fromhex(
    "53444d41300000001000000000000000"
    "0100006000000000010100014c40016d"
    "cc6c3313000033330000000000000000"
)
SDMA_HEAD = bytes.fromhex(
    "53444d41300000001000000000000000"
    "0100006000000000010100014c40016d"
    "99596626ff7f00400000000000000000"
)
SDMA_UNIFORM = bytes.fromhex(
    "53444d41300000001000000000000000"
    "0100006000000000010100014c40016d"
    "99596626000099590000000000000000"
)
SDMA_EYE_BROW = bytes.fromhex(
    "53444d41300000001000000000000000"
    "0100006000000000010100014c40016d"
    "66269959000000000000000000000000"
)


def encode_hidden_mh24_draw() -> bytes:
    """Encodes an exact vanilla-schema 3-target MH24 DRAW block (mids=[0x00, 0x49, 0x4f], tot==hsz==0x30)
    containing a single valid 0.5mm micro-triangle tucked inside CJ's skull center (0.0, -1.584, -0.014).
    """
    verts = [(0.0, -1.5840, -0.0140), (0.0005, -1.5840, -0.0140), (0.0, -1.5835, -0.0140)]
    norms = [(0.0, 0.0, 1.0)] * 3
    uvs = [(0.05, 0.05), (0.06, 0.05), (0.05, 0.06)]
    batch = [(0, 0x0003), (1, 0x0003), (2, 0x0003)]
    mids = (0x00, 0x49, 0x4F)
    hsz = 0x30  # 16B hdr + 3*4B mids + 3*4B moffs + 8B (st_off, 0)
    tot = hsz
    st_off = tot
    static_sub = _encode_morph_static_subblock(batch, uvs, is_last=True, gif_hi=0x1000)
    assert len(static_sub) % 16 == 0
    moffs = []
    mblobs = bytearray()
    cur = st_off + len(static_sub)
    for _ in mids:
        assert cur % 16 == 0
        moffs.append(cur)
        pA = _encode_morph_pos_norm_part(batch, verts, norms, 0x8000, 0x803A)
        pB = _encode_morph_pos_norm_part(batch, verts, norms, 0x801D, 0x8057)
        pA_off = 0x10
        pB_off = 0x10 + len(pA)
        btot = pB_off + len(pB)
        assert pB_off % 16 == 0 and btot % 16 == 0
        mblobs.extend(struct.pack("<4I", btot, pA_off, pB_off, 0))
        mblobs.extend(pA)
        mblobs.extend(pB)
        cur += btot
    hdr = (
        struct.pack("<4sIII", b"DRAW", tot, hsz, len(mids) << 16)
        + struct.pack("<3I", *mids)
        + struct.pack("<3I", *moffs)
        + struct.pack("<II", st_off, 0)
    )
    assert len(hdr) == hsz
    out = hdr + static_sub + bytes(mblobs)
    assert len(out) == cur and len(out) % 16 == 0
    return out


def clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def smoothstep(e0, e1, x):
    if abs(e1 - e0) < 1e-8:
        return 1.0 if x >= e1 else 0.0
    t = clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def tailor_yh0_ct_pos(tx, ty, tz):
    """Exact same athletic tailoring as blender_fit_cj.py, applied directly in CT PS2 coords!
    CT (tx, ty, tz) <-> Blender (bx=-tx, by=-tz, bz=-ty).
    """
    bx, by, bz = -tx, -tz, -ty
    ax = abs(bx)
    sx = 1.0 if bx >= 0 else -1.0

    # Sleeves (+9mm radial clearance around CJ's muscular biceps)
    if ax > 0.165 and bz > 1.25:
        t_sl = smoothstep(0.165, 0.23, ax)
        dy = by - 0.046
        dz = bz - 1.384
        r = math.hypot(dy, dz)
        if r > 1e-4:
            by += (dy / r) * 0.009 * t_sl
            bz += (dz / r) * 0.009 * t_sl
        bx += sx * 0.006 * t_sl

    # Collar (+6mm radial clearance around CJ's sculpted neck)
    if bz > 1.43 and ax < 0.14:
        t_col = smoothstep(1.43, 1.47, bz) * (1.0 - smoothstep(0.08, 0.14, ax))
        dx = bx
        dy = by - 0.032
        r = math.hypot(dx, dy)
        if r > 1e-4:
            bx += (dx / r) * 0.006 * t_col
            by += (dy / r) * 0.006 * t_col

    # Shorts cuffs (+6mm radial clearance around CJ's thighs)
    if 0.66 < bz < 0.92 and ax > 0.02:
        t_sh = smoothstep(0.92, 0.78, bz) * smoothstep(0.66, 0.73, bz)
        dx = bx - sx * 0.082
        dy = by - 0.026
        r = math.hypot(dx, dy)
        if r > 1e-4:
            bx += (dx / r) * 0.006 * t_sh
            by += (dy / r) * 0.006 * t_sh

    return (-bx, -bz, -by)


def transform_draw_verts_inplace(draw_bytes: bytes, fn) -> bytes:
    """Clones a native PS2 DRAW block byte-for-byte, applying fn(x,y,z) ONLY to UNPACK V3_32 (0x78) positions!"""
    out = bytearray(draw_bytes)
    tot, hsz = struct.unpack_from("<II", out, 4)
    pos = hsz
    end = tot
    while pos + 16 <= end:
        qwc, pad, tb = struct.unpack_from("<HBB", out, pos)
        tid = (tb >> 4) & 7
        vp = pos + 8
        vend = pos + 16 + qwc * 16
        while vp + 4 <= vend:
            w = struct.unpack_from("<I", out, vp)[0]
            vp += 4
            cmd = (w >> 24) & 0x7F
            num = (w >> 16) & 0xFF
            if cmd == 0x20:
                vp += 4
            elif cmd in (0x30, 0x31):
                vp += 16
            elif cmd >= 0x60:
                vn = (cmd >> 2) & 3
                vl = cmd & 3
                comps = vn + 1
                bpc = [4, 2, 1, 2][vl]
                n_el = 256 if num == 0 else num
                raw_sz = ((n_el * comps * bpc) + 3) & ~3
                if cmd == 0x78:
                    for i in range(n_el):
                        x, y, z = struct.unpack_from("<fff", out, vp + i * 12)
                        nx, ny, nz = fn(x, y, z)
                        struct.pack_into("<fff", out, vp + i * 12, nx, ny, nz)
                vp += raw_sz
        pos += 16 + qwc * 16
        if tid in (6, 7):
            break
    return bytes(out)


def stripify_for_vu1(verts, norms, uvs, weights, tris, max_batch=48):
    """Converts triangles into compact PS2 triangle strips split cleanly into batches of <= max_batch vertices.
    Every strip start marks its first 2 vertices with ADC=0x8003 (32771, no-draw) and subsequent verts with 0x0003.
    Verifies EVERY triangle's geometric winding against stored vertex normals so ZERO backface flips occur on PS2 GS!
    """
    n_t = len(tris)
    if n_t == 0:
        return []

    def tri_geom_normal(a, b, c):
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

    # Build greedy strips (guaranteed correct winding!)
    edge_map = defaultdict(list)
    for ti, (a, b, c) in enumerate(tris):
        edge_map[(a, b)].append(ti)
        edge_map[(b, c)].append(ti)
        edge_map[(c, a)].append(ti)

    used = [False] * n_t
    strips = []  # each strip is list of (vi, adc)

    for start_ti in range(n_t):
        if used[start_ti]:
            continue
        used[start_ti] = True
        a, b, c = tris[start_ti]
        # Verify initial triangle winding matches vertex normal average!
        fn = tri_geom_normal(a, b, c)
        an = (
            norms[a][0] + norms[b][0] + norms[c][0],
            norms[a][1] + norms[b][1] + norms[c][1],
            norms[a][2] + norms[b][2] + norms[c][2],
        )
        if dot3(fn, an) < 0.0:
            a, b = b, a
        strip = [(a, 0x8003), (b, 0x8003), (c, 0x0003)]
        prev2, prev1 = b, c
        parity = 1  # next tri (4th vert) will have flipped winding (prev1, prev2, nxt) in PS2 GS!
        while len(strip) < max_batch:
            # For parity=1, PS2 GS draws (prev1, prev2, nxt), so we want a tri containing directed edge (prev1, prev2) or (prev2, prev1)
            want_edge = (prev1, prev2) if (parity % 2 == 1) else (prev2, prev1)
            found = None
            for nti in edge_map.get(want_edge, ()):
                if not used[nti]:
                    ta, tb, tc = tris[nti]
                    nxt = ta if (ta != prev2 and ta != prev1) else (tb if (tb != prev2 and tb != prev1) else tc)
                    if nxt == prev2 or nxt == prev1:
                        continue
                    # Check winding matches GS parity!
                    gs_n = tri_geom_normal(prev1, prev2, nxt) if (parity % 2 == 1) else tri_geom_normal(prev2, prev1, nxt)
                    tn = (
                        norms[prev2][0] + norms[prev1][0] + norms[nxt][0],
                        norms[prev2][1] + norms[prev1][1] + norms[nxt][1],
                        norms[prev2][2] + norms[prev1][2] + norms[nxt][2],
                    )
                    if dot3(gs_n, tn) >= 0.0:
                        found = (nti, nxt)
                        break
            if found is None:
                break
            nti, nxt = found
            used[nti] = True
            strip.append((nxt, 0x0003))
            prev2, prev1 = prev1, nxt
            parity += 1
        strips.append(strip)

    # Pack strips into DMA batches of <= max_batch vertices
    batches = []
    cur = []
    for st in strips:
        if cur and len(cur) + len(st) > max_batch:
            batches.append(cur)
            cur = []
        cur.extend(st)
    if cur:
        batches.append(cur)
    # Match 100% vanilla PS2 convention: first 2 vertices of every packet use ADC=0x0003
    # (GS TRISTRIP queue suppresses first 2 verts automatically; ADC=0x8003 is ONLY for mid-packet strip restarts!)
    for b in batches:
        if len(b) >= 2:
            b[0] = (b[0][0], 0x0003)
            b[1] = (b[1][0], 0x0003)
    return batches


def encode_draw_vif(verts, norms, uvs, weights, tris, f2: int, gif_hi: int = 0x1000) -> bytes:
    """Encodes triangles into a 100% native LWCV0100 DRAW block with exact PS2 DMA+VIF1 packets!"""
    batches = stripify_for_vu1(verts, norms, uvs, weights, tris, max_batch=48)
    if not batches:
        # Valid non-degenerate 0.5mm micro-triangle tucked deep inside CJ's skull center (0.0, -1.584, -0.014)
        # with vanilla ADC=[0x0003, 0x0003, 0x0003] (ZERO all-ADC / zero-area packets on ps2_netemu RSX!)
        verts = [(0.0, -1.5840, -0.0140), (0.0005, -1.5840, -0.0140), (0.0, -1.5835, -0.0140)]
        norms = [(0.0, 0.0, 1.0)] * 3
        uvs = [(0.05, 0.05), (0.06, 0.05), (0.05, 0.06)]
        weights = [(0, 1.0, 0, 0.0)] * 3
        batches = [[(0, 0x0003), (1, 0x0003), (2, 0x0003)]]

    dma_stream = bytearray()
    for bi, batch in enumerate(batches):
        n = len(batch)
        is_last = (bi == len(batches) - 1)

        # Build VIF stream inside DMA packet (note: first 2 VIF words go into DMA tag bytes 8..16!)
        # Header VIF: STCYCL 01,01 (0x01000101), UNPACK V4_32 n=1 @0x124 flg=1 (0x6C018124)
        pkt = bytearray()
        # GIFTag (16 bytes): [0x8000|n, 0x303e4000, 0x412, gif_hi|n]
        pkt.extend(struct.pack("<4I", 0x8000 | n, 0x303E4000, 0x00000412, gif_hi | n))

        # 1. RGBA vertex colors: STCYCL 01,01 + UNPACK V4_8 (0x6E) usn=1 flg=1 @0x074
        pkt.extend(struct.pack("<II", 0x01000101, 0x6E000000 | (n << 16) | 0xC074))
        pkt.extend(b"\x80\x80\x80\x80" * n)

        # 2. 2-bone skin weights (f2 == 2 ONLY!): STCYCL 01,01 + UNPACK V4_16 (0x6D) flg=1 @0x0E8
        if f2 == 2:
            pkt.extend(struct.pack("<II", 0x01000101, 0x6D000000 | (n << 16) | 0x80E8))
            for (vi, _) in batch:
                bA, wA, bB, wB = weights[vi]
                iA = int(round(clamp(wA, 0.0, 1.0) * 32767.0))
                iB = 32767 - iA
                if iB == 0:
                    pkt.extend(struct.pack("<hhhh", 0, 32767, 0, 0))
                elif iA == 0:
                    pkt.extend(struct.pack("<hhhh", 17, 32767, 0, 0))
                else:
                    pkt.extend(struct.pack("<hhhh", 0, iA, 17, iB))

        # 3. Vertex positions: STMASK 0x40 + STCYCL 01,01 + UNPACK V3_32 (0x78) flg=1 @0x000
        pkt.extend(struct.pack("<IIII", 0x20000000, 0x00000040, 0x01000101, 0x78000000 | (n << 16) | 0x8000))
        for (vi, _) in batch:
            x, y, z = verts[vi]
            pkt.extend(struct.pack("<fff", float(x), float(y), float(z)))

        # 4. Normals: STCYCL 01,01 + UNPACK V3_16 (0x79) flg=1 @0x03A
        pkt.extend(struct.pack("<II", 0x01000101, 0x79000000 | (n << 16) | 0x803A))
        n_raw = bytearray()
        for (vi, _) in batch:
            nx, ny, nz = norms[vi]
            ln = math.sqrt(nx * nx + ny * ny + nz * nz)
            if ln > 1e-8:
                nx, ny, nz = nx / ln, ny / ln, nz / ln
            else:
                nx, ny, nz = 0.0, 0.0, 1.0
            n_raw.extend(struct.pack("<hhh",
                int(round(clamp(nx, -1.0, 1.0) * 32767.0)),
                int(round(clamp(ny, -1.0, 1.0) * 32767.0)),
                int(round(clamp(nz, -1.0, 1.0) * 32767.0)),
            ))
        while len(n_raw) % 4 != 0:
            n_raw.append(0)
        pkt.extend(n_raw)

        # 5. UVs: STMASK 0x50 + STCYCL 01,01 + UNPACK V2_16 (0x75) flg=1 @0x0AE
        pkt.extend(struct.pack("<IIII", 0x20000000, 0x00000050, 0x01000101, 0x75000000 | (n << 16) | 0x80AE))
        for (vi, _) in batch:
            u, v = uvs[vi]
            iu = int(round(clamp(u, 0.001, 0.999) * 32768.0))
            iv = int(round(clamp(v, 0.001, 0.999) * 32768.0))
            pkt.extend(struct.pack("<hh", min(32767, iu), min(32767, iv)))

        # 6. ADC kick flags: STMASK 0x3F + STCYCL 01,01 + UNPACK V1_16 (0x71) usn=1 flg=1 @0x0AE
        pkt.extend(struct.pack("<IIII", 0x20000000, 0x0000003F, 0x01000101, 0x71000000 | (n << 16) | 0xC0AE))
        a_raw = bytearray()
        for (_, adc) in batch:
            a_raw.extend(struct.pack("<H", adc))
        while len(a_raw) % 4 != 0:
            a_raw.append(0)
        pkt.extend(a_raw)

        # 7. VIF MSCNT (0x17000000) + pad to 16-byte qword boundary
        pkt.extend(struct.pack("<I", 0x17000000))
        while len(pkt) % 16 != 0:
            pkt.extend(b"\x00")

        qwc = len(pkt) // 16
        tag_byte = 0x60 if is_last else 0x10  # RET (6) on last packet, CNT (1) otherwise!
        dma_hdr = struct.pack("<HBBIII", qwc, 0, tag_byte, 0, 0x01000101, 0x6C018124)
        dma_stream.extend(dma_hdr)
        dma_stream.extend(pkt)

    # Wrap in 16-byte DRAW header ("DRAW", total_sz, hdr_sz=0x10, 0)
    hsz = 0x10
    total_sz = hsz + len(dma_stream)
    return struct.pack("<4sIII", b"DRAW", total_sz, hsz, 0) + bytes(dma_stream)


def compute_bsphere(verts):
    if not verts:
        return (0.0, -1.0, 0.0, 0.05)
    arr = np.array(verts, dtype=np.float64)
    c = (arr.min(axis=0) + arr.max(axis=0)) * 0.5
    r = float(np.max(np.linalg.norm(arr - c, axis=1))) + 0.02
    return (float(c[0]), float(c[1]), float(c[2]), max(0.05, r))


# ============================================================================
# 2. Full LWCV0100 Parser + Clean Rebuilder (Preserves All Other Parts 100%!)
# ============================================================================

def parse_lcv_full(data: bytes):
    """Parses LWCV0100 into an editable Python object tree preserving EVERY byte of unmodified surfaces!"""
    assert data[:8] == b"LWCV0100"
    hdr_sz = struct.unpack_from("<I", data, 12)[0]
    fname = data[16:48]
    dthd_pos = hdr_sz
    assert data[dthd_pos : dthd_pos + 4] == b"DTHD"
    u0, n_tex, rtdt1_rel, rtdt2_rel = struct.unpack_from("<HHII", data, dthd_pos + 4)
    tex_rels = struct.unpack_from(f"<{n_tex}I", data, dthd_pos + 16)
    txdts = []
    tx_pos_to_idx = {}
    for i, tr in enumerate(tex_rels):
        tp = dthd_pos + tr
        tx_pos_to_idx[tp] = i
        tx_raw = data[tp : tp + 48]
        tx_name = tx_raw[4:28].split(b"\x00")[0].decode("latin1")
        txdts.append((tx_name, tx_raw))

    rtdt1_raw = data[dthd_pos + rtdt1_rel : dthd_pos + rtdt2_rel]
    rtdt2_pos = dthd_pos + rtdt2_rel
    rtdt2_pre = data[rtdt2_pos : rtdt2_pos + 0x20]
    ru0, n_bones, rn_tex, u1, u2 = struct.unpack_from("<HHHBB", data, rtdt2_pos + 0x20)
    boffs = struct.unpack_from(f"<{n_bones}I", data, rtdt2_pos + 0x28)
    tag_start = rtdt2_pos + 0x28 + n_bones * 4 + rn_tex * 4
    bndt0 = rtdt2_pos + boffs[0]
    n_tags_hdr = u1 | (u2 << 8)
    n_tags_slot = (bndt0 - tag_start) // 4
    n_tags = n_tags_hdr if 0 < n_tags_hdr <= n_tags_slot else n_tags_slot
    part_tags = [data[tag_start + i * 4 : tag_start + (i + 1) * 4] for i in range(n_tags)]

    # First pass: collect ALL SDMA and DRAW chunk starts across ALL (n_op + n_al) surfaces so
    # morph-target DRAWs (u3 >> 16 > 0) and animated DRAWs (e.g. FLAG u3 & 0xFFFF > 0) keep 100% of their payload!
    chunk_starts = set()
    for bi, bo in enumerate(boffs):
        bpos = rtdt2_pos + bo
        n_ly = struct.unpack_from("<H", data, bpos + 48)[0]
        ly_offs = struct.unpack_from(f"<{n_ly}i", data, bpos + 56)
        for lo in ly_offs:
            lpos = bpos + lo
            n_op, n_al = struct.unpack_from("<HH", data, lpos + 4)
            sf_offs = struct.unpack_from(f"<{n_op + n_al}i", data, lpos + 36)
            for so in sf_offs:
                spos = lpos + so
                sdma_rel, draw_rel = struct.unpack_from("<ii", data, spos + 16)
                chunk_starts.add(spos + sdma_rel)
                chunk_starts.add(spos + draw_rel)
    sorted_starts = sorted(chunk_starts)
    next_start_map = {}
    for idx_s, st_p in enumerate(sorted_starts):
        next_start_map[st_p] = sorted_starts[idx_s + 1] if idx_s + 1 < len(sorted_starts) else len(data)

    bones = []
    for bi, bo in enumerate(boffs):
        bpos = rtdt2_pos + bo
        assert data[bpos : bpos + 4] == b"BNDT"
        b_hdr = data[bpos : bpos + 48]  # includes "BNDT", name[26], bflag, pos4f
        n_ly, b_id, p_id, f2 = struct.unpack_from("<HHHH", data, bpos + 48)
        ly_offs = struct.unpack_from(f"<{n_ly}i", data, bpos + 56)
        extra_start = bpos + 56 + n_ly * 4
        tag_idxs = list(data[extra_start : extra_start + n_ly])

        layers = []
        for li, lo in enumerate(ly_offs):
            lpos = bpos + lo
            assert data[lpos : lpos + 4] == b"LYDT"
            n_op, n_al, ly_u2, ly_u3 = struct.unpack_from("<HHHH", data, lpos + 4)
            n_sf = n_op + n_al
            tag4 = data[lpos + 12 : lpos + 16]
            bsph = struct.unpack_from("<5f", data, lpos + 16)
            sf_offs = struct.unpack_from(f"<{n_sf}i", data, lpos + 36)
            surfaces = []
            for so in sf_offs:
                spos = lpos + so
                assert data[spos : spos + 4] == b"SFDT"
                sf_u = struct.unpack_from("<4H", data, spos + 4)
                tx_rel = struct.unpack_from("<i", data, spos + 12)[0]
                if tx_rel == 0:
                    tx_idx = -1
                else:
                    tx_pos = spos + tx_rel
                    tx_idx = tx_pos_to_idx[tx_pos]
                sdma_rel, draw_rel = struct.unpack_from("<ii", data, spos + 16)
                sdma_pos = spos + sdma_rel
                sdma_sz = struct.unpack_from("<I", data, sdma_pos + 4)[0]
                sdma_raw = data[sdma_pos : sdma_pos + sdma_sz]
                draw_pos = spos + draw_rel
                draw_tot, draw_hsz, draw_u3 = struct.unpack_from("<III", data, draw_pos + 4)
                draw_span = next_start_map[draw_pos] - draw_pos if draw_u3 != 0 else draw_tot
                draw_raw = data[draw_pos : draw_pos + max(draw_tot, draw_span)]
                surfaces.append(dict(sf_u=sf_u, tx_idx=tx_idx, sdma=sdma_raw, draw=draw_raw))
            layers.append(dict(
                tag4=tag4, tag_idx=tag_idxs[li], n_op=n_op, n_al=n_al, ly_u=(ly_u2, ly_u3),
                bsph=bsph, surfaces=surfaces,
            ))
        bones.append(dict(b_hdr=b_hdr, b_id=b_id, p_id=p_id, f2=f2, layers=layers))

    return dict(
        fname=fname, u0=u0, txdts=txdts, rtdt1_raw=rtdt1_raw, rtdt2_pre=rtdt2_pre,
        ru0=ru0, u1=u1, u2=u2, part_tags=part_tags, bones=bones,
    )


def build_lcv_full(model: dict) -> bytes:
    """Serializes an editable LWCV0100 model back to 100% 16-byte aligned native PS2 binary!"""
    out = bytearray()
    # 0x00..0x30 header (body_sz patched at end)
    out.extend(b"LWCV0100")
    out.extend(struct.pack("<II", 0, 0x30))
    out.extend(model["fname"][:32].ljust(32, b"\x00"))

    # DTHD at 0x30
    dthd_pos = len(out)
    n_tex = len(model["txdts"])
    out.extend(b"DTHD")
    out.extend(struct.pack("<HHII", model["u0"], n_tex, 0, 0))
    tex_tbl_pos = len(out)
    out.extend(b"\x00" * (n_tex * 4))
    while len(out) % 16 != 0:
        out.append(0)

    # TXDT array
    txdt_positions = []
    for i, (tx_name, tx_raw) in enumerate(model["txdts"]):
        tp = len(out)
        txdt_positions.append(tp)
        struct.pack_into("<I", out, tex_tbl_pos + i * 4, tp - dthd_pos)
        out.extend(tx_raw)

    # RTDT1
    rtdt1_pos = len(out)
    struct.pack_into("<I", out, dthd_pos + 8, rtdt1_pos - dthd_pos)
    out.extend(model["rtdt1_raw"])

    # RTDT2
    rtdt2_pos = len(out)
    struct.pack_into("<I", out, dthd_pos + 12, rtdt2_pos - dthd_pos)
    n_bones = len(model["bones"])
    n_tags = len(model["part_tags"])
    out.extend(model["rtdt2_pre"])
    out.extend(struct.pack("<HHHBB", model["ru0"], n_bones, n_tex, n_tags & 0xFF, (n_tags >> 8) & 0xFF))
    boff_tbl_pos = len(out)
    out.extend(b"\x00" * (n_bones * 4))
    # Negative relative offsets to TXDTs (relative to rtdt2_pos!)
    for tp in txdt_positions:
        out.extend(struct.pack("<i", tp - rtdt2_pos))
    # 4-byte part tags
    for t4 in model["part_tags"]:
        out.extend(t4[:4].ljust(4, b"\x00"))
    while len(out) % 16 != 0:
        out.append(0)

    # BNDT table (record positions to patch LYDT relative offsets)
    bndt_positions = []
    bndt_lytbl_positions = []
    for bi, b in enumerate(model["bones"]):
        bpos = len(out)
        bndt_positions.append(bpos)
        struct.pack_into("<I", out, boff_tbl_pos + bi * 4, bpos - rtdt2_pos)
        out.extend(b["b_hdr"])
        n_ly = len(b["layers"])
        out.extend(struct.pack("<HHHH", n_ly, b["b_id"], b["p_id"], b["f2"]))
        lytbl_pos = len(out)
        bndt_lytbl_positions.append(lytbl_pos)
        out.extend(b"\x00" * (n_ly * 4))
        # Trailing uint8 tag index array!
        for ly in b["layers"]:
            out.append(ly["tag_idx"] & 0xFF)
        while len(out) % 16 != 0:
            out.append(0)

    # LYDT section (CRITICAL: every LYDT stores uint32 tex_indices[n_tex_used] immediately after sf_offs[]!
    # SLUS_219.91 0x127240 returns LYDT + 36 + (n_op+n_al)*4, and 0x1910f8/0x1e9050 loop lh(LYDT+8) times
    # indexing tex_table[tex_indices[i] * 32]. Omitting tex_indices[] causes 0x191114 to read the next
    # layer's "LYDT" magic (0x5444594c) as a texture index -> illegal KSEG0 load at 0x89xxxxxx -> PS3 freeze!)
    lydt_sf_patch = []  # (lpos, sftbl_pos, surfaces)
    all_ly = [(bi, li, ly) for bi, b in enumerate(model["bones"]) for li, ly in enumerate(b["layers"])]
    for idx_ly, (bi, li, ly) in enumerate(all_ly):
        bpos = bndt_positions[bi]
        lytbl_pos = bndt_lytbl_positions[bi]
        if idx_ly > 0:
            while len(out) % 16 != 0:
                out.append(0)
        lpos = len(out)
        struct.pack_into("<i", out, lytbl_pos + li * 4, lpos - bpos)
        n_sf = len(ly["surfaces"])
        n_op = ly.get("n_op", n_sf)
        n_al = ly.get("n_al", 0)
        assert n_op + n_al == n_sf, f"LYDT {ly['tag4']}: n_op({n_op})+n_al({n_al}) != len(surfaces)({n_sf})"
        tex_idxs = []
        for sf in ly["surfaces"]:
            ti = sf["tx_idx"]
            if ti >= 0 and ti not in tex_idxs:
                tex_idxs.append(ti)
        out.extend(b"LYDT")
        out.extend(struct.pack("<HHHH", n_op, n_al, len(tex_idxs), ly["ly_u"][1]))
        out.extend(ly["tag4"][:4].ljust(4, b"\x00"))
        out.extend(struct.pack("<5f", *ly["bsph"]))
        sftbl_pos = len(out)
        out.extend(b"\x00" * (n_sf * 4))
        for ti in tex_idxs:
            out.extend(struct.pack("<I", ti))
        lydt_sf_patch.append((lpos, sftbl_pos, ly["surfaces"]))

    # SFDT section
    sf_payload_patch = []  # (spos, surface_dict)
    for lpos, sftbl_pos, surfaces in lydt_sf_patch:
        for si, sf in enumerate(surfaces):
            spos = len(out)
            struct.pack_into("<i", out, sftbl_pos + si * 4, spos - lpos)
            out.extend(b"SFDT")
            out.extend(struct.pack("<4H", *sf["sf_u"]))
            tx_rel_out = 0 if sf["tx_idx"] < 0 else (txdt_positions[sf["tx_idx"]] - spos)
            out.extend(struct.pack("<iii", tx_rel_out, 0, 0))
            sf_payload_patch.append((spos, sf))

    # SDMA + DRAW geometry section (CRITICAL PS2 EE DMAC RULE: BOTH sdma_pos+sdma_hsz AND draw_pos+draw_hsz MUST be aligned!)
    for spos, sf in sf_payload_patch:
        sdma_raw = sf["sdma"]
        sdma_tot, sdma_hsz = struct.unpack_from("<II", sdma_raw, 4)
        while (len(out) + sdma_hsz) % 16 != 0:
            out.append(0)
        sdma_pos = len(out)
        assert (sdma_pos + sdma_hsz) % 16 == 0, f"Misaligned SDMA DMA tag at 0x{sdma_pos+sdma_hsz:x}"
        out.extend(sdma_raw)
        draw_raw = sf["draw"]
        draw_hsz = struct.unpack_from("<I", draw_raw, 8)[0]
        # Match 100% vanilla LWCV0100 invariant: EVERY (draw_pos + draw_hsz) is 128-byte aligned
        # (EE D-cache line / Cell SPU 128B MFC DMA alignment; draw_pos stays 16B-aligned since draw_hsz % 16 == 0!)
        while (len(out) + draw_hsz) % 128 != 0:
            out.append(0)
        draw_pos = len(out)
        assert draw_pos % 16 == 0 and (draw_pos + draw_hsz) % 128 == 0, f"Misaligned DRAW DMA tag at 0x{draw_pos+draw_hsz:x}"
        out.extend(draw_raw)
        struct.pack_into("<ii", out, spos + 16, sdma_pos - spos, draw_pos - spos)

    while len(out) % 16 != 0:
        out.append(0)

    # Patch total file size at offset 8!
    struct.pack_into("<I", out, 8, len(out))
    return bytes(out)


# ============================================================================
# 3. Inject Exclusive CJ Parts into ch00_00.lcv & dm_player.lcv!
# ============================================================================

def inject_cj_into_modular_lcv(src_lcv_path: str, dst_lcv_path: str, cj_export: dict, is_dm_player=False):
    with open(src_lcv_path, "rb") as f:
        orig_bytes = f.read()
    model = parse_lcv_full(orig_bytes)
    tx_idx_by_name = {nm: i for i, (nm, _) in enumerate(model["txdts"])}
    print(f"\n=== Building {os.path.basename(dst_lcv_path)} (orig={len(orig_bytes):,} B, n_bones={len(model['bones'])}, n_tags={len(model['part_tags'])}) ===")

    # Build map of (f2, boneA, boneB) -> target BNDT index in THIS model!
    # (Remember ch00_00.lcv has 40 bones and dm_player.lcv has 39 bones with slightly different indices!)
    bone_map = {}
    for bi, b in enumerate(model["bones"]):
        f2 = b["f2"]
        bA = b["b_id"] & 0xFF
        bB = (b["b_id"] >> 8) & 0xFF
        key = (f2, bA, bB if f2 == 2 else 0)
        if key not in bone_map:
            bone_map[key] = bi

    # Assign tag indices cleanly (< 255!), giving SH11 TWO CONSECUTIVE part_tags slots
    # (static SH11 FIRST + morphed SH11 SECOND, matching 11/11 vanilla SH00..SH10 [2k, 2k+1]!)
    # Uses native vanilla col[1]=1 muscular body (YH+0, SH+0, HO+0, HC+0) -> ZERO ELF patches & ZERO extra body layers in ch00_00.lcv!
    tag_idx_map = {}
    sh11_morph_tidx = None
    if not is_dm_player:
        # In ch00_00.lcv (n_tags=257), reuse ONLY 2 CONSECUTIVE 100%-unused tag slots (MH22=124, MH23=125)!
        renames = {
            b"MH22": b"SH11",   # Static SH11 (neck on B8 & B36, tidx=124)
            b"MH23": b"SH11",   # Morphed SH11 (5-target mouth on B8, tidx=125 — consecutive with 124 like vanilla SH00..SH10!)
        }
        old_removed = set(renames.keys())
        for i, t in enumerate(model["part_tags"]):
            if t in renames:
                new_tag = renames[t]
                model["part_tags"][i] = new_tag
                if t == b"MH23":
                    sh11_morph_tidx = i
                else:
                    tag_idx_map[new_tag] = i
        assert sh11_morph_tidx == tag_idx_map[b"SH11"] + 1, (
            f"Expected consecutive SH11 tag_idx pair, got {tag_idx_map[b'SH11']}, {sh11_morph_tidx}"
        )
        # Remove any old layers on bones that used the renamed unused tags (MH22, MH23)
        for b in model["bones"]:
            b["layers"] = [ly for ly in b["layers"] if ly["tag4"] not in old_removed]
    else:
        # In dm_player.lcv (n_tags=171), cleanly append YH+0 (needed for col[1]=1) + consecutive SH11 pair (all < 180 << 255!)
        for new_t in [b"YH+0", b"EH27", b"MH24", b"SH11"]:
            if new_t in model["part_tags"]:
                tag_idx_map[new_t] = model["part_tags"].index(new_t)
            else:
                tag_idx_map[new_t] = len(model["part_tags"])
                model["part_tags"].append(new_t)
        # Allocate a SECOND consecutive b"SH11" slot for morphed B8 mouth (matching vanilla SH00 [17, 18]!)
        sh11_morph_tidx = len(model["part_tags"])
        model["part_tags"].append(b"SH11")
        assert sh11_morph_tidx == tag_idx_map[b"SH11"] + 1

    for existing_t in [b"HH00", b"HL09", b"EH27", b"MH24"]:
        if existing_t in model["part_tags"]:
            tag_idx_map[existing_t] = model["part_tags"].index(existing_t)

    # 1. Replace HH00, HL09, EH27, MH24 layers cleanly!
    #    - HH00 -> CJ authentic GTA SA Head (ch00_00_9.tm2, split into 2 vanilla-sized SFDTs!)
    #    - HL09 -> Decimated Low-LOD CJ Head (ch00_00_9.tm2!; HL00 left 100% untouched for other players!)
    #    - EH27, MH24 -> Exact vanilla schemas (EH27: n=(1,1) ch00_00_6.tm2; MH24: n=(0,1) nm=3 ch00_00_4.tm2)
    #                    carrying a hidden 0.5mm micro-triangle inside CJ's skull (ZERO anime eyes/brows visible!)
    replace_tags = {b"HH00", b"HL09", b"EH27", b"MH24"}
    for b in model["bones"]:
        b["layers"] = [ly for ly in b["layers"] if ly["tag4"] not in replace_tags]

    # Add hidden EH27 (exact vanilla n=(1,1), ly_u=(1,704), ch00_00_6.tm2) & MH24 (exact vanilla n=(0,1), ly_u=(1,576), nm=3, ch00_00_4.tm2)
    head_bi = bone_map[(1, 8, 0)]
    hidden_static_draw = encode_draw_vif([], [], [], [], [], f2=1, gif_hi=0x1000)
    hidden_mh24_draw = encode_hidden_mh24_draw()
    if b"EH27" in tag_idx_map:
        model["bones"][head_bi]["layers"].append(dict(
            tag4=b"EH27", tag_idx=tag_idx_map[b"EH27"], n_op=1, n_al=1, ly_u=(1, 704),
            bsph=(0.0, -1.581, 0.046, 1.0, 0.065),
            surfaces=[
                dict(sf_u=(1, 0, 17, 0), tx_idx=tx_idx_by_name["ch00_00_6.tm2"], sdma=SDMA_EYE_BROW, draw=hidden_static_draw),
                dict(sf_u=(1, 64, 17, 0), tx_idx=tx_idx_by_name["ch00_00_6.tm2"], sdma=SDMA_EYE_BROW, draw=hidden_static_draw),
            ],
        ))
    if b"MH24" in tag_idx_map:
        model["bones"][head_bi]["layers"].append(dict(
            tag4=b"MH24", tag_idx=tag_idx_map[b"MH24"], n_op=0, n_al=1, ly_u=(1, 576),
            bsph=(0.0, -1.601, 0.049, 1.0, 0.068),
            surfaces=[
                dict(sf_u=(1, 64, 17, 0), tx_idx=tx_idx_by_name["ch00_00_4.tm2"], sdma=SDMA_EYE_BROW, draw=hidden_mh24_draw),
            ],
        ))

    # 2. In dm_player.lcv ONLY, clone YH_0 -> YH+0 so native vanilla col[1]=1 muscular body works in all
    #    dm_player cutscenes (SH+0, HO+0, HC+0 already exist in dm_player.lcv; ch00_00.lcv already has ALL 4!).
    if is_dm_player and b"YH+0" in tag_idx_map:
        cnt = 0
        for b in model["bones"]:
            new_lys = []
            for ly in b["layers"]:
                if ly["tag4"] == b"YH_0":
                    new_lys.append(dict(
                        tag4=b"YH+0", tag_idx=tag_idx_map[b"YH+0"], n_op=ly["n_op"], n_al=ly["n_al"], ly_u=ly["ly_u"],
                        bsph=ly["bsph"], surfaces=ly["surfaces"],
                    ))
                    cnt += 1
            b["layers"].extend(new_lys)
        print(f"  Cloned native watertight YH_0 -> YH+0 in dm_player.lcv ({cnt} bone layers)")

    # 3. Inject Blender-built authentic CJ GTA SA Head cleanly split within 100% vanilla PS2/PS3 invariants:
    #    - HH00 (B8): Static cranium/hair/ears/eyes/nose split into 2 vanilla-sized SFDTs (n=(2,0), <= 17 KB each,
    #                 sf_u=(1, 0, 81, 89), SDMA_UNIFORM, ch00_00_9.tm2 — exact vanilla ch00_00_9.tm2 material!)
    #    - SH11 (B8) L[first] (tidx=124, nm=0): Static upper neck (ch00_00_2.tm2, sf_u=(1, 0, 81, 51), SDMA_SKIN)
    #    - SH11 (B8) L[second] (tidx=125, nm=5, ADJACENT!): 16 static head tris (tot > hsz, matching 11/11 vanilla
    #                 SH00..SH10 so ZERO dangling back-to-back MSCALs!) + 5-target VU1-morphed 3D mouth/lips/chin
    #                 (ch00_00_9.tm2, sf_u=(1, 0, 81, 89), SDMA_UNIFORM, <= 12 batches, max_moff < 0x10000, DRAW <= 56 KB!)
    #    - HL09 (B8): Static Low-LOD CJ head (ch00_00_9.tm2, sf_u=(1, 0, 81, 89), SDMA_UNIFORM)
    #    - SH11 (B36/B32): Static 2-bone sculpted CJ lower neck (ch00_00_2.tm2)
    cj_head_morph = build_cj_morphed_head_data(f"{BIO}/cj_gta_parts.json", offset_ct=(0.0, 0.0, 0.0))
    orig_hh00 = cj_export["HH00"][0]
    assert len(cj_head_morph["verts_by_target"][0]) == len(orig_hh00["verts"])
    max_base_diff = max(
        max(abs(a[k] - b[k]) for k in range(3))
        for a, b in zip(cj_head_morph["verts_by_target"][0], orig_hh00["verts"])
    )
    assert max_base_diff < 1e-5, f"CJ BASE morph drifted from static HH00 by {max_base_diff}!"

    # Verify ZERO boundary seam: every shared vertex between static head and morphed mouth has 0 delta & identical normal!
    static_vset = {vi for tri in cj_head_morph["static_tris"] for vi in tri}
    morph_vset = {vi for tri in cj_head_morph["morph_tris"] for vi in tri}
    shared_vset = static_vset & morph_vset
    assert len(shared_vset) > 0, "Expected welded shared boundary vertices between static head and morphed mouth!"
    for ti in range(1, 5):
        for vi in shared_vset:
            p0 = cj_head_morph["verts_by_target"][0][vi]
            pt = cj_head_morph["verts_by_target"][ti][vi]
            n0 = cj_head_morph["norms_by_target"][0][vi]
            nt = cj_head_morph["norms_by_target"][ti][vi]
            assert max(abs(p0[k] - pt[k]) for k in range(3)) == 0.0, f"Shared boundary vert {vi} moved in target {ti}!"
            assert max(abs(n0[k] - nt[k]) for k in range(3)) == 0.0, f"Shared boundary vert {vi} normal drifted in target {ti}!"

    # Partition static head tris cleanly (zero overlap, 100% coverage):
    #   - 16 tris -> SH11 nm=5 static DMA section (ensuring tot > hsz, matching 11/11 vanilla SH00..SH10!)
    #   - remaining ~559 tris -> split evenly into 2 SFDTs on HH00 (matching vanilla HH00 2-SFDT budget!)
    all_static_tris = cj_head_morph["static_tris"]
    sh11_static_tris = all_static_tris[:16]
    hh00_rem_tris = all_static_tris[16:]
    hh00_mid = len(hh00_rem_tris) // 2
    hh00_tris_0 = hh00_rem_tris[:hh00_mid]
    hh00_tris_1 = hh00_rem_tris[hh00_mid:]

    # 3a. Static HH00 (n=(2,0), nm = 0, exact vanilla ch00_00_9.tm2 sf_u=(1,0,81,89) + SDMA_UNIFORM!)
    hh00_draw_0 = encode_draw_vif(
        cj_head_morph["verts_by_target"][0],
        cj_head_morph["norms_by_target"][0],
        cj_head_morph["uvs"],
        None,
        hh00_tris_0,
        f2=1,
        gif_hi=0x1000,
    )
    hh00_draw_1 = encode_draw_vif(
        cj_head_morph["verts_by_target"][0],
        cj_head_morph["norms_by_target"][0],
        cj_head_morph["uvs"],
        None,
        hh00_tris_1,
        f2=1,
        gif_hi=0x1000,
    )
    assert (struct.unpack_from("<I", hh00_draw_0, 12)[0] >> 16) == 0, "HH00 sf0 must have nm=0!"
    assert (struct.unpack_from("<I", hh00_draw_1, 12)[0] >> 16) == 0, "HH00 sf1 must have nm=0!"
    assert len(hh00_draw_0) <= 20000 and len(hh00_draw_1) <= 20000, f"HH00 SFDT too big: {len(hh00_draw_0)}, {len(hh00_draw_1)}"
    bx, by, bz, br = compute_bsphere(cj_head_morph["verts_by_target"][0])
    model["bones"][head_bi]["layers"].append(dict(
        tag4=b"HH00", tag_idx=tag_idx_map[b"HH00"], n_op=2, n_al=0, ly_u=(1, 0x80),
        bsph=(bx, by, bz, 1.0, br),
        surfaces=[
            dict(sf_u=(1, 0, 81, 89), tx_idx=tx_idx_by_name["ch00_00_9.tm2"], sdma=SDMA_UNIFORM, draw=hh00_draw_0),
            dict(sf_u=(1, 0, 81, 89), tx_idx=tx_idx_by_name["ch00_00_9.tm2"], sdma=SDMA_UNIFORM, draw=hh00_draw_1),
        ],
    ))

    # 3b. Inject HL09 (Low-LOD CJ head) BEFORE the adjacent SH11 pair!
    if b"HL09" in tag_idx_map:
        t_idx = tag_idx_map[b"HL09"]
        by_target_bi = defaultdict(list)
        for ch in cj_export["HL00"]:
            f2 = ch["f2"]
            key = (f2, ch["boneA"], ch["boneB"] if f2 == 2 else 0)
            if key not in bone_map:
                key = (1, ch["boneA"], 0); f2 = 1
            by_target_bi[bone_map[key]].append((ch, f2))
        for tbi, items in by_target_bi.items():
            all_v = [v for ch, _ in items for v in ch["verts"]]
            hbx, hby, hbz, hbr = compute_bsphere(all_v)
            sfs = [
                dict(
                    sf_u=(1, 0, 113, 89) if f2 == 2 else (1, 0, 81, 89),
                    tx_idx=tx_idx_by_name[ch["tx"]],
                    sdma=SDMA_UNIFORM,
                    draw=encode_draw_vif(ch["verts"], ch["norms"], ch["uvs"], ch["weights"], ch["tris"], f2=f2, gif_hi=0x1000),
                )
                for ch, f2 in items
            ]
            model["bones"][tbi]["layers"].append(dict(
                tag4=b"HL09", tag_idx=t_idx, n_op=len(sfs), n_al=0, ly_u=(1, 0x80),
                bsph=(hbx, hby, hbz, 1.0, hbr), surfaces=sfs,
            ))
        print(f"  Injected CJ mesh HL09 : {len(cj_export['HL00']):2d} chunks -> {len(by_target_bi):2d} bones (tag_idx={t_idx})")

    # 3c. Inject SH11 static neck (tidx=124, nm=0) FIRST, then SH11 morphed mouth (tidx=125, nm=5, tot > hsz)
    #     IMMEDIATELY ADJACENT on B[8], matching 11/11 vanilla SH00..SH10 [2k, 2k+1] invariant!
    sh11_static_tidx = tag_idx_map[b"SH11"]
    by_target_bi = defaultdict(list)
    for ch in cj_export["SH11"]:
        f2 = ch["f2"]
        key = (f2, ch["boneA"], ch["boneB"] if f2 == 2 else 0)
        if key not in bone_map:
            key = (1, ch["boneA"], 0); f2 = 1
        by_target_bi[bone_map[key]].append((ch, f2))
    for tbi, items in by_target_bi.items():
        all_v = [v for ch, _ in items for v in ch["verts"]]
        sbx, sby, sbz, sbr = compute_bsphere(all_v)
        sfs = [
            dict(
                sf_u=(1, 0, 113, 51) if f2 == 2 else (1, 0, 81, 51),
                tx_idx=tx_idx_by_name[ch["tx"]],
                sdma=SDMA_SKIN,
                draw=encode_draw_vif(ch["verts"], ch["norms"], ch["uvs"], ch["weights"], ch["tris"], f2=f2, gif_hi=0x1000),
            )
            for ch, f2 in items
        ]
        model["bones"][tbi]["layers"].append(dict(
            tag4=b"SH11", tag_idx=sh11_static_tidx, n_op=len(sfs), n_al=0, ly_u=(1, 0x280),
            bsph=(sbx, sby, sbz, 1.0, sbr), surfaces=sfs,
        ))
    print(f"  Injected CJ mesh SH11 : {len(cj_export['SH11']):2d} static neck chunks -> {len(by_target_bi):2d} bones (tag_idx={sh11_static_tidx})")

    # Now append SH11 morphed mouth (tidx=sh11_morph_tidx, nm=5, tot > hsz!) IMMEDIATELY AFTER SH11 static on B[8]!
    cj_sh11_morph_data = dict(cj_head_morph)
    cj_sh11_morph_data["static_tris"] = sh11_static_tris
    sh11_morph_draw = encode_morphed_draw_vif(
        cj_sh11_morph_data,
        stripify_fn=stripify_compact_vanilla,
        max_morph_batch=27,
        gif_hi=0x1000,
        include_static=True,
    )
    sh11_vinfo = verify_and_decode_morphed_draw(sh11_morph_draw, 0)
    sh11_tot, sh11_hsz = struct.unpack_from("<II", sh11_morph_draw, 4)
    assert sh11_tot > sh11_hsz, f"SH11 morphed DRAW must have tot > hsz (got {sh11_tot} vs {sh11_hsz})!"
    assert sh11_vinfo["n_morph_batches"] <= 12, f"SH11 morph batches {sh11_vinfo['n_morph_batches']} > 12!"
    assert sh11_vinfo["max_morph_batch"] <= 27, f"SH11 max batch {sh11_vinfo['max_morph_batch']} > 27!"
    assert sh11_vinfo["max_moff"] < 0x10000, f"SH11 max_moff 0x{sh11_vinfo['max_moff']:x} >= 64KB!"
    assert len(sh11_morph_draw) <= 58000, f"SH11 morph DRAW {len(sh11_morph_draw)} > 58000 B!"
    sh11_vset = morph_vset | {vi for tri in sh11_static_tris for vi in tri}
    m_verts_base = [cj_head_morph["verts_by_target"][0][vi] for vi in sh11_vset]
    mbx, mby, mbz, mbr = compute_bsphere(m_verts_base)
    model["bones"][head_bi]["layers"].append(dict(
        tag4=b"SH11", tag_idx=sh11_morph_tidx, n_op=1, n_al=0, ly_u=(1, 0x280),
        bsph=(mbx, mby, mbz, 1.0, mbr),
        surfaces=[dict(
            sf_u=(1, 0, 81, 89),  # exact vanilla ch00_00_9.tm2 material/lighting (matches HH00 -> 0 seam!)
            tx_idx=tx_idx_by_name["ch00_00_9.tm2"],
            sdma=SDMA_UNIFORM,
            draw=sh11_morph_draw,
        )],
    ))
    print(
        f"  Injected HARDENED SPLIT CJ HEAD: HH00 n=(2,0) nm=0 ({len(hh00_tris_0)}+{len(hh00_tris_1)} tris, {len(hh00_draw_0):,}+{len(hh00_draw_1):,} B) + "
        f"SH11 morphed nm=5 (tot={sh11_tot}>hsz={sh11_hsz}, {sh11_vinfo['n_static_tris']} static + {len(cj_head_morph['morph_tris'])} morph tris, "
        f"{sh11_vinfo['n_morph_batches']} batches, max {sh11_vinfo['max_morph_batch']} v/batch, max_moff=0x{sh11_vinfo['max_moff']:x}, {len(sh11_morph_draw):,} B)"
    )

    rebuilt = build_lcv_full(model)
    # Full round-trip structural + final file-offset VU1 hardware morph verification!
    verify = parse_lcv_full(rebuilt)
    assert len(verify["bones"]) == len(model["bones"])
    assert len(verify["part_tags"]) == len(model["part_tags"])
    # Verify final serialized SH11 morphed DRAW offset is 16-byte aligned and passes full VU1 decode!
    sh11_pos = rebuilt.find(sh11_morph_draw)
    assert sh11_pos != -1 and sh11_pos % 16 == 0, f"SH11 morphed DRAW misaligned in {dst_lcv_path}: 0x{sh11_pos:x}"
    verify_and_decode_morphed_draw(sh11_morph_draw, sh11_pos)
    with open(dst_lcv_path, "wb") as wf:
        wf.write(rebuilt)
    print(f"  Wrote & VU1-verified {dst_lcv_path}: {len(rebuilt):,} B (delta {len(rebuilt)-len(orig_bytes):+,} B, SH11_morph@0x{sh11_pos:x})")
    return rebuilt


# ============================================================================
# 4. Build Ending CJ (ed_tubasa.lcv + dm00_p.tm2)!
# ============================================================================

def build_ending_cj():
    """Replaces Tsubasa's head & skin in ed_tubasa.lcv with CJ wearing Tsubasa's exact white shirt & blue jeans!"""
    # 1. Pack CJ's warm brown skin swatch into dm00_p.tm2's unused right-side green area [x=192..256, y=16..144]
    #    Let's extract raw dm00_p.tm2 from st_end11_3.pac first!
    import ct_tools
    base = os.path.join(ROOT, "extracted_ct")
    with open(f"{base}/data.AFS", "rb") as f:
        entries, names, _ = ct_tools.afs_read_index(f"{base}/data.AFS")
        idx = names.index("st_end11_3.pac")
        f.seek(entries[idx][0])
        st_pac = f.read(entries[idx][1])
    _, top_e = ct_tools.pac_parse(st_pac)
    ch41_pac = [e["data"] for e in top_e if e["name"].lower() == "ch41.pac"][0]
    _, ch41_e = ct_tools.pac_parse(ch41_pac)
    dm00_tmz = [e["data"] for e in ch41_e if e["name"].lower() == "dm00_p.tmz"][0]
    _, dm00_orig, _ = ct_tools.lzs_decompress(dm00_tmz)

    im_dm, meta_dm = tim2_decode(dm00_orig, 0)
    arr_dm = np.array(im_dm)
    # Paint CJ brown skin gradient into [x=192..252, y=16..140] (unused green region of dm00_p.tm2!)
    # Use MEDIANCUT keeping 224 colors for shirt/jeans/shoes + 32 colors for CJ's brown skin swatch!
    skin_patch = np.zeros((124, 60, 3), dtype=np.uint8)
    for y in range(124):
        shade = 0.82 + 0.30 * (1.0 - abs(y - 62) / 62.0)
        skin_patch[y, :, 0] = np.clip(int(115 * shade), 0, 255)
        skin_patch[y, :, 1] = np.clip(int(69 * shade), 0, 255)
        skin_patch[y, :, 2] = np.clip(int(54 * shade), 0, 255)
    arr_new = arr_dm[:, :, :3].copy()
    arr_new[16:140, 192:252] = skin_patch
    q = Image.fromarray(arr_new, "RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    idx_dm = np.array(q, dtype=np.uint8)
    pal_dm = np.hstack([np.array(q.getpalette()[:256*3], dtype=np.uint8).reshape(256, 3), np.full((256, 1), 0x80, dtype=np.uint8)])
    out_dm = bytearray(dm00_orig)
    img_off = meta_dm["pos"] + meta_dm["hdr_sz"]
    clut_off = img_off + meta_dm["img_sz"]
    out_dm[img_off : img_off + 65536] = idx_dm.tobytes()
    out_dm[clut_off : clut_off + 1024] = csm1_swizzle_blocks(pal_dm).tobytes()
    with open(f"{OUT}/dm00_p.tm2", "wb") as wf: wf.write(out_dm)
    with open(f"{OUT}/dm00_p.tmz", "wb") as wf: wf.write(lzs_compress(bytes(out_dm), "dm00_p.tm2"))

    # 2. Modify ed_tubasa.lcv:
    #    - Replace B[8] (@head) layers with CJ's head (HH00 -> ch00_00_9.tm2!)
    #    - Replace B[33] (brest@+@head) neck with CJ's sculpted neck (dm00_p.tm2 CJ skin swatch!)
    #    - Retexture ANY other ch00_00_2.tm2 exposed arms/hands surfaces in ed_tubasa.lcv to dm00_p.tm2 CJ skin swatch
    #      (remap their UVs into u=[0.80..0.94], v=[0.12..0.48]) so CJ's hands/arms in the ending are CJ's brown skin too!
    with open(f"{WORK}/decomp_models/ed_tubasa.lcv", "rb") as f:
        ed_orig = f.read()
    ed_model = parse_lcv_full(ed_orig)
    tx_map = {nm: i for i, (nm, _) in enumerate(ed_model["txdts"])}
    with open(f"{BIO}/cj_ending_export.json") as f:
        ed_cj = json.load(f)

    # Helper to remap UV bytes in a DRAW block cleanly into dm00_p.tm2 CJ skin swatch [0.80..0.94, 0.14..0.46]!
    def remap_draw_uv_to_skin(draw_b):
        out = bytearray(draw_b)
        tot, hsz = struct.unpack_from("<II", out, 4)
        pos = hsz
        while pos + 16 <= tot:
            qwc, pad, tb = struct.unpack_from("<HBB", out, pos)
            tid = (tb >> 4) & 7
            vp = pos + 8; vend = pos + 16 + qwc * 16
            while vp + 4 <= vend:
                w = struct.unpack_from("<I", out, vp)[0]; vp += 4
                cmd = (w >> 24) & 0x7F; num = (w >> 16) & 0xFF
                if cmd == 0x20: vp += 4
                elif cmd in (0x30, 0x31): vp += 16
                elif cmd >= 0x60:
                    vn = (cmd >> 2) & 3; vl = cmd & 3
                    comps = vn + 1; bpc = [4, 2, 1, 2][vl]
                    n_el = 256 if num == 0 else num
                    raw_sz = ((n_el * comps * bpc) + 3) & ~3
                    if cmd == 0x75:
                        for i in range(n_el):
                            u, v = struct.unpack_from("<hh", out, vp + i * 4)
                            nu = int(round((0.80 + (clamp(u / 32768.0, 0.0, 1.0)) * 0.14) * 32768.0))
                            nv = int(round((0.14 + (clamp(v / 32768.0, 0.0, 1.0)) * 0.32) * 32768.0))
                            struct.pack_into("<hh", out, vp + i * 4, nu, nv)
                    vp += raw_sz
            pos += 16 + qwc * 16
            if tid in (6, 7): break
        return bytes(out)

    # Replace head (B[8] with 5-target VU1-morphed CJ head!) and neck (B[33]) AND remap arms/hands skin surfaces!
    ed_head_draw = None
    for bi, b in enumerate(ed_model["bones"]):
        if bi == 8:
            # Slight Y/Z shift to match ed_tubasa head center (-1.587 vs ch00 -1.604 -> +0.017 in CT Y!)
            # Split cleanly into static head (nm=0, tag_idx=9) + morphed mouth (nm=5, tag_idx=2, 0 static pkts <= 55 KB),
            # matching vanilla ed_tubasa.lcv B[8] layout!
            ed_head_morph = build_cj_morphed_head_data(f"{BIO}/cj_gta_parts.json", offset_ct=(0.0, +0.017, +0.010))
            ed_st_all = ed_head_morph["static_tris"]
            ed_sh_st = ed_st_all[:16]
            ed_hh_rem = ed_st_all[16:]
            ed_hh_mid = len(ed_hh_rem) // 2
            ed_static_draw_0 = encode_draw_vif(
                ed_head_morph["verts_by_target"][0],
                ed_head_morph["norms_by_target"][0],
                ed_head_morph["uvs"],
                None,
                ed_hh_rem[:ed_hh_mid],
                f2=1,
                gif_hi=0x1000,
            )
            ed_static_draw_1 = encode_draw_vif(
                ed_head_morph["verts_by_target"][0],
                ed_head_morph["norms_by_target"][0],
                ed_head_morph["uvs"],
                None,
                ed_hh_rem[ed_hh_mid:],
                f2=1,
                gif_hi=0x1000,
            )
            ed_sh_morph_data = dict(ed_head_morph)
            ed_sh_morph_data["static_tris"] = ed_sh_st
            ed_head_draw = encode_morphed_draw_vif(
                ed_sh_morph_data,
                stripify_fn=stripify_compact_vanilla,
                max_morph_batch=27,
                gif_hi=0x1000,
                include_static=True,
            )
            ed_vinfo = verify_and_decode_morphed_draw(ed_head_draw, 0)
            ed_tot, ed_hsz = struct.unpack_from("<II", ed_head_draw, 4)
            assert ed_tot > ed_hsz and ed_vinfo["n_morph_batches"] <= 12
            assert ed_vinfo["max_moff"] < 0x10000 and len(ed_head_draw) <= 58000
            bx, by, bz, br = compute_bsphere(ed_head_morph["verts_by_target"][0])
            mv_set = {vi for tri in ed_head_morph["morph_tris"] for vi in tri} | {vi for tri in ed_sh_st for vi in tri}
            mbx, mby, mbz, mbr = compute_bsphere([ed_head_morph["verts_by_target"][0][vi] for vi in mv_set])
            b["layers"] = [
                dict(
                    tag4=b"\x00\x00\x00\x00", tag_idx=2, n_op=1, n_al=0, ly_u=(1, 0x280),
                    bsph=(mbx, mby, mbz, 1.0, mbr),
                    surfaces=[dict(sf_u=(1, 0, 81, 89), tx_idx=tx_map["ch00_00_9.tm2"], sdma=SDMA_UNIFORM, draw=ed_head_draw)],
                ),
                dict(
                    tag4=b"\x00\x00\x00\x00", tag_idx=9, n_op=2, n_al=0, ly_u=(1, 0x80),
                    bsph=(bx, by, bz, 1.0, br),
                    surfaces=[
                        dict(sf_u=(1, 0, 81, 89), tx_idx=tx_map["ch00_00_9.tm2"], sdma=SDMA_UNIFORM, draw=ed_static_draw_0),
                        dict(sf_u=(1, 0, 81, 89), tx_idx=tx_map["ch00_00_9.tm2"], sdma=SDMA_UNIFORM, draw=ed_static_draw_1),
                    ],
                ),
            ]
            print(
                f"  Injected HARDENED Ending CJ Head (B[8]): HH n=(2,0) nm=0 ({len(ed_hh_rem)} tris, {len(ed_static_draw_0):,}+{len(ed_static_draw_1):,} B) + "
                f"SH morphed nm=5 (tot={ed_tot}>hsz={ed_hsz}, {ed_vinfo['total_tris']} tris, {ed_vinfo['n_morph_batches']} batches, "
                f"max_moff=0x{ed_vinfo['max_moff']:x}, {len(ed_head_draw):,} B)"
            )
        elif bi == 33:
            ch = ed_cj["neck"][0]
            adj_v = [[v[0], v[1] + 0.015, v[2] + 0.008] for v in ch["verts"]]
            draw_n = encode_draw_vif(adj_v, ch["norms"], ch["uvs"], ch["weights"], ch["tris"], f2=2, gif_hi=0x1000)
            bx, by, bz, br = compute_bsphere(adj_v)
            b["layers"] = [dict(
                tag4=b["layers"][0]["tag4"], tag_idx=b["layers"][0]["tag_idx"], n_op=1, n_al=0, ly_u=(1, 0x280),
                bsph=(bx, by, bz, 1.0, br),
                surfaces=[dict(sf_u=(1, 0, 113, 51), tx_idx=tx_map["dm00_p.tm2"], sdma=SDMA_SKIN, draw=draw_n)],
            )]
        else:
            # Any ch00_00_2.tm2 exposed skin (arms/hands) -> remap to dm00_p.tm2 CJ brown skin swatch!
            for ly in b["layers"]:
                for sf in ly["surfaces"]:
                    if sf["tx_idx"] == tx_map.get("ch00_00_2.tm2"):
                        sf["tx_idx"] = tx_map["dm00_p.tm2"]
                        sf["draw"] = remap_draw_uv_to_skin(sf["draw"])

    ed_rebuilt = build_lcv_full(ed_model)
    parse_lcv_full(ed_rebuilt)  # round-trip check
    ed_hpos = ed_rebuilt.find(ed_head_draw)
    assert ed_hpos != -1 and ed_hpos % 16 == 0, f"ed_tubasa B[8] DRAW misaligned: 0x{ed_hpos:x}"
    verify_and_decode_morphed_draw(ed_head_draw, ed_hpos)
    with open(f"{OUT}/ed_tubasa.lcv", "wb") as wf: wf.write(ed_rebuilt)
    with open(f"{OUT}/ed_tubasa.lcz", "wb") as wf: wf.write(lzs_compress(ed_rebuilt, "ed_tubasa.lcv"))
    print(f"\n=== Built & VU1-verified ed_tubasa.lcv ({len(ed_rebuilt):,} B, B[8]@0x{ed_hpos:x}) + dm00_p.tm2 ===")


# ============================================================================
# 5. Update Metadata Tables (unit_data.anm, morph_data.anm, eye_data.anm)
# ============================================================================

def build_metadata_and_textures():
    import ct_tools

    # 1. unit_data.anm: update ONLY records [6] (Middle School / Japan Youth / All-Star Tsubasa)
    #    and [149] (Elementary School Tsubasa)!
    with open(f"{WORK}/decomp/unit_data.anm", "rb") as f:
        ud = bytearray(f.read())
    for rec_idx in (6, 149):
        off = rec_idx * 28
        vals = list(struct.unpack_from("<12Hf", ud, off))
        print(f"unit_data[{rec_idx}] BEFORE: {vals}")
        vals[1] = 1   # col[1] = 1 -> NATIVE VANILLA ATHLETIC '+' BODY (YH+0, SH+0, HO+0, HC+0; ZERO ELF PATCHES!)
        vals[2] = 0   # HH00 / HL09 -> CJ authentic GTA SA Head!
        vals[3] = 11  # SH11 -> CJ sculpted neck + 5-target morphed mouth!
        vals[4] = 27  # EH27 -> Hidden micro-tri anime eyes (exact vanilla n=(1,1) schema)!
        vals[5] = 24  # MH24 -> Hidden micro-tri anime brows (exact vanilla n=(0,1) nm=3 schema)!
        vals[8] = 7   # CLUT #7 of ch00_00_2.tm2 -> CJ exact brown skin tone!
        print(f"unit_data[{rec_idx}] AFTER : {vals}")
        struct.pack_into("<12Hf", ud, off, *vals)
    with open(f"{OUT}/unit_data.anm", "wb") as wf: wf.write(ud)
    with open(f"{OUT}/unit_data.anz", "wb") as wf: wf.write(lzs_compress(bytes(ud), "unit_data.anm", len_bits=4))

    # 2. morph_data.anz: copy BYTE-FOR-BYTE VERBATIM vanilla morph_data.anz from extracted_ct/boot.pac!
    with open(os.path.join(ROOT, "extracted_ct", "boot.pac"), "rb") as f:
        _, be0 = ct_tools.pac_parse(f.read())
    bd_b = [e["data"] for e in be0 if e["name"] == "boot_data.pac"][0]
    _, be1 = ct_tools.pac_parse(bd_b)
    sy_b = [e["data"] for e in be1 if e["name"] == "system.pac"][0]
    _, be2 = ct_tools.pac_parse(sy_b)
    ch_b = [e["data"] for e in be2 if e["name"] == "ch00.pac"][0]
    _, be3 = ct_tools.pac_parse(ch_b)
    md_anz_van = [e["data"] for e in be3 if e["name"] == "morph_data.anz"][0]
    _, md_van, md_prm = ct_tools.lzs_decompress(md_anz_van)
    assert len(md_van) == 532 and md_van[-4:] == b"\xff\xff\xff\xff" and md_prm["len_bits"] == 4
    with open(f"{OUT}/morph_data.anm", "wb") as wf: wf.write(md_van)
    with open(f"{OUT}/morph_data.anz", "wb") as wf: wf.write(md_anz_van)
    print(f"Copied VERBATIM vanilla morph_data.anz ({len(md_anz_van)} B, len_bits=4, raw={len(md_van)} B)")

    # 3. eye_data.anm: clear EH27 blink overlay ("EH27EBa\0EBb\0" -> "EH27\0\0\0\0\0\0\0\0"), LZS len_bits=4!
    with open(f"{WORK}/decomp/eye_data.anm", "rb") as f:
        ed = bytearray(f.read())
    pos = ed.find(b"EH27")
    assert pos != -1
    ed[pos + 4 : pos + 12] = b"\x00" * 8
    with open(f"{OUT}/eye_data.anm", "wb") as wf: wf.write(ed)
    with open(f"{OUT}/eye_data.anz", "wb") as wf: wf.write(lzs_compress(bytes(ed), "eye_data.anm", len_bits=4))

    # 3b. hilow_data.anm: remap ONLY HH00 -> HL09 (exclusive CJ Low-LOD head), LZS len_bits=4!
    with open(f"{WORK}/decomp/hilow_data.anm", "rb") as f:
        hl = bytearray(f.read())
    assert hl[:8] == b"HH00HL00", f"Unexpected hilow_data header: {hl[:16]!r}"
    hl[4:8] = b"HL09"
    with open(f"{OUT}/hilow_data.anm", "wb") as wf: wf.write(hl)
    with open(f"{OUT}/hilow_data.anz", "wb") as wf: wf.write(lzs_compress(bytes(hl), "hilow_data.anm", len_bits=4))

    # 4. Fine-tune ch00_00_2.tm2 CLUT #7 to match CJ's exact GTA SA face tone ([116, 73, 58] mean, smooth highlights!)
    #    while keeping CLUTs #0..#6 100% untouched!
    with open(f"{WORK}/decomp/ch00_00_2.tm2", "rb") as f:
        tm2_orig = bytearray(f.read())
    _, meta2 = tim2_decode(bytes(tm2_orig), 0)
    clut_base = meta2["pos"] + meta2["hdr_sz"] + meta2["img_sz"]
    c0_raw = np.frombuffer(tm2_orig[clut_base : clut_base + 1024], dtype=np.uint8).reshape(256, 4).copy()
    c0 = csm1_swizzle_blocks(c0_raw)
    # Map CLUT #0 pale anime skin (median ~[235, 194, 160]) -> CJ warm brown skin matching ch00_00_9.tm2 face!
    # Preserves full dynamic range (bright highlights to shadowed creases on SH+0/HO+0/SH11!).
    c7 = c0.astype(np.float64).copy()
    lum0 = (0.299 * c0[:, 0] + 0.587 * c0[:, 1] + 0.114 * c0[:, 2]) / 210.0  # ~1.0 at mid-skin, ~1.12 highlight, ~0.75 shadow
    # Apply subtle gamma to preserve clean anatomical muscle contrast without getting muddy
    sh = np.clip(lum0, 0.35, 1.25) ** 1.15
    c7[:, 0] = np.clip(124.0 * sh, 0, 255)
    c7[:, 1] = np.clip(78.0 * sh, 0, 255)
    c7[:, 2] = np.clip(62.0 * sh, 0, 255)
    c7[:, 3] = c0[:, 3]  # preserve exact PS2 0..128 alpha!
    tm2_orig[clut_base + 7 * 1024 : clut_base + 8 * 1024] = csm1_swizzle_blocks(c7.astype(np.uint8)).tobytes()
    with open(f"{OUT}/ch00_00_2.tm2", "wb") as wf: wf.write(tm2_orig)
    tmz2 = lzs_compress(bytes(tm2_orig), "ch00_00_2.tm2")
    with open(f"{OUT}/ch00_00_2.tmz", "wb") as wf: wf.write(tmz2)
    print(f"Built & compressed tuned ch00_00_2.tm2 (CLUT #7 synced to CJ face!): raw={len(tm2_orig):,} B -> tmz={len(tmz2):,} B")

    # 5. Copy & LZS-compress ch00_00_9_cj.tm2!
    with open(f"{BIO}/ch00_00_9_cj.tm2", "rb") as f:
        raw9 = f.read()
    with open(f"{OUT}/ch00_00_9.tm2", "wb") as wf: wf.write(raw9)
    tmz9 = lzs_compress(raw9, "ch00_00_9.tm2")
    with open(f"{OUT}/ch00_00_9.tmz", "wb") as wf: wf.write(tmz9)
    print(f"Compressed ch00_00_9.tm2: raw={len(raw9):,} B -> tmz={len(tmz9):,} B")

    # 6. Patch ALL 6 FTXT text files across the game so EVERY HUD, clash banner, special move,
    #    roster, and Story Mode dialogue says "CJ" / "Carl Johnson" instead of "Tsubasa"!
    def enc_ftx_std(text):
        b = bytearray()
        for ch in text:
            if ch == " ": b.extend(struct.pack("<H", 0x0001))
            elif "A" <= ch <= "Z": b.extend(struct.pack("<H", 0x03C2 + ord(ch) - ord("A")))
            elif "a" <= ch <= "z": b.extend(struct.pack("<H", 0x03DC + ord(ch) - ord("a")))
            else: raise ValueError(f"Unsupported std char {ch!r}")
        return bytes(b)

    def enc_ftx_hud(text):
        # font_n.ftx & font_b.ftx glyph table ('A'=0x15, 'a'=0x30, ' '=0x01)
        b = bytearray()
        for ch in text:
            if ch == " ": b.extend(struct.pack("<H", 0x0001))
            elif "A" <= ch <= "Z": b.extend(struct.pack("<H", 0x0015 + ord(ch) - ord("A")))
            elif "a" <= ch <= "z": b.extend(struct.pack("<H", 0x0030 + ord(ch) - ord("a")))
            else: raise ValueError(f"Unsupported hud char {ch!r}")
        return bytes(b)

    def patch_ftx_file(src_path, out_ftx, out_ftz, inner_name, replacements_bytes):
        """Cleanly replaces substrings inside an FTXT file and updates the u16 offset table if string lengths shrink!"""
        raw = open(src_path, "rb").read()
        assert raw[:4] == b"FTXT"
        hdr_off = 0x30
        cnt, = struct.unpack_from("<I", raw, 12)
        tbl_end = hdr_off + cnt * 2
        # Verify offset table uses u16
        offs = list(struct.unpack_from(f"<{cnt}H", raw, hdr_off))
        # Find exact string pool start (first non-zero offset >= tbl_end)
        nz_offs = sorted(set(o for o in offs if o >= tbl_end))
        pool_start = nz_offs[0]
        # Map each unique string start offset -> string bytes up to next offset (including 0xFFFF terminator & any padding)
        old_to_new_off = {}
        new_pool = bytearray()
        total_reps = 0
        for idx_o, o in enumerate(nz_offs):
            end_o = nz_offs[idx_o + 1] if idx_o + 1 < len(nz_offs) else len(raw)
            seg = raw[o:end_o]
            new_seg = seg
            for pat, rep in replacements_bytes:
                if pat in new_seg:
                    # Only replace on 2-byte glyph boundaries!
                    out_s = bytearray()
                    p = 0
                    plen = len(pat)
                    while p < len(new_seg):
                        if p + plen <= len(new_seg) and new_seg[p : p + plen] == pat:
                            out_s.extend(rep)
                            total_reps += 1
                            p += plen
                        else:
                            out_s.extend(new_seg[p : p + 2])
                            p += 2
                    new_seg = bytes(out_s)
            old_to_new_off[o] = pool_start + len(new_pool)
            new_pool.extend(new_seg)

        new_offs = [old_to_new_off.get(o, o) for o in offs]
        assert max(new_offs) < 65536, f"FTXT u16 offset overflow in {inner_name}!"
        out_b = bytearray(raw[:hdr_off])
        for o in new_offs:
            out_b.extend(struct.pack("<H", o))
        if len(out_b) < pool_start:
            out_b.extend(raw[len(out_b) : pool_start])
        out_b.extend(new_pool)
        # Keep 2-byte alignment
        while len(out_b) % 2 != 0:
            out_b.append(0)
        with open(out_ftx, "wb") as wf: wf.write(out_b)
        ftz_b = lzs_compress(bytes(out_b), inner_name)
        # Pad .ftz to 16-byte multiple matching TeamBT4's vanilla boot.pac/demo_sys.pac/*.ftz!
        if len(ftz_b) % 16 != 0:
            ftz_b = ftz_b + b"\x00" * (16 - (len(ftz_b) % 16))
        with open(out_ftz, "wb") as wf: wf.write(ftz_b)
        print(f"Patched {inner_name:14s}: {total_reps:3d} replacements ({len(raw):,} -> {len(out_b):,} B, ftz={len(ftz_b):,} B)")

    hud_reps = [(enc_ftx_hud("Tsubasa"), enc_ftx_hud("CJ"))]
    std_reps = [
        (enc_ftx_std("Tsubasa Oozora"), enc_ftx_std("Carl Johnson")),
        (enc_ftx_std("Tsubasa Ozora"),  enc_ftx_std("Carl Johnson")),
        (enc_ftx_std("Tsubasa"),        enc_ftx_std("CJ")),
    ]
    for fn, reps in [
        ("font_n.ftx",     hud_reps),
        ("font_b.ftx",     hud_reps),
        ("name.ftx",       std_reps),
        ("field.ftx",      std_reps),
        ("st_demo.ftx",    std_reps),
        ("debug_menu.ftx", std_reps),
    ]:
        patch_ftx_file(f"{WORK}/decomp/{fn}", f"{OUT}/{fn}", f"{OUT}/{fn[:-4]}.ftz", fn, reps)


if __name__ == "__main__":
    with open(f"{BIO}/cj_fitted_export.json") as f:
        cj_exp = json.load(f)

    # 1. Build ch00_00.lcv + ch00_00.lcz
    ch00_b = inject_cj_into_modular_lcv(f"{WORK}/decomp/ch00_00.lcv", f"{OUT}/ch00_00.lcv", cj_exp, is_dm_player=False)
    ch00_lcz = lzs_compress(ch00_b, "ch00_00.lcv")
    with open(f"{OUT}/ch00_00.lcz", "wb") as wf: wf.write(ch00_lcz)
    print(f"  Compressed ch00_00.lcz: {len(ch00_lcz):,} B")

    # 2. Build dm_player.lcv + dm_player.lcz
    dm_b = inject_cj_into_modular_lcv(f"{WORK}/decomp_models/dm_player.lcv", f"{OUT}/dm_player.lcv", cj_exp, is_dm_player=True)
    dm_lcz = lzs_compress(dm_b, "dm_player.lcv")
    with open(f"{OUT}/dm_player.lcz", "wb") as wf: wf.write(dm_lcz)
    print(f"  Compressed dm_player.lcz: {len(dm_lcz):,} B")

    # 3. Build ed_tubasa.lcv + dm00_p.tm2
    build_ending_cj()

    # 4. Build metadata & textures
    build_metadata_and_textures()
    print("\nALL NATIVE PS2 CJ MODEL & TEXTURE ASSETS BUILT & VERIFIED!")
