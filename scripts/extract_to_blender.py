#!/usr/bin/env python3
"""
Decodes GTA SA PS2 TXD textures + RenderWare DFF meshes from work/gta_cj/ (extracted from GTA-San-USA.iso)
AND parses Captain Tsubasa ch00_00.lcv + ed_tubasa.lcv meshes/skeleton into clean intermediate JSON/OBJ/NPZ
files ready to import into live Blender!
"""

import os
import json
import struct
import numpy as np
from PIL import Image

WORK = os.environ.get("CAPTAIN_MOD_WORK", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
GTA_DIR = os.path.join(WORK, "gta_cj")
GTA_TEX_OUT = os.path.join(GTA_DIR, "decoded_png")
MESH_OUT = os.path.join(WORK, "blender_io")
os.makedirs(GTA_TEX_OUT, exist_ok=True)
os.makedirs(MESH_OUT, exist_ok=True)


# ============================================================================
# 1. GTA SA PS2 TXD Decoder (RenderWare 3.6 PS2 Native Texture)
# ============================================================================

def rw_chunks(data, off, end):
    res = []
    pos = off
    while pos + 12 <= end:
        ct, cs, cv = struct.unpack_from("<III", data, pos)
        if pos + 12 + cs > end:
            break
        res.append((ct, pos + 12, pos + 12 + cs))
        pos += 12 + cs
    return res


def unswizzle8(src_1d, w, h):
    dst = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            block_loc = (y & ~0xF) * w + (x & ~0xF) * 2
            swap_sel = (((y + 2) >> 2) & 0x1) * 4
            pos_y = (((y & ~3) >> 1) + (y & 1)) & 0x7
            col_loc = pos_y * w * 2 + ((x + swap_sel) & 0x7) * 4
            byte_num = ((y >> 1) & 1) + ((x >> 2) & 2)
            dst[y, x] = src_1d[block_loc + col_loc + byte_num]
    return dst


def unswizzle4(src_bytes, w, h):
    # PS2 4bpp swizzle -> unpack via 8bpp-equivalent or direct formula
    # Standard GTA SA PS2 4bpp unswizzle (128x128/64x64):
    dst = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            page_x = x & (~0x7F)
            page_y = y & (~0x7F)
            pages_horz = (w + 127) // 128
            pages_vert = (h + 127) // 128
            page_number = (page_y // 128) * pages_horz + (page_x // 128)
            page32y = (page_number // pages_vert) * 32
            page32x = (page_number % pages_vert) * 64
            page_loc = page32y * w * 2 + page32x * 4
            loc_x = x & 0x7F
            loc_y = y & 0x7F
            # Fallback: let's check if GH-port already decoded exact same GTA-San-USA.iso TXDs or decode cleanly!
            dst[y, x] = 0
    return dst


def decode_gta_ps2_txd(txd_path):
    """Decodes PS2 RenderWare TXD textures into PNGs."""
    with open(txd_path, "rb") as f:
        data = f.read()
    txd_name = os.path.splitext(os.path.basename(txd_path))[0]
    dict_chunks = [c for c in rw_chunks(data, 0, len(data)) if c[0] == 0x16]
    if not dict_chunks:
        return []
    dc = dict_chunks[0]
    out_files = []
    for ct, s, e in rw_chunks(data, dc[1], dc[2]):
        if ct != 0x15:
            continue
        subs = rw_chunks(data, s, e)
        # sub[0] = Struct (platform=0x00325350 'PS2\0'), sub[1] = String (name), sub[2] = String (mask), sub[3] = Struct (raster)
        strs = [data[cs:ce].split(b"\x00")[0].decode("latin1", errors="replace") for (cct, cs, ce) in subs if cct == 0x02]
        name = strs[0] if strs else "tex"
        structs = [(cs, ce) for (cct, cs, ce) in subs if cct == 0x01]
        if len(structs) < 2:
            continue
        rs, re = structs[1]
        # Inside raster struct: nested rw_chunks -> Struct (header), Struct (pixels + clut)
        rsubs = rw_chunks(data, rs, re)
        if len(rsubs) < 2:
            continue
        hs, he = rsubs[0][1], rsubs[0][2]
        w, h, depth, rfmt = struct.unpack_from("<IIII", data, hs)
        ps, pe = rsubs[1][1], rsubs[1][2]
        # PS2 RW raster payload: starts with 80-byte (0x50) GS DMA header before pixel data!
        # Let's check exact offset by looking for image size
        payload = data[ps:pe]
        # Standard PS2 RW3.6 GTA SA TXD: 0x50 header (if swizzled/tiled) then pixels, then 0x50 header then CLUT!
        if depth == 8:
            img_sz = w * h
            # Check if payload has 0x50 header
            if len(payload) >= 0x50 + img_sz + 0x50 + 1024:
                pix_raw = np.frombuffer(payload[0x50 : 0x50 + img_sz], dtype=np.uint8)
                clut_off = 0x50 + img_sz + 0x50
                clut_raw = np.frombuffer(payload[clut_off : clut_off + 1024], dtype=np.uint8).reshape(256, 4).copy()
            elif len(payload) >= img_sz + 1024:
                pix_raw = np.frombuffer(payload[:img_sz], dtype=np.uint8)
                clut_raw = np.frombuffer(payload[img_sz : img_sz + 1024], dtype=np.uint8).reshape(256, 4).copy()
            else:
                print(f"  [SKIP 8bpp] {txd_name}/{name}: w={w} h={h} payload={len(payload)}")
                continue
            # Unswizzle CLUT (CSM1)
            clut = clut_raw.copy()
            for bi in range(0, 256, 32):
                clut[bi + 8 : bi + 16] = clut_raw[bi + 16 : bi + 24]
                clut[bi + 16 : bi + 24] = clut_raw[bi + 8 : bi + 16]
            clut[:, 3] = np.clip(clut[:, 3].astype(np.int32) * 255 // 128, 0, 255).astype(np.uint8)
            swizzled = (rfmt & 0x20000) != 0 or (len(payload) >= 0x50 + img_sz + 0x50 + 1024)
            # Check swizzle flag at hs+40 or try unswizzle8 when w>=16 and h>=16
            if swizzled and w >= 16 and h >= 16:
                idx = unswizzle8(pix_raw, w, h)
            else:
                idx = pix_raw.reshape(h, w)
            im = Image.fromarray(clut[idx], "RGBA")
            out_p = os.path.join(GTA_TEX_OUT, f"{txd_name}_{name}.png")
            im.save(out_p)
            out_files.append((out_p, w, h, depth))
        else:
            print(f"  [INFO] {txd_name}/{name}: w={w} h={h} depth={depth} rfmt=0x{rfmt:X} payload={len(payload)}")
    return out_files


# ============================================================================
# 2. GTA SA CJ Body DFF Parser (Standard RW 3.6 + Skin PLG 0x0116 + HAnim)
# ============================================================================

def parse_gta_dff(path):
    with open(path, "rb") as f:
        data = f.read()
    clump = [c for c in rw_chunks(data, 0, len(data)) if c[0] == 0x10][0]
    glist = [c for c in rw_chunks(data, clump[1], clump[2]) if c[0] == 0x1A][0]
    geom = [c for c in rw_chunks(data, glist[1], glist[2]) if c[0] == 0x0F][0]
    gsubs = rw_chunks(data, geom[1], geom[2])
    gs = [c for c in gsubs if c[0] == 0x01][0]
    off = gs[1]
    flags, ntri, nvert, nmorph = struct.unpack_from("<IIII", data, off)
    off += 16
    if flags & 0x08:
        off += nvert * 4
    num_uvs = (flags >> 16) & 0xFF
    if num_uvs == 0 and (flags & 0x04):
        num_uvs = 1
    if num_uvs == 0 and (flags & 0x80):
        num_uvs = 2
    uvs = []
    for u in range(num_uvs):
        uv_set = [struct.unpack_from("<ff", data, off + i * 8) for i in range(nvert)]
        if u == 0:
            uvs = uv_set
        off += nvert * 8
    tris = []
    for i in range(ntri):
        v2, v1, mat, v3 = struct.unpack_from("<HHHH", data, off + i * 8)
        tris.append((v1, v2, v3, mat))
    off += ntri * 8
    off += 16  # bounding sphere
    has_v, has_n = struct.unpack_from("<II", data, off)
    off += 8
    verts = [struct.unpack_from("<fff", data, off + i * 12) for i in range(nvert)]
    off += nvert * 12
    norms = [struct.unpack_from("<fff", data, off + i * 12) for i in range(nvert)] if has_n else [(0.0, 0.0, 1.0)] * nvert

    # Material texture names
    mat_list = [c for c in gsubs if c[0] == 0x08]
    mat_names = []
    if mat_list:
        for ct, ms, me in rw_chunks(data, mat_list[0][1], mat_list[0][2]):
            if ct == 0x07:
                tname = ""
                for mct, mms, mme in rw_chunks(data, ms, me):
                    if mct == 0x06:
                        strs = [data[cs:ce].split(b"\x00")[0].decode("latin1", errors="replace")
                                for (sct, cs, ce) in rw_chunks(data, mms, mme) if sct == 0x02]
                        if strs:
                            tname = strs[0]
                mat_names.append(tname)

    # Skin PLG (0x0116)
    gext = [c for c in gsubs if c[0] == 0x03][0]
    skin = [c for c in rw_chunks(data, gext[1], gext[2]) if c[0] == 0x0116][0]
    nbones, nused, maxw, _ = struct.unpack_from("<BBBB", data, skin[1])
    soff = skin[1] + 4 + nused
    bidx = [struct.unpack_from("<4B", data, soff + i * 4) for i in range(nvert)]
    soff += nvert * 4
    bwei = [struct.unpack_from("<4f", data, soff + i * 16) for i in range(nvert)]
    soff += nvert * 16
    inv_mats = []
    for b in range(nbones):
        m = np.array(struct.unpack_from("<16f", data, soff + b * 64), dtype=np.float64).reshape(4, 4)
        m[:, 3] = [0.0, 0.0, 0.0, 1.0]
        inv_mats.append(m.tolist())

    return dict(
        verts=verts, norms=norms, uvs=uvs, tris=tris,
        mat_names=mat_names, bidx=bidx, bwei=bwei, inv_mats=inv_mats,
    )


# ============================================================================
# 3. Captain Tsubasa LWCV0100 Mesh + Skeleton + Skin Weight Extractor
# ============================================================================

def extract_lcv_meshes(lcv_path, wanted_tags=None):
    """Extracts bones and triangulated meshes (with bone weights & UVs & textures) from LWCV0100."""
    with open(lcv_path, "rb") as f:
        d = f.read()
    rtdt2 = 0x30 + struct.unpack_from("<I", d, 0x30 + 12)[0]
    u0, n_bones, n_tex, u1, u2 = struct.unpack_from("<HHHBB", d, rtdt2 + 0x20)
    boffs = struct.unpack_from(f"<{n_bones}I", d, rtdt2 + 0x28)

    bones = []
    meshes = []

    for bi, bo in enumerate(boffs):
        bpos = rtdt2 + bo
        bparts = [s.decode("latin1") for s in d[bpos + 4 : bpos + 30].split(b"\x00") if s]
        bflag = struct.unpack_from("<H", d, bpos + 30)[0]
        px, py, pz, pw = struct.unpack_from("<4f", d, bpos + 32)
        n_ly, b_id, p_id, f2 = struct.unpack_from("<HHHH", d, bpos + 48)
        boneA = b_id & 0xFF
        boneB = (b_id >> 8) & 0xFF
        bones.append(dict(bi=bi, parts=bparts, pos=[px, py, pz], boneA=boneA, boneB=boneB, f2=f2, bflag=bflag))
        ly_offs = struct.unpack_from(f"<{n_ly}i", d, bpos + 56)

        for lo in ly_offs:
            lpos = bpos + lo
            n_sf = struct.unpack_from("<H", d, lpos + 4)[0]
            tag = d[lpos + 12 : lpos + 16].decode("latin1", errors="replace").strip("\x00")
            if wanted_tags is not None and tag not in wanted_tags:
                continue
            sf_offs = struct.unpack_from(f"<{n_sf}i", d, lpos + 36)
            for sfi, so in enumerate(sf_offs):
                spos = lpos + so
                tx_rel = struct.unpack_from("<i", d, spos + 12)[0]
                tx_pos = spos + tx_rel
                tx_name = d[tx_pos + 4 : tx_pos + 28].split(b"\x00")[0].decode("latin1", errors="replace")
                o1, o2 = struct.unpack_from("<ii", d, spos + 16)
                dpos = spos + o2
                tot, hsz = struct.unpack_from("<II", d, dpos + 4)
                pos = dpos + hsz
                end = dpos + tot

                all_v = []
                all_n = []
                all_uv = []
                all_w = []  # (boneA, wA, boneB, wB)
                all_tris = []

                while pos + 16 <= end:
                    qwc, pad, tb = struct.unpack_from("<HBB", d, pos)
                    tid = (tb >> 4) & 7
                    buf = d[pos + 8 : pos + 16 + qwc * 16]
                    vp = 0
                    cur_v, cur_n, cur_uv, cur_adc, cur_wt = [], [], [], [], []
                    while vp + 4 <= len(buf):
                        w = struct.unpack_from("<I", buf, vp)[0]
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
                            chunk = buf[vp : vp + raw_sz]
                            vp += raw_sz
                            if cmd == 0x78:
                                cur_v = [struct.unpack_from("<fff", chunk, i * 12) for i in range(n_el)]
                            elif cmd == 0x79:
                                cur_n = [tuple(c / 32767.0 for c in struct.unpack_from("<hhh", chunk, i * 6)) for i in range(n_el)]
                            elif cmd == 0x75:
                                cur_uv = [(struct.unpack_from("<hh", chunk, i * 4)[0] / 32768.0,
                                           struct.unpack_from("<hh", chunk, i * 4)[1] / 32768.0) for i in range(n_el)]
                            elif cmd == 0x71:
                                cur_adc = [struct.unpack_from("<H", chunk, i * 2)[0] for i in range(n_el)]
                            elif cmd == 0x6D:
                                cur_wt = [struct.unpack_from("<hhhh", chunk, i * 8) for i in range(n_el)]
                        elif cmd == 0x17 and cur_v:
                            base_idx = len(all_v)
                            nv = len(cur_v)
                            for i in range(nv):
                                all_v.append(cur_v[i])
                                all_n.append(cur_n[i] if i < len(cur_n) else (0.0, 0.0, 1.0))
                                all_uv.append(cur_uv[i] if i < len(cur_uv) else (0.0, 0.0))
                                if f2 == 2 and i < len(cur_wt):
                                    s0, w0, s1, w1 = cur_wt[i]
                                    # slot 0 = boneA, slot 17 = boneB
                                    wA = (w0 if s0 == 0 else w1) / 32767.0
                                    wB = (w1 if s1 == 17 else (w0 if s0 == 17 else 0)) / 32767.0
                                    all_w.append((boneA, wA, boneB, wB))
                                else:
                                    all_w.append((boneA, 1.0, 0, 0.0))
                            # Decode triangle strip respecting ADC bit 0x8000 (32771 = no draw, 3 = draw)
                            # Verify winding against stored PS2 vertex normals (eliminates any strip-parity flips!)
                            for i in range(nv):
                                adc = cur_adc[i] if i < len(cur_adc) else 3
                                if adc & 0x8000:
                                    continue
                                if i >= 2:
                                    v0, v1, v2 = base_idx + i - 2, base_idx + i - 1, base_idx + i
                                    p0, p1, p2 = all_v[v0], all_v[v1], all_v[v2]
                                    if p0 == p1 or p1 == p2 or p0 == p2:
                                        continue
                                    e1 = (p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2])
                                    e2 = (p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2])
                                    fn = (e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0])
                                    n0, n1, n2 = all_n[v0], all_n[v1], all_n[v2]
                                    an = (n0[0]+n1[0]+n2[0], n0[1]+n1[1]+n2[1], n0[2]+n1[2]+n2[2])
                                    dot = fn[0]*an[0] + fn[1]*an[1] + fn[2]*an[2]
                                    if dot >= 0.0:
                                        all_tris.append((v0, v1, v2))
                                    else:
                                        all_tris.append((v1, v0, v2))
                            cur_v, cur_n, cur_uv, cur_adc, cur_wt = [], [], [], [], []
                    pos += 16 + qwc * 16
                    if tid in (6, 7):
                        break

                if all_v and all_tris:
                    meshes.append(dict(
                        tag=tag, bi=bi, bparts=bparts, boneA=boneA, boneB=boneB, f2=f2,
                        tx=tx_name, verts=all_v, norms=all_n, uvs=all_uv, weights=all_w, tris=all_tris,
                    ))
    return dict(bones=bones, meshes=meshes)


if __name__ == "__main__":
    print("=== 1. Decoding GTA SA CJ TXDs ===")
    for fn in sorted(os.listdir(GTA_DIR)):
        if fn.endswith(".txd"):
            res = decode_gta_ps2_txd(os.path.join(GTA_DIR, fn))
            for r in res:
                print("  Decoded:", r)

    print("\n=== 2. Parsing GTA SA CJ Body DFFs ===")
    cj_parts = {}
    for fn in ("head.dff", "torso.dff", "legs.dff", "hands.dff", "feet.dff", "vest.dff", "jeans.dff", "sneaker.dff"):
        p = os.path.join(GTA_DIR, fn)
        d = parse_gta_dff(p)
        v = np.array(d["verts"])
        print(f"  {fn:12s}: {len(v):4d} v, {len(d['tris']):4d} tri, x=[{v[:,0].min():+.3f},{v[:,0].max():+.3f}] y=[{v[:,1].min():+.3f},{v[:,1].max():+.3f}] z=[{v[:,2].min():+.3f},{v[:,2].max():+.3f}] mats={d['mat_names']}")
        cj_parts[fn[:-4]] = d
    with open(os.path.join(MESH_OUT, "cj_gta_parts.json"), "w") as wf:
        json.dump(cj_parts, wf)

    print("\n=== 3. Extracting Tsubasa ch00_00.lcv (Tsubasa tags) & ed_tubasa.lcv ===")
    tsub_tags = {"YH_0", "SH_0", "HO_0", "HC_0", "SH00", "HH00", "EH00", "MH00", "NO10", "YL_0", "SL_0", "HL00"}
    ch00_data = extract_lcv_meshes(os.path.join(WORK, "decomp/ch00_00.lcv"), tsub_tags)
    print(f"  ch00_00.lcv extracted: {len(ch00_data['bones'])} bones, {len(ch00_data['meshes'])} meshes")
    with open(os.path.join(MESH_OUT, "tsubasa_ch00.json"), "w") as wf:
        json.dump(ch00_data, wf)

    ed_data = extract_lcv_meshes(os.path.join(WORK, "decomp_models/ed_tubasa.lcv"), None)
    print(f"  ed_tubasa.lcv extracted: {len(ed_data['bones'])} bones, {len(ed_data['meshes'])} meshes")
    with open(os.path.join(MESH_OUT, "tsubasa_ending.json"), "w") as wf:
        json.dump(ed_data, wf)
    print("DONE!")
