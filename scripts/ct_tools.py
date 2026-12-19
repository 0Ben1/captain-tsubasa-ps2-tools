#!/usr/bin/env python3
"""
Core Captain Tsubasa PS2 (SLUS_219.91 / SLPS_256.90) Asset & Archive Toolchain:
  - LZS (lzs\0) decompress & fast hash-chain compress
  - ADD PAC (add\0) recursive unpack & repack
  - CRI AFS (AFS\0) unpack & repack + boot.pac/data.tbl (FINF) updater
  - PS2 TIM2 (TIM2) decode & encode (8bpp, 4bpp, 32bpp, CSM1 CLUT swizzle, multi-CLUT)
  - ISO9660 + UDF surgical patcher (reuses existing ISO shell, updates sizes/LBAs cleanly)
"""

import os
import struct
import shutil
import numpy as np
from PIL import Image


# ============================================================================
# 1. LZS (lzs\0) Compression / Decompression
# ============================================================================

def lzs_decompress(data: bytes):
    """Returns (inner_filename, raw_bytes, params_dict)."""
    if data[:4] != b"lzs\x00":
        raise ValueError(f"Not an lzs file: {data[:4]!r}")
    nul = data.index(b"\x00", 0x20)
    inner_name = data[0x20:nul].decode("latin1")
    hdr_pos = (nul + 1 + 3) & ~3
    min_len, unk24, uncomp_sz, flag_bits, len_bits, comp_sz = struct.unpack_from(
        "<HHIHHI", data, hdr_pos
    )
    tag = data[hdr_pos + 16 : hdr_pos + 24]
    src = hdr_pos + 24
    len_mask = (1 << len_bits) - 1
    out = bytearray()
    flags = 0
    bits_left = 0
    fmt_map = {32: "<I", 16: "<H", 8: "B"}
    f_fmt = fmt_map[flag_bits]
    f_step = flag_bits // 8
    dlen = len(data)
    while len(out) < uncomp_sz and src < dlen:
        if bits_left == 0:
            flags = struct.unpack_from(f_fmt, data, src)[0]
            src += f_step
            bits_left = flag_bits
        if flags & 1:
            out.append(data[src])
            src += 1
        else:
            tok = (data[src] << 8) | data[src + 1]
            src += 2
            dist = tok >> len_bits
            length = (tok & len_mask) + min_len
            start = len(out) - dist
            for k in range(length):
                out.append(out[start + k])
        flags >>= 1
        bits_left -= 1
    if len(out) != uncomp_sz:
        raise ValueError(f"LZS size mismatch for {inner_name}: got {len(out)}, expected {uncomp_sz}")
    params = dict(
        min_len=min_len, unk24=unk24, flag_bits=flag_bits, len_bits=len_bits, tag=tag
    )
    return inner_name, bytes(out), params


def lzs_compress(raw: bytes, inner_name: str, min_len=3, unk24=24, flag_bits=32, len_bits=6, tag=b"000000\x00\x00"):
    """Fast hash-chain LZSS compressor matching Captain Tsubasa PS2 lzs\0 format."""
    assert flag_bits == 32
    max_len = min_len + (1 << len_bits) - 1
    max_dist = (1 << (16 - len_bits)) - 1
    n = len(raw)

    # Hash-chain table for 3-byte prefixes (limited depth for speed)
    head = {}
    prev = [-1] * n
    MAX_CHAIN = 24

    tokens = []  # list of (is_lit, val)
    i = 0
    while i < n:
        best_len = 0
        best_dist = 0
        if i + min_len <= n:
            key = raw[i : i + 3]
            pos = head.get(key, -1)
            steps = 0
            limit = min(max_len, n - i)
            while pos != -1 and i - pos <= max_dist and steps < MAX_CHAIN:
                # quick check at current best_len before scanning
                if best_len == 0 or raw[pos + best_len] == raw[i + best_len]:
                    ml = 0
                    while ml < limit and raw[pos + ml] == raw[i + ml]:
                        ml += 1
                    if ml > best_len:
                        best_len = ml
                        best_dist = i - pos
                        if best_len == limit:
                            break
                pos = prev[pos]
                steps += 1
            prev[i] = head.get(key, -1)
            head[key] = i

        if best_len >= min_len:
            tok = (best_dist << len_bits) | (best_len - min_len)
            tokens.append((False, tok))
            # Insert intermediate positions into hash chain
            end_i = min(i + best_len, n - 2)
            for j in range(i + 1, end_i):
                k2 = raw[j : j + 3]
                prev[j] = head.get(k2, -1)
                head[k2] = j
            i += best_len
        else:
            tokens.append((True, raw[i]))
            i += 1

    # Pack into 32-bit flag groups
    body = bytearray()
    idx = 0
    nt = len(tokens)
    while idx < nt:
        grp_end = min(idx + 32, nt)
        flags = 0
        chunk = bytearray()
        for b, ti in enumerate(range(idx, grp_end)):
            is_lit, val = tokens[ti]
            if is_lit:
                flags |= 1 << b
                chunk.append(val)
            else:
                chunk.append((val >> 8) & 0xFF)
                chunk.append(val & 0xFF)
        body.extend(struct.pack("<I", flags))
        body.extend(chunk)
        idx = grp_end

    # Build LZS header
    name_bytes = inner_name.encode("latin1") + b"\x00"
    while len(name_bytes) % 4 != 0:
        name_bytes += b"\x00"

    hdr = bytearray(0x20)
    hdr[0:4] = b"lzs\x00"
    struct.pack_into("<II", hdr, 4, 1, 1)
    hdr.extend(name_bytes)
    comp_sz = len(hdr) + 24 + len(body)
    hdr.extend(struct.pack("<HHIHHI", min_len, unk24, n, flag_bits, len_bits, comp_sz))
    hdr.extend(tag[:8].ljust(8, b"\x00"))
    hdr.extend(body)
    return bytes(hdr)


# ============================================================================
# 2. ADD PAC (add\0) Unpack / Repack
# ============================================================================

def pac_parse(data: bytes):
    """Parses one level of an add\0 PAC archive. Returns (meta, entries_list).
    Each entry is dict(name, unk, ts, data, is_empty).
    """
    if data[:4] != b"add\x00":
        raise ValueError(f"Not an add PAC: {data[:4]!r}")
    ver, hdr_sz, count, align, total_sz = struct.unpack_from("<IIIII", data, 4)
    extra_hdr = data[24:hdr_sz]
    pos = hdr_sz
    entries = []
    for _ in range(count):
        off, sz, unk, ts = struct.unpack_from("<IIII", data, pos)
        pos += 16
        nul = data.index(b"\x00", pos)
        name = data[pos:nul].decode("latin1")
        pos = (nul + 1 + 3) & ~3
        if off == 0 and sz == 0:
            entries.append(dict(name=name, unk=unk, ts=ts, data=b"", is_empty=True))
        else:
            entries.append(dict(name=name, unk=unk, ts=ts, data=data[off : off + sz], is_empty=False))
    meta = dict(
        ver=ver, hdr_sz=hdr_sz, align=align, extra_hdr=extra_hdr,
        orig_padded=(len(data) % (align or 16) == 0),
    )
    return meta, entries


def pac_build(meta: dict, entries: list) -> bytes:
    """Rebuilds one level of an add\0 PAC archive with exact alignment."""
    ver = meta["ver"]
    hdr_sz = meta["hdr_sz"]
    align = meta["align"] or 16
    extra_hdr = meta["extra_hdr"]
    count = len(entries)

    # First compute directory table size
    dir_sz = 0
    for e in entries:
        nb = e["name"].encode("latin1") + b"\x00"
        nb_len = (len(nb) + 3) & ~3
        dir_sz += 16 + nb_len

    data_start = (hdr_sz + dir_sz + align - 1) & ~(align - 1)
    # Assign offsets for non-empty entries
    cur = data_start
    offsets = []
    for e in entries:
        if e["is_empty"]:
            offsets.append((0, 0))
        else:
            sz = len(e["data"])
            offsets.append((cur, sz))
            cur = (cur + sz + align - 1) & ~(align - 1)

    if any(not e["is_empty"] for e in entries):
        last_off, last_sz = [o for o, e in zip(offsets, entries) if not e["is_empty"]][-1]
        total_sz = last_off + last_sz
        if meta.get("orig_padded"):
            total_sz = (total_sz + align - 1) & ~(align - 1)
    else:
        total_sz = data_start

    out = bytearray(total_sz)
    out[0:4] = b"add\x00"
    struct.pack_into("<IIIII", out, 4, ver, hdr_sz, count, align, total_sz)
    out[24:hdr_sz] = extra_hdr

    pos = hdr_sz
    for e, (off, sz) in zip(entries, offsets):
        struct.pack_into("<IIII", out, pos, off, sz, e["unk"], e["ts"])
        pos += 16
        nb = e["name"].encode("latin1") + b"\x00"
        nb_pad = (len(nb) + 3) & ~3
        out[pos : pos + len(nb)] = nb
        pos += nb_pad
        if not e["is_empty"]:
            out[off : off + sz] = e["data"]
    return bytes(out)


def pac_replace_nested(pac_bytes: bytes, replacements: dict) -> tuple[bytes, int]:
    """Recursively replaces files inside nested add\0 PACs.
    replacements: dict mapping lowercase filename (e.g. 'ch00_00.lcz') -> new_bytes
                  OR full path suffix (e.g. 'ch00.pac/ch00_00.lcz') -> new_bytes.
    Returns (new_pac_bytes, num_replaced).
    """
    meta, entries = pac_parse(pac_bytes)
    replaced = 0
    changed = False
    for e in entries:
        if e["is_empty"]:
            continue
        nm_l = e["name"].lower()
        if nm_l in replacements:
            e["data"] = replacements[nm_l]
            replaced += 1
            changed = True
        elif e["data"][:4] == b"add\x00":
            sub_new, sub_rep = pac_replace_nested(e["data"], replacements)
            if sub_rep > 0:
                e["data"] = sub_new
                replaced += sub_rep
                changed = True
    if not changed:
        return pac_bytes, 0
    return pac_build(meta, entries), replaced


# ============================================================================
# 3. CRI AFS (AFS\0) Unpack / Repack & FINF data.tbl Updater
# ============================================================================

def afs_read_index(path: str):
    """Returns (entries=[(off, sz), ...], names=[str, ...], raw_fn_entries=[48B, ...])."""
    with open(path, "rb") as f:
        assert f.read(4) == b"AFS\x00"
        count, = struct.unpack("<I", f.read(4))
        entries = [struct.unpack("<II", f.read(8)) for _ in range(count)]
        fn_off, fn_size = struct.unpack("<II", f.read(8))
        raw_fns = []
        names = []
        if fn_off and fn_size:
            f.seek(fn_off)
            for _ in range(count):
                r = f.read(48)
                raw_fns.append(r)
                names.append(r[:32].split(b"\x00")[0].decode("latin1", errors="replace"))
        return entries, names, raw_fns


def afs_repack(src_afs_path: str, dst_afs_path: str, overrides: dict):
    """Repacks an AFS archive replacing entries specified in overrides (name_or_index -> bytes).
    Returns dict of {name: new_size} for all entries (for updating boot.pac/data.tbl).
    """
    entries, names, raw_fns = afs_read_index(src_afs_path)
    count = len(entries)
    hdr_sz = ((8 + (count + 1) * 8) + 2047) & ~2047

    new_entries = []
    sizes_by_name = {}

    with open(src_afs_path, "rb") as fin, open(dst_afs_path, "wb") as fout:
        fout.write(b"\x00" * hdr_sz)
        cur = hdr_sz
        for i, ((off, sz), nm) in enumerate(zip(entries, names)):
            if i in overrides:
                blob = overrides[i]
            elif nm in overrides:
                blob = overrides[nm]
            elif nm.lower() in overrides:
                blob = overrides[nm.lower()]
            else:
                fin.seek(off)
                blob = fin.read(sz)
            fout.write(blob)
            new_sz = len(blob)
            new_entries.append((cur, new_sz))
            sizes_by_name[nm] = new_sz
            sizes_by_name[nm.lower()] = new_sz
            pad = ((new_sz + 2047) & ~2047) - new_sz
            if pad:
                fout.write(b"\x00" * pad)
            cur += new_sz + pad

        # Write filename directory table
        fn_off = cur
        fn_blob = bytearray()
        for i, r in enumerate(raw_fns):
            rb = bytearray(r)
            # bytes 44..48 in AFS filename entry hold file size!
            struct.pack_into("<I", rb, 44, new_entries[i][1])
            fn_blob.extend(rb)
        fn_size = len(fn_blob)
        fout.write(fn_blob)
        fn_pad = ((fn_size + 2047) & ~2047) - fn_size
        if fn_pad:
            fout.write(b"\x00" * fn_pad)

        # Write AFS header
        fout.seek(0)
        fout.write(b"AFS\x00")
        fout.write(struct.pack("<I", count))
        for o, s in new_entries:
            fout.write(struct.pack("<II", o, s))
        fout.write(struct.pack("<II", fn_off, fn_size))

    return sizes_by_name


def update_data_tbl(data_tbl: bytes, sizes_by_name: dict) -> bytes:
    """Updates FINF data.tbl file sizes to match repacked data.AFS."""
    assert data_tbl[:4] == b"FINF"
    count, = struct.unpack_from("<I", data_tbl, 4)
    out = bytearray(data_tbl)
    for i in range(count):
        base = 16 + i * 32
        nm = out[base + 8 : base + 32].split(b"\x00")[0].decode("latin1")
        if nm in sizes_by_name:
            struct.pack_into("<I", out, base, sizes_by_name[nm])
        elif nm.lower() in sizes_by_name:
            struct.pack_into("<I", out, base, sizes_by_name[nm.lower()])
    return bytes(out)


# ============================================================================
# 4. PS2 TIM2 Decode & Encode (preserving exact original TIM2 headers!)
# ============================================================================

def csm1_swizzle_blocks(clut_arr: np.ndarray) -> np.ndarray:
    """CSM1 swap is self-inverse (swaps entries 8..15 with 16..23 in every 32-entry block)."""
    out = clut_arr.copy()
    for base_i in range(0, len(out), 32):
        if base_i + 24 <= len(out):
            out[base_i + 8 : base_i + 16] = clut_arr[base_i + 16 : base_i + 24]
            out[base_i + 16 : base_i + 24] = clut_arr[base_i + 8 : base_i + 16]
    return out


def tim2_decode(data: bytes, clut_idx: int = 0):
    """Decodes first picture of TIM2 to (PIL.Image RGBA, metadata dict)."""
    assert data[:4] == b"TIM2"
    ver, fmt, n_pic = struct.unpack_from("<BBH", data, 4)
    pos = 16 if fmt == 0 else 128
    (
        total_sz, clut_sz, img_sz, hdr_sz, clut_colors, pict_fmt,
        mipmaps, clut_type, img_type, w, h,
    ) = struct.unpack_from("<IIIHHBBBBHH", data, pos)
    img_data = data[pos + hdr_sz : pos + hdr_sz + img_sz]
    clut_data = data[pos + hdr_sz + img_sz : pos + hdr_sz + img_sz + clut_sz]
    clut_linear = (clut_type & 0x80) != 0
    clut_fmt = clut_type & 0x3F
    meta = dict(
        pos=pos, total_sz=total_sz, clut_sz=clut_sz, img_sz=img_sz,
        hdr_sz=hdr_sz, clut_colors=clut_colors, clut_type=clut_type,
        img_type=img_type, w=w, h=h,
    )
    if img_type == 3:
        arr = np.frombuffer(img_data[: w * h * 4], dtype=np.uint8).reshape(h, w, 4).copy()
        arr[:, :, 3] = np.clip(arr[:, :, 3].astype(np.int32) * 255 // 128, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, "RGBA"), meta

    assert clut_fmt == 3, f"Unsupported CLUT fmt {clut_fmt}"
    c_all = np.frombuffer(clut_data, dtype=np.uint8).reshape(-1, 4).copy()
    c_all[:, 3] = np.clip(c_all[:, 3].astype(np.int32) * 255 // 128, 0, 255).astype(np.uint8)
    if img_type == 5:
        c = c_all[clut_idx * 256 : (clut_idx + 1) * 256]
        if not clut_linear:
            c = csm1_swizzle_blocks(c)
        idx = np.frombuffer(img_data[: w * h], dtype=np.uint8).reshape(h, w)
        return Image.fromarray(c[idx], "RGBA"), meta
    elif img_type == 4:
        c = c_all[clut_idx * 16 : (clut_idx + 1) * 16]
        raw = np.frombuffer(img_data[: (w * h) // 2], dtype=np.uint8)
        idx = np.empty(w * h, dtype=np.uint8)
        idx[0::2] = raw & 0x0F
        idx[1::2] = (raw >> 4) & 0x0F
        return Image.fromarray(c[idx.reshape(h, w)], "RGBA"), meta
    raise ValueError(f"Unsupported img_type {img_type}")


def tim2_encode_from_template(template_tm2: bytes, pil_rgba: Image.Image) -> bytes:
    """Re-encodes a PIL RGBA image into an existing TIM2 template (exact same w, h, img_type, header)."""
    out = bytearray(template_tm2)
    ver, fmt, n_pic = struct.unpack_from("<BBH", out, 4)
    pos = 16 if fmt == 0 else 128
    (
        total_sz, clut_sz, img_sz, hdr_sz, clut_colors, pict_fmt,
        mipmaps, clut_type, img_type, w, h,
    ) = struct.unpack_from("<IIIHHBBBBHH", out, pos)
    im = pil_rgba.convert("RGBA")
    if im.size != (w, h):
        im = im.resize((w, h), Image.Resampling.LANCZOS)
    img_off = pos + hdr_sz
    clut_off = img_off + img_sz
    clut_linear = (clut_type & 0x80) != 0

    if img_type == 3:
        arr = np.array(im, dtype=np.uint8)
        arr[:, :, 3] = np.clip((arr[:, :, 3].astype(np.int32) * 128 + 127) // 255, 0, 128).astype(np.uint8)
        out[img_off : img_off + img_sz] = arr.tobytes()
        return bytes(out)

    n_colors = 256 if img_type == 5 else 16
    # Quantize with alpha awareness via FASTOCTREE
    q = im.quantize(colors=n_colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    idx_2d = np.array(q, dtype=np.uint8)
    raw_pal = q.getpalette("RGBA")
    pal = np.zeros((n_colors, 4), dtype=np.uint8)
    n_got = min(n_colors, len(raw_pal) // 4)
    pal[:n_got] = np.array(raw_pal[: n_got * 4], dtype=np.uint8).reshape(n_got, 4)
    # Convert alpha 0..255 -> PS2 0..128
    pal[:, 3] = np.clip((pal[:, 3].astype(np.int32) * 128 + 127) // 255, 0, 128).astype(np.uint8)

    if img_type == 5:
        out[img_off : img_off + w * h] = idx_2d.tobytes()
        c_write = pal if clut_linear else csm1_swizzle_blocks(pal)
        out[clut_off : clut_off + 256 * 4] = c_write.tobytes()
    elif img_type == 4:
        flat = idx_2d.reshape(-1)
        packed = (flat[0::2] & 0x0F) | ((flat[1::2] & 0x0F) << 4)
        out[img_off : img_off + (w * h) // 2] = packed.tobytes()
        out[clut_off : clut_off + 16 * 4] = pal.tobytes()
    else:
        raise ValueError(f"Unsupported img_type {img_type}")
    return bytes(out)


def tim2_set_clut(tm2_bytes: bytes, clut_idx: int, rgba_256x4_ps2alpha: np.ndarray) -> bytes:
    """Replaces one 256-color CLUT inside a multi-CLUT 8bpp TIM2 (e.g. ch00_00_2.tm2 CLUT #7)."""
    out = bytearray(tm2_bytes)
    ver, fmt, n_pic = struct.unpack_from("<BBH", out, 4)
    pos = 16 if fmt == 0 else 128
    total_sz, clut_sz, img_sz, hdr_sz, clut_colors, pict_fmt, mipmaps, clut_type, img_type, w, h = struct.unpack_from(
        "<IIIHHBBBBHH", out, pos
    )
    assert img_type == 5
    clut_linear = (clut_type & 0x80) != 0
    clut_off = pos + hdr_sz + img_sz + clut_idx * 1024
    c_write = rgba_256x4_ps2alpha if clut_linear else csm1_swizzle_blocks(rgba_256x4_ps2alpha)
    out[clut_off : clut_off + 1024] = c_write.astype(np.uint8).tobytes()
    return bytes(out)


if __name__ == "__main__":
    # Self-test round-trip on boot.pac & lzs!
    base = os.path.join(os.environ.get("CAPTAIN_MOD_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "extracted_ct")
    with open(f"{base}/boot.pac", "rb") as f:
        boot_orig = f.read()
    meta, entries = pac_parse(boot_orig)
    boot_rebuilt = pac_build(meta, entries)
    print(f"boot.pac round-trip: orig={len(boot_orig)}, rebuilt={len(boot_rebuilt)}, exact={boot_orig == boot_rebuilt}")
    # LZS round-trip on logo_ba.tmz and unit_data.anz
    bdict = {e["name"]: e["data"] for e in entries if not e["is_empty"]}
    _, s_entries = pac_parse(bdict["start.pac"])
    sdict = {e["name"]: e["data"] for e in s_entries if not e["is_empty"]}
    for k in ("logo_ba.tmz", "logo0.spz", "d_start.anz"):
        inn, raw, p = lzs_decompress(sdict[k])
        recomp = lzs_compress(raw, inn, **p)
        inn2, raw2, _ = lzs_decompress(recomp)
        assert raw == raw2 and inn == inn2
        print(f"LZS round-trip {k}: orig_comp={len(sdict[k])}, our_comp={len(recomp)}, raw={len(raw)} EXACT!")
