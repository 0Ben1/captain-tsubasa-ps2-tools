#!/usr/bin/env python3
"""
Extracts /PS3DBG/LOG.TXT telemetry logs from a PS3 Virtual PS2 Memory Card (.VM2,
8,650,752 B = 16,384 pages x 528 B with 16-byte ECC) or PCSX2 Memory Card (.ps2).

Supports BOTH:
  1. Proper PS2 Memory Card FAT filesystem traversal (reads exact /PS3DBG/LOG.TXT
     or /PS3DBG.TXT cluster chain).
  2. Raw ECC-stripped cluster scan fallback for '===CTDBG_V1===' .. '===CTDBG_END==='
     markers — so even if a hard PS3 freeze interrupted a FAT update, every flushed
     page on disk is still recovered!
"""

import struct
import sys


def strip_ecc(raw: bytes) -> bytes:
    """Strips 16-byte ECC from 528-byte pages if present; returns raw 512-byte pages."""
    if len(raw) == 8650752:  # 16384 * 528 (standard 8MB PS2 MC / PS3 .VM2)
        out = bytearray(8388608)
        for p in range(16384):
            out[p * 512 : (p + 1) * 512] = raw[p * 528 : p * 528 + 512]
        return bytes(out)
    if len(raw) == 8388608:
        return raw
    if len(raw) % 528 == 0:
        n = len(raw) // 528
        out = bytearray(n * 512)
        for p in range(n):
            out[p * 512 : (p + 1) * 512] = raw[p * 528 : p * 528 + 512]
        return bytes(out)
    return raw


def read_ps2mc_path(img: bytes, path: str = "/PS3DBG/LOG.TXT"):
    """Parses Sony PS2 Memory Card superblock + FAT + directories to extract path."""
    if img[:28] != b"Sony PS2 Memory Card Format ":
        return None
    page_len, pages_per_cluster, pages_per_block = struct.unpack_from("<HHH", img, 40)
    clusters_per_card, alloc_offset, alloc_end, rootdir_cluster = struct.unpack_from("<IIII", img, 48)
    ifc_list = struct.unpack_from("<32I", img, 80)
    cluster_size = page_len * pages_per_cluster

    def read_cluster(c):
        off = c * cluster_size
        return img[off : off + cluster_size]

    def read_alloc_cluster(c):
        return read_cluster(alloc_offset + c)

    fat = []
    entries_per_fat_cluster = cluster_size // 4
    for ifc_c in ifc_list:
        if ifc_c == 0 or ifc_c == 0xFFFFFFFF:
            continue
        ifc_data = read_cluster(ifc_c)
        for j in range(entries_per_fat_cluster):
            fat_c = struct.unpack_from("<I", ifc_data, j * 4)[0]
            if fat_c == 0xFFFFFFFF or fat_c >= clusters_per_card:
                continue
            fat_data = read_cluster(fat_c)
            fat.extend(struct.unpack_from(f"<{entries_per_fat_cluster}I", fat_data, 0))

    def read_chain(start_cluster, max_bytes=None):
        buf = bytearray()
        c = start_cluster
        seen = set()
        while c not in seen and c < len(fat):
            seen.add(c)
            buf.extend(read_alloc_cluster(c))
            if max_bytes is not None and len(buf) >= max_bytes:
                return bytes(buf[:max_bytes])
            nxt = fat[c]
            if nxt == 0xFFFFFFFF or (nxt & 0x80000000) == 0:
                break
            c = nxt & 0x7FFFFFFF
        return bytes(buf[:max_bytes] if max_bytes is not None else buf)

    parts = [p for p in path.strip("/").split("/") if p]
    cur_cluster = rootdir_cluster
    cur_entries = None
    for idx, part in enumerate(parts):
        if cur_entries is None:
            dir_hdr = read_chain(cur_cluster, 512)
            if len(dir_hdr) < 512:
                return None
            num_entries = struct.unpack_from("<I", dir_hdr, 4)[0]
        else:
            num_entries = cur_entries
        dir_raw = read_chain(cur_cluster, num_entries * 512)
        found = None
        for i in range(num_entries):
            ent = dir_raw[i * 512 : (i + 1) * 512]
            if len(ent) < 512:
                break
            mode = struct.unpack_from("<H", ent, 0)[0]
            length = struct.unpack_from("<I", ent, 4)[0]
            cluster = struct.unpack_from("<I", ent, 16)[0]
            name = ent[64:96].split(b"\x00", 1)[0].decode("ascii", errors="replace")
            if (mode & 0x8000) and name.upper() == part.upper():
                found = (mode, length, cluster)
                break
        if found is None:
            return None
        mode, length, cluster = found
        if idx == len(parts) - 1:
            return read_chain(cluster, length)
        cur_cluster = cluster
        cur_entries = length
    return None


def raw_scan_logs(img: bytes):
    """Fallback: finds all ===CTDBG_V1=== blocks directly in ECC-stripped card bytes."""
    hdr = b"===CTDBG_V1===\n"
    ftr = b"===CTDBG_END===\n"
    found = []
    pos = 0
    while True:
        idx = img.find(hdr, pos)
        if idx < 0:
            break
        end = img.find(ftr, idx)
        if end >= 0:
            found.append((idx, img[idx : end + len(ftr)]))
            pos = end + len(ftr)
        else:
            found.append((idx, img[idx : idx + 6144]))
            pos = idx + len(hdr)
    return found


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <path/to/card.VM2 | Mcd001.ps2>")
        sys.exit(1)
    path = sys.argv[1]
    with open(path, "rb") as f:
        raw = f.read()
    img = strip_ecc(raw)
    print(f"Loaded {path}: raw={len(raw):,} B -> stripped={len(img):,} B")

    for target in ("/PS3DBG/LOG.TXT", "/PS3DBG.TXT"):
        data = read_ps2mc_path(img, target)
        if data is not None:
            print(f"\n=== Extracted {target} via PS2 MC FAT ({len(data)} bytes) ===")
            print(data.decode("ascii", errors="replace"))
            return

    print("\n[!] /PS3DBG/LOG.TXT not found in FAT — scanning raw ECC-stripped sectors...")
    hits = raw_scan_logs(img)
    if not hits:
        print("No ===CTDBG_V1=== markers found on this memory card.")
        sys.exit(2)
    for off, blob in hits:
        print(f"\n=== Raw hit @ offset 0x{off:06x} ({len(blob)} B) ===")
        print(blob.decode("ascii", errors="replace"))


if __name__ == "__main__":
    main()
