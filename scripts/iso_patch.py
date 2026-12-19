#!/usr/bin/env python3
"""
ISO9660 + UDF (1.02) surgical rebuilder for SLUS_219.91.Captain Tsubasa.iso.
Rewrites modified files (SLUS_219.91, boot.pac, data.AFS, sadx.afs) cleanly while keeping
total disc geometry intact by reclaiming unused zero-filled sectors from dummy file a1024.
Updates BOTH ISO9660 root directory (sector 261) and UDF File Entries (sectors 266..275)
with valid UDF ITU-T CRC16 and Tag Checksum, and enforces Sony PS2 DVD-ROM header
compliance (unpadded Root Directory Data Length for PS3 Cobra EMU_PS2_DVD / PCSX2
ISOTYPE_DVD detection, PVD root timestamp, and non-overlapping UDF partition length).
"""

import sys
import os
import struct
import shutil

SECTOR = 2048
PART_LBA = 262  # UDF Partition start LBA

# UDF File Entry sector for each filename (lowercase)
UDF_FE_MAP = {
    "slus_219.91": 266,
    "a01.pss": 267,
    "a1024": 268,
    "afs.lst": 269,
    "boot.pac": 270,
    "data.afs": 271,
    "ioprp310.img": 272,
    "sadx.afs": 273,
    "system.cnf": 274,
    "z00": 275,
}


def udf_crc16(data: bytes) -> int:
    """ECMA-167 / OSTA UDF CRC-16-CCITT (poly 0x1021, init 0)."""
    crc = 0
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def fix_udf_tag(sector_bytes: bytearray):
    """Recomputes Descriptor CRC (bytes 8..10) and Tag Checksum (byte 4)."""
    crc_len = struct.unpack_from("<H", sector_bytes, 10)[0]
    crc = udf_crc16(bytes(sector_bytes[16 : 16 + crc_len]))
    struct.pack_into("<H", sector_bytes, 8, crc)
    cksum = (sum(sector_bytes[0:4]) + sum(sector_bytes[5:16])) & 0xFF
    sector_bytes[4] = cksum


def read_iso9660_root(iso_file):
    iso_file.seek(261 * SECTOR)
    buf = bytearray(iso_file.read(SECTOR))
    pos = 0
    recs = {}
    while pos < SECTOR:
        rlen = buf[pos]
        if rlen == 0:
            break
        lba = struct.unpack_from("<I", buf, pos + 2)[0]
        sz = struct.unpack_from("<I", buf, pos + 10)[0]
        nlen = buf[pos + 32]
        raw_name = buf[pos + 33 : pos + 33 + nlen].decode("latin1", errors="replace")
        clean = raw_name.split(";")[0].rstrip(".").lower()
        if clean:
            recs[clean] = dict(pos=pos, lba=lba, sz=sz, raw_name=raw_name)
        pos += rlen
    return buf, recs


def compute_iso9660_root_unpadded_len(root_buf: bytearray | bytes) -> int:
    """Computes exact unpadded byte length of ISO9660 Root Directory in sector 261."""
    pos = 0
    while pos < SECTOR:
        rlen = root_buf[pos]
        if rlen == 0:
            break
        if pos + rlen > SECTOR:
            raise ValueError(f"ISO9660 root directory record overflows sector: pos={pos}, rlen={rlen}")
        pos += rlen
    assert 0 < pos < SECTOR, f"Expected 0 < root_unpadded_len < {SECTOR}, got {pos}"
    return pos


def apply_ps2_dvd_header_fixes(f, root_buf: bytearray, volume_id: str | None = None):
    """Applies Sony PS2 DVD-ROM header compliance fixes to ISO9660 + UDF 1.02 descriptors:
      1. ISO9660 Root Directory Data Length (2048 -> exact unpadded byte length, e.g. 674):
         - Sector 261 '.' and '..' self-records (+10 LE, +14 BE)
         - Sector 16 PVD Root Directory Record (0xA6 LE, 0xAA BE — exact check used by PS3 Cobra & PCSX2)
      2. Sector 16 PVD Root Directory Recording Date (0xAE..0xB5):
         - Copies the 7-byte timestamp from Sector 261 '.' record (bytes 18..25)
      3. UDF 1.02 Partition Length overlap fix (sectors 34, 50, 64):
         - Sets PartitionLength (sec 34 & 50) and LVID SizeTable (sec 64) to total_sectors - 1 - PART_LBA
           so the closing AVDP at (total_sectors - 1) sits cleanly outside the partition,
           recomputing exact UDF CRC16 & Tag Checksum via fix_udf_tag().
      4. Optional ISO9660 PVD Volume Identifier (sector 16, bytes 40..71).
    """
    # --- Fix 1a: Sector 261 Root Directory '.' and '..' Data Length -> exact unpadded length ---
    root_unpadded_len = compute_iso9660_root_unpadded_len(root_buf)
    rec0_len = root_buf[0]
    assert root_buf[32] == 1 and root_buf[33] == 0, "Sector 261 record 0 is not ISO9660 '.' entry"
    assert root_buf[rec0_len + 32] == 1 and root_buf[rec0_len + 33] == 1, (
        f"Sector 261 record 1 at offset {rec0_len} is not ISO9660 '..' entry"
    )
    root_dot_date = bytes(root_buf[18:25])
    assert any(root_dot_date), "Sector 261 '.' record has an all-zero recording timestamp"

    struct.pack_into("<I", root_buf, 10, root_unpadded_len)
    struct.pack_into(">I", root_buf, 14, root_unpadded_len)
    struct.pack_into("<I", root_buf, rec0_len + 10, root_unpadded_len)
    struct.pack_into(">I", root_buf, rec0_len + 14, root_unpadded_len)
    f.seek(261 * SECTOR)
    f.write(root_buf)

    # --- Fix 1b, Fix 2, and optional Volume ID on Sector 16 (ISO9660 PVD) ---
    f.seek(16 * SECTOR)
    pvd = bytearray(f.read(SECTOR))
    assert pvd[0] == 1 and pvd[1:6] == b"CD001" and pvd[6] == 1, (
        f"Invalid ISO9660 PVD at sector 16: type={pvd[0]}, id={bytes(pvd[1:6])!r}, ver={pvd[6]}"
    )
    # PVD Root Directory Record Data Length: 0xA6 (<I, PCSX2) and 0xAA (>I, PS3 Cobra EMU_PS2_DVD)
    struct.pack_into("<I", pvd, 0xA6, root_unpadded_len)
    struct.pack_into(">I", pvd, 0xAA, root_unpadded_len)
    # PVD Root Directory Record 7-byte Recording Date: 0xAE..0xB5
    pvd[0xAE:0xB5] = root_dot_date

    if volume_id is not None:
        vol_bytes = volume_id.encode("ascii")
        if len(vol_bytes) > 32:
            raise ValueError(f"ISO9660 volume_id too long ({len(vol_bytes)} > 32): {volume_id!r}")
        pvd[40:72] = vol_bytes.ljust(32, b" ")

    f.seek(16 * SECTOR)
    f.write(pvd)
    print(
        f"[ISO] Patched PS2 DVD-ROM ISO9660 RootDir len={root_unpadded_len} (0x{root_unpadded_len:04X}) "
        f"at sec 16 (0x80A6/0x80AA) & sec 261 (./..), PVD root date={list(root_dot_date)}"
        + (f", vol_id={volume_id!r}" if volume_id is not None else "")
    )

    # --- Fix 3: UDF 1.02 Partition Length overlap (sec 34, sec 50, sec 64) ---
    f.seek(0, os.SEEK_END)
    iso_size = f.tell()
    assert iso_size % SECTOR == 0, f"ISO size {iso_size} is not a multiple of {SECTOR}"
    total_sectors = iso_size // SECTOR
    closing_avdp_sec = total_sectors - 1
    f.seek(closing_avdp_sec * SECTOR)
    avdp = f.read(SECTOR)
    avdp_tag, avdp_loc = struct.unpack_from("<H", avdp, 0)[0], struct.unpack_from("<I", avdp, 12)[0]
    assert avdp_tag == 2 and avdp_loc == closing_avdp_sec, (
        f"Expected closing UDF AVDP (tag 2) at sector {closing_avdp_sec}, got tag={avdp_tag}, loc={avdp_loc}"
    )

    new_part_len = closing_avdp_sec - PART_LBA
    assert PART_LBA + new_part_len == closing_avdp_sec

    # Main (sec 34) & Reserve (sec 50) Partition Descriptors (Tag ID 5)
    for pd_sec in (34, 50):
        f.seek(pd_sec * SECTOR)
        pd = bytearray(f.read(SECTOR))
        pd_tag = struct.unpack_from("<H", pd, 0)[0]
        pd_loc = struct.unpack_from("<I", pd, 12)[0]
        pd_start = struct.unpack_from("<I", pd, 188)[0]
        assert pd_tag == 5 and pd_loc == pd_sec and pd_start == PART_LBA, (
            f"Unexpected UDF Partition Descriptor at sec {pd_sec}: tag={pd_tag}, loc={pd_loc}, start={pd_start}"
        )
        struct.pack_into("<I", pd, 192, new_part_len)
        fix_udf_tag(pd)
        f.seek(pd_sec * SECTOR)
        f.write(pd)

    # Logical Volume Integrity Descriptor (sec 64, Tag ID 9) SizeTable
    f.seek(64 * SECTOR)
    lvid = bytearray(f.read(SECTOR))
    lvid_tag = struct.unpack_from("<H", lvid, 0)[0]
    lvid_loc = struct.unpack_from("<I", lvid, 12)[0]
    num_parts = struct.unpack_from("<I", lvid, 72)[0]
    assert lvid_tag == 9 and lvid_loc == 64 and num_parts == 1, (
        f"Unexpected UDF LVID at sec 64: tag={lvid_tag}, loc={lvid_loc}, num_parts={num_parts}"
    )
    size_table_off = 80 + 4 * num_parts  # 84
    struct.pack_into("<I", lvid, size_table_off, new_part_len)
    fix_udf_tag(lvid)
    f.seek(64 * SECTOR)
    f.write(lvid)
    print(
        f"[ISO] Patched UDF 1.02 PartitionLength & LVID SizeTable (sec 34/50/64) -> {new_part_len} "
        f"(PartitionStart={PART_LBA}, end={PART_LBA + new_part_len} == closing AVDP {closing_avdp_sec})"
    )


def build_modded_iso(src_iso: str, dst_iso: str, file_overrides: dict, volume_id: str | None = None):
    """Creates dst_iso from src_iso replacing any files in file_overrides (lowercase name -> file_path or bytes).
    If volume_id is specified, patches ONLY the ISO9660 Primary Volume Descriptor Volume Identifier
    (sector 16, bytes 40..71, right-padded with 0x20).
    Layout strategy:
      - Keeps system.cnf (LBA 276) and a01.pss (LBA 277..45389) untouched!
      - Keeps SLUS_219.91 (LBA 577356) in-place if size <= original (else relocates)!
      - Places afs.lst, boot.pac, data.AFS, ioprp310.img, sadx.afs tightly packed right before SLUS_219.91,
        and shrinks dummy zero-file a1024 (at LBA 45390) to fill the exact gap up to afs.lst!
    """
    overrides_norm = {k.lower(): v for k, v in file_overrides.items()}

    # Copy base ISO cleanly (sparse/fast copy)
    if os.path.abspath(src_iso) != os.path.abspath(dst_iso):
        shutil.copyfile(src_iso, dst_iso)

    with open(dst_iso, "r+b") as f:
        root_buf, recs = read_iso9660_root(f)

        # Read original files that may need relocating if anything grew
        def get_blob(name):
            if name in overrides_norm:
                v = overrides_norm[name]
                if isinstance(v, (bytes, bytearray)):
                    return bytes(v)
                with open(v, "rb") as vf:
                    return vf.read()
            r = recs[name]
            f.seek(r["lba"] * SECTOR)
            return f.read(r["sz"])

        def get_size(name):
            if name in overrides_norm:
                v = overrides_norm[name]
                return len(v) if isinstance(v, (bytes, bytearray)) else os.path.getsize(v)
            return recs[name]["sz"]

        # Check if everything fits in-place first (super fast!)
        in_place_ok = True
        for nm in overrides_norm:
            if nm not in recs:
                raise KeyError(f"Unknown ISO file: {nm}")
            orig_secs = (recs[nm]["sz"] + SECTOR - 1) // SECTOR
            new_secs = (get_size(nm) + SECTOR - 1) // SECTOR
            if new_secs > orig_secs:
                in_place_ok = False

        updated_meta = {}  # name -> (new_lba, new_sz)

        if in_place_ok:
            print("[ISO] All modified files fit in-place! Patching directly...")
            for nm in overrides_norm:
                blob = get_blob(nm)
                lba = recs[nm]["lba"]
                orig_secs = (recs[nm]["sz"] + SECTOR - 1) // SECTOR
                f.seek(lba * SECTOR)
                f.write(blob)
                rem = orig_secs * SECTOR - len(blob)
                if rem > 0:
                    f.write(b"\x00" * rem)
                updated_meta[nm] = (lba, len(blob))
        else:
            print("[ISO] Re-laying out data block into a1024 padding space...")
            # Pack [afs.lst, boot.pac, data.afs, ioprp310.img, sadx.afs, slus_219.91] backwards from z00 LBA (578214)!
            z00_lba = recs["z00"]["lba"]
            a1024_lba = recs["a1024"]["lba"]
            order = ["afs.lst", "boot.pac", "data.afs", "ioprp310.img", "sadx.afs", "slus_219.91"]
            # Load unmodified small/medium files into memory before writing if they overlap
            blobs = {}
            sizes = {}
            for nm in order:
                sizes[nm] = get_size(nm)
                if nm not in ("data.afs", "sadx.afs") or nm not in overrides_norm:
                    blobs[nm] = get_blob(nm)

            total_secs = sum((sizes[nm] + SECTOR - 1) // SECTOR for nm in order)
            start_lba = z00_lba - total_secs
            assert start_lba > a1024_lba + 16, f"Overflowed a1024 padding! start_lba={start_lba}"

            # Write a1024 shrunk/expanded size (must fit in UDF 30-bit Short AD length)
            new_a1024_sz = (start_lba - a1024_lba) * SECTOR
            assert 0 < new_a1024_sz < 0x40000000, f"a1024 size out of UDF short_ad range: {new_a1024_sz}"
            for nm, sz in sizes.items():
                assert sz < 0x40000000, f"{nm} size out of UDF short_ad range: {sz}"
            # If a1024 expanded into previously occupied afs.lst/boot.pac/etc. sectors, zero the tail cleanly
            orig_a1024_end_lba = a1024_lba + ((recs["a1024"]["sz"] + SECTOR - 1) // SECTOR)
            if start_lba > orig_a1024_end_lba:
                zero_secs = start_lba - orig_a1024_end_lba
                f.seek(orig_a1024_end_lba * SECTOR)
                zero_chunk = b"\x00" * (1024 * SECTOR)
                rem_bytes = zero_secs * SECTOR
                while rem_bytes > 0:
                    w = min(rem_bytes, len(zero_chunk))
                    f.write(zero_chunk[:w])
                    rem_bytes -= w
            updated_meta["a1024"] = (a1024_lba, new_a1024_sz)

            cur_lba = start_lba
            for nm in order:
                sz = sizes[nm]
                secs = (sz + SECTOR - 1) // SECTOR
                f.seek(cur_lba * SECTOR)
                if nm in overrides_norm and isinstance(overrides_norm[nm], str):
                    with open(overrides_norm[nm], "rb") as vf:
                        shutil.copyfileobj(vf, f, 4 * 1024 * 1024)
                else:
                    f.write(blobs[nm])
                pad = secs * SECTOR - sz
                if pad:
                    f.write(b"\x00" * pad)
                updated_meta[nm] = (cur_lba, sz)
                print(f"  Placed {nm:14s}: LBA={cur_lba:7d} sz={sz:10d} ({secs} sectors)")
                cur_lba += secs
            assert cur_lba == z00_lba

        # Update ISO9660 Root Directory (sector 261) file entries
        for nm, (lba, sz) in updated_meta.items():
            p = recs[nm]["pos"]
            struct.pack_into("<I", root_buf, p + 2, lba)
            struct.pack_into(">I", root_buf, p + 6, lba)
            struct.pack_into("<I", root_buf, p + 10, sz)
            struct.pack_into(">I", root_buf, p + 14, sz)

        # Update UDF File Entries (sectors 266..275)
        for nm, (lba, sz) in updated_meta.items():
            fe_sec = UDF_FE_MAP[nm]
            f.seek(fe_sec * SECTOR)
            fe = bytearray(f.read(SECTOR))
            assert struct.unpack_from("<H", fe, 0)[0] == 261
            ea_len, ad_len = struct.unpack_from("<II", fe, 168)
            ad_pos = 176 + ea_len
            # Update Information Length (offset 56, u64), Logical Blocks Recorded (offset 64, u64)
            secs = (sz + SECTOR - 1) // SECTOR
            struct.pack_into("<Q", fe, 56, sz)
            struct.pack_into("<Q", fe, 64, secs)
            # Short Allocation Descriptor: u32 extent_len, u32 extent_pos (relative to PART_LBA)
            struct.pack_into("<II", fe, ad_pos, sz, lba - PART_LBA)
            fix_udf_tag(fe)
            f.seek(fe_sec * SECTOR)
            f.write(fe)

        # Apply Sony PS2 DVD-ROM ISO9660 + UDF 1.02 header fixes (writes sec 261, sec 16, sec 34/50/64)
        apply_ps2_dvd_header_fixes(f, root_buf, volume_id=volume_id)

    print(f"[ISO] Successfully wrote {dst_iso}!")


if __name__ == "__main__":
    # Verify UDF CRC16 matches existing sector 270 (boot.pac) bit-for-bit!
    root = os.environ.get("CAPTAIN_MOD_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    iso = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "SLUS_219.91.Captain Tsubasa.iso")
    with open(iso, "rb") as f:
        for sec in (266, 270, 271, 273):
            f.seek(sec * SECTOR)
            orig = f.read(SECTOR)
            test = bytearray(orig)
            test[4] = 0
            test[8:10] = b"\x00\x00"
            fix_udf_tag(test)
            assert bytes(test) == orig, f"UDF CRC mismatch on sector {sec}!"
            print(f"UDF CRC16 + Tag Checksum verified bit-exact on sector {sec}!")
