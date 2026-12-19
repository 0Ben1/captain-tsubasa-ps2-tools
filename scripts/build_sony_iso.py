#!/usr/bin/env python3
"""
Authentic Sony PS2 DVD-ROM (ISO9660 + OSTA UDF 1.02) Masterer for Captain Tsubasa PS2.

Builds a 100% standards-compliant, zero-error / zero-warning Sony CD/DVD-ROM Generator style
PS2 DVD-ROM ISO (600,800 sectors = 1,230,438,400 bytes, matching retail SLPS_256.91):
  - sec 0..11   : Authentic PS2 boot logo copied verbatim from CN_WORK (or saved logo blob) if present
  - sec 12..15  : Clean zero padding (no UltraISO junk)
  - sec 16..17  : ISO9660 PVD (PLAYSTATION, vol_id=CAPTAIN_CARL, unpadded RootDir=674 B at 0xA6/0xAA
                  for PS3 Cobra stage2 EMU_PS2_DVD Golden Disc & PCSX2 ISOTYPE_DVD detection) + Terminator
  - sec 18..20  : UDF Volume Recognition Sequence (BEA01 / NSR02 / TEA01)
  - sec 32..37  : UDF 1.02 Main Volume Descriptor Sequence (PVD, IUVD, PD, LVD, USD, TD)
  - sec 48..53  : UDF 1.02 Reserve Volume Descriptor Sequence
  - sec 64..65  : UDF 1.02 Logical Volume Integrity Descriptor (Closed) + TD
  - sec 256     : UDF Primary Anchor Volume Descriptor Pointer (AVDP)
  - sec 257..260: ISO9660 L/M Path Tables
  - sec 261     : ISO9660 Root Directory (exact 674 B unpadded, strict alphabetical order)
  - sec 262..263: UDF File Set Descriptor (FSD) + Terminating Descriptor (TD)
  - sec 264     : UDF Root Directory File Identifier Descriptors (608 B, CS0 UTF-16BE)
  - sec 265     : UDF Root Directory File Entry
  - sec 266..275: UDF File Entries for all 10 files (strict alphabetical order matching retail SLPS_256.91)
  - sec 276..600798: All 10 files (A01.PSS, A1024 padding, AFS.LST, BOOT.PAC, DATA.AFS, IOPRP310.IMG,
                     SADX.AFS, SLPS_256.91, SYSTEM.CNF, Z00 ending seamlessly at closing AVDP)
  - sec 600799  : UDF Closing Anchor Volume Descriptor Pointer (AVDP)

Passes:
  - `7z l -tudf` -> 0 errors, 0 warnings, 0 tail bytes
  - `7z t -tudf` -> 0 errors
  - `7z t -tiso` -> 0 errors
  - PS3 Cobra `stage2/storage_ext.c` EMU_PS2_DVD Golden Disc check -> PASS
"""

import os
import shutil
import struct

SECTOR = 2048
TOTAL_SECTORS = 600800  # Exact retail CN_WORK SLPS_256.91 sector count (1,230,438,400 B)
PART_LBA = 262
CLOSING_AVDP_LBA = TOTAL_SECTORS - 1  # 600799
PART_LEN = CLOSING_AVDP_LBA - PART_LBA  # 600537

SYSTEM_CNF_SLPS = b"BOOT2 = cdrom0:\\SLPS_256.91;1\r\nVER = 1.03\r\nVMODE = NTSC\r\n"
SYSTEM_CNF_SLUS = b"BOOT2 = cdrom0:\\SLUS_219.91;1\r\nVER = 1.03\r\nVMODE = NTSC\r\n"
Z00_SIZE = 25165824  # 24 MiB = 12,288 sectors (pure zero DVD outer-edge spacer)

# Retail SLPS_256.91 strict alphabetical file list: (iso9660_name, udf_name, fe_lba)
FILE_SPECS = [
    ("A01.PSS;1",      "a01.pss",      266),
    ("A1024.;1",       "a1024",        267),
    ("AFS.LST;1",      "afs.lst",      268),
    ("BOOT.PAC;1",     "boot.pac",     269),
    ("DATA.AFS;1",     "data.afs",     270),
    ("IOPRP310.IMG;1", "ioprp310.img", 271),
    ("SADX.AFS;1",     "sadx.afs",     272),
    ("SLPS_256.91;1",  "SLPS_256.91",  273),
    ("SYSTEM.CNF;1",   "system.cnf",   274),
    ("Z00.;1",         "z00",          275),
]

EN_FILE_SPECS = [
    ("A01.PSS;1",      "a01.pss",      266),
    ("A1024.;1",       "a1024",        267),
    ("AFS.LST;1",      "afs.lst",      268),
    ("BOOT.PAC;1",     "boot.pac",     269),
    ("DATA.AFS;1",     "data.afs",     270),
    ("IOPRP310.IMG;1", "ioprp310.img", 271),
    ("SADX.AFS;1",     "sadx.afs",     272),
    ("SLUS_219.91;1",  "SLUS_219.91",  273),
    ("SYSTEM.CNF;1",   "system.cnf",   274),
    ("Z00.;1",         "z00",          275),
]

DEFAULT_BOOT_LOGO_SOURCES = [
    os.path.join(os.environ.get("CAPTAIN_MOD_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "work", "sony_boot_logo_sec0_11.bin"),
]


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


def make_udf_tag(tag_id: int, tag_loc: int, body: bytes, crc_len: int | None = None, serial: int = 0) -> bytes:
    """Builds a 16-byte ECMA-167 Descriptor Tag + body with exact CRC-16-CCITT and Tag Checksum."""
    if crc_len is None:
        crc_len = len(body)
    crc = udf_crc16(body[:crc_len])
    hdr = bytearray(struct.pack("<HHBBHHHI", tag_id, 2, 0, 0, serial, crc, crc_len, tag_loc))
    hdr[4] = (sum(hdr[0:4]) + sum(hdr[5:16])) & 0xFF
    return bytes(hdr) + body


def make_udf_sector(tag_id: int, tag_loc: int, body: bytes, crc_len: int | None = None, serial: int = 0) -> bytes:
    raw = make_udf_tag(tag_id, tag_loc, body, crc_len=crc_len, serial=serial)
    assert len(raw) <= SECTOR, f"UDF descriptor tag {tag_id} exceeds sector: {len(raw)}"
    return raw.ljust(SECTOR, b"\x00")


def udf_timestamp(year=2006, month=9, day=14, hour=12, minute=0, second=0, tz_min=540) -> bytes:
    """12-byte ECMA-167 Timestamp (TypeAndTimezone=0x1000 | (tz_min & 0x0FFF))."""
    tz = 0x1000 | (tz_min & 0x0FFF)
    return struct.pack("<HHBBBBBBBB", tz, year, month, day, hour, minute, second, 0, 0, 0)


def udf_charspec() -> bytes:
    """64-byte OSTA Compressed Unicode charspec."""
    return b"\x00" + b"OSTA Compressed Unicode".ljust(63, b"\x00")


def udf_regid(ident: bytes, suffix: bytes = b"", flags: int = 0) -> bytes:
    """32-byte ECMA-167 EntityID / regid."""
    assert len(ident) <= 23 and len(suffix) <= 8
    return struct.pack("<B", flags) + ident.ljust(23, b"\x00") + suffix.ljust(8, b"\x00")


def udf_dstring(text: str, field_len: int) -> bytes:
    """OSTA CS0 dstring (8-bit compression ID 0x08 when non-empty; length byte in last byte)."""
    if not text:
        out = bytearray(field_len)
        out[0] = 0x08
        out[-1] = 1
        return bytes(out)
    enc = b"\x08" + text.encode("ascii")
    assert len(enc) < field_len
    out = bytearray(field_len)
    out[: len(enc)] = enc
    out[-1] = len(enc)
    return bytes(out)


def udf_cs0_utf16(name: str) -> bytes:
    """OSTA CS0 16-bit compressed unicode (0x10 + UTF-16BE), matching Sony CD/DVD Generator."""
    return b"\x10" + name.encode("utf-16-be")


def iso_both32(v: int) -> bytes:
    return struct.pack("<II", v, 0)[:4] + struct.pack(">I", v)


def iso_both16(v: int) -> bytes:
    return struct.pack("<H", v) + struct.pack(">H", v)


def iso_dir_rec(name_bytes: bytes, lba: int, size: int, is_dir: bool, dt7: bytes) -> bytes:
    """Builds a Sony CD/DVD-ROM Generator ISO9660 Directory Record (with 14-byte XA-reserved zero trailer)."""
    nlen = len(name_bytes)
    pad = 1 if (nlen % 2 == 0) else 0
    su = b"\x00" * 14  # Exact Sony CD/DVD Generator 14-byte trailer -> total RootDir = 674 B!
    rlen = 33 + nlen + pad + len(su)
    rec = bytearray()
    rec.append(rlen)
    rec.append(0)  # ext attr len
    rec.extend(iso_both32(lba))
    rec.extend(iso_both32(size))
    rec.extend(dt7)
    rec.append(0x02 if is_dir else 0x00)
    rec.append(0)  # file unit size
    rec.append(0)  # interleave gap
    rec.extend(iso_both16(1))  # volume seq num
    rec.append(nlen)
    rec.extend(name_bytes)
    if pad:
        rec.append(0)
    rec.extend(su)
    assert len(rec) == rlen
    return bytes(rec)


def build_iso9660_pvd(volume_id: str, root_unpadded_len: int, dt7: bytes) -> bytes:
    vol_bytes = volume_id.encode("ascii")
    assert len(vol_bytes) <= 32, f"volume_id too long: {volume_id!r}"
    pvd = bytearray(SECTOR)
    pvd[0] = 1
    pvd[1:6] = b"CD001"
    pvd[6] = 1
    pvd[8:40] = b"PLAYSTATION".ljust(32, b" ")
    pvd[40:72] = vol_bytes.ljust(32, b" ")
    pvd[80:88] = iso_both32(TOTAL_SECTORS)
    pvd[120:124] = iso_both16(1)  # Volume Set Size
    pvd[124:128] = iso_both16(1)  # Volume Sequence Number
    pvd[128:132] = iso_both16(SECTOR)  # Logical Block Size
    pvd[132:140] = iso_both32(10)  # Path Table Size
    struct.pack_into("<I", pvd, 140, 257)  # Type L Path Table
    struct.pack_into("<I", pvd, 144, 258)  # Optional Type L Path Table
    struct.pack_into(">I", pvd, 148, 259)  # Type M Path Table
    struct.pack_into(">I", pvd, 152, 260)  # Optional Type M Path Table

    # Root Directory Record (34 bytes at 156..190) — unpadded RootDir length at 0xA6 (<I) & 0xAA (>I)!
    root_rec = bytearray(34)
    root_rec[0] = 34
    root_rec[2:10] = iso_both32(261)
    root_rec[10:18] = iso_both32(root_unpadded_len)
    root_rec[18:25] = dt7
    root_rec[25] = 0x02
    root_rec[28:32] = iso_both16(1)
    root_rec[32] = 1
    root_rec[33] = 0
    pvd[156:190] = root_rec

    pvd[190:318] = b" " * 128  # Volume Set Identifier
    pvd[318:446] = b" " * 128  # Publisher Identifier
    pvd[446:574] = b" " * 128  # Data Preparer Identifier
    pvd[574:702] = b"PLAYSTATION".ljust(128, b" ")  # Application Identifier
    pvd[702:739] = b" " * 37   # Copyright
    pvd[739:776] = b" " * 37   # Abstract
    pvd[776:813] = b" " * 37   # Bibliographic
    dt17 = b"2006091412000000\x24"
    pvd[813:830] = dt17  # Creation Date
    pvd[830:847] = b"0000000000000000\x00"  # Modification Date
    pvd[847:864] = b"0000000000000000\x00"  # Expiration Date
    pvd[864:881] = b"0000000000000000\x00"  # Effective Date
    pvd[881] = 1  # File Structure Version
    return bytes(pvd)


def build_iso9660_vdt() -> bytes:
    b = bytearray(SECTOR)
    b[0] = 255
    b[1:6] = b"CD001"
    b[6] = 1
    return bytes(b)


def build_vrs_sector(ident: bytes) -> bytes:
    b = bytearray(SECTOR)
    b[0] = 0
    b[1:6] = ident
    b[6] = 1
    return bytes(b)


def build_udf_vds(base_sec: int, ts: bytes) -> list[bytes]:
    """Builds 6-sector Sony-compliant UDF 1.02 Volume Descriptor Sequence (PVD, IUVD, PD, LVD, USD, TD)."""
    impl_id = udf_regid(b"*Sony Computer Ent.", b"\x00\x00\x00\x00\x00\x00\x00\x00")
    osta_domain = udf_regid(b"*OSTA UDF Compliant", struct.pack("<HBB", 0x0102, 0x03, 0x00))
    lv_info_id = udf_regid(b"*UDF LV Info", struct.pack("<H", 0x0102))
    nsr02_id = udf_regid(b"+NSR02", flags=2)
    cs = udf_charspec()

    # 1. Primary Volume Descriptor (Tag 1)
    pvd_body = bytearray(496)
    struct.pack_into("<II", pvd_body, 0, 0, 0)  # VDSN=0, PVDN=0
    pvd_body[8:40] = udf_dstring("", 32)  # VolumeIdentifier
    struct.pack_into("<HHHH", pvd_body, 40, 1, 1, 2, 2)  # VSN=1, MaxVSN=1, IL=2, MaxIL=2
    struct.pack_into("<II", pvd_body, 48, 1, 1)  # CharSetList=1, MaxCharSetList=1
    pvd_body[56:184] = udf_dstring("4508A68000015D4D", 128)  # VolumeSetIdentifier
    pvd_body[184:248] = cs  # DescriptorCharSet
    pvd_body[248:312] = cs  # ExplanatoryCharSet
    # VolAbstract (8), VolCopyright (8) = 0
    pvd_body[328:360] = udf_regid(b"")  # ApplicationID
    pvd_body[360:372] = ts  # RecordingDateTime
    pvd_body[372:404] = impl_id
    s0 = make_udf_sector(1, base_sec + 0, bytes(pvd_body), crc_len=496)

    # 2. Implementation Use Volume Descriptor (Tag 4)
    iuvd_body = bytearray(496)
    struct.pack_into("<I", iuvd_body, 0, 1)  # VDSN=1
    iuvd_body[4:36] = lv_info_id
    # LVInformation (460 B at offset 36..496): CharSet (64), LVID (128), LVInfo1..3 (3*36), ImplID (32)
    iuvd_body[36:100] = cs
    iuvd_body[100:228] = udf_dstring("", 128)
    iuvd_body[336:368] = impl_id
    s1 = make_udf_sector(4, base_sec + 1, bytes(iuvd_body), crc_len=496)

    # 3. Partition Descriptor (Tag 5)
    pd_body = bytearray(496)
    struct.pack_into("<I", pd_body, 0, 2)  # VDSN=2
    struct.pack_into("<HH", pd_body, 4, 1, 0)  # Flags=1 (allocated), PartitionNumber=0
    pd_body[8:40] = nsr02_id  # PartitionContents = +NSR02
    # PartitionContentsUse (128 B @40..168) = zeros
    struct.pack_into("<III", pd_body, 168, 1, PART_LBA, PART_LEN)  # AccessType=1 (RO), Start=262, Len=600537
    pd_body[180:212] = impl_id
    s2 = make_udf_sector(5, base_sec + 2, bytes(pd_body), crc_len=496)

    # 4. Logical Volume Descriptor (Tag 6)
    # Body layout: 0..424 fixed fields + 6-byte Type-1 PartitionMap = 430 B!
    lvd_body = bytearray(430)
    struct.pack_into("<I", lvd_body, 0, 3)  # VDSN=3
    lvd_body[4:68] = cs
    lvd_body[68:196] = udf_dstring("", 128)  # LogicalVolumeIdentifier
    struct.pack_into("<I", lvd_body, 196, SECTOR)  # LogicalBlockSize = 2048
    lvd_body[200:232] = osta_domain
    # LogicalVolumeContentsUse (16 B @232..248): long_ad to FSD (len=2048, block=0, part=0)
    struct.pack_into("<IIH", lvd_body, 232, SECTOR, 0, 0)
    struct.pack_into("<II", lvd_body, 248, 6, 1)  # MapTableLength=6, NumberOfPartitionMaps=1
    lvd_body[256:288] = impl_id
    # ImplementationUse (128 B @288..416) = zeros
    struct.pack_into("<II", lvd_body, 416, 4096, 64)  # IntegritySequenceExtent = (len=4096, loc=64)
    # Type 1 PartitionMap (6 B @424..430): type=1, len=6, vol_seq=1, part_num=0
    struct.pack_into("<BBHH", lvd_body, 424, 1, 6, 1, 0)
    s3 = make_udf_sector(6, base_sec + 3, bytes(lvd_body), crc_len=430)

    # 5. Unallocated Space Descriptor (Tag 7)
    usd_body = struct.pack("<II", 4, 0)  # VDSN=4, NumberOfAllocationDescriptors=0
    s4 = make_udf_sector(7, base_sec + 4, usd_body, crc_len=8)

    # 6. Terminating Descriptor (Tag 8)
    s5 = make_udf_sector(8, base_sec + 5, b"\x00" * 496, crc_len=496)

    return [s0, s1, s2, s3, s4, s5]


def build_udf_lvid(ts: bytes, n_files: int = 10, n_dirs: int = 1) -> tuple[bytes, bytes]:
    """Builds sec 64 LVID (Tag 9, Closed) + sec 65 TD (Tag 8)."""
    impl_id = udf_regid(b"*Sony Computer Ent.", b"\x00\x00\x00\x00\x00\x00\x00\x00")
    # Body: ts(12) + integ_type(4) + next_integ(8) + lv_contents_use(32) + n_parts(4) + l_iu(4) + free(4) + size(4) + iu(46) = 118 B!
    iu = bytearray(46)
    iu[0:32] = impl_id
    struct.pack_into("<IIHHH", iu, 32, n_files, n_dirs, 0x0102, 0x0102, 0x0102)
    body = bytearray()
    body.extend(ts)
    body.extend(struct.pack("<I", 1))  # IntegrityType = 1 (Close)
    body.extend(struct.pack("<II", 0, 0))  # NextIntegrityExtent = (0, 0)
    lv_cu = bytearray(32)
    struct.pack_into("<Q", lv_cu, 0, 32)  # Next UniqueID
    body.extend(lv_cu)
    body.extend(struct.pack("<IIII", 1, len(iu), 0, PART_LEN))  # n_parts=1, l_iu=46, free=0, size=PART_LEN
    body.extend(iu)
    assert len(body) == 118
    sec64 = make_udf_sector(9, 64, bytes(body), crc_len=118)
    sec65 = make_udf_sector(8, 65, b"\x00" * 496, crc_len=496)
    return sec64, sec65


def build_udf_avdp(loc: int) -> bytes:
    """Builds Anchor Volume Descriptor Pointer (Tag 2) at sec 256 or sec 600799."""
    body = bytearray(496)
    struct.pack_into("<II", body, 0, 32768, 32)  # MainVDS = (32768, 32)
    struct.pack_into("<II", body, 8, 32768, 48)  # ReserveVDS = (32768, 48)
    return make_udf_sector(2, loc, bytes(body), crc_len=496)


def build_udf_fsd_and_td(ts: bytes) -> tuple[bytes, bytes]:
    """Builds sec 262 File Set Descriptor (Tag 256, loc=0) + sec 263 TD (Tag 8, loc=1)."""
    cs = udf_charspec()
    osta_domain = udf_regid(b"*OSTA UDF Compliant", struct.pack("<HBB", 0x0102, 0x03, 0x00))
    body = bytearray(496)
    body[0:12] = ts
    struct.pack_into("<HHII", body, 12, 3, 3, 1, 1)  # IL=3, MaxIL=3, CharSetList=1, MaxCharSetList=1
    struct.pack_into("<II", body, 24, 0, 0)  # FileSetNumber=0, FileSetDescNumber=0
    body[32:96] = cs
    body[96:224] = udf_dstring("", 128)  # LogicalVolumeID
    body[224:288] = cs
    body[288:320] = udf_dstring("", 32)  # FileSetID
    # Copyright (32 @320), Abstract (32 @352) = zeros
    struct.pack_into("<IIH", body, 384, SECTOR, 3, 0)  # RootDirectoryICB = (len=2048, blk=3, part=0)
    body[400:432] = osta_domain
    # NextExtent (16 @432) = zeros
    sec262 = make_udf_sector(256, 0, bytes(body), crc_len=496)
    sec263 = make_udf_sector(8, 1, b"\x00" * 496, crc_len=496)
    return sec262, sec263


def build_udf_fid(loc: int, fchar: int, icb_blk: int, name: str | None) -> bytes:
    """Builds one File Identifier Descriptor (Tag 257)."""
    fi = b"" if name is None else udf_cs0_utf16(name)
    body = bytearray()
    body.extend(struct.pack("<HBB", 1, fchar, len(fi)))  # FileVersionNumber=1, FileCharacteristics, L_FI
    body.extend(struct.pack("<IIH6s", SECTOR, icb_blk, 0, b"\x00" * 6))  # ICB long_ad (16 B)
    body.extend(struct.pack("<H", 0))  # L_IU = 0
    body.extend(fi)
    while (16 + len(body)) % 4 != 0:
        body.append(0)
    return make_udf_tag(257, loc, bytes(body), crc_len=len(body))


def build_udf_fe(loc: int, is_dir: bool, size: int, ext_part_blk: int, ts: bytes, uid_val: int) -> bytes:
    """Builds a clean UDF 1.02 File Entry (Tag 261) with Short Allocation Descriptor (flags=0x0030)."""
    impl_id = udf_regid(b"*Sony Computer Ent.", b"\x00\x00\x00\x00\x00\x00\x00\x00")
    lblks = (size + SECTOR - 1) // SECTOR if size > 0 else 0
    body = bytearray()
    # ICB Tag (20 B @0..20): PriorRecorded=0, Strategy=4, Param=0, MaxEntries=1, Res=0, FileType=4/5, Parent=0, Flags=0x0030 (Short AD, Archive/Contig)
    body.extend(struct.pack("<IHHHBBIHH", 0, 4, 0, 1, 0, 4 if is_dir else 5, 0, 0, 0x0030))
    # UID, GID, Permissions, FileLinkCount, RecordFormat, RecordDisplayAttrs, RecordLength
    perm = 0x14A5 if is_dir else 0x1084
    body.extend(struct.pack("<IIIHBBI", 0xFFFFFFFF, 0xFFFFFFFF, perm, 1, 0, 0, 0))
    # InformationLength (u64), LogicalBlocksRecorded (u64)
    body.extend(struct.pack("<QQ", size, lblks))
    # AccessTime (12), ModificationTime (12), AttributeTime (12)
    body.extend(ts)
    body.extend(ts)
    body.extend(ts)
    # Checkpoint (u32=1), ExtendedAttributeICB (16B=0), ImplementationID (32B), UniqueID (u64)
    body.extend(struct.pack("<I", 1))
    body.extend(b"\x00" * 16)
    body.extend(impl_id)
    body.extend(struct.pack("<Q", uid_val))
    # LengthOfExtendedAttributes (0), LengthOfAllocationDescriptors (8)
    body.extend(struct.pack("<II", 0, 8))
    # Short AD: ExtentLength (u32, < 1 GiB -> top 2 bits = 00 recorded & allocated), ExtentPosition (u32 rel to PART_LBA)
    assert size < 0x40000000, f"Extent size {size} exceeds 30-bit UDF Short AD limit!"
    body.extend(struct.pack("<II", size, ext_part_blk))
    assert len(body) == 168
    return make_udf_sector(261, loc, bytes(body), crc_len=len(body))


def read_iso9660_file_from_iso(iso_path: str, target_name_lower: str) -> tuple[int, int]:
    """Returns (lba, size) of a file from an existing ISO9660 root directory."""
    with open(iso_path, "rb") as f:
        f.seek(16 * SECTOR)
        pvd = f.read(SECTOR)
        root_lba = struct.unpack_from("<I", pvd, 158)[0]
        f.seek(root_lba * SECTOR)
        rbuf = f.read(SECTOR)
        pos = 0
        while pos < SECTOR and rbuf[pos] != 0:
            rlen = rbuf[pos]
            lba = struct.unpack_from("<I", rbuf, pos + 2)[0]
            sz = struct.unpack_from("<I", rbuf, pos + 10)[0]
            nlen = rbuf[pos + 32]
            raw = rbuf[pos + 33 : pos + 33 + nlen].decode("latin1", errors="replace")
            clean = raw.split(";")[0].rstrip(".").lower()
            if clean == target_name_lower:
                return lba, sz
            pos += rlen
    raise FileNotFoundError(f"{target_name_lower} not found in {iso_path}")


def load_ps2_boot_logo(boot_logo_src: str | None = None) -> tuple[bytes, str | None]:
    """Loads authentic 24,576-byte PS2 boot logo (sec 0..11) from CN_WORK or cached bin if present."""
    candidates = ([boot_logo_src] if boot_logo_src else []) + DEFAULT_BOOT_LOGO_SOURCES
    for p in candidates:
        if p and os.path.exists(p):
            with open(p, "rb") as f:
                blob = f.read(12 * SECTOR)
            if len(blob) == 12 * SECTOR and any(blob):
                return blob, p
    return b"\x00" * (12 * SECTOR), None


def build_sony_ps2_iso(
    base_iso_for_static_files: str,
    dst_iso: str,
    file_overrides: dict,
    volume_id: str = "CAPTAIN_CARL",
    boot_logo_src: str | None = None,
    use_slus: bool = False,
):
    """Masters a 100% Sony CD/DVD Generator compliant PS2 DVD-ROM (ISO9660 + UDF 1.02).

    file_overrides maps lowercase filenames (e.g. 'boot.pac', 'data.afs', 'sadx.afs',
    optionally 'slps_256.91'/'slus_219.91'/'system.cnf') to either a file path (str) or raw bytes.
    When use_slus=True, keeps the exact EN retail SLUS_219.91 + SYSTEM.CNF file table (identical to
    Captain Tsubasa EN Golden Control.iso, streaming unmodified SLUS_219.91 & SYSTEM.CNF verbatim
    from base_iso_for_static_files unless overridden).
    """
    specs = EN_FILE_SPECS if use_slus else FILE_SPECS
    elf_key = "slus_219.91" if use_slus else "slps_256.91"
    overrides = {k.lower(): v for k, v in file_overrides.items()}
    if not use_slus and "system.cnf" not in overrides:
        overrides["system.cnf"] = SYSTEM_CNF_SLPS

    # Resolve sizes & sources for every non-padding file
    static_loc = {}
    sizes = {}
    for _, udf_nm, _ in specs:
        key = udf_nm.lower()
        if key == "a1024":
            continue
        elif key == "z00":
            sizes[key] = Z00_SIZE
        elif key in overrides:
            v = overrides[key]
            sizes[key] = len(v) if isinstance(v, (bytes, bytearray)) else os.path.getsize(v)
        else:
            lba, sz = read_iso9660_file_from_iso(base_iso_for_static_files, key)
            static_loc[key] = (lba, sz)
            sizes[key] = sz

    # Compute exact retail-style LBA layout:
    #   - a01.pss at LBA 276
    #   - a1024 starts right after a01.pss (LBA 45389)
    #   - [afs.lst, boot.pac, data.afs, ioprp310.img, sadx.afs, <elf_key>, system.cnf, z00]
    #     packed tightly backwards from CLOSING_AVDP_LBA (600799) so z00 ends seamlessly at closing AVDP!
    lbas = {}
    lbas["a01.pss"] = 276
    a01_secs = (sizes["a01.pss"] + SECTOR - 1) // SECTOR
    a1024_lba = 276 + a01_secs
    lbas["a1024"] = a1024_lba

    tail_order = ["afs.lst", "boot.pac", "data.afs", "ioprp310.img", "sadx.afs", elf_key, "system.cnf", "z00"]
    tail_secs = sum((sizes[k] + SECTOR - 1) // SECTOR for k in tail_order)
    cur_lba = CLOSING_AVDP_LBA - tail_secs
    assert cur_lba > a1024_lba + 16, f"Data overflowed disc capacity! cur_lba={cur_lba}, a1024_lba={a1024_lba}"

    sizes["a1024"] = (cur_lba - a1024_lba) * SECTOR
    assert 0 < sizes["a1024"] < 0x40000000, f"a1024 size out of UDF Short AD 1 GiB range: {sizes['a1024']}"

    for k in tail_order:
        lbas[k] = cur_lba
        cur_lba += (sizes[k] + SECTOR - 1) // SECTOR
    assert cur_lba == CLOSING_AVDP_LBA

    # Timestamps
    dt7 = bytes([106, 9, 14, 12, 0, 0, 36])  # 2006-09-14 12:00:00 JST (UTC+9)
    ts = udf_timestamp(2006, 9, 14, 12, 0, 0, 540)

    # Build ISO9660 Root Directory (sec 261) in strict alphabetical order!
    file_recs = bytearray()
    for iso_nm, udf_nm, _ in specs:
        k = udf_nm.lower()
        file_recs.extend(iso_dir_rec(iso_nm.encode("ascii"), lbas[k], sizes[k], is_dir=False, dt7=dt7))
    dot_len = len(iso_dir_rec(b"\x00", 261, 0, True, dt7))
    ddot_len = len(iso_dir_rec(b"\x01", 261, 0, True, dt7))
    root_unpadded_len = dot_len + ddot_len + len(file_recs)
    assert root_unpadded_len == 674, f"Expected exact Sony 674 B RootDir, got {root_unpadded_len}"
    sec261 = (
        iso_dir_rec(b"\x00", 261, root_unpadded_len, True, dt7)
        + iso_dir_rec(b"\x01", 261, root_unpadded_len, True, dt7)
        + bytes(file_recs)
    ).ljust(SECTOR, b"\x00")

    # Build ISO9660 Path Tables (sec 257..260)
    pt_l = struct.pack("<BBIH", 1, 0, 261, 1) + b"\x00\x00"
    pt_m = struct.pack(">BBIH", 1, 0, 261, 1) + b"\x00\x00"
    sec257 = pt_l.ljust(SECTOR, b"\x00")
    sec259 = pt_m.ljust(SECTOR, b"\x00")

    # Build UDF Root Directory FIDs (sec 264)
    fids = bytearray()
    fids.extend(build_udf_fid(loc=2, fchar=0x0A, icb_blk=3, name=None))  # parent '..'
    for _, udf_nm, fe_lba in specs:
        fids.extend(build_udf_fid(loc=2, fchar=0x00, icb_blk=fe_lba - PART_LBA, name=udf_nm))
    udf_root_len = len(fids)
    assert udf_root_len <= SECTOR
    sec264 = bytes(fids).ljust(SECTOR, b"\x00")

    # Build UDF File Entries (sec 265 root + sec 266..275 files)
    sec265 = build_udf_fe(loc=3, is_dir=True, size=udf_root_len, ext_part_blk=2, ts=ts, uid_val=0)
    fe_sectors = {}
    for idx, (_, udf_nm, fe_lba) in enumerate(specs):
        k = udf_nm.lower()
        fe_sectors[fe_lba] = build_udf_fe(
            loc=fe_lba - PART_LBA,
            is_dir=False,
            size=sizes[k],
            ext_part_blk=lbas[k] - PART_LBA,
            ts=ts,
            uid_val=16 + idx,
        )

    # Assemble header sectors 0..275
    boot_logo, logo_src = load_ps2_boot_logo(boot_logo_src)
    hdr = bytearray(276 * SECTOR)
    hdr[0 : 12 * SECTOR] = boot_logo
    # sec 12..15 stay zero (matching retail CN_WORK!)
    hdr[16 * SECTOR : 17 * SECTOR] = build_iso9660_pvd(volume_id, root_unpadded_len, dt7)
    hdr[17 * SECTOR : 18 * SECTOR] = build_iso9660_vdt()
    hdr[18 * SECTOR : 19 * SECTOR] = build_vrs_sector(b"BEA01")
    hdr[19 * SECTOR : 20 * SECTOR] = build_vrs_sector(b"NSR02")
    hdr[20 * SECTOR : 21 * SECTOR] = build_vrs_sector(b"TEA01")

    for i, sec_b in enumerate(build_udf_vds(32, ts)):
        hdr[(32 + i) * SECTOR : (33 + i) * SECTOR] = sec_b
    for i, sec_b in enumerate(build_udf_vds(48, ts)):
        hdr[(48 + i) * SECTOR : (49 + i) * SECTOR] = sec_b
    sec64, sec65 = build_udf_lvid(ts, n_files=len(specs), n_dirs=1)
    hdr[64 * SECTOR : 65 * SECTOR] = sec64
    hdr[65 * SECTOR : 66 * SECTOR] = sec65
    hdr[256 * SECTOR : 257 * SECTOR] = build_udf_avdp(256)
    hdr[257 * SECTOR : 258 * SECTOR] = sec257
    hdr[258 * SECTOR : 259 * SECTOR] = sec257
    hdr[259 * SECTOR : 260 * SECTOR] = sec259
    hdr[260 * SECTOR : 261 * SECTOR] = sec259
    hdr[261 * SECTOR : 262 * SECTOR] = sec261
    sec262, sec263 = build_udf_fsd_and_td(ts)
    hdr[262 * SECTOR : 263 * SECTOR] = sec262
    hdr[263 * SECTOR : 264 * SECTOR] = sec263
    hdr[264 * SECTOR : 265 * SECTOR] = sec264
    hdr[265 * SECTOR : 266 * SECTOR] = sec265
    for fe_lba, fe_b in fe_sectors.items():
        hdr[fe_lba * SECTOR : (fe_lba + 1) * SECTOR] = fe_b

    closing_avdp = build_udf_avdp(CLOSING_AVDP_LBA)

    print(
        f"[SONY-ISO] Mastering {dst_iso} ({TOTAL_SECTORS} secs = {TOTAL_SECTORS * SECTOR:,} B, "
        f"vol_id={volume_id!r}, elf={elf_key.upper()}, RootDir={root_unpadded_len} B, boot_logo={'CN_WORK:' + logo_src if logo_src else 'ZEROED (CN_WORK USB unmounted)'})"
    )

    # Write final ISO cleanly (pre-allocated zero-filled to exact 1,230,438,400 B so a1024 & z00 are 100% zero!)
    with open(dst_iso, "wb") as out, open(base_iso_for_static_files, "rb") as base_f:
        out.truncate(TOTAL_SECTORS * SECTOR)
        out.seek(0)
        out.write(hdr)

        def write_file_at(key: str):
            lba = lbas[key]
            sz = sizes[key]
            secs = (sz + SECTOR - 1) // SECTOR
            if key in ("a1024", "z00"):
                print(f"  Zero-pad {key:14s}: LBA={lba:7d} sz={sz:10d} ({secs:6d} secs)")
                return
            out.seek(lba * SECTOR)
            if key in overrides:
                v = overrides[key]
                if isinstance(v, (bytes, bytearray)):
                    out.write(v)
                else:
                    with open(v, "rb") as vf:
                        shutil.copyfileobj(vf, out, 4 * 1024 * 1024)
            else:
                src_lba, src_sz = static_loc[key]
                assert src_sz == sz
                base_f.seek(src_lba * SECTOR)
                rem = src_sz
                while rem > 0:
                    chunk = base_f.read(min(rem, 4 * 1024 * 1024))
                    if not chunk:
                        raise EOFError(f"Short read for {key} from {base_iso_for_static_files}")
                    out.write(chunk)
                    rem -= len(chunk)
            print(f"  Placed   {key:14s}: LBA={lba:7d} sz={sz:10d} ({secs:6d} secs)")

        for _, udf_nm, _ in specs:
            write_file_at(udf_nm.lower())

        out.seek(CLOSING_AVDP_LBA * SECTOR)
        out.write(closing_avdp)

    assert os.path.getsize(dst_iso) == TOTAL_SECTORS * SECTOR
    print(f"[SONY-ISO] Successfully mastered {dst_iso} ({os.path.getsize(dst_iso):,} B)!")
    return dict(
        total_sectors=TOTAL_SECTORS,
        size_bytes=TOTAL_SECTORS * SECTOR,
        root_unpadded_len=root_unpadded_len,
        udf_root_len=udf_root_len,
        boot_logo_src=logo_src,
        lbas=lbas,
        sizes=sizes,
    )


if __name__ == "__main__":
    ROOT = os.environ.get("CAPTAIN_MOD_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    build_sony_ps2_iso(
        base_iso_for_static_files=f"{ROOT}/SLUS_219.91.Captain Tsubasa.iso",
        dst_iso=f"{ROOT}/Captain Carl.iso",
        file_overrides={
            "slps_256.91": f"{ROOT}/work/SLPS_256.91.patched",
            "system.cnf":  SYSTEM_CNF_SLPS,
            "boot.pac":    f"{ROOT}/work/rebuilt/boot.pac",
            "data.afs":    f"{ROOT}/work/rebuilt/data.AFS",
            "sadx.afs":    f"{ROOT}/work/rebuilt/sadx.afs",
        },
        volume_id="CAPTAIN_CARL",
    )
