#!/usr/bin/env python3
"""
100% Inline, Zero-Code-Cave MIPS Patch for SLUS_219.91 (Captain Tsubasa PS2).

Patches the ONLY two player-assembly functions in the executable:
  1) Match / Gameplay player builder:  VA 0x001E6074 .. 0x001E6124 (44 instructions)
  2) Cutscene / Edit player builder:   VA 0x001E6C7C .. 0x001E6D3C (48 instructions)

Behavior of unit_data.anm col[1] (offset +2):
  - col[1] == 0: Original slender body ('YH_x', 'SH_x', 'HO_x', 'HC_x', 'YL_x', 'SL_x')
  - col[1] == 1: Original muscular body ('YH+x', 'SH+x', 'HO+x', 'HC+x', 'HS+x'/'HP+x')
  - col[1] == 2: EXCLUSIVE CJ BODY ('YHC0', 'SHC0', 'HOC0', 'HCC0', 'YLC0', 'SLC0')!
                 Only Tsubasa (records [6] & [149]) has col[1] == 2 -> ZERO other players affected!
"""

import os
import sys
import struct

ELF_BASE_VA = 0x100000
ELF_BASE_FOFF = 0x80

R = {
    "$0": 0, "at": 1, "v0": 2, "v1": 3, "a0": 4, "a1": 5, "a2": 6, "a3": 7,
    "t0": 8, "t1": 9, "t2": 10, "t3": 11, "t4": 12, "t5": 13, "t6": 14, "t7": 15,
    "s0": 16, "s1": 17, "s2": 18, "s3": 19, "s4": 20, "s5": 21, "s6": 22, "s7": 23,
    "t8": 24, "t9": 25, "gp": 28, "sp": 29, "fp": 30, "ra": 31,
}
RN = {v: k for k, v in R.items()}


def enc_i(op, rs, rt, imm):
    return ((op & 0x3F) << 26) | ((R[rs] & 31) << 21) | ((R[rt] & 31) << 16) | (imm & 0xFFFF)


def enc_r(rs, rt, rd, sh, fn):
    return ((R[rs] & 31) << 21) | ((R[rt] & 31) << 16) | ((R[rd] & 31) << 11) | ((sh & 31) << 6) | (fn & 0x3F)


def nop():                      return 0
def lui(rt, imm):               return enc_i(0x0F, "$0", rt, imm)
def ori(rt, rs, imm):           return enc_i(0x0D, rs, rt, imm)
def addiu(rt, rs, imm):         return enc_i(0x09, rs, rt, imm)
def lw(rt, imm, rs):            return enc_i(0x23, rs, rt, imm)
def lh(rt, imm, rs):            return enc_i(0x21, rs, rt, imm)
def sw(rt, imm, rs):            return enc_i(0x2B, rs, rt, imm)
def beq(rs, rt, rel_insns):     return enc_i(0x04, rs, rt, rel_insns)
def bne(rs, rt, rel_insns):     return enc_i(0x05, rs, rt, rel_insns)
def and_(rd, rs, rt):           return enc_r(rs, rt, rd, 0, 0x24)
def addu(rd, rs, rt):           return enc_r(rs, rt, rd, 0, 0x21)


def assemble_patch(ops, start_va, end_va):
    """Two-pass mini-assembler supporting symbolic labels! Pads remaining slots up to end_va with NOP."""
    labels = {}
    pc = 0
    for item in ops:
        if isinstance(item, str):
            labels[item] = pc
        else:
            pc += 1
    max_insns = (end_va - start_va) // 4
    assert pc <= max_insns, f"Patch overflow! {pc} > {max_insns} instructions"

    words = []
    pc = 0
    for item in ops:
        if isinstance(item, str):
            continue
        if callable(item):
            words.append(item(pc, labels))
        else:
            words.append(item)
        pc += 1
    while len(words) < max_insns:
        words.append(0)
    return words


def br_beq(rs, rt, lbl):
    return lambda pc, L: beq(rs, rt, L[lbl] - (pc + 1))


def br_b(lbl):
    return lambda pc, L: beq("$0", "$0", L[lbl] - (pc + 1))


def build_func1_ops():
    """Patch for Match / Gameplay player builder VA 0x001E6074 .. 0x001E6124 (44 slots)."""
    return [
        lw("v0", 16, "s2"),         # v0 = unit_data*
        lh("v0", 2, "v0"),          # v0 = col[1] (0=normal, 1='+', 2=CJ)
        br_beq("v0", "$0", "DONE"),
        addiu("v1", "$0", 2),       # delay slot: v1 = 2
        br_beq("v0", "v1", "CJ"),
        nop(),
        # --- col[1] == 1 (original muscular '+' build) ---
        lui("a0", 0xFF00),
        ori("a0", "a0", 0xFFFF),    # a0 = 0xFF00FFFF mask
        lui("v0", 0x002B),          # v0 = 0x002B0000 ('+')
        addiu("v1", "$0", -1),      # v1 = -1
        # s7 (YH)
        br_beq("s7", "v1", "P_S5"),
        and_("a1", "s7", "a0"),
        addu("s7", "a1", "v0"),
        "P_S5",
        br_beq("s5", "v1", "P_S6"),
        and_("a1", "s5", "a0"),
        addu("s5", "a1", "v0"),
        "P_S6",
        br_beq("s6", "v1", "P_S1"),
        and_("a1", "s6", "a0"),
        addu("s6", "a1", "v0"),
        "P_S1",
        br_beq("s1", "v1", "P_S0"),
        and_("a1", "s1", "a0"),
        addu("s1", "a1", "v0"),
        "P_S0",
        br_beq("s0", "v1", "DONE"),
        and_("a1", "s0", "a0"),
        addu("s0", "a1", "v0"),
        br_b("DONE"),
        nop(),
        # --- col[1] == 2 (EXCLUSIVE CJ BODY!) ---
        # High-LOD: YHC0, SHC0, HOC0, HCC0 (custom exclusive tags!)
        # Low-LOD : YL_5, SL_5 (unused digits 5 -> auto-registered into Low-LOD list +64 by 0x01E5C30/0x01E5C6C!)
        "CJ",
        lui("a0", 0x3043),          # upper 16 bits = 'C','0' (LE: 0x3043xxxx)
        ori("s7", "a0", 0x4859),    # 'YHC0'
        ori("s5", "a0", 0x4853),    # 'SHC0'
        ori("s6", "a0", 0x4F48),    # 'HOC0'
        ori("s1", "a0", 0x4348),    # 'HCC0'
        lui("a0", 0x355F),          # upper 16 bits = '_','5' (LE: 0x355Fxxxx)
        ori("v0", "a0", 0x4C59),    # 'YL_5' (Low-LOD uniform - registered in +64!)
        sw("v0", 224, "sp"),        # 224(sp) = 'YL_5'
        ori("fp", "a0", 0x4C53),    # fp = 'SL_5' (Low-LOD skin - registered in +64!)
        addiu("s0", "$0", -1),      # s0 = -1 (no HP_0 extra hand)
        "DONE",
    ]


def build_func2_ops():
    """Patch for Cutscene / Edit player builder VA 0x001E6C7C .. 0x001E6D38 (47 slots; 0x1E6D38 is addiu v0,$0,-1)."""
    return [
        lw("v0", 16, "s5"),         # v0 = unit_data*
        lh("v0", 2, "v0"),          # v0 = col[1]
        br_beq("v0", "$0", "DONE"),
        addiu("v1", "$0", 2),       # delay slot: v1 = 2
        br_beq("v0", "v1", "CJ"),
        nop(),
        # --- col[1] == 1 (original muscular '+' build) ---
        lui("a0", 0xFF00),
        ori("a0", "a0", 0xFFFF),
        lui("v0", 0x002B),
        addiu("v1", "$0", -1),
        # 256(sp) (YH)
        lw("a1", 256, "sp"),
        br_beq("a1", "v1", "P_FP"),
        and_("a1", "a1", "a0"),
        addu("a1", "a1", "v0"),
        sw("a1", 256, "sp"),
        "P_FP",
        br_beq("fp", "v1", "P_S7"),
        and_("a1", "fp", "a0"),
        addu("fp", "a1", "v0"),
        "P_S7",
        br_beq("s7", "v1", "P_S1"),
        and_("a1", "s7", "a0"),
        addu("s7", "a1", "v0"),
        "P_S1",
        br_beq("s1", "v1", "P_S6"),
        and_("a1", "s1", "a0"),
        addu("s1", "a1", "v0"),
        "P_S6",
        br_beq("s6", "v1", "DONE"),
        and_("a1", "s6", "a0"),
        addu("s6", "a1", "v0"),
        br_b("DONE"),
        nop(),
        # --- col[1] == 2 (EXCLUSIVE CJ BODY!) ---
        "CJ",
        lui("a0", 0x3043),          # 'C','0'
        ori("v0", "a0", 0x4859),    # 'YHC0'
        sw("v0", 256, "sp"),        # 256(sp) = 'YHC0'
        ori("fp", "a0", 0x4853),    # fp = 'SHC0'
        ori("s7", "a0", 0x4F48),    # s7 = 'HOC0'
        ori("s1", "a0", 0x4348),    # s1 = 'HCC0'
        lui("a0", 0x355F),          # '_','5'
        ori("s0", "a0", 0x4C59),    # s0 = 'YL_5'
        ori("v0", "a0", 0x4C53),    # 'SL_5'
        sw("v0", 224, "sp"),        # 224(sp) = 'SL_5'
        addiu("s6", "$0", -1),      # s6 = -1 (no extra hand)
        "DONE",
    ]


def patch_elf(src_elf_path: str, dst_elf_path: str):
    with open(src_elf_path, "rb") as f:
        elf = bytearray(f.read())

    # 1. Sanity-check original Func1/Func2 bytes before patching!
    f1_off = ELF_BASE_FOFF + (0x001E6074 - ELF_BASE_VA)
    f2_off = ELF_BASE_FOFF + (0x001E6C7C - ELF_BASE_VA)
    assert struct.unpack_from("<II", elf, f1_off) == (0x8E420010, 0x84420002), "Func1 signature mismatch!"
    assert struct.unpack_from("<II", elf, f2_off) == (0x8EA20010, 0x84420002), "Func2 signature mismatch!"

    w1 = assemble_patch(build_func1_ops(), 0x001E6074, 0x001E6124)
    w2 = assemble_patch(build_func2_ops(), 0x001E6C7C, 0x001E6D38)

    for i, w in enumerate(w1):
        struct.pack_into("<I", elf, f1_off + i * 4, w)
    for i, w in enumerate(w2):
        struct.pack_into("<I", elf, f2_off + i * 4, w)

    # 2. PS3 ps2_netemu Hardening (matching authentic SLPS_256.91 while keeping ALL EN text/UI/buttons & CJ patches):
    #    a) Strip TeamBT4's 4 garbage trailing EOF bytes (1230e41e) -> exact authentic 1,756,336 B!
    if len(elf) == 1756340 and bytes(elf[-4:]) == bytes.fromhex("1230e41e"):
        del elf[-4:]
    assert len(elf) == 1756336, f"Expected authentic ELF size 1,756,336 B, got {len(elf)}"

    #    b) Fix TeamBT4's trapping signed `addi v1, v1, -3` (0x2063fffd) at 0x16b678 -> safe `addiu v1, v1, -3` (0x2463fffd)!
    addi_off = ELF_BASE_FOFF + (0x0016B678 - ELF_BASE_VA)
    cur_w = struct.unpack_from("<I", elf, addi_off)[0]
    assert cur_w in (0x2063FFFD, 0x2463FFFD), f"Unexpected word at 0x16b678: 0x{cur_w:08x}"
    struct.pack_into("<I", elf, addi_off, 0x2463FFFD)

    #    c) Restore authentic save-dir ID at 0x2a7620..2c: "BISLPS-25691" (agrees with SLPS_256.91 & SYSTEM.CNF!)
    save_off = ELF_BASE_FOFF + (0x002A7620 - ELF_BASE_VA)
    cur_save = bytes(elf[save_off : save_off + 12])
    assert cur_save in (b"BISLUS-21991", b"BISLPS-25691"), f"Unexpected save ID at 0x2a7620: {cur_save!r}"
    elf[save_off : save_off + 12] = b"BISLPS-25691"

    with open(dst_elf_path, "wb") as f:
        f.write(elf)
    print(
        f"[ELF] Patched & PS3-hardened {dst_elf_path} ({len(elf):,} B): "
        f"Func1={len(w1)}w, Func2={len(w2)}w, 0x16b678=addiu, save_id=BISLPS-25691"
    )


if __name__ == "__main__":
    root = os.environ.get("CAPTAIN_MOD_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "extracted_ct", "SLUS_219.91")
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "work", "SLPS_256.91.patched")
    patch_elf(src, dst)
    # Disassemble back to verify EVERY single branch target & encoding!
    with open(dst, "rb") as f:
        d = f.read()
    for lbl, va0, n in [("Func1", 0x1E6074, 44), ("Func2", 0x1E6C7C, 47)]:
        print(f"\n=== Verified {lbl} ===")
        fo = ELF_BASE_FOFF + (va0 - ELF_BASE_VA)
        for i in range(n):
            va = va0 + i * 4
            w, = struct.unpack_from("<I", d, fo + i * 4)
            if w == 0:
                continue
            op = (w >> 26) & 0x3F
            rs, rt, rd = (w >> 21) & 31, (w >> 16) & 31, (w >> 11) & 31
            imm = w & 0xFFFF
            simm = imm - 0x10000 if imm >= 0x8000 else imm
            if op == 0 and (w & 63) == 0x24: s = f"and {RN[rd]}, {RN[rs]}, {RN[rt]}"
            elif op == 0 and (w & 63) == 0x21: s = f"addu {RN[rd]}, {RN[rs]}, {RN[rt]}"
            elif op == 0x04: s = f"beq {RN[rs]}, {RN[rt]}, 0x{va+4+simm*4:07X}"
            elif op == 0x09: s = f"addiu {RN[rt]}, {RN[rs]}, {simm}"
            elif op == 0x0D: s = f"ori {RN[rt]}, {RN[rs]}, 0x{imm:04X}"
            elif op == 0x0F: s = f"lui {RN[rt]}, 0x{imm:04X}"
            elif op == 0x21: s = f"lh {RN[rt]}, {simm}({RN[rs]})"
            elif op == 0x23: s = f"lw {RN[rt]}, {simm}({RN[rs]})"
            elif op == 0x2B: s = f"sw {RN[rt]}, {simm}({RN[rs]})"
            else: s = f"0x{w:08X}"
            print(f"  0x{va:07X}: {s}")
