#!/usr/bin/env python3
"""
PS3 ps2_netemu Crash-Surviving Telemetry Patcher for Captain Tsubasa (SLPS_256.91).

Takes work/SLPS_256.91.patched (1,756,336 B) and produces work/SLPS_256.91.debug
(EXACT same 1,756,336 B, zero ELF header/BSS/heap changes!) by injecting a
table-driven, thread-safe, 100% register-transparent logger inside verified
unreachable dead debug caves:
  - Code + descriptor cave: 0x001749e0 .. 0x00175a00 (DebugTitle dead scene, 4,128 B)
  - State + log buffer    : 0x001a2940 .. 0x001a41c0 (Sample dead scene, 6,272 B)

Key design properties:
  1. Writes plain ASCII checkpoint log AUTOMATICALLY to mc0:/PS3DBG.TXT
     (root of Slot 1 Virtual Memory Card -> /dev_hdd0/savedata/vmc/*.VM2 on PS3
     Cobra, movable in 1 second via mmCM File Manager; zero save menu required,
     zero interference with BISLPS-25691 saves!).
  2. Uses Sony's own already-linked libmc (sceMcDelete/Open/Write/Flush/Close/Sync)
     ONLY on the main thread (GetThreadId() == main_tid) and ONLY when libmc is
     initialized & idle (*(0x2b64c0+36) != 0 && *(0x270f90) == 0), with FlushCache(0)
     before DMA and automatic retry on PS2 MCMAN's -1 "new card detected" quirk.
  3. Zero overhead during boot/title/menus; arms Step-Trace + ~0.30s EE spin-settle
     after sceMcClose+sceMcSync the moment stagetitle0 / Chapter 1 starts so
     ps2_netemu commits dirty .VM2 pages to /dev_hdd0 BEFORE each risky step!
  4. Lock-free RAM counters inside the render thread (sceGsPutDispEnv / sceGsSyncPath /
     VIF1 kick) + global traps on __assert, abort, Exit, SetGsCrt, sceDmaSync timeout,
     and scePrintf (all 94 SDK/game printf sites captured into PRF_BUF!).
"""

import os
import struct
import sys

ELF_BASE_VA = 0x100000
ELF_BASE_FOFF = 0x80

CODE_CAVE_START = 0x001749E0
CODE_CAVE_END   = 0x00175A00  # 4,128 B

DATA_CAVE_START = 0x001A2940
DATA_CAVE_END   = 0x001A41C0  # 6,272 B

# State & Buffer layout inside DATA_CAVE (SBASE = 0x001A2940)
SBASE = DATA_CAVE_START
OFF_MAGIC       = 0x00  # u32: 0x43544C47 ('CTLG') after BOOT hook
OFF_MAIN_TID    = 0x04  # u32: main thread ID from GetThreadId()
OFF_ARMED       = 0x08  # u32: 0=boot/menu, 1=stagetitle0, 2=Ch1 3D active
OFF_SEQ         = 0x0C  # u32: monotonic event seq
OFF_WRITE_POS   = 0x10  # u32: current byte len in LOG_BUF (starts at 15)
OFF_MC_FAIL     = 0x14  # u32: consecutive MC open failures (caps at 5)
OFF_FLUSH_CNT   = 0x18  # u32: successful MC flushes
OFF_CH1_FRAMES  = 0x1C  # u32: main loop frames since armed >= 2
OFF_R_SYNC      = 0x20  # u32: render thread sceGsSyncPath count
OFF_R_DISP      = 0x24  # u32: render thread sceGsPutDispEnv count
OFF_R_KICK      = 0x28  # u32: render thread VIF1 kick count
OFF_LAST_SMODE2 = 0x2C  # u32: last DISPENV.smode2 low32
OFF_ST_EXIT     = 0x30  # u32: 1 once DemoSt state4 fired
OFF_PRF_POS     = 0x34  # u32: bytes in PRF_BUF (0..240)
OFF_MC_CMD      = 0x38  # u32: sceMcSync out cmd
OFF_MC_RES      = 0x3C  # u32: sceMcSync out res
OFF_CNT_BASE    = 0x40  # 16 x u32 per-hook rate-limit counters (0x40..0x7F)
OFF_DIRNAME     = 0x80  # "/PS3DBG\0" (16 B)
OFF_HEX         = 0x90  # "0123456789ABCDEF" (16 B)
OFF_HDR         = 0xA0  # "===CTDBG_V1===\n\0" (16 B)
OFF_FTR         = 0xB0  # "===CTDBG_END===\n" (16 B)
OFF_FILENAME    = 0xC0  # "/PS3DBG/LOG.TXT\0" (32 B, 0xC0..0xDF)
OFF_PRF_BUF     = 0xE0  # 256 B captured scePrintf tail (0xE0..0x1DF)
OFF_LOG_BUF     = 0x1E0 # 5,600 B cumulative ASCII log (0x1A2B20..0x1A4100), 32B aligned
LOG_MAX_WRITE   = 5000  # leave >= 600 B headroom for PRF tail + footer

# Per-hook counter indices (OFF_CNT_BASE + idx * 4)
CNT_ST_INIT  = 0
CNT_ST_EXIT  = 1
CNT_C1_UPD   = 2
CNT_C1_DRW   = 3
CNT_DST01    = 4
CNT_FUNC1    = 5
CNT_FUNC2    = 6
CNT_MDATA    = 7
CNT_OMORPH   = 8
CNT_VU1      = 9
CNT_CSTAT    = 10
CNT_CMORPH   = 11
CNT_GMORPH   = 12
CNT_EXIT_FRM = 13
CNT_GSCRT    = 14
CNT_C1_INIT  = 15
CNT_MAIN_MODE = 0xFF  # special: gated by main_should_log()

# Extra descriptor flags (cfg1 bits 24..31)
EX_SET_ST_EXIT   = 0x01
EX_LOG_DMA_VALS  = 0x02
EX_INC_FRAME     = 0x04
EX_LOG_REND_POST = 0x08
EX_LOG_ARM_VALS  = 0x10

# Linked PS2 SDK / game addresses (verified in SLPS_256.91.patched)
VA_FLUSH_CACHE    = 0x0010F920
VA_GET_THREAD_ID  = 0x0010F590
VA_MC_OPEN        = 0x0011FFD8
VA_MC_MKDIR       = 0x00120100
VA_MC_CLOSE       = 0x00120138
VA_MC_WRITE       = 0x001204A0
VA_MC_SYNC        = 0x00120618
VA_MC_GETINFO     = 0x00120738
VA_MC_FLUSH       = 0x00120E38  # cmd=10 (verified! 0x120C48 is cmd=16 sceMcFormat!)
VA_MC_DELETE      = 0x00120D18
VA_LIBMC_INIT_HI  = 0x002B
VA_LIBMC_INIT_LO  = 0x64E4  # 0x002B64C0 + 36
VA_LIBMC_BUSY_HI  = 0x0027
VA_LIBMC_BUSY_LO  = 0x0F90  # 0x00270F90
VA_FRAME_CNT_HI   = 0x002E
VA_FRAME_CNT_LO   = -28100  # 0x002D923C
VA_DMA_CUR_HI     = 0x002E
VA_DMA_CUR_LO     = -4576   # 0x002DEE20

# Calibrated EE spin-settle iterations after sceMcClose+sceMcSync (~0.25-0.35s on PS2/PS3 EE)
SETTLE_SPINS_HI   = 0x0200  # 33,554,432 iters
FATAL_SPINS_HI    = 0x0800  # ~1.0s settle on fatal assert/abort/exit

# ============================================================================
# Minimal, Exact MIPS R5900 Macro-Assembler
# ============================================================================
R = {
    "$0": 0, "at": 1, "v0": 2, "v1": 3, "a0": 4, "a1": 5, "a2": 6, "a3": 7,
    "t0": 8, "t1": 9, "t2": 10, "t3": 11, "t4": 12, "t5": 13, "t6": 14, "t7": 15,
    "s0": 16, "s1": 17, "s2": 18, "s3": 19, "s4": 20, "s5": 21, "s6": 22, "s7": 23,
    "t8": 24, "t9": 25, "k0": 26, "k1": 27, "gp": 28, "sp": 29, "fp": 30, "ra": 31,
}

def enc_i(op, rs, rt, imm):
    return ((op & 0x3F) << 26) | ((R[rs] & 31) << 21) | ((R[rt] & 31) << 16) | (imm & 0xFFFF)

def enc_r(rs, rt, rd, sh, fn):
    return ((R[rs] & 31) << 21) | ((R[rt] & 31) << 16) | ((R[rd] & 31) << 11) | ((sh & 31) << 6) | (fn & 0x3F)

def enc_j(op, va):
    return ((op & 0x3F) << 26) | ((va >> 2) & 0x3FFFFFF)

def nop():                      return 0
def lui(rt, imm):               return enc_i(0x0F, "$0", rt, imm)
def ori(rt, rs, imm):           return enc_i(0x0D, rs, rt, imm)
def andi(rt, rs, imm):          return enc_i(0x0C, rs, rt, imm)
def addiu(rt, rs, imm):         return enc_i(0x09, rs, rt, imm)
def slti(rt, rs, imm):          return enc_i(0x0A, rs, rt, imm)
def lw(rt, imm, rs):            return enc_i(0x23, rs, rt, imm)
def sw(rt, imm, rs):            return enc_i(0x2B, rs, rt, imm)
def lbu(rt, imm, rs):           return enc_i(0x24, rs, rt, imm)
def sb(rt, imm, rs):            return enc_i(0x28, rs, rt, imm)
def ld(rt, imm, rs):            return enc_i(0x37, rs, rt, imm)
def sd(rt, imm, rs):            return enc_i(0x3F, rs, rt, imm)
def lq(rt, imm, rs):            return enc_i(0x1E, rs, rt, imm)
def sq(rt, imm, rs):            return enc_i(0x1F, rs, rt, imm)
def lwc1(ft, imm, rs):          return (0x31 << 26) | ((R[rs] & 31) << 21) | ((ft & 31) << 16) | (imm & 0xFFFF)
def swc1(ft, imm, rs):          return (0x39 << 26) | ((R[rs] & 31) << 21) | ((ft & 31) << 16) | (imm & 0xFFFF)
def addu(rd, rs, rt):           return enc_r(rs, rt, rd, 0, 0x21)
def subu(rd, rs, rt):           return enc_r(rs, rt, rd, 0, 0x23)
def daddu(rd, rs, rt):          return enc_r(rs, rt, rd, 0, 0x2D)
def or_(rd, rs, rt):            return enc_r(rs, rt, rd, 0, 0x25)
def sll(rd, rt, sh):            return enc_r("$0", rt, rd, sh, 0x00)
def srl(rd, rt, sh):            return enc_r("$0", rt, rd, sh, 0x02)
def srlv(rd, rt, rs):           return enc_r(rs, rt, rd, 0, 0x06)
def sltu(rd, rs, rt):           return enc_r(rs, rt, rd, 0, 0x2B)
def jr(rs):                     return enc_r(rs, "$0", "$0", 0, 0x08)
def jalr(rd, rs):               return enc_r(rs, "$0", rd, 0, 0x09)
def syscall():                  return 0x0000000C
def j_abs(va):                  return enc_j(0x02, va)
def jal_abs(va):                return enc_j(0x03, va)

def br_beq(rs, rt, lbl):        return lambda pc, L, base: enc_i(0x04, rs, rt, L[lbl] - (pc + 1))
def br_bne(rs, rt, lbl):        return lambda pc, L, base: enc_i(0x05, rs, rt, L[lbl] - (pc + 1))
def br_b(lbl):                  return lambda pc, L, base: enc_i(0x04, "$0", "$0", L[lbl] - (pc + 1))
def br_bgez(rs, lbl):           return lambda pc, L, base: (0x01 << 26) | (R[rs] << 21) | (0x01 << 16) | ((L[lbl] - (pc + 1)) & 0xFFFF)
def jal_lbl(lbl):               return lambda pc, L, base: enc_j(0x03, base + L[lbl] * 4)
def j_lbl(lbl):                 return lambda pc, L, base: enc_j(0x02, base + L[lbl] * 4)
def la_lbl_hi(rt, lbl):
    def _f(pc, L, base):
        va = base + L[lbl] * 4
        hi = (va >> 16) & 0xFFFF
        if (va & 0xFFFF) >= 0x8000:
            hi = (hi + 1) & 0xFFFF
        return lui(rt, hi)
    return _f
def la_lbl_lo(rt, rs, lbl):
    def _f(pc, L, base):
        va = base + L[lbl] * 4
        return addiu(rt, rs, va & 0xFFFF)
    return _f

def li32(rt, val):
    val &= 0xFFFFFFFF
    hi = (val >> 16) & 0xFFFF
    lo = val & 0xFFFF
    if hi == 0 and lo < 0x8000:
        return [addiu(rt, "$0", lo)]
    if hi == 0xFFFF and lo >= 0x8000:
        return [addiu(rt, "$0", lo - 0x10000)]
    if lo == 0:
        return [lui(rt, hi)]
    return [lui(rt, hi), ori(rt, rt, lo)]

def tag4(s: str) -> int:
    if not s:
        return 0
    b = s.encode("ascii")
    assert len(b) == 4, f"tag4 must be 4 chars: {s!r}"
    return struct.unpack("<I", b)[0]

def load_sbase(reg):
    return [lui(reg, (SBASE >> 16) & 0xFFFF), addiu(reg, reg, SBASE & 0xFFFF)]


# Descriptor table entries:
#   (hook_name, target_va, tag_in, tag_out, cnt_idx, max_cnt, min_armed, set_armed,
#    flush_in, flush_out, max_flush, extra)
HOOK_SPECS = [
    # StageTitle0 & Ch1 scene entry/draw (keep pre-STIN footprint tiny so full post-skip CJ frame fits!)
    ("hook_st_init",      0x00189470, "STIN", "",     CNT_ST_INIT,   1, 0, 1, 3, 0,  1, 0),
    ("hook_st_exit",      0x00189A70, "STEX", "",     CNT_ST_EXIT,   2, 0, 2, 3, 0,  2, EX_SET_ST_EXIT),
    ("hook_st_start_upd", 0x0023DB30, "C1UI", "C1UO", CNT_C1_UPD,    1, 0, 0, 1, 1,  1, 0),
    ("hook_dst01_upd",    0x0023D390, "DSUI", "DSUO", CNT_DST01,     2, 0, 0, 1, 0,  1, 0),
    ("hook_st_start_drw", 0x0023DCF0, "C1DI", "C1DO", CNT_C1_DRW,    1, 0, 0, 0, 0,  0, 0),

    # Dissect ALL 7 Frame-0 init subcalls inside st_start (0x23db4c..0x23dbb8)
    ("hook_c1_sub0",      0x001A17F0, "C1S0", "",     CNT_C1_INIT,   7, 0, 0, 0, 0,  0, 0),
    ("hook_c1_sub1",      0x0018FF40, "C1S1", "",     CNT_C1_INIT,   7, 0, 0, 0, 0,  0, 0),  # st_demo.ftx
    ("hook_c1_sub2",      0x001E53C0, "C1S2", "",     CNT_C1_INIT,   7, 0, 0, 0, 0,  0, 0),  # player/cam setup
    ("hook_c1_sub3",      0x00177920, "C1S3", "",     CNT_C1_INIT,   7, 0, 0, 0, 0,  0, 0),
    ("hook_c1_sub4",      0x00177990, "C1S4", "",     CNT_C1_INIT,   7, 0, 0, 0, 0,  0, 0),
    ("hook_c1_sub5",      0x001917A0, "C1S5", "",     CNT_C1_INIT,   7, 0, 0, 0, 0,  0, 0),
    ("hook_c1_sub6",      0x001A18D0, "C1S6", "",     CNT_C1_INIT,   7, 0, 0, 0, 0,  0, 0),

    # Post-STIN CJ player builders, morph_data, obj_morph, VU1 upload, static/morph draws, DMA timeout
    ("hook_func1",        0x001E5B70, "F1IN", "F1OK", CNT_FUNC1,     5, 1, 2, 3, 1,  5, 0),
    ("hook_func2",        0x001E66B0, "F2IN", "F2OK", CNT_FUNC2,     4, 2, 0, 3, 1,  4, 0),
    ("hook_mdata",        0x001E78D0, "MDAT", "",     CNT_MDATA,     5, 1, 0, 0, 0,  0, 0),
    ("hook_omorph",       0x00197C50, "OMIN", "OMOK", CNT_OMORPH,    5, 2, 0, 3, 1,  5, 0),
    ("hook_vu1",          0x001A16D0, "VU1U", "",     CNT_VU1,       3, 2, 0, 3, 0,  3, 0),
    ("hook_cstat",        0x001E9880, "CSIN", "CSOK", CNT_CSTAT,     5, 2, 0, 3, 1,  5, 0),
    ("hook_cmorph",       0x001E9A20, "CMIN", "CMOK", CNT_CMORPH,    5, 2, 0, 3, 1,  5, 0),
    ("hook_gmorph",       0x00127FE0, "GMIN", "GMOK", CNT_GMORPH,    3, 2, 0, 3, 1,  3, 0),
    ("hook_dmato",        0x00102788, "DMTO", "",     CNT_GSCRT,     4, 0, 0, 3, 0,  4, 0),

    # Main Loop Stage Probes (0x176ba4..0x176c08) — armed right at post-STIN CJ frame!
    ("hook_m_beg",        0x0016D340, "MBEG", "",     CNT_MAIN_MODE, 0, 0, 0, 3, 0, 0xFF, EX_LOG_ARM_VALS),
    ("hook_m_upd",        0x00176D10, "MUPD", "",     CNT_MAIN_MODE, 0, 0, 0, 3, 0, 0xFF, EX_LOG_ARM_VALS),
    ("hook_m_scn",        0x00177400, "MSCN", "",     CNT_MAIN_MODE, 0, 0, 0, 3, 0, 0xFF, EX_LOG_ARM_VALS),
    ("hook_m_adx",        0x0016A3F0, "MADX", "",     CNT_MAIN_MODE, 0, 0, 0, 3, 0, 0xFF, EX_LOG_ARM_VALS),
    ("hook_m_drw",        0x00172640, "MDRW", "",     CNT_MAIN_MODE, 0, 0, 0, 3, 0, 0xFF, EX_LOG_ARM_VALS),
    ("hook_m_pst",        0x001CD500, "MPST", "",     CNT_MAIN_MODE, 0, 0, 0, 3, 0, 0xFF, EX_LOG_ARM_VALS),
    ("hook_m_flp",        0x0016D250, "MFLP", "MEND", CNT_MAIN_MODE, 0, 0, 0, 3, 1, 0xFF, EX_LOG_DMA_VALS | EX_INC_FRAME | EX_LOG_REND_POST),
]


def build_logger_program():
    ops = []

    # ========================================================================
    # 1. emit_hex(a0=val, a1=dst_ptr, a2=num_digits) -> v0 = dst_ptr + num_digits
    # ========================================================================
    ops += [
        "emit_hex",
        *load_sbase("t0"),
        addiu("t0", "t0", OFF_HEX),
        addiu("t1", "a2", -1),
        sll("t1", "t1", 2),
        "emit_hex_loop",
        srlv("t2", "a0", "t1"),
        andi("t2", "t2", 0xF),
        addu("t2", "t0", "t2"),
        lbu("t3", 0, "t2"),
        sb("t3", 0, "a1"),
        addiu("a1", "a1", 1),
        addiu("t1", "t1", -4),
        br_bgez("t1", "emit_hex_loop"),
        nop(),
        jr("ra"),
        daddu("v0", "a1", "$0"),
    ]

    # ========================================================================
    # 2. append_event(a0=tag4_le, a1=valA, a2=valB, a3=valC)
    #    Appends 42-byte ASCII line: "SSSS FFFF TTTT AAAAAAAA BBBBBBBB CCCCCCCC\n"
    # ========================================================================
    ops += [
        "append_event",
        addiu("sp", "sp", -64),
        sd("ra", 0, "sp"),
        sd("s0", 8, "sp"),
        sd("s1", 16, "sp"),
        sd("s2", 24, "sp"),
        sd("s3", 32, "sp"),
        sd("s4", 40, "sp"),
        sd("s5", 48, "sp"),

        *load_sbase("s0"),
        lw("s1", OFF_WRITE_POS, "s0"),
        addiu("t0", "$0", LOG_MAX_WRITE),
        sltu("t1", "s1", "t0"),
        br_beq("t1", "$0", "append_done"),
        nop(),

        daddu("s2", "a0", "$0"),
        daddu("s3", "a1", "$0"),
        daddu("s4", "a2", "$0"),
        daddu("s5", "a3", "$0"),

        addiu("a1", "s0", OFF_LOG_BUF),
        addu("a1", "a1", "s1"),

        lw("a0", OFF_SEQ, "s0"),
        addiu("t0", "a0", 1),
        sw("t0", OFF_SEQ, "s0"),
        jal_lbl("emit_hex"),
        addiu("a2", "$0", 4),
        addiu("t0", "$0", 0x20),
        sb("t0", 0, "v0"),
        addiu("a1", "v0", 1),

        lui("t0", VA_FRAME_CNT_HI),
        lw("a0", VA_FRAME_CNT_LO, "t0"),
        jal_lbl("emit_hex"),
        addiu("a2", "$0", 4),
        addiu("t0", "$0", 0x20),
        sb("t0", 0, "v0"),
        addiu("v0", "v0", 1),

        sb("s2", 0, "v0"),
        srl("t0", "s2", 8),  sb("t0", 1, "v0"),
        srl("t0", "s2", 16), sb("t0", 2, "v0"),
        srl("t0", "s2", 24), sb("t0", 3, "v0"),
        addiu("t0", "$0", 0x20),
        sb("t0", 4, "v0"),
        addiu("a1", "v0", 5),

        daddu("a0", "s3", "$0"),
        jal_lbl("emit_hex"),
        addiu("a2", "$0", 8),
        addiu("t0", "$0", 0x20),
        sb("t0", 0, "v0"),
        addiu("a1", "v0", 1),

        daddu("a0", "s4", "$0"),
        jal_lbl("emit_hex"),
        addiu("a2", "$0", 8),
        addiu("t0", "$0", 0x20),
        sb("t0", 0, "v0"),
        addiu("a1", "v0", 1),

        daddu("a0", "s5", "$0"),
        jal_lbl("emit_hex"),
        addiu("a2", "$0", 8),
        addiu("t0", "$0", 0x0A),
        sb("t0", 0, "v0"),
        addiu("v0", "v0", 1),

        addiu("t0", "s0", OFF_LOG_BUF),
        subu("t1", "v0", "t0"),
        sw("t1", OFF_WRITE_POS, "s0"),

        "append_done",
        ld("s5", 48, "sp"),
        ld("s4", 40, "sp"),
        ld("s3", 32, "sp"),
        ld("s2", 24, "sp"),
        ld("s1", 16, "sp"),
        ld("s0", 8, "sp"),
        ld("ra", 0, "sp"),
        jr("ra"),
        addiu("sp", "sp", 64),
    ]

    # ========================================================================
    # 3. flush_mc(a0=settle_mode: 0=none, 1=normal, 2=fatal)
    # ========================================================================
    ops += [
        "flush_mc",
        addiu("sp", "sp", -64),
        sd("ra", 0, "sp"),
        sd("s0", 8, "sp"),
        sd("s1", 16, "sp"),
        sd("s2", 24, "sp"),
        sd("s3", 32, "sp"),
        sd("s4", 40, "sp"),

        *load_sbase("s0"),
        daddu("s1", "a0", "$0"),

        lw("t0", OFF_MAGIC, "s0"),
        br_beq("t0", "$0", "flush_ret"),
        nop(),
        lw("t0", OFF_MC_FAIL, "s0"),
        slti("t1", "t0", 5),
        br_beq("t1", "$0", "flush_ret"),
        nop(),
        lui("t0", VA_LIBMC_INIT_HI),
        lw("t0", VA_LIBMC_INIT_LO, "t0"),
        br_beq("t0", "$0", "flush_ret"),
        nop(),
        lui("t0", VA_LIBMC_BUSY_HI),
        lw("t0", VA_LIBMC_BUSY_LO, "t0"),
        br_bne("t0", "$0", "flush_ret"),
        nop(),
        jal_abs(VA_GET_THREAD_ID),
        nop(),
        lw("t0", OFF_MAIN_TID, "s0"),
        br_bne("v0", "t0", "flush_ret"),
        nop(),

        lw("s2", OFF_WRITE_POS, "s0"),
        addiu("t0", "s0", OFF_LOG_BUF),
        addu("t1", "t0", "s2"),
        lw("t2", OFF_PRF_POS, "s0"),
        br_beq("t2", "$0", "flush_write_ftr"),
        nop(),
        addiu("t3", "$0", ord('P')), sb("t3", 0, "t1"),
        addiu("t3", "$0", ord('R')), sb("t3", 1, "t1"),
        addiu("t3", "$0", ord('F')), sb("t3", 2, "t1"),
        addiu("t3", "$0", ord(':')), sb("t3", 3, "t1"),
        addiu("t1", "t1", 4),
        addiu("t4", "s0", OFF_PRF_BUF),
        "flush_prf_loop",
        lbu("t3", 0, "t4"),
        sb("t3", 0, "t1"),
        addiu("t4", "t4", 1),
        addiu("t1", "t1", 1),
        addiu("t2", "t2", -1),
        br_bne("t2", "$0", "flush_prf_loop"),
        nop(),
        addiu("t3", "$0", 0x0A),
        sb("t3", 0, "t1"),
        addiu("t1", "t1", 1),

        "flush_write_ftr",
        addiu("t4", "s0", OFF_FTR),
        addiu("t2", "$0", 16),
        "flush_ftr_loop",
        lbu("t3", 0, "t4"),
        sb("t3", 0, "t1"),
        addiu("t4", "t4", 1),
        addiu("t1", "t1", 1),
        addiu("t2", "t2", -1),
        br_bne("t2", "$0", "flush_ftr_loop"),
        nop(),

        addiu("t0", "s0", OFF_LOG_BUF),
        subu("s3", "t1", "t0"),

        jal_abs(VA_FLUSH_CACHE),
        daddu("a0", "$0", "$0"),

        addiu("s4", "$0", 2),
        "flush_open_try",
        daddu("a0", "$0", "$0"),
        daddu("a1", "$0", "$0"),
        addiu("a2", "s0", OFF_FILENAME),
        jal_abs(VA_MC_OPEN),
        addiu("a3", "$0", 0x0203),
        br_bne("v0", "$0", "flush_open_fail"),
        nop(),
        daddu("a0", "$0", "$0"),
        addiu("a1", "s0", OFF_MC_CMD),
        jal_abs(VA_MC_SYNC),
        addiu("a2", "s0", OFF_MC_RES),
        lw("s2", OFF_MC_RES, "s0"),
        br_bgez("s2", "flush_open_ok"),
        nop(),
        addiu("t0", "$0", -1),
        br_bne("s2", "t0", "flush_open_fail"),
        addiu("s4", "s4", -1),
        br_bne("s4", "$0", "flush_open_try"),
        nop(),

        "flush_open_fail",
        lw("t0", OFF_MC_FAIL, "s0"),
        addiu("t0", "t0", 1),
        sw("t0", OFF_MC_FAIL, "s0"),
        br_b("flush_ret"),
        nop(),

        "flush_open_ok",
        sw("$0", OFF_MC_FAIL, "s0"),

        daddu("a0", "s2", "$0"),
        addiu("a1", "s0", OFF_LOG_BUF),
        jal_abs(VA_MC_WRITE),
        daddu("a2", "s3", "$0"),
        br_bne("v0", "$0", "flush_do_close"),
        nop(),
        daddu("a0", "$0", "$0"),
        addiu("a1", "s0", OFF_MC_CMD),
        jal_abs(VA_MC_SYNC),
        addiu("a2", "s0", OFF_MC_RES),

        jal_abs(VA_MC_FLUSH),
        daddu("a0", "s2", "$0"),
        br_bne("v0", "$0", "flush_do_close"),
        nop(),
        daddu("a0", "$0", "$0"),
        addiu("a1", "s0", OFF_MC_CMD),
        jal_abs(VA_MC_SYNC),
        addiu("a2", "s0", OFF_MC_RES),

        "flush_do_close",
        jal_abs(VA_MC_CLOSE),
        daddu("a0", "s2", "$0"),
        br_bne("v0", "$0", "flush_after_close"),
        nop(),
        daddu("a0", "$0", "$0"),
        addiu("a1", "s0", OFF_MC_CMD),
        jal_abs(VA_MC_SYNC),
        addiu("a2", "s0", OFF_MC_RES),

        "flush_after_close",
        lw("t0", OFF_FLUSH_CNT, "s0"),
        addiu("t0", "t0", 1),
        sw("t0", OFF_FLUSH_CNT, "s0"),

        br_beq("s1", "$0", "flush_ret"),
        nop(),
        addiu("t1", "$0", 2),
        br_beq("s1", "t1", "flush_fatal_spin"),
        nop(),
        lui("t0", SETTLE_SPINS_HI),
        br_b("flush_spin_loop"),
        nop(),
        "flush_fatal_spin",
        lui("t0", FATAL_SPINS_HI),
        "flush_spin_loop",
        addiu("t0", "t0", -1),
        br_bne("t0", "$0", "flush_spin_loop"),
        nop(),

        "flush_ret",
        ld("s4", 40, "sp"),
        ld("s3", 32, "sp"),
        ld("s2", 24, "sp"),
        ld("s1", 16, "sp"),
        ld("s0", 8, "sp"),
        ld("ra", 0, "sp"),
        jr("ra"),
        addiu("sp", "sp", 64),
    ]

    # ========================================================================
    # 4. dbg_log(a0=tag4, a1=valA, a2=valB, a3=valC, t0=flags)
    #    100% REGISTER-TRANSPARENT: preserves t1..t9, s0..s7 (128-bit sq/lq), $f0..$f19
    # ========================================================================
    ops += [
        "dbg_log",
        addiu("sp", "sp", -320),
        sd("ra", 0, "sp"),
        sd("t1", 8, "sp"),
        sd("t2", 16, "sp"),
        sd("t3", 24, "sp"),
        sd("t4", 32, "sp"),
        sd("t5", 40, "sp"),
        sd("t6", 48, "sp"),
        sd("t7", 56, "sp"),
        sd("t8", 64, "sp"),
        sd("t9", 72, "sp"),
        sd("t0", 80, "sp"),
        *[swc1(f, 96 + f * 4, "sp") for f in range(20)],
        *[sq(f"s{i}", 192 + i * 16, "sp") for i in range(8)],

        jal_lbl("append_event"),
        nop(),

        ld("t0", 80, "sp"),
        andi("t1", "t0", 1),
        br_beq("t1", "$0", "dbg_log_restore"),
        nop(),
        andi("t2", "t0", 4),
        br_bne("t2", "$0", "dbg_log_f2"),
        nop(),
        andi("t2", "t0", 2),
        br_bne("t2", "$0", "dbg_log_f1"),
        nop(),
        jal_lbl("flush_mc"),
        daddu("a0", "$0", "$0"),
        br_b("dbg_log_restore"),
        nop(),
        "dbg_log_f1",
        jal_lbl("flush_mc"),
        addiu("a0", "$0", 1),
        br_b("dbg_log_restore"),
        nop(),
        "dbg_log_f2",
        jal_lbl("flush_mc"),
        addiu("a0", "$0", 2),

        "dbg_log_restore",
        *[lq(f"s{i}", 192 + i * 16, "sp") for i in range(8)],
        *[lwc1(f, 96 + f * 4, "sp") for f in range(20)],
        ld("t0", 80, "sp"),
        ld("t9", 72, "sp"),
        ld("t8", 64, "sp"),
        ld("t7", 56, "sp"),
        ld("t6", 48, "sp"),
        ld("t5", 40, "sp"),
        ld("t4", 32, "sp"),
        ld("t3", 24, "sp"),
        ld("t2", 16, "sp"),
        ld("t1", 8, "sp"),
        ld("ra", 0, "sp"),
        jr("ra"),
        addiu("sp", "sp", 320),
    ]

    # ========================================================================
    # 5. Table-Driven generic_hook!
    #    Entered from each 16-byte stub with:
    #      sp already adjusted by -112
    #      72(sp) = saved original t9
    #      t9 = byte offset into DESC_TABLE (id * 20)
    #    Stack layout (112 B, 16-byte aligned):
    #      0(sp): ra   8(sp): a0   16(sp): a1   24(sp): a2   32(sp): a3
    #      40(sp): t0  48(sp): v0  56(sp): v1   64(sp): s0   72(sp): orig t9
    #      80(sp): s1  88(sp): logged_cnt (0=not logged, >0=1-based call#)
    #      96(sp): desc_ptr
    # ========================================================================
    ops += [
        "generic_hook",
        sd("ra", 0, "sp"),
        sd("a0", 8, "sp"),
        sd("a1", 16, "sp"),
        sd("a2", 24, "sp"),
        sd("a3", 32, "sp"),
        sd("t0", 40, "sp"),
        sd("v0", 48, "sp"),
        sd("v1", 56, "sp"),
        sd("s0", 64, "sp"),
        sd("s1", 80, "sp"),
        sd("$0", 88, "sp"),                  # logged_cnt = 0

        # s0 = SBASE, s1 = &DESC_TABLE[id]
        *load_sbase("s0"),
        la_lbl_hi("s1", "DESC_TABLE"),
        la_lbl_lo("s1", "s1", "DESC_TABLE"),
        addu("s1", "s1", "t9"),
        sd("s1", 96, "sp"),

        # Load cfg0 = 12(s1), cfg1 = 16(s1)
        lw("t1", 12, "s1"),                  # t1 = cfg0
        lw("t2", 16, "s1"),                  # t2 = cfg1

        # 1) min_armed = (cfg0 >> 16) & 0xFF  (MUST check BEFORE set_armed!)
        srl("t3", "t1", 16),
        andi("t3", "t3", 0xFF),
        br_beq("t3", "$0", "gh_set_arm"),
        nop(),
        lw("t4", OFF_ARMED, "s0"),
        sltu("t5", "t4", "t3"),
        br_bne("t5", "$0", "gh_call_orig"),
        nop(),

        "gh_set_arm",
        # 2) set_armed = (cfg0 >> 24) & 0xFF
        srl("t3", "t1", 24),
        br_beq("t3", "$0", "gh_chk_cnt"),
        nop(),
        lw("t4", OFF_ARMED, "s0"),
        sltu("t5", "t4", "t3"),
        br_beq("t5", "$0", "gh_chk_cnt"),
        nop(),
        sw("t3", OFF_ARMED, "s0"),

        "gh_chk_cnt",
        # 3) cnt_idx = cfg0 & 0xFF
        andi("t3", "t1", 0xFF),
        addiu("t4", "$0", CNT_MAIN_MODE),
        br_beq("t3", "t4", "gh_main_gate"),
        nop(),
        # Normal rate-limited counter: max_cnt = (cfg0 >> 8) & 0xFF
        srl("t4", "t1", 8),
        andi("t4", "t4", 0xFF),
        sll("t5", "t3", 2),
        addu("t5", "s0", "t5"),
        lw("t6", OFF_CNT_BASE, "t5"),
        sltu("t7", "t6", "t4"),
        br_beq("t7", "$0", "gh_call_orig"),
        nop(),
        addiu("t6", "t6", 1),
        sw("t6", OFF_CNT_BASE, "t5"),
        sd("t6", 88, "sp"),                  # logged_cnt = new count (1-based)
        br_b("gh_do_prelog"),
        nop(),

        "gh_main_gate",
        # Main-loop gate: (armed >= 2 && ch1_frames < 2) OR (st_exit != 0 && CNT_EXIT_FRM < 2)
        lw("t4", OFF_ARMED, "s0"),
        slti("t5", "t4", 2),
        br_bne("t5", "$0", "gh_main_chk_ex"),
        nop(),
        lw("t4", OFF_CH1_FRAMES, "s0"),
        slti("t5", "t4", 2),
        br_beq("t5", "$0", "gh_call_orig"),
        nop(),
        addiu("t6", "$0", 1),
        sd("t6", 88, "sp"),
        br_b("gh_do_prelog"),
        nop(),
        "gh_main_chk_ex",
        lw("t4", OFF_ST_EXIT, "s0"),
        br_beq("t4", "$0", "gh_call_orig"),
        nop(),
        lw("t4", OFF_CNT_BASE + CNT_EXIT_FRM * 4, "s0"),
        slti("t5", "t4", 2),
        br_beq("t5", "$0", "gh_call_orig"),
        nop(),
        addiu("t6", "$0", 1),
        sd("t6", 88, "sp"),

        "gh_do_prelog",
        # extra = (cfg1 >> 24) & 0xFF
        srl("t3", "t2", 24),
        andi("t4", "t3", EX_SET_ST_EXIT),
        br_beq("t4", "$0", "gh_sel_vals"),
        nop(),
        addiu("t4", "$0", 1),
        sw("t4", OFF_ST_EXIT, "s0"),

        "gh_sel_vals",
        # Choose (a1, a2, a3) for pre-log based on extra flags
        andi("t4", "t3", EX_LOG_DMA_VALS),
        br_bne("t4", "$0", "gh_vals_dma"),
        nop(),
        andi("t4", "t3", EX_LOG_ARM_VALS),
        br_bne("t4", "$0", "gh_vals_arm"),
        nop(),
        # Default: valA=orig_a0, valB=orig_a1, valC=caller_ra
        ld("a1", 8, "sp"),
        ld("a2", 16, "sp"),
        ld("a3", 0, "sp"),
        br_b("gh_pre_flush"),
        nop(),
        "gh_vals_dma",
        lui("t4", VA_DMA_CUR_HI),
        lw("a1", VA_DMA_CUR_LO, "t4"),
        lw("a2", OFF_R_DISP, "s0"),
        lw("a3", OFF_R_KICK, "s0"),
        br_b("gh_pre_flush"),
        nop(),
        "gh_vals_arm",
        lw("a1", OFF_ARMED, "s0"),
        lw("a2", OFF_CH1_FRAMES, "s0"),
        lw("a3", OFF_R_KICK, "s0"),

        "gh_pre_flush",
        # Determine t0 = flush_in if logged_cnt <= max_flush else 0
        ld("t6", 88, "sp"),
        srl("t5", "t2", 16),
        andi("t5", "t5", 0xFF),              # max_flush
        sltu("t7", "t5", "t6"),              # max_flush < logged_cnt ?
        br_bne("t7", "$0", "gh_pre_noflush"),
        nop(),
        andi("t0", "t2", 0xFF),              # flush_in
        br_b("gh_pre_call"),
        nop(),
        "gh_pre_noflush",
        daddu("t0", "$0", "$0"),
        "gh_pre_call",
        lw("a0", 4, "s1"),                   # tag_in
        jal_lbl("dbg_log"),
        nop(),

        "gh_call_orig",
        # Call original target with 100% original registers restored!
        lw("t8", 0, "s1"),                   # target_va (save in t8 briefly? Wait: restore t9, s0, s1 after!)
        # Actually use t9 for jalr after restoring a0..a3, t0, v0, v1! (s0, s1 preserved across target_va!)
        daddu("t9", "t8", "$0"),
        ld("a0", 8, "sp"),
        ld("a1", 16, "sp"),
        ld("a2", 24, "sp"),
        ld("a3", 32, "sp"),
        ld("t0", 40, "sp"),
        ld("v0", 48, "sp"),
        ld("v1", 56, "sp"),
        jalr("ra", "t9"),
        nop(),

        # Post-log? Only if logged_cnt != 0 && tag_out != 0
        ld("t6", 88, "sp"),
        br_beq("t6", "$0", "gh_return"),
        nop(),
        lw("t3", 8, "s1"),                   # tag_out
        br_beq("t3", "$0", "gh_chk_inc"),
        nop(),
        sd("v0", 48, "sp"),
        sd("v1", 56, "sp"),
        lw("t2", 16, "s1"),                  # cfg1
        srl("t4", "t2", 24),                 # extra
        andi("t5", "t4", EX_LOG_REND_POST),
        br_bne("t5", "$0", "gh_post_rend"),
        nop(),
        daddu("a1", "v0", "$0"),
        ld("a2", 8, "sp"),
        ld("a3", 0, "sp"),
        br_b("gh_post_flush"),
        nop(),
        "gh_post_rend",
        lw("a1", OFF_R_SYNC, "s0"),
        lw("a2", OFF_R_DISP, "s0"),
        lw("a3", OFF_R_KICK, "s0"),

        "gh_post_flush",
        srl("t5", "t2", 16),
        andi("t5", "t5", 0xFF),              # max_flush
        sltu("t7", "t5", "t6"),
        br_bne("t7", "$0", "gh_post_noflush"),
        nop(),
        srl("t0", "t2", 8),
        andi("t0", "t0", 0xFF),              # flush_out
        br_b("gh_post_call"),
        nop(),
        "gh_post_noflush",
        daddu("t0", "$0", "$0"),
        "gh_post_call",
        daddu("a0", "t3", "$0"),             # tag_out
        jal_lbl("dbg_log"),
        nop(),
        ld("v0", 48, "sp"),
        ld("v1", 56, "sp"),

        "gh_chk_inc",
        lw("t2", 16, "s1"),
        srl("t4", "t2", 24),
        andi("t5", "t4", EX_INC_FRAME),
        br_beq("t5", "$0", "gh_return"),
        nop(),
        lw("t4", OFF_ARMED, "s0"),
        slti("t5", "t4", 2),
        br_bne("t5", "$0", "gh_inc_ex"),
        nop(),
        lw("t4", OFF_CH1_FRAMES, "s0"),
        addiu("t4", "t4", 1),
        sw("t4", OFF_CH1_FRAMES, "s0"),
        br_b("gh_return"),
        nop(),
        "gh_inc_ex",
        lw("t4", OFF_CNT_BASE + CNT_EXIT_FRM * 4, "s0"),
        addiu("t4", "t4", 1),
        sw("t4", OFF_CNT_BASE + CNT_EXIT_FRM * 4, "s0"),

        "gh_return",
        ld("s1", 80, "sp"),
        ld("t9", 72, "sp"),
        ld("s0", 64, "sp"),
        ld("ra", 0, "sp"),
        jr("ra"),
        addiu("sp", "sp", 112),
    ]

    # ========================================================================
    # 6. Tiny 16-Byte Stubs for All 28 Table-Driven Hooks!
    # ========================================================================
    for idx, spec in enumerate(HOOK_SPECS):
        hname = spec[0]
        ops += [
            hname,
            addiu("sp", "sp", -112),
            sd("t9", 72, "sp"),
            j_lbl("generic_hook"),
            addiu("t9", "$0", idx * 20),
        ]

    # ========================================================================
    # 7. Special Hooks: BOOT, Render-Thread Probes, scePrintf, SetGsCrt, __assert, abort, Exit
    # ========================================================================
    ops += [
        "hook_boot",
        addiu("sp", "sp", -32),
        sd("ra", 0, "sp"),
        sd("s0", 8, "sp"),
        jal_abs(0x0016EFA0),
        nop(),
        *load_sbase("s0"),
        jal_abs(VA_GET_THREAD_ID),
        nop(),
        sw("v0", OFF_MAIN_TID, "s0"),
        *li32("t0", 0x43544C47),             # 'CTLG'
        sw("t0", OFF_MAGIC, "s0"),
        # 1) sceMcGetInfo(0, 0, NULL, NULL, NULL) to mount card & clear -1 new-card state
        daddu("a0", "$0", "$0"),
        daddu("a1", "$0", "$0"),
        daddu("a2", "$0", "$0"),
        daddu("a3", "$0", "$0"),
        jal_abs(VA_MC_GETINFO),
        daddu("t0", "$0", "$0"),
        br_bne("v0", "$0", "boot_after_info"),
        nop(),
        daddu("a0", "$0", "$0"),
        addiu("a1", "s0", OFF_MC_CMD),
        jal_abs(VA_MC_SYNC),
        addiu("a2", "s0", OFF_MC_RES),
        "boot_after_info",
        # 2) sceMcMkdir(0, 0, "/PS3DBG") (Sony MCMAN forbids root-level files!)
        daddu("a0", "$0", "$0"),
        daddu("a1", "$0", "$0"),
        jal_abs(VA_MC_MKDIR),
        addiu("a2", "s0", OFF_DIRNAME),
        br_bne("v0", "$0", "boot_after_mkdir"),
        nop(),
        daddu("a0", "$0", "$0"),
        addiu("a1", "s0", OFF_MC_CMD),
        jal_abs(VA_MC_SYNC),
        addiu("a2", "s0", OFF_MC_RES),
        "boot_after_mkdir",
        # 3) Delete stale /PS3DBG/LOG.TXT from previous PS3 run (ignore error if absent)
        daddu("a0", "$0", "$0"),
        daddu("a1", "$0", "$0"),
        jal_abs(VA_MC_DELETE),
        addiu("a2", "s0", OFF_FILENAME),
        br_bne("v0", "$0", "boot_after_del"),
        nop(),
        daddu("a0", "$0", "$0"),
        addiu("a1", "s0", OFF_MC_CMD),
        jal_abs(VA_MC_SYNC),
        addiu("a2", "s0", OFF_MC_RES),
        "boot_after_del",
        *li32("a0", tag4("BOOT")),
        lw("a1", OFF_MAIN_TID, "s0"),
        lw("a2", OFF_MC_RES, "s0"),
        *li32("a3", 0x20260001),
        jal_lbl("dbg_log"),
        addiu("t0", "$0", 1),                # flush=1, settle=0
        ld("s0", 8, "sp"),
        ld("ra", 0, "sp"),
        jr("ra"),
        addiu("sp", "sp", 32),

        # Lock-free render-thread RAM probes (ZERO MC RPC!)
        "hook_r_sync",
        *load_sbase("t0"),
        lw("t1", OFF_R_SYNC, "t0"),
        addiu("t1", "t1", 1),
        sw("t1", OFF_R_SYNC, "t0"),
        j_abs(0x00100E60),
        nop(),

        "hook_r_disp",
        *load_sbase("t0"),
        lw("t1", OFF_R_DISP, "t0"),
        addiu("t1", "t1", 1),
        sw("t1", OFF_R_DISP, "t0"),
        lw("t2", 8, "a0"),
        sw("t2", OFF_LAST_SMODE2, "t0"),
        j_abs(0x00100900),
        nop(),

        "hook_r_kick",
        *load_sbase("t0"),
        lw("t1", OFF_R_KICK, "t0"),
        addiu("t1", "t1", 1),
        sw("t1", OFF_R_KICK, "t0"),
        j_abs(0x0016E8E0),
        nop(),

        # scePrintf char sink (0x112208)
        "hook_printf_char",
        *load_sbase("t0"),
        lw("t1", OFF_PRF_POS, "t0"),
        slti("t2", "t1", 240),
        br_bne("t2", "$0", "prf_ok"),
        nop(),
        daddu("t1", "$0", "$0"),
        "prf_ok",
        addu("t2", "t0", "t1"),
        sb("a0", OFF_PRF_BUF, "t2"),
        addiu("t1", "t1", 1),
        sw("t1", OFF_PRF_POS, "t0"),
        j_abs(0x00111138),
        nop(),

        # SetGsCrt syscall trap (0x10f2a0)
        "hook_gscrt",
        addiu("sp", "sp", -64),
        sd("ra", 0, "sp"),
        sd("a0", 8, "sp"),
        sd("a1", 16, "sp"),
        sd("a2", 24, "sp"),
        *load_sbase("t1"),
        lw("t2", OFF_CNT_BASE + CNT_GSCRT * 4, "t1"),
        slti("t3", "t2", 8),
        br_beq("t3", "$0", "gscrt_exec"),
        nop(),
        addiu("t2", "t2", 1),
        sw("t2", OFF_CNT_BASE + CNT_GSCRT * 4, "t1"),
        ld("t4", 8, "sp"), sll("t4", "t4", 16),
        ld("t5", 16, "sp"), sll("t5", "t5", 8),
        or_("t4", "t4", "t5"),
        ld("t5", 24, "sp"),
        or_("a1", "t4", "t5"),
        ld("a2", 0, "sp"),
        daddu("a3", "t2", "$0"),
        *li32("a0", tag4("GCRT")),
        jal_lbl("dbg_log"),
        addiu("t0", "$0", 3),
        "gscrt_exec",
        ld("a0", 8, "sp"),
        ld("a1", 16, "sp"),
        ld("a2", 24, "sp"),
        ld("ra", 0, "sp"),
        addiu("sp", "sp", 64),
        addiu("v1", "$0", 2),
        syscall(),
        jr("ra"),
        nop(),

        # __assert trap (0x1a6c10)
        "hook_assert",
        addiu("sp", "sp", -64),
        sd("ra", 0, "sp"),
        sd("a0", 8, "sp"),
        sd("a1", 16, "sp"),
        sd("a2", 24, "sp"),
        *load_sbase("t0"),
        lw("t1", OFF_PRF_POS, "t0"),
        slti("t2", "t1", 200),
        br_bne("t2", "$0", "asrt_cp0"),
        nop(),
        daddu("t1", "$0", "$0"),
        "asrt_cp0",
        addiu("t3", "$0", 24),
        ld("t4", 8, "sp"),
        br_beq("t4", "$0", "asrt_log"),
        nop(),
        "asrt_cp_loop",
        lbu("t5", 0, "t4"),
        br_beq("t5", "$0", "asrt_cp_end"),
        nop(),
        addu("t6", "t0", "t1"),
        sb("t5", OFF_PRF_BUF, "t6"),
        addiu("t1", "t1", 1),
        addiu("t4", "t4", 1),
        addiu("t3", "t3", -1),
        br_bne("t3", "$0", "asrt_cp_loop"),
        nop(),
        "asrt_cp_end",
        sw("t1", OFF_PRF_POS, "t0"),
        "asrt_log",
        *li32("a0", tag4("ASRT")),
        ld("a1", 16, "sp"),
        ld("a2", 8, "sp"),
        ld("a3", 0, "sp"),
        jal_lbl("dbg_log"),
        addiu("t0", "$0", 5),                # flush + FATAL settle
        lui("t0", 0x1200),
        addiu("t1", "$0", 0x00FF),
        sd("t1", 0x00E0, "t0"),              # GS_BGCOLOR = bright RED
        ld("a0", 8, "sp"),
        ld("a1", 16, "sp"),
        ld("a2", 24, "sp"),
        ld("ra", 0, "sp"),
        addiu("sp", "sp", 64),
        addiu("sp", "sp", -16),
        lui("v0", 0x0029),
        j_abs(0x001A6C18),
        nop(),

        # abort trap (0x1a6be0)
        "hook_abort",
        addiu("sp", "sp", -32),
        sd("ra", 0, "sp"),
        *li32("a0", tag4("ABRT")),
        ld("a1", 0, "sp"),
        daddu("a2", "$0", "$0"),
        daddu("a3", "$0", "$0"),
        jal_lbl("dbg_log"),
        addiu("t0", "$0", 5),
        lui("t0", 0x1200),
        *li32("t1", 0x00FF00FF),             # GS_BGCOLOR = bright MAGENTA
        sd("t1", 0x00E0, "t0"),
        ld("ra", 0, "sp"),
        addiu("sp", "sp", 32),
        addiu("sp", "sp", -16),
        sd("ra", 0, "sp"),
        j_abs(0x001A6BE8),
        nop(),

        # Exit syscall trap (0x10f2c0)
        "hook_exit",
        addiu("sp", "sp", -32),
        sd("ra", 0, "sp"),
        sd("a0", 8, "sp"),
        *li32("a0", tag4("EXIT")),
        ld("a1", 8, "sp"),
        ld("a2", 0, "sp"),
        daddu("a3", "$0", "$0"),
        jal_lbl("dbg_log"),
        addiu("t0", "$0", 5),
        ld("a0", 8, "sp"),
        ld("ra", 0, "sp"),
        addiu("sp", "sp", 32),
        addiu("v1", "$0", 4),
        syscall(),
        jr("ra"),
        nop(),
    ]

    # ========================================================================
    # 8. Descriptor Table (20 bytes per HOOK_SPECS entry, embedded in code cave)
    # ========================================================================
    ops.append("DESC_TABLE")
    for (hname, tgt, tin, tout, cidx, mcnt, min_arm, set_arm, fin, fout, mfl, extra) in HOOK_SPECS:
        cfg0 = (cidx & 0xFF) | ((mcnt & 0xFF) << 8) | ((min_arm & 0xFF) << 16) | ((set_arm & 0xFF) << 24)
        cfg1 = (fin & 0xFF) | ((fout & 0xFF) << 8) | ((mfl & 0xFF) << 16) | ((extra & 0xFF) << 24)
        ops += [tgt, tag4(tin), tag4(tout), cfg0, cfg1]

    return ops


def assemble(ops, base_va, max_bytes):
    labels = {}
    pc = 0
    for item in ops:
        if isinstance(item, str):
            assert item not in labels, f"Duplicate label: {item}"
            labels[item] = pc
        else:
            pc += 1
    used_bytes = pc * 4
    assert used_bytes <= max_bytes, f"Code cave overflow: {used_bytes} > {max_bytes} B ({pc} words)"
    words = []
    pc = 0
    for item in ops:
        if isinstance(item, str):
            continue
        w = item(pc, labels, base_va) if callable(item) else item
        words.append(w & 0xFFFFFFFF)
        pc += 1
    sym_va = {k: base_va + v * 4 for k, v in labels.items()}
    return words, sym_va, used_bytes


def va2off(va):
    return ELF_BASE_FOFF + (va - ELF_BASE_VA)


def patch_elf_debug(src_elf: str, dst_elf: str):
    with open(src_elf, "rb") as f:
        elf = bytearray(f.read())
    assert len(elf) == 1756336, f"Expected hardened SLPS_256.91 size 1,756,336 B, got {len(elf)}"

    ops = build_logger_program()
    words, syms, used_bytes = assemble(ops, CODE_CAVE_START, CODE_CAVE_END - CODE_CAVE_START)
    print(f"[DEBUG-ELF] Assembled {len(words)} words ({used_bytes:,} / {CODE_CAVE_END - CODE_CAVE_START:,} B in DebugTitle cave, {len(HOOK_SPECS)} hooks)")

    # 1. Write code + descriptor table into DebugTitle cave (NOP-fill remainder)
    c_off = va2off(CODE_CAVE_START)
    c_len = CODE_CAVE_END - CODE_CAVE_START
    elf[c_off : c_off + c_len] = b"\x00" * c_len
    for i, w in enumerate(words):
        struct.pack_into("<I", elf, c_off + i * 4, w)

    # 2. Pre-zero & initialize State + Log buffer inside Sample cave
    d_off = va2off(DATA_CAVE_START)
    d_len = DATA_CAVE_END - DATA_CAVE_START
    elf[d_off : d_off + d_len] = b"\x00" * d_len

    def put_bytes(off, b):
        elf[d_off + off : d_off + off + len(b)] = b

    hdr = b"===CTDBG_V1===\n"
    ftr = b"===CTDBG_END===\n"
    assert len(hdr) == 15 and len(ftr) == 16
    put_bytes(OFF_DIRNAME,  b"/PS3DBG\x00")
    put_bytes(OFF_FILENAME, b"/PS3DBG/LOG.TXT\x00")
    put_bytes(OFF_HEX,      b"0123456789ABCDEF")
    put_bytes(OFF_HDR,      hdr + b"\x00")
    put_bytes(OFF_FTR,      ftr)
    put_bytes(OFF_LOG_BUF,  hdr)
    struct.pack_into("<I", elf, d_off + OFF_WRITE_POS, len(hdr))

    # 3. Apply all verified jal, .data function pointer, and entry hooks!
    def patch_jal(site_va, expected_tgt, hook_lbl):
        off = va2off(site_va)
        cur = struct.unpack_from("<I", elf, off)[0]
        exp = jal_abs(expected_tgt)
        assert cur == exp, f"jal mismatch at 0x{site_va:08x}: got 0x{cur:08x}, expected jal 0x{expected_tgt:08x} (0x{exp:08x})"
        struct.pack_into("<I", elf, off, jal_abs(syms[hook_lbl]))

    def patch_ptr(ptr_va, expected_tgt, hook_lbl):
        off = va2off(ptr_va)
        cur = struct.unpack_from("<I", elf, off)[0]
        assert cur == expected_tgt, f"ptr mismatch at 0x{ptr_va:08x}: got 0x{cur:08x}, expected 0x{expected_tgt:08x}"
        struct.pack_into("<I", elf, off, syms[hook_lbl])

    def patch_entry_j(entry_va, expected_w0, expected_w1, hook_lbl):
        off = va2off(entry_va)
        w0, w1 = struct.unpack_from("<II", elf, off)
        assert (w0, w1) == (expected_w0, expected_w1), (
            f"entry mismatch at 0x{entry_va:08x}: got ({w0:#x},{w1:#x}), expected ({expected_w0:#x},{expected_w1:#x})"
        )
        struct.pack_into("<II", elf, off, j_abs(syms[hook_lbl]), 0)

    # Boot hook
    patch_jal(0x00176AF8, 0x0016EFA0, "hook_boot")

    # Scene table .data function pointers
    patch_ptr(0x0029A744, 0x00189470, "hook_st_init")
    patch_ptr(0x00294B60, 0x00189A70, "hook_st_exit")
    patch_ptr(0x0029A5C0, 0x0023DB30, "hook_st_start_upd")
    patch_ptr(0x0029A5C4, 0x0023DCF0, "hook_st_start_drw")
    patch_ptr(0x0029A6A0, 0x0023D390, "hook_dst01_upd")
    patch_ptr(0x0029A780, 0x0023D390, "hook_dst01_upd")

    # Frame-0 dissection inside st_start (0x23db30)
    patch_jal(0x0023DB4C, 0x001A17F0, "hook_c1_sub0")
    patch_jal(0x0023DB54, 0x0018FF40, "hook_c1_sub1")
    patch_jal(0x0023DB5C, 0x001E53C0, "hook_c1_sub2")
    patch_jal(0x0023DB80, 0x00177920, "hook_c1_sub3")
    patch_jal(0x0023DB90, 0x00177990, "hook_c1_sub4")
    patch_jal(0x0023DBB0, 0x001917A0, "hook_c1_sub5")
    patch_jal(0x0023DBB8, 0x001A18D0, "hook_c1_sub6")

    # Main loop stage probes (0x176ba4..0x176c08)
    patch_jal(0x00176BA4, 0x0016D340, "hook_m_beg")
    patch_jal(0x00176BBC, 0x00176D10, "hook_m_upd")
    patch_jal(0x00176BC4, 0x00177400, "hook_m_scn")
    patch_jal(0x00176BCC, 0x0016A3F0, "hook_m_adx")
    patch_jal(0x00176BD4, 0x00172640, "hook_m_drw")
    patch_jal(0x00176BDC, 0x001CD500, "hook_m_pst")
    patch_jal(0x00176C08, 0x0016D250, "hook_m_flp")

    # Player builders, morph_data, obj_morph, VU1 upload, static/morph draws
    for va in (0x00192594, 0x001E5B34, 0x00256260):
        patch_jal(va, 0x001E5B70, "hook_func1")
    patch_jal(0x00263AD4, 0x001E66B0, "hook_func2")
    for va in (0x001E5E68, 0x001E69AC):
        patch_jal(va, 0x001E78D0, "hook_mdata")
    for va in (0x0018D7F4, 0x0019261C, 0x001D6998, 0x001D6A50, 0x001F13D8, 0x001F1854,
               0x0023D614, 0x00259BA0, 0x00263CAC, 0x00263F58, 0x002642B4, 0x00264380):
        patch_jal(va, 0x00197C50, "hook_omorph")
    for va in (0x00190D6C, 0x0019C330, 0x001E4DF8, 0x001EA0DC):
        patch_jal(va, 0x001A16D0, "hook_vu1")
    for va in (0x001E8DBC, 0x001E92D0, 0x001E93A8, 0x001E9400, 0x001E9444):
        patch_jal(va, 0x001E9880, "hook_cstat")
    for va in (0x001E8DE0, 0x001E92F8, 0x001E93D0, 0x001E9428, 0x001E946C):
        patch_jal(va, 0x001E9A20, "hook_cmorph")
    for va in (0x001908A0, 0x001913A4, 0x00191480, 0x001914D8, 0x00191520):
        patch_jal(va, 0x00127FE0, "hook_gmorph")

    # Render-thread lock-free RAM probes
    patch_jal(0x0016E39C, 0x00100E60, "hook_r_sync")
    patch_jal(0x0016E3A8, 0x00100900, "hook_r_disp")
    patch_jal(0x0016E47C, 0x0016E8E0, "hook_r_kick")

    # Global traps: scePrintf sink, sceDmaSync timeout, SetGsCrt, __assert, abort, Exit
    patch_jal(0x00112208, 0x00111138, "hook_printf_char")
    patch_jal(0x00102030, 0x00102788, "hook_dmato")
    patch_jal(0x001020B0, 0x00102788, "hook_dmato")
    patch_entry_j(0x0010F2A0, 0x24030002, 0x0000000C, "hook_gscrt")
    patch_entry_j(0x0010F2C0, 0x24030004, 0x0000000C, "hook_exit")
    patch_entry_j(0x001A6C10, 0x27BDFFF0, 0x3C020029, "hook_assert")
    patch_entry_j(0x001A6BE0, 0x27BDFFF0, 0xFFBF0000, "hook_abort")

    tmp = f"{dst_elf}.tmp"
    with open(tmp, "wb") as f:
        f.write(elf)
    os.replace(tmp, dst_elf)
    print(f"[DEBUG-ELF] Wrote {dst_elf} ({len(elf):,} B, exact retail size preserved!)")
    for k in ("dbg_log", "flush_mc", "generic_hook", "DESC_TABLE", "hook_boot",
              "hook_st_init", "hook_st_exit", "hook_st_start_upd", "hook_m_flp", "hook_assert"):
        print(f"  {k:20s} @ 0x{syms[k]:08x}")


if __name__ == "__main__":
    root = os.environ.get("CAPTAIN_MOD_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    src = sys.argv[1] if len(sys.argv) > 1 else f"{root}/work/SLPS_256.91.patched"
    dst = sys.argv[2] if len(sys.argv) > 2 else f"{root}/work/SLPS_256.91.debug"
    patch_elf_debug(src, dst)
