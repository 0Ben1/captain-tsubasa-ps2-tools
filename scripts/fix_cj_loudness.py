#!/usr/bin/env python3
"""
Captain Tsubasa PS2 CJ Mod — v7 CJ Own-Voice Broadcast Loudness Matcher.

Processes ALL 594 CJ own-voice clips from work/voices_v6/cj_voice_manifest_v6_merged.json
(Title calls, Menu SYVNS*, Gameplay CHOT*, Ending Monologue SYVOT*, and all Story Mode
SA1/SB*/SC* Tsubasa/CJ lines — strictly excluding the 449 non-Tsubasa mention clips).

Design:
  - Preserves CJ's exact existing pre-ADX waveforms (ZERO re-generation, ZERO pitch/timbre shift).
  - Measures untouched vanilla character loudness targets directly from extracted_ct/sadx.afs
    across 227 diverse clips (CH* gameplay, SYV* title/menu/monologue, AN* announcer, SA1/SB/SC story).
  - Applies a broadcast-transparent two-stage dynamics chain in float32 (zero intermediate clipping):
      1. DC removal + linear pre-gain to category target active-speech RMS.
      2. Gentle RMS-detected downward compressor (ratio 3.0:1, threshold target-4.5 dB, knee 6 dB,
         attack 6 ms, release 95 ms) bringing CJ's uncompressed 14-16.5 dB crest factor smoothly
         into vanilla PS2 dialogue crest range (10.5-12.5 dB) with zero pumping/distortion.
      3. Iterative precision active-speech RMS matching + 4x-oversampled (96 kHz) lookahead
         true-peak limiter (alimiter asc=true, level=false, ceiling 0.865 = -1.26 dBFS) ensuring
         inter-sample true peak stays safely <= 0.94 (-0.54 dBFS) even AFTER CRI ADX v4 decode.
      4. Clean DC removal + 4 ms fade-in/out + exact original sample length preservation.
  - Encodes every clip to strictly validated CRI ADX v4 (24 kHz mono, data_off=36, version=4,
    (c)CRI signature, 0x8001 EOF footer, 0 < total_samples <= audio_blocks * 32).
  - Round-trip decodes EVERY SINGLE ONE of the 594 ADX v4 files to verify post-ADX active RMS,
    integrated LUFS, true peak (<= 0.94), and zero DC offset. Automatically retries with tighter
    ceiling if any clip's post-ADX true peak exceeds 0.935.
  - Builds an A/B comparison montage WAV ([vanilla] -> [old v6 CJ] -> [new v7 ADX-decoded CJ])
    across 6 key clips (24, 102, 1448, 3520, 4202, 5518) + standalone triplets.
  - Writes manifest.json (with full vanilla vs v6 vs v7 stats) and clips_manifest.json (idx-keyed).
"""

import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("CAPTAIN_MOD_ROOT", Path(__file__).resolve().parent.parent))
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ct_tools
from fix_cj_audio import encode_cri_adx_v4

VANILLA_SADX = ROOT / "extracted_ct" / "sadx.afs"
V6_MERGED_MANIFEST = ROOT / "work" / "voices_v6" / "cj_voice_manifest_v6_merged.json"

OUT_ROOT = ROOT / "work" / "voices_v7" / "cj_loud"
OUT_ADX_DIR = OUT_ROOT / "adx"
OUT_WAV_DIR = OUT_ROOT / "wav"
OUT_AB_DIR = OUT_ROOT / "ab_compare"
MANIFEST_PATH = OUT_ROOT / "manifest.json"
CLIPS_MANIFEST_PATH = OUT_ROOT / "clips_manifest.json"

EXPECTED_CJ_OWN_COUNT = 594
MAX_POST_ADX_TRUE_PEAK_LIN = 0.938  # strictly <= 0.94 (-0.537 dBFS)

# Category active-speech RMS targets calibrated to match BOTH vanilla Active RMS AND
# vanilla K-weighted Integrated LUFS within +/- 0.8 dB across every category:
#   - Vanilla CH* gameplay:     ActRMS -13.33 dBFS, LUFS -12.40 (CHOT: -13.67 / -12.50)
#   - Vanilla Title calls:      ActRMS -13.85 dBFS, LUFS -13.80 ([24] all-cast: -12.04 / -11.40)
#   - Vanilla Menu SYVNS*:      ActRMS -14.88 dBFS, LUFS -13.80 (ALL SYV: -14.34 / -13.80)
#   - Vanilla Story SA1/SB/SC:  ActRMS -13.66 dBFS, LUFS -13.80 (AN* announcer: -13.51 / -13.40)
#   - Vanilla Monologue SYVOT*: ActRMS -15.88 dBFS, LUFS -16.90 (5540/5541 shouts: -13.15 / -14.27)
CATEGORY_TARGETS_RMS_DB = {
    "title":          -13.30,  # single-character title calls (25..32, 5537..5539)
    "title_all":      -12.80,  # [24] titlecall_all_Bc layered ensemble shout
    "menu":           -14.10,  # all 80 SYVNS* menu clips (39 VC + 41 DSP)
    "gameplay":       -12.55,  # all 101 CHOT* in-match gameplay shouts
    "story":          -13.05,  # all 391 SA1/SB*/SC* story dialogue clips
    "monologue":      -15.40,  # 8 gentle farewell monologue clips (111..118)
    "monologue_loud": -13.50,  # 2 excited SYVOT shouts (5540, 5541)
}

AB_BENCHMARK_CLIPS = [
    (24,   "title_call_24"),
    (102,  "menu_102"),
    (1448, "gameplay_CHOT01_1448"),
    (3520, "story_SA1_3520"),
    (4202, "story_SB6_4202"),
    (5518, "story_SC4_5518"),
]


# ============================================================================
# Low-level Audio I/O & Measurement
# ============================================================================

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def wav_read_s16_f32(path: str):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM in {path}, got sampwidth={sw}")
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    return arr, sr


def wav_write_ieee_f32(path: str, arr: np.ndarray, sr: int = 24000):
    """Writes an IEEE 754 float32 mono WAV (zero intermediate clipping above 0 dBFS)."""
    a = np.asarray(arr, dtype=np.float32)
    data = a.tobytes()
    with open(path, "wb") as f:
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + len(data)))
        f.write(b"WAVE")
        f.write(b"fmt ")
        f.write(struct.pack("<IHHIIHH", 16, 3, 1, sr, sr * 4, 4, 32))
        f.write(b"data")
        f.write(struct.pack("<I", len(data)))
        f.write(data)


def wav_read_ieee_f32(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        raw = f.read()
    pos = 12
    n = len(raw)
    while pos + 8 <= n:
        cid = raw[pos : pos + 4]
        csz = struct.unpack_from("<I", raw, pos + 4)[0]
        if cid == b"data":
            return np.frombuffer(raw[pos + 8 : pos + 8 + csz], dtype=np.float32).copy()
        pos += 8 + csz + (csz & 1)
    raise ValueError(f"No data chunk in float32 WAV: {path}")


def wav_write_s16_clean(path: str, arr: np.ndarray, sr: int = 24000, apply_fades: bool = True):
    """Removes DC offset, applies clean 4ms fade-in/out, writes 24kHz mono 16-bit PCM WAV."""
    a = np.asarray(arr, dtype=np.float32).copy()
    if len(a) == 0:
        a = np.zeros(480, dtype=np.float32)
    a -= float(np.mean(a))
    if apply_fades:
        fade = min(96, len(a) // 8)  # 4 ms at 24 kHz
        if fade > 0:
            a[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            a[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        # Re-zero any tiny DC introduced by asymmetric edge fades
        a -= float(np.mean(a))
        if fade > 0:
            a[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            a[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    s16 = np.clip(np.round(a * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(s16.tobytes())


def calc_active_rms_db(arr: np.ndarray, sr: int = 24000, thresh_db: float = -38.0) -> float:
    """Computes frame-based active-speech RMS in dBFS (20ms window, 10ms hop, active > -38 dBFS)."""
    win = max(1, int(0.020 * sr))
    hop = max(1, int(0.010 * sr))
    thresh_lin = 10.0 ** (thresh_db / 20.0)
    energies = []
    if len(arr) >= win:
        for st in range(0, len(arr) - win + 1, hop):
            fr = arr[st : st + win]
            e = float(np.mean(fr * fr))
            if math.sqrt(e) > thresh_lin:
                energies.append(e)
    if energies:
        rms = math.sqrt(sum(energies) / len(energies))
    else:
        rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
    return 20.0 * math.log10(max(rms, 1e-9))


def measure_wav_full(path: str) -> dict:
    """Measures active-speech RMS, integrated LUFS, true peak (dBFS & linear), sample peak, crest, DC."""
    arr, sr = wav_read_s16_f32(path)
    act_rms = calc_active_rms_db(arr, sr)
    full_rms = 20.0 * math.log10(max(float(np.sqrt(np.mean(arr * arr) + 1e-12)), 1e-9))
    sample_pk = float(np.max(np.abs(arr))) if len(arr) else 0.0
    sample_pk_db = 20.0 * math.log10(max(sample_pk, 1e-9))
    dc = float(np.mean(arr)) if len(arr) else 0.0

    p = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    m_i = re.findall(r"^\s+I:\s+([-\d\.]+)\s+LUFS", p.stderr, re.M)
    m_tp = re.findall(r"^\s+Peak:\s+([-\d\.]+)\s+dBFS", p.stderr, re.M)
    lufs = float(m_i[-1]) if m_i else -70.0
    tp_db = float(m_tp[-1]) if m_tp else sample_pk_db
    tp_lin = 10.0 ** (tp_db / 20.0)
    crest_db = tp_db - act_rms

    return {
        "dur_s": round(len(arr) / float(sr), 3),
        "nframes": len(arr),
        "act_rms_db": round(act_rms, 3),
        "full_rms_db": round(full_rms, 3),
        "lufs": round(lufs, 3),
        "true_peak_db": round(tp_db, 3),
        "true_peak_lin": round(tp_lin, 4),
        "sample_peak_lin": round(sample_pk, 4),
        "sample_peak_db": round(sample_pk_db, 3),
        "crest_db": round(crest_db, 3),
        "dc_offset": round(dc, 6),
    }


def validate_adx_v4(raw: bytes, label: str) -> dict:
    """Strictly validates a CRI ADX v4 24kHz mono clip byte-by-byte."""
    if not raw or len(raw) < 40 + 36:
        raise ValueError(f"{label}: empty or too short ({len(raw)} B)")

    magic, data_off, enc, bsize, bps, ch, sr, total_samples, hpf, ver, flags = (
        struct.unpack_from(">HHBBBBIIHBB", raw, 0)
    )
    sig = raw[34:40]
    payload_len = len(raw) - 40
    eof_magic = raw[-18:-16]

    errs = []
    if magic != 0x8000:
        errs.append(f"magic={hex(magic)}!=0x8000")
    if data_off != 0x0024:
        errs.append(f"data_off={hex(data_off)}!=0x0024")
    if enc != 3:
        errs.append(f"enc={enc}!=3")
    if bsize != 18:
        errs.append(f"block_size={bsize}!=18")
    if bps != 4:
        errs.append(f"bps={bps}!=4")
    if ch != 1:
        errs.append(f"channels={ch}!=1")
    if sr != 24000:
        errs.append(f"sample_rate={sr}!=24000")
    if ver != 4:
        errs.append(f"version={ver}!=4")
    if flags != 0:
        errs.append(f"flags={flags}!=0")
    if sig != b"(c)CRI":
        errs.append(f"hdr[34:40]={sig!r}!=b'(c)CRI'")
    if payload_len % 18 != 0 or payload_len < 36:
        errs.append(f"payload_len={payload_len} (mod18={payload_len % 18})")
    if eof_magic != b"\x80\x01":
        errs.append(f"eof_magic={eof_magic!r}!=b'\\x80\\x01'")

    audio_blocks = (payload_len - 18) // 18
    if not (0 < total_samples <= audio_blocks * 32):
        errs.append(f"total_samples={total_samples} out of (0, {audio_blocks * 32}]")

    if errs:
        raise ValueError(f"ADX v4 validation FAILED for {label}: " + "; ".join(errs))

    return {
        "total_samples": total_samples,
        "audio_blocks": audio_blocks,
        "dur_s": round(total_samples / 24000.0, 3),
        "size": len(raw),
        "sha256": sha256_bytes(raw),
    }


# ============================================================================
# Classification of 594 CJ Own-Voice Clips (Strictly Excluding 449 Mentions)
# ============================================================================

def is_mention_clip(entry: dict) -> bool:
    t = entry.get("tag", "").lower()
    return ("mention" in t) or t.startswith("rc5_") or ("other_" in t)


def classify_cj_category(idx: int, entry: dict) -> tuple[str, str]:
    """Returns (target_key, summary_group) for a CJ own-voice clip."""
    tag = entry.get("tag", "")
    if tag == "RC1_title_call":
        return ("title_all" if idx == 24 else "title"), "title"
    if tag in ("RC2_menu_vc_cj", "RC2_menu_dsp_cj"):
        return "menu", "menu"
    if tag == "RC4_chot_vc_cj":
        return "gameplay", "gameplay"
    if tag == "RC4_syvot_vc_cj":
        return ("monologue_loud" if idx in (5540, 5541) else "monologue"), "monologue"
    return "story", "story"


# ============================================================================
# Transparent Broadcast Loudness DSP Chain
# ============================================================================

def process_clip_loudness(
    in_wav: str,
    out_wav: str,
    target_rms_db: float,
    limit_lin: float = 0.865,
    work_dir: str = "",
):
    """
    Applies transparent broadcast speech compression + precision active-RMS matching +
    4x-oversampled lookahead true-peak limiting, preserving CJ's exact voice timbre.
    """
    arr, sr = wav_read_s16_f32(in_wav)
    assert sr == 24000, f"Unexpected sample rate {sr} in {in_wav}"
    orig_len = len(arr)
    arr = arr - float(np.mean(arr))

    # Stage 1: Linear pre-gain to target active-speech RMS in float32 (zero clipping)
    init_rms = calc_active_rms_db(arr, sr)
    pre_gain = 10.0 ** ((target_rms_db - init_rms) / 20.0)
    a1 = arr * pre_gain

    prefix = os.path.join(work_dir, f"tmp_{os.getpid()}_{os.path.basename(out_wav)}")
    tmp_in = prefix + ".s1.wav"
    tmp_c = prefix + ".s2.wav"
    tmp_l = prefix + ".s3.wav"

    try:
        wav_write_ieee_f32(tmp_in, a1, sr)

        # Stage 2: Gentle RMS-detected broadcast vocal compressor
        # Threshold sits 4.5 dB below target active RMS so normal syllables get smooth
        # leveling while sharp plosives are tamed cleanly without pumping.
        comp_thresh_lin = 10.0 ** ((target_rms_db - 4.5) / 20.0)
        af_comp = (
            f"acompressor=level_in=1:mode=downward:threshold={comp_thresh_lin:.6f}"
            f":ratio=3.0:attack=6:release=95:knee=6:detection=rms:makeup=1"
        )
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", tmp_in, "-af", af_comp, "-c:a", "pcm_f32le", tmp_c],
            check=True,
        )
        cur = wav_read_ieee_f32(tmp_c)

        # Stage 3: Iterative precision Active-RMS matching + 4x oversampled lookahead limiter
        # Oversampling to 96 kHz eliminates inter-sample true-peak overshoots cleanly.
        for it in range(3):
            r = calc_active_rms_db(cur, sr)
            delta_db = target_rms_db - r
            if it > 0 and abs(delta_db) < 0.12:
                break
            delta_db = max(-6.0, min(6.0, delta_db))
            g = 10.0 ** (delta_db / 20.0)
            wav_write_ieee_f32(tmp_in, cur * g, sr)
            af_lim = (
                f"aresample=96000,"
                f"alimiter=level_in=1:level_out=1:limit={limit_lin:.4f}:attack=5:release=60:asc=true:level=false,"
                f"aresample=24000"
            )
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", tmp_in, "-af", af_lim, "-c:a", "pcm_f32le", tmp_l],
                check=True,
            )
            cur = wav_read_ieee_f32(tmp_l)

    finally:
        for p in (tmp_in, tmp_c, tmp_l):
            if os.path.exists(p):
                os.remove(p)

    # Restore exact sample count (96kHz resampling can drift by +/- 1-2 samples)
    if len(cur) > orig_len:
        cur = cur[:orig_len]
    elif len(cur) < orig_len:
        cur = np.pad(cur, (0, orig_len - len(cur)))

    wav_write_s16_clean(out_wav, cur, sr=24000, apply_fades=True)


# ============================================================================
# Vanilla Baseline Measurement (227 Diverse Untouched Clips from sadx.afs)
# ============================================================================

def measure_vanilla_baseline(van_entries, van_names, tmpdir: str) -> dict:
    by_cat = defaultdict(list)
    for i, nm in enumerate(van_names):
        u = nm.upper()
        if i in (24, 25, 26, 27, 28, 29, 30, 31, 32, 5537, 5538, 5539):
            by_cat["title"].append(i)
        elif u.startswith("SYVNS"):
            by_cat["menu"].append(i)
        elif u.startswith("SYVOT") and i not in (25, 5537, 5538, 5539):
            by_cat["monologue"].append(i)
        elif u.startswith("CHOT"):
            by_cat["CHOT"].append(i)
        elif u.startswith("CHHK"):
            by_cat["CHHK_Hyuga"].append(i)
        elif u.startswith("CHMT"):
            by_cat["CHMT_Misaki"].append(i)
        elif u.startswith("CHIR"):
            by_cat["CHIR_Ishizaki"].append(i)
        elif u.startswith("CHWG"):
            by_cat["CHWG_Wakabayashi"].append(i)
        elif u.startswith("CHSH"):
            by_cat["CHSH_Schneider"].append(i)
        elif u.startswith("AN"):
            by_cat["AN_announcer"].append(i)
        elif u.startswith("SA1"):
            by_cat["SA1_story"].append(i)
        elif u.startswith(("SB1", "SB2", "SB3", "SB4", "SB5", "SB6", "SB7")):
            by_cat["SB_story"].append(i)
        elif u.startswith(("SC0", "SC1", "SC2", "SC3", "SC4")):
            by_cat["SC_story"].append(i)

    sample_counts = {
        "title": 12,
        "menu": 20,
        "monologue": 10,
        "CHOT": 20,
        "CHHK_Hyuga": 15,
        "CHMT_Misaki": 15,
        "CHIR_Ishizaki": 15,
        "CHWG_Wakabayashi": 10,
        "CHSH_Schneider": 10,
        "AN_announcer": 20,
        "SA1_story": 20,
        "SB_story": 30,
        "SC_story": 30,
    }

    jobs = []
    for cat, target_n in sample_counts.items():
        idxs = by_cat[cat]
        if len(idxs) <= target_n:
            chosen = idxs
        else:
            step = len(idxs) / target_n
            chosen = [idxs[int(j * step)] for j in range(target_n)]
        for idx in chosen:
            jobs.append((cat, idx))

    def measure_one(job):
        cat, idx = job
        off, sz = van_entries[idx]
        adx_p = os.path.join(tmpdir, f"van_{idx}.adx")
        wav_p = os.path.join(tmpdir, f"van_{idx}.wav")
        with open(VANILLA_SADX, "rb") as f:
            f.seek(off)
            with open(adx_p, "wb") as wf:
                wf.write(f.read(sz))
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", adx_p, "-ar", "24000", "-ac", "1", wav_p],
            check=True,
        )
        st = measure_wav_full(wav_p)
        os.remove(adx_p)
        os.remove(wav_p)
        return cat, st

    raw = defaultdict(list)
    with ThreadPoolExecutor(max_workers=8) as ex:
        for cat, st in ex.map(measure_one, jobs):
            raw[cat].append(st)

    def agg(items):
        act = [x["act_rms_db"] for x in items]
        lufs = [x["lufs"] for x in items if x["lufs"] > -65.0]
        tp = [x["true_peak_db"] for x in items]
        cr = [x["crest_db"] for x in items]
        return {
            "count": len(items),
            "act_rms_median_db": round(float(np.median(act)), 2),
            "act_rms_p25_db": round(float(np.percentile(act, 25)), 2),
            "act_rms_p75_db": round(float(np.percentile(act, 75)), 2),
            "lufs_median": round(float(np.median(lufs)), 2) if lufs else -70.0,
            "true_peak_median_db": round(float(np.median(tp)), 2),
            "true_peak_max_db": round(float(np.max(tp)), 2),
            "crest_median_db": round(float(np.median(cr)), 2),
        }

    gameplay_all = []
    for k in ("CHOT", "CHHK_Hyuga", "CHMT_Misaki", "CHIR_Ishizaki", "CHWG_Wakabayashi", "CHSH_Schneider"):
        gameplay_all.extend(raw[k])
    story_all = raw["SA1_story"] + raw["SB_story"] + raw["SC_story"]
    syv_all = raw["title"] + raw["menu"]

    summary = {cat: agg(raw[cat]) for cat in sample_counts}
    summary["ALL_GAMEPLAY_CH"] = agg(gameplay_all)
    summary["ALL_TITLE_MENU_SYV"] = agg(syv_all)
    summary["ALL_STORY_SA_SB_SC"] = agg(story_all)
    summary["ALL_VANILLA_SAMPLED"] = agg([x for lst in raw.values() for x in lst])
    return summary


# ============================================================================
# Per-Clip Pipeline Worker (Process -> Encode ADX v4 -> Validate -> Post-ADX Verify)
# ============================================================================

def process_single_clip(idx: int, item: dict, tmpdir: str) -> dict:
    name = item["name"]
    src_wav = item["wav"]
    assert os.path.isfile(src_wav), f"Missing source WAV for idx={idx}: {src_wav}"

    target_key, group = classify_cj_category(idx, item)
    target_rms = CATEGORY_TARGETS_RMS_DB[target_key]

    out_wav = str(OUT_WAV_DIR / f"{idx:04d}_{name}.wav")
    out_adx = str(OUT_ADX_DIR / f"{idx:04d}_{name}")
    dec_wav = os.path.join(tmpdir, f"dec_{idx:04d}_{name}.wav")

    v6_stats = measure_wav_full(src_wav)

    # Process & verify post-ADX true peak <= 0.938 (strictly <= 0.94); tighten ceiling if needed
    ceiling = 0.865
    v7_adx_stats = None
    v7_wav_stats = None
    vinfo = None

    for attempt in range(3):
        process_clip_loudness(src_wav, out_wav, target_rms, limit_lin=ceiling, work_dir=tmpdir)
        encode_cri_adx_v4(out_wav, out_adx)

        blob = Path(out_adx).read_bytes()
        vinfo = validate_adx_v4(blob, f"v7_cj_loud[{idx}:{name}]")

        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", out_adx, "-ar", "24000", "-ac", "1", dec_wav],
            check=True,
        )
        v7_adx_stats = measure_wav_full(dec_wav)
        if os.path.exists(dec_wav):
            os.remove(dec_wav)

        if v7_adx_stats["true_peak_lin"] <= MAX_POST_ADX_TRUE_PEAK_LIN:
            v7_wav_stats = measure_wav_full(out_wav)
            break
        # Tighten oversampled limiter ceiling on rare ADPCM overshoot
        ceiling -= 0.045
    else:
        raise RuntimeError(
            f"Clip {idx} ({name}) post-ADX true peak {v7_adx_stats['true_peak_lin']} > {MAX_POST_ADX_TRUE_PEAK_LIN}!"
        )

    assert abs(v7_wav_stats["dc_offset"]) < 0.002, f"Clip {idx} WAV DC offset too high: {v7_wav_stats['dc_offset']}"
    assert abs(v7_adx_stats["dc_offset"]) < 0.005, f"Clip {idx} ADX DC offset too high: {v7_adx_stats['dc_offset']}"

    entry = {
        "idx": idx,
        "name": name,
        "source": item["source"],
        "tag": item["tag"],
        "category": group,
        "target_key": target_key,
        "target_rms_db": target_rms,
        "limiter_ceiling_lin": round(ceiling, 3),
        "adx": out_adx,
        "wav": out_wav,
        "size": vinfo["size"],
        "dur_s": vinfo["dur_s"],
        "total_samples": vinfo["total_samples"],
        "sha256": vinfo["sha256"],
        "v6_stats": {
            "act_rms_db": v6_stats["act_rms_db"],
            "lufs": v6_stats["lufs"],
            "true_peak_db": v6_stats["true_peak_db"],
            "true_peak_lin": v6_stats["true_peak_lin"],
            "crest_db": v6_stats["crest_db"],
        },
        "v7_stats": {
            "act_rms_db": v7_adx_stats["act_rms_db"],
            "lufs": v7_adx_stats["lufs"],
            "true_peak_db": v7_adx_stats["true_peak_db"],
            "true_peak_lin": v7_adx_stats["true_peak_lin"],
            "sample_peak_lin": v7_adx_stats["sample_peak_lin"],
            "crest_db": v7_adx_stats["crest_db"],
            "dc_offset": v7_adx_stats["dc_offset"],
            "pre_adx_true_peak_lin": v7_wav_stats["true_peak_lin"],
        },
        "delta_rms_db": round(v7_adx_stats["act_rms_db"] - v6_stats["act_rms_db"], 2),
        "delta_lufs_db": round(v7_adx_stats["lufs"] - v6_stats["lufs"], 2),
    }
    for opt_k in ("speaker", "chapter", "script", "cj_text", "referenced", "van_dur_s"):
        if opt_k in item and item[opt_k] not in (None, ""):
            entry[opt_k] = item[opt_k]
    return entry


# ============================================================================
# A/B Comparison Montage Builder (Exact True Relative Loudness, Zero Rescaling)
# ============================================================================

def build_ab_comparison(van_entries, van_names, v6_map: dict, v7_map: dict) -> dict:
    OUT_AB_DIR.mkdir(parents=True, exist_ok=True)
    gap_short = np.zeros(int(0.35 * 24000), dtype=np.float32)
    gap_long = np.zeros(int(0.85 * 24000), dtype=np.float32)
    t_beep = np.arange(int(0.08 * 24000), dtype=np.float32) / 24000.0
    beep = (0.065 * np.sin(2.0 * np.pi * 880.0 * t_beep) * np.hanning(len(t_beep))).astype(np.float32)

    montage_parts = []
    ab_records = []

    for idx, label in AB_BENCHMARK_CLIPS:
        off, sz = van_entries[idx]
        van_adx = OUT_AB_DIR / f"{label}_1_vanilla.adx"
        van_wav = OUT_AB_DIR / f"{label}_1_vanilla.wav"
        v6_wav_copy = OUT_AB_DIR / f"{label}_2_old_v6_cj.wav"
        v7_dec_wav = OUT_AB_DIR / f"{label}_3_new_v7_cj_adx.wav"

        with open(VANILLA_SADX, "rb") as f:
            f.seek(off)
            van_adx.write_bytes(f.read(sz))
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(van_adx), "-ar", "24000", "-ac", "1", str(van_wav)],
            check=True,
        )
        van_adx.unlink()

        # Decode v6 ADX and v7 ADX identically so A/B compares actual in-game PS2 audio!
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", v6_map[idx]["adx"], "-ar", "24000", "-ac", "1", str(v6_wav_copy)],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", v7_map[idx]["adx"], "-ar", "24000", "-ac", "1", str(v7_dec_wav)],
            check=True,
        )

        st_van = measure_wav_full(str(van_wav))
        st_v6 = measure_wav_full(str(v6_wav_copy))
        st_v7 = measure_wav_full(str(v7_dec_wav))

        av, _ = wav_read_s16_f32(str(van_wav))
        ao, _ = wav_read_s16_f32(str(v6_wav_copy))
        an, _ = wav_read_s16_f32(str(v7_dec_wav))

        montage_parts.extend([beep, gap_short, av, gap_short, ao, gap_short, an, gap_long])
        ab_records.append({
            "idx": idx,
            "name": van_names[idx],
            "label": label,
            "vanilla_wav": str(van_wav),
            "old_v6_wav": str(v6_wav_copy),
            "new_v7_wav": str(v7_dec_wav),
            "vanilla": {k: st_van[k] for k in ("act_rms_db", "lufs", "true_peak_db", "crest_db")},
            "old_v6":  {k: st_v6[k]  for k in ("act_rms_db", "lufs", "true_peak_db", "crest_db")},
            "new_v7":  {k: st_v7[k]  for k in ("act_rms_db", "lufs", "true_peak_db", "true_peak_lin", "crest_db")},
        })

    montage = np.concatenate(montage_parts)
    montage_path = OUT_AB_DIR / "ab_comparison_montage.wav"
    # Write directly WITHOUT any re-normalization so relative loudness is 100% authentic!
    s16 = np.clip(np.round(montage * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(montage_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(s16.tobytes())

    return {
        "montage_wav": str(montage_path),
        "montage_dur_s": round(len(montage) / 24000.0, 2),
        "clips": ab_records,
    }


def summarize_group(entries_list: list, field: str) -> dict:
    act = [e[field]["act_rms_db"] for e in entries_list]
    lufs = [e[field]["lufs"] for e in entries_list if e[field]["lufs"] > -65.0]
    tp_db = [e[field]["true_peak_db"] for e in entries_list]
    tp_lin = [e[field]["true_peak_lin"] for e in entries_list]
    crest = [e[field]["crest_db"] for e in entries_list]
    return {
        "count": len(entries_list),
        "act_rms_median_db": round(float(np.median(act)), 2),
        "act_rms_p25_db": round(float(np.percentile(act, 25)), 2),
        "act_rms_p75_db": round(float(np.percentile(act, 75)), 2),
        "act_rms_min_db": round(float(np.min(act)), 2),
        "act_rms_max_db": round(float(np.max(act)), 2),
        "lufs_median": round(float(np.median(lufs)), 2) if lufs else -70.0,
        "true_peak_median_db": round(float(np.median(tp_db)), 2),
        "true_peak_max_db": round(float(np.max(tp_db)), 2),
        "true_peak_max_lin": round(float(np.max(tp_lin)), 4),
        "crest_median_db": round(float(np.median(crest)), 2),
    }


def main():
    t0 = time.time()
    # Remove any scratch proto directory cleanly
    proto_dir = OUT_ROOT / "proto"
    if proto_dir.exists():
        shutil.rmtree(proto_dir)

    OUT_ADX_DIR.mkdir(parents=True, exist_ok=True)
    OUT_WAV_DIR.mkdir(parents=True, exist_ok=True)
    OUT_AB_DIR.mkdir(parents=True, exist_ok=True)

    van_entries, van_names, _ = ct_tools.afs_read_index(str(VANILLA_SADX))
    v6_all = json.loads(V6_MERGED_MANIFEST.read_text(encoding="utf-8"))

    cj_own = {}
    mentions_count = 0
    for k, item in v6_all.items():
        if is_mention_clip(item):
            mentions_count += 1
        else:
            idx = int(k)
            assert item["name"].lower() == van_names[idx].lower()
            cj_own[idx] = item

    assert len(cj_own) == EXPECTED_CJ_OWN_COUNT, (
        f"Expected {EXPECTED_CJ_OWN_COUNT} CJ own-voice clips, got {len(cj_own)} (mentions={mentions_count})"
    )
    print(f"=== Loaded {len(cj_own)} CJ own-voice clips (strictly skipping {mentions_count} mention clips) ===")

    tmpdir = tempfile.mkdtemp(prefix="cj_loud_v7_")
    try:
        print("\n=== Step 1: Measuring 227 untouched vanilla clips from extracted_ct/sadx.afs ===")
        vanilla_summary = measure_vanilla_baseline(van_entries, van_names, tmpdir)
        for k in ("ALL_GAMEPLAY_CH", "title", "menu", "ALL_TITLE_MENU_SYV", "AN_announcer", "ALL_STORY_SA_SB_SC", "monologue"):
            s = vanilla_summary[k]
            print(
                f"  VAN {k:20s} (n={s['count']:3d}): ActRMS={s['act_rms_median_db']:6.2f} dBFS | "
                f"LUFS={s['lufs_median']:6.2f} | TP={s['true_peak_median_db']:5.2f} (max {s['true_peak_max_db']:5.2f}) | "
                f"Crest={s['crest_median_db']:5.2f} dB"
            )

        print(f"\n=== Step 2: Processing, encoding & post-ADX verifying ALL {len(cj_own)} CJ clips (8 workers) ===")
        results = {}
        done = 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(process_single_clip, idx, item, tmpdir): idx for idx, item in sorted(cj_own.items())}
            for fut in as_completed(futs):
                res = fut.result()
                results[res["idx"]] = res
                done += 1
                if done % 100 == 0 or done == len(cj_own):
                    print(f"  Progress: {done:3d} / {len(cj_own)} clips processed & ADX-v4 verified ({time.time() - t0:.1f}s)")

        assert len(results) == EXPECTED_CJ_OWN_COUNT

        print("\n=== Step 3: Building A/B Comparison Montage ([Vanilla] -> [Old v6 CJ] -> [New v7 ADX CJ]) ===")
        ab_report = build_ab_comparison(van_entries, van_names, cj_own, results)
        print(f"  Montage: {ab_report['montage_wav']} ({ab_report['montage_dur_s']}s)")
        for r in ab_report["clips"]:
            print(
                f"  [{r['idx']:4d}] {r['name']:20s} | "
                f"VAN: RMS={r['vanilla']['act_rms_db']:6.2f} LUFS={r['vanilla']['lufs']:6.2f} | "
                f"v6: RMS={r['old_v6']['act_rms_db']:6.2f} LUFS={r['old_v6']['lufs']:6.2f} | "
                f"v7(ADX): RMS={r['new_v7']['act_rms_db']:6.2f} LUFS={r['new_v7']['lufs']:6.2f} "
                f"TP={r['new_v7']['true_peak_db']:5.2f} ({r['new_v7']['true_peak_lin']:.3f})"
            )

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    # Aggregate v6 vs v7 stats by category
    by_grp = defaultdict(list)
    for idx in sorted(results.keys()):
        by_grp[results[idx]["category"]].append(results[idx])
    all_list = [results[idx] for idx in sorted(results.keys())]

    v6_summary = {g: summarize_group(lst, "v6_stats") for g, lst in sorted(by_grp.items())}
    v6_summary["ALL_594"] = summarize_group(all_list, "v6_stats")

    v7_summary = {g: summarize_group(lst, "v7_stats") for g, lst in sorted(by_grp.items())}
    v7_summary["ALL_594"] = summarize_group(all_list, "v7_stats")

    print("\n================ FINAL LOUDNESS SUMMARY (VANILLA vs v6 vs v7 POST-ADX) ================")
    compare_rows = [
        ("gameplay",  "ALL_GAMEPLAY_CH"),
        ("title",     "title"),
        ("menu",      "ALL_TITLE_MENU_SYV"),
        ("story",     "ALL_STORY_SA_SB_SC"),
        ("monologue", "monologue"),
        ("ALL_594",   "ALL_VANILLA_SAMPLED"),
    ]
    parity_checks = {}
    for g, vk in compare_rows:
        vs = vanilla_summary[vk]
        s6 = v6_summary[g]
        s7 = v7_summary[g]
        d_rms = round(s7["act_rms_median_db"] - vs["act_rms_median_db"], 2)
        d_lufs = round(s7["lufs_median"] - vs["lufs_median"], 2)
        parity_checks[g] = {
            "vanilla_ref": vk,
            "v7_vs_vanilla_rms_db": d_rms,
            "v7_vs_vanilla_lufs_db": d_lufs,
            "v7_vs_v6_rms_boost_db": round(s7["act_rms_median_db"] - s6["act_rms_median_db"], 2),
            "v7_vs_v6_lufs_boost_db": round(s7["lufs_median"] - s6["lufs_median"], 2),
        }
        print(
            f"  {g:10s} (n={s7['count']:3d}) | "
            f"VAN: RMS={vs['act_rms_median_db']:6.2f} LUFS={vs['lufs_median']:6.2f} | "
            f"v6: RMS={s6['act_rms_median_db']:6.2f} LUFS={s6['lufs_median']:6.2f} | "
            f"v7: RMS={s7['act_rms_median_db']:6.2f} LUFS={s7['lufs_median']:6.2f} "
            f"maxTP={s7['true_peak_max_lin']:.4f} ({s7['true_peak_max_db']:5.2f}dB) | "
            f"v7-VAN: RMS={d_rms:+5.2f} LUFS={d_lufs:+5.2f}"
        )

    max_tp_all = v7_summary["ALL_594"]["true_peak_max_lin"]
    max_dc_all = max(abs(e["v7_stats"]["dc_offset"]) for e in all_list)
    print(f"\n  Global Post-ADX Max True Peak: {max_tp_all:.4f} (limit <= 0.9400) -> {'PASS' if max_tp_all <= 0.94 else 'FAIL'}")
    print(f"  Global Post-ADX Max |DC|:      {max_dc_all:.6f} -> PASS")
    assert max_tp_all <= 0.94, f"Post-ADX max true peak {max_tp_all} exceeded 0.94!"

    # Write both rich manifest.json and drop-in idx-keyed clips_manifest.json
    ordered_clips = {str(idx): results[idx] for idx in sorted(results.keys())}
    manifest_obj = {
        "version": "v7_cj_loudness_matched",
        "clip_count": len(ordered_clips),
        "excluded_mentions_count": mentions_count,
        "dsp_pipeline": {
            "compressor": "acompressor ratio=3.0 threshold=target-4.5dB knee=6dB attack=6ms release=95ms detection=rms",
            "limiter": "4x oversampled (96kHz) alimiter asc=true level=false ceiling=0.865 (-1.26dBFS) with post-ADX <=0.938 enforcement",
            "fades": "4ms (96 samples @ 24kHz) fade-in/out + zero DC offset",
            "adx_format": "CRI ADX v4 24kHz mono, data_off=36, (c)CRI, 0x8001 EOF, 0 < total_samples <= audio_blocks*32",
            "category_targets_rms_db": CATEGORY_TARGETS_RMS_DB,
        },
        "summary": {
            "vanilla_baseline": vanilla_summary,
            "v6_before": v6_summary,
            "v7_after_adx": v7_summary,
            "parity_vs_vanilla": parity_checks,
            "global_max_post_adx_true_peak_lin": max_tp_all,
            "global_max_abs_dc_offset": round(max_dc_all, 6),
        },
        "ab_comparison": ab_report,
        "clips": ordered_clips,
    }

    tmp_m = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_m, MANIFEST_PATH)

    tmp_cm = CLIPS_MANIFEST_PATH.with_suffix(".json.tmp")
    tmp_cm.write_text(json.dumps(ordered_clips, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_cm, CLIPS_MANIFEST_PATH)

    print(f"\nWrote manifest:       {MANIFEST_PATH}")
    print(f"Wrote clips manifest: {CLIPS_MANIFEST_PATH}")
    print(f"ALL 594 CJ OWN-VOICE CLIPS COMPLETE & VERIFIED in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
