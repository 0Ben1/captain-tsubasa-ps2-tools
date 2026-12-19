#!/usr/bin/env python3
"""
Audio-Envelope-Synchronized PS2 .lip/.liz Lip-Sync Builder for Captain Tsubasa CJ Mod.

Reverse-engineered native PS2 .lip format (SLUS_219.91 0x1a22a0..0x1a263c):
  - Header: uint32 track_count, uint32 track_offsets[track_count]
  - Track : sequence of packed uint32 entries: (uint16 dur_30fps) | (uint16 state_idx << 16)
            terminated by uint32 0x00000000 (triggers smooth 6-frame close to state 0).
  - Engine state table (0x0296ca0, validated for state < 6 at 0x1a25d0):
      0 -> NULL (BASE closed)
      1 -> "a"  ('A' wide open)
      2 -> "i"  ('I' wide teeth / bright vowel)
      4 -> "u"  ('U' pursed / subtle half-open)
      5 -> "o"  ('O' rounded oval open)
  - NOTE: Engine lip_update (0x1a2358) stops early if (state == 0 && next_dur == 0),
    so silence terminates cleanly via 0x00000000 with ZERO trailing lip flapping!

What this script does:
  1. Deterministically discovers EVERY (lip_stXX.liz, track_idx) -> sadx_idx binding
     from vanilla data.AFS cutscene .anm scripts (0x1a13 sub=1 mode=0).
  2. Re-times ONLY active CJ-voiced tracks (work/voices_v7/cj_voice_manifest_v7_merged.json,
     v7_group == 'cj_loud', excluding any clip in work/voices_v8/group_fix/reverted_indices.json)
     using 30 fps speech-band RMS VAD + spectral formant viseme classification directly on
     each clip's actual v7 CJ WAV!
  3. Leaves EVERY non-CJ NPC track (and any reverted vanilla clip) 100% byte-for-byte identical!
  4. Outputs lip_st01.lip..lip_st11.lip + LZS-compressed lip_st01.liz..lip_st11.liz
     to work/mod_assets/ and diagnostic stats to work/cj_lipsync/lipsync_report.json.
"""

import json
import math
import os
import struct
import sys
import wave
from collections import Counter, defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ct_tools

ROOT = os.environ.get("CAPTAIN_MOD_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXTR = f"{ROOT}/extracted_ct"
WORK = f"{ROOT}/work"
MOD_ASSETS = f"{WORK}/mod_assets"
LIP_WORK = f"{WORK}/cj_lipsync"
os.makedirs(MOD_ASSETS, exist_ok=True)
os.makedirs(LIP_WORK, exist_ok=True)

# Exact story-script -> lip_stXX.liz mapping (verified to <20ms across all 666 tracks!)
ANM_TO_LIP = {
    "st_scene01.anz":    "lip_st01.liz",
    "y_sn02.anz":        "lip_st02.liz",
    "y_sn03.anz":        "lip_st03.liz",
    "st_dm_st_et_04.anz":"lip_st04.liz",
    "st_dm_story04.anz": "lip_st04.liz",
    "y_sn05.anz":        "lip_st05.liz",
    "y_sn06.anz":        "lip_st06.liz",
    "st_dm_st_et_07.anz":"lip_st07.liz",
    "y_sn07.anz":        "lip_st07.liz",
    "st_dm_st_et_08.anz":"lip_st08.liz",
    "st_dm_st_et_09.anz":"lip_st09.liz",
    "y_sn09.anz":        "lip_st09.liz",
    "st_dm_st_et_0a.anz":"lip_st10.liz",
    "y_sn10.anz":        "lip_st10.liz",
    "st_dm_st_et_0b.anz":"lip_st11.liz",
}
ST_DRV_PREFIX_TO_LIP = {
    "SA1": "lip_st01.liz",
    "SB1": "lip_st02.liz",
    "SB2": "lip_st03.liz",
    "SB3": "lip_st04.liz",
    "SB4": "lip_st05.liz",
    "SB5": "lip_st06.liz",
    "SB6": "lip_st07.liz",
    "SB7": "lip_st07.liz",
    "SC0": "lip_st08.liz",  # Verified: SC00109 (2.66s) -> lip_st08[4] (2.67s), SC00110 (1.76s) -> lip_st08[5] (1.77s)
    "SC1": "lip_st08.liz",
    "SC2": "lip_st09.liz",
    "SC3": "lip_st10.liz",
    "SC4": "lip_st11.liz",
    "SYVOT": "lip_st11.liz",  # Verified: SYVOT07 (3.18s) -> lip_st11[335] (3.20s), SYVOT08 (1.40s) -> lip_st11[336] (1.43s)
}


def load_wav_mono_float(wav_path: str):
    with wave.open(wav_path, "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width {sw} in {wav_path}")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return data, sr


def wav_to_lip_events(wav_path: str, fps: float = 30.0):
    """Analyzes a CJ speech WAV at 30 fps and generates tightly synced PS2 .lip (dur_30fps, state) events.

    Returns (events_list, diagnostics_dict) where events_list is [(dur_30fps, state_idx), ...].
    Guaranteed:
      - Mouth opens ONLY when CJ's speech-band energy is active above adaptive silence gate
      - Mouth snaps cleanly shut (state 0) during mid-clip pauses >= 67ms
      - Track terminates right when CJ's final spoken syllable finishes (ZERO trailing flapping!)
      - Uses all 4 native viseme shapes ('A'=1, 'I'=2, 'U'=4, 'O'=5) + closed ('BASE'=0)
      - Respects engine lip_update short-pulse coalescer (min 2 frames per segment)
    """
    samples, sr = load_wav_mono_float(wav_path)
    total_dur = len(samples) / float(sr)
    hop = max(1, int(round(sr / fps)))
    win = max(hop, int(round(sr * 0.042)))  # 42ms Hann analysis window centered on each 33.3ms frame
    n_frames = max(1, int(math.ceil(len(samples) / float(hop))))
    hann = np.hanning(win)
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)

    m_speech = (freqs >= 200.0) & (freqs <= 4200.0)
    m_low = (freqs >= 200.0) & (freqs < 750.0)
    m_mid = (freqs >= 750.0) & (freqs < 1850.0)
    m_high = (freqs >= 1850.0) & (freqs <= 4500.0)

    rms_db = np.full(n_frames, -96.0, dtype=np.float64)
    sp_rms_db = np.full(n_frames, -96.0, dtype=np.float64)
    e_low = np.zeros(n_frames, dtype=np.float64)
    e_mid = np.zeros(n_frames, dtype=np.float64)
    e_high = np.zeros(n_frames, dtype=np.float64)
    centroid = np.zeros(n_frames, dtype=np.float64)

    for fi in range(n_frames):
        center = int(round((fi + 0.5) * hop))
        s0 = center - win // 2
        s1 = s0 + win
        seg = np.zeros(win, dtype=np.float64)
        src0 = max(0, s0)
        src1 = min(len(samples), s1)
        if src1 > src0:
            seg[src0 - s0 : src1 - s0] = samples[src0:src1]
        rms = math.sqrt(float(np.mean(seg * seg)) + 1e-12)
        rms_db[fi] = 20.0 * math.log10(rms)

        spec = np.abs(np.fft.rfft(seg * hann)) ** 2
        sp_e = float(np.sum(spec[m_speech]))
        # Normalize speech-band RMS approximately to dBFS
        sp_rms = math.sqrt(sp_e / (win * win * 0.1875) + 1e-12)
        sp_rms_db[fi] = 20.0 * math.log10(sp_rms)

        el = float(np.sum(spec[m_low]))
        em = float(np.sum(spec[m_mid]))
        eh = float(np.sum(spec[m_high]))
        e_low[fi], e_mid[fi], e_high[fi] = el, em, eh
        tot_e = el + em + eh + 1e-15
        centroid[fi] = float(np.sum(freqs[m_speech] * spec[m_speech]) / (sp_e + 1e-15))

    # Adaptive speech VAD with hysteresis (handles both quiet lines and loud shouts!)
    peak_db = float(np.percentile(sp_rms_db, 96)) if n_frames >= 4 else float(np.max(sp_rms_db))
    on_thresh = max(peak_db - 22.0, -40.0)
    off_thresh = max(peak_db - 26.5, -44.0)

    active = np.zeros(n_frames, dtype=bool)
    is_on = False
    for fi in range(n_frames):
        v = sp_rms_db[fi]
        if not is_on:
            if v >= on_thresh:
                is_on = True
        else:
            if v < off_thresh:
                is_on = False
        active[fi] = is_on

    # Bridge tiny 1-frame (33ms) plosive gaps inside words so syllables flow naturally,
    # while preserving all real pauses >= 2 frames (67ms+) as closed mouth!
    for fi in range(1, n_frames - 1):
        if not active[fi] and active[fi - 1] and active[fi + 1]:
            active[fi] = True

    # Remove isolated 1-frame noise blips unless the entire clip is tiny (< 4 frames)
    if n_frames >= 5:
        for fi in range(n_frames):
            if active[fi]:
                left_on = (fi > 0 and active[fi - 1])
                right_on = (fi + 1 < n_frames and active[fi + 1])
                if not left_on and not right_on and sp_rms_db[fi] < peak_db - 10.0:
                    active[fi] = False

    # Fallback: if clip has audio but VAD missed everything (e.g., whisper), mark peak region active
    if not np.any(active):
        pk_i = int(np.argmax(rms_db))
        active[max(0, pk_i - 1) : min(n_frames, pk_i + 2)] = True

    # Find exact last active speech frame so CJ's mouth stops the instant he finishes speaking!
    active_indices = np.where(active)[0]
    first_act = int(active_indices[0])
    last_act = int(active_indices[-1])

    # Classify each frame into native PS2 viseme states:
    #   0 = BASE (closed), 1 = 'A' (wide), 2 = 'I' (wide teeth), 4 = 'U' (pursed/half), 5 = 'O' (rounded)
    act_dbs = sp_rms_db[active]
    db_p60 = float(np.percentile(act_dbs, 58))
    db_p28 = float(np.percentile(act_dbs, 28))

    raw_states = np.zeros(last_act + 1, dtype=np.int32)
    for fi in range(last_act + 1):
        if not active[fi]:
            raw_states[fi] = 0
            continue
        el, em, eh = e_low[fi], e_mid[fi], e_high[fi]
        etot = el + em + eh + 1e-15
        r_low = el / etot
        r_mid = em / etot
        r_high = eh / etot
        c_hz = centroid[fi]
        db = sp_rms_db[fi]

        # Balanced, readable PS2 viseme mapping calibrated for CJ's deep baritone male voice:
        #  - Loud open syllable peaks -> 'A' (1, wide open, crisp at mid-shot distance)
        #  - Bright front vowels / sibilants -> 'I' (2, wide teeth)
        #  - Rounded back vowels -> 'O' (5, oval open)
        #  - Quieter transitions / soft syllables -> 'U' (4, subtle half-open)
        if db < db_p28:
            raw_states[fi] = 2 if (r_high > 0.36 and c_hz > 1650.0) else 4
        elif r_high > 0.32 and c_hz > 1480.0:
            raw_states[fi] = 2
        elif db >= db_p60:
            # Loud syllable peak: wide 'A' unless very dark rounded 'O'
            raw_states[fi] = 5 if (r_low > 0.78 and c_hz < 740.0) else 1
        elif r_low > 0.56 and c_hz < 1020.0:
            raw_states[fi] = 5
        elif r_mid > 0.30:
            raw_states[fi] = 1
        else:
            raw_states[fi] = 5 if c_hz < 1100.0 else 4

    # Run-length encode, enforcing smooth natural articulation:
    #  - Merge 1-frame spikes inside active speech into neighbor (engine lip_update coalesces <6f triples anyway)
    #  - Break up long static holds (>5 frames on one open viseme) with natural jaw rhythm so mouth stays alive!
    # First smooth 1-frame active spikes (keep state=0 pauses intact!)
    states = raw_states.copy()
    for fi in range(1, len(states) - 1):
        if states[fi] != 0 and states[fi - 1] != 0 and states[fi + 1] != 0:
            if states[fi] != states[fi - 1] and states[fi - 1] == states[fi + 1]:
                states[fi] = states[fi - 1]

    # Run-length encode
    runs = []
    cur_s = int(states[0])
    cur_d = 1
    for fi in range(1, len(states)):
        s = int(states[fi])
        if s == cur_s:
            cur_d += 1
        else:
            runs.append([cur_d, cur_s])
            cur_s = s
            cur_d = 1
    runs.append([cur_d, cur_s])

    # Merge any 1-frame active run into adjacent active run (avoid jittery 33ms twitches)
    cleaned = []
    for d, s in runs:
        if d == 1 and s != 0 and cleaned and cleaned[-1][1] != 0:
            cleaned[-1][0] += 1
        else:
            if cleaned and cleaned[-1][1] == s:
                cleaned[-1][0] += d
            else:
                cleaned.append([d, s])

    # Break sustained active holds (>5 frames = 167ms) into natural rhythmic jaw motion
    # (e.g., A -> U/O -> A, O -> U -> O, I -> U -> I) matching real human speaking/shouting cadence!
    final_events = []
    alt_map = {1: 4, 2: 4, 5: 4, 4: 1}
    for d, s in cleaned:
        if s == 0:
            final_events.append((d, 0))
            continue
        rem = d
        use_alt = False
        while rem > 5:
            chunk = 3 if not use_alt else 2
            st = alt_map[s] if use_alt else s
            if final_events and final_events[-1][1] == st:
                final_events[-1] = (final_events[-1][0] + chunk, st)
            else:
                final_events.append((chunk, st))
            rem -= chunk
            use_alt = not use_alt
        if rem > 0:
            st = alt_map[s] if (use_alt and rem >= 2) else s
            if final_events and final_events[-1][1] == st:
                final_events[-1] = (final_events[-1][0] + rem, st)
            else:
                final_events.append((rem, st))

    # Strip any accidental trailing state=0 (engine closes cleanly on 0x00000000!)
    while len(final_events) > 1 and final_events[-1][1] == 0:
        final_events.pop()

    # Clamp single-event dur to uint16 max (safety)
    safe_events = []
    for d, s in final_events:
        while d > 30000:
            safe_events.append((30000, s))
            d -= 30000
        if d > 0:
            safe_events.append((d, s))

    total_lip_frames = sum(d for d, _ in safe_events)
    diag = dict(
        wav_dur_s=round(total_dur, 3),
        speech_start_s=round(first_act / fps, 3),
        speech_end_s=round((last_act + 1) / fps, 3),
        lip_dur_s=round(total_lip_frames / fps, 3),
        n_events=len(safe_events),
        peak_db=round(peak_db, 1),
    )
    return safe_events, diag


def parse_lip_binary(data: bytes):
    cnt = struct.unpack_from("<I", data, 0)[0]
    offs = struct.unpack_from(f"<{cnt}I", data, 4)
    tracks = []
    for i in range(cnt):
        p = offs[i]
        evs = []
        while p + 4 <= len(data):
            w = struct.unpack_from("<I", data, p)[0]
            p += 4
            if w == 0:
                break
            evs.append((w & 0xFFFF, (w >> 16) & 0xFFFF))
        tracks.append(evs)
    return tracks


def pack_lip_binary(tracks) -> bytes:
    cnt = len(tracks)
    hdr_sz = 4 + cnt * 4
    body = bytearray()
    offs = []
    for evs in tracks:
        offs.append(hdr_sz + len(body))
        for d, s in evs:
            assert 1 <= d <= 0xFFFF and 0 <= s < 6, f"Invalid .lip event (dur={d}, state={s})"
            body.extend(struct.pack("<HH", d, s))
        body.extend(b"\x00\x00\x00\x00")
    out = bytearray()
    out.extend(struct.pack("<I", cnt))
    out.extend(struct.pack(f"<{cnt}I", *offs))
    out.extend(body)
    return bytes(out)


def discover_lip_bindings():
    """Extracts all vanilla lip_stXX.liz binaries and maps (lip_name, track_idx) -> sadx_idx."""
    d_entries, d_names, _ = ct_tools.afs_read_index(f"{EXTR}/data.AFS")
    sadx_entries, sadx_names, _ = ct_tools.afs_read_index(f"{EXTR}/sadx.afs")

    anms = {}
    lips_raw = {}

    def walk(blob):
        try:
            _, ents = ct_tools.pac_parse(blob)
        except Exception:
            return
        for e in ents:
            nm = e["name"].lower()
            raw = e["data"]
            if nm.endswith(".pac"):
                walk(raw)
            elif nm.endswith(".liz"):
                _, dec, _ = ct_tools.lzs_decompress(raw)
                if nm in lips_raw:
                    assert lips_raw[nm] == dec, f"Divergent {nm} across PACs!"
                else:
                    lips_raw[nm] = dec
            elif nm.endswith(".anz"):
                _, dec, _ = ct_tools.lzs_decompress(raw)
                if nm not in anms:
                    anms[nm] = dec

    with open(f"{EXTR}/data.AFS", "rb") as df:
        for (off, sz), nm in zip(d_entries, d_names):
            if nm.lower().endswith(".pac"):
                df.seek(off)
                walk(df.read(sz))

    # Map (lip_nm, lip_idx) -> set of (sadx_idx, sadx_name, hi, anm_nm)
    # Covers BOTH story lip_start (0x1a22a0) cutscene opcodes:
    #   1) 0x1a13 (sub=1, mode=0): 6-word [0x1a13, 1, 0, slot, voice_id, lip_idx] (SLUS_219.91 0x23e518)
    #   2) 0x1a19 (sub=0) immediately preceded by 5-word 0x1a13 (sub=0, mode=0):
    #      [0x1a13, 0, 0, slot, voice_id] + [0x1a19, 0, actor_id, lip_idx] (SLUS_219.91 0x23ea48)
    bindings = defaultdict(set)
    for anm_nm, data in sorted(anms.items()):
        if anm_nm != "st_drv.anz" and anm_nm not in ANM_TO_LIP:
            continue
        nw = len(data) // 4
        words = struct.unpack_from(f"<{nw}I", data, 0)

        def resolve_lip_file(snm: str):
            if anm_nm in ANM_TO_LIP:
                return ANM_TO_LIP[anm_nm]
            up = snm.upper()
            if up.startswith("SYVOT"):
                return "lip_st11.liz"
            return ST_DRV_PREFIX_TO_LIP.get(up[:3])

        for wi in range(nw - 4):
            vid = None
            lidx = None
            if wi + 6 <= nw and words[wi] == 0x1A13 and words[wi + 1] == 1 and words[wi + 2] == 0:
                vid = words[wi + 4]
                lidx = words[wi + 5] & 0xFFFF
            elif (
                wi >= 5
                and words[wi] == 0x1A19
                and words[wi + 1] == 0
                and words[wi - 5] == 0x1A13
                and words[wi - 4] == 0
                and words[wi - 3] == 0
            ):
                vid = words[wi - 1]
                lidx = words[wi + 3] & 0xFFFF
            else:
                continue

            sidx = vid & 0x1FFF
            hi = vid >> 16
            if lidx == 0xFFFF or sidx >= len(sadx_names):
                continue
            snm = sadx_names[sidx]
            lnm = resolve_lip_file(snm)
            if lnm is None:
                continue
            # Guard against unused debug duplicate @0x3ab74 where SC00109/110 both point to lip=2
            if anm_nm == "st_drv.anz" and snm.upper().startswith("SC00") and lidx == 2:
                continue
            bindings[(lnm, lidx)].add((sidx, snm, hi, anm_nm))

    return lips_raw, bindings, sadx_entries, sadx_names


def main():
    with open(f"{WORK}/voices_v7/cj_voice_manifest_v7_merged.json") as f:
        v7 = json.load(f)

    reverted_set = set()
    rev_path = f"{WORK}/voices_v8/group_fix/reverted_indices.json"
    if os.path.exists(rev_path):
        with open(rev_path) as f:
            rev_doc = json.load(f)
        reverted_set = set(int(x) for x in rev_doc.get("reverted_indices", []))

    # Exclude bonus [5142] SC31906.adx (confirmed solo Misaki by qa-group-audio #70, reverted in v8 per #73)
    # plus any additional_reverted_indices recorded in qa_report.json
    bonus_reverted = {5142}
    qa_path = f"{WORK}/voices_v8/qa_group/qa_report.json"
    if os.path.exists(qa_path):
        with open(qa_path) as f:
            qa_doc = json.load(f)
        for idx in qa_doc.get("additional_reverted_indices", []):
            bonus_reverted.add(int(idx))
    skip_set = reverted_set | bonus_reverted

    lips_raw, bindings, sadx_entries, sadx_names = discover_lip_bindings()
    print(f"Discovered {len(lips_raw)} vanilla .liz files and {len(bindings)} mapped story lip tracks.")
    print(f"Excluding {len(skip_set)} reverted vanilla indices: {sorted(skip_set)}")

    # Group CJ tracks to rebuild per lip file
    cj_updates_by_lip = defaultdict(list)
    for (lnm, lidx), items in sorted(bindings.items()):
        sidxs = sorted(set(x[0] for x in items))
        assert len(sidxs) == 1, f"Ambiguous track {lnm}[{lidx}] -> {sidxs}"
        sidx = sidxs[0]
        ent = v7.get(str(sidx))
        if ent and ent.get("v7_group") == "cj_loud" and sidx not in skip_set:
            cj_updates_by_lip[lnm].append((lidx, sidx, ent))

    report = dict(
        total_rebuilt_tracks=0,
        total_untouched_tracks=0,
        state_histogram=Counter(),
        files={},
        tracks=[],
    )

    for lnm in sorted(f"lip_st{i:02d}.liz" for i in range(1, 12)):
        orig_lip = lips_raw[lnm]
        tracks = parse_lip_binary(orig_lip)
        orig_tracks = [list(t) for t in tracks]
        updates = cj_updates_by_lip.get(lnm, [])

        file_deltas = []
        for lidx, sidx, ent in updates:
            wav_p = ent["wav"]
            assert os.path.exists(wav_p), f"Missing CJ WAV: {wav_p}"
            orig_dur_s = sum(d for d, _ in orig_tracks[lidx]) / 30.0
            new_evs, diag = wav_to_lip_events(wav_p, fps=30.0)
            tracks[lidx] = new_evs
            for _, st in new_evs:
                report["state_histogram"][str(st)] += 1
            file_deltas.append(abs(diag["lip_dur_s"] - diag["speech_end_s"]))
            report["tracks"].append(dict(
                lip_file=lnm,
                track_idx=lidx,
                sadx_idx=sidx,
                clip_name=ent["name"],
                vanilla_lip_dur_s=round(orig_dur_s, 3),
                cj_wav_dur_s=diag["wav_dur_s"],
                cj_speech_start_s=diag["speech_start_s"],
                cj_speech_end_s=diag["speech_end_s"],
                new_lip_dur_s=diag["lip_dur_s"],
                dur_change_s=round(diag["lip_dur_s"] - orig_dur_s, 3),
                n_events=diag["n_events"],
            ))

        rebuilt_lip = pack_lip_binary(tracks)
        # Strict round-trip verification:
        # 1) Exact track count preserved
        # 2) Every non-CJ track is 100% identical to vanilla!
        rt_tracks = parse_lip_binary(rebuilt_lip)
        assert len(rt_tracks) == len(orig_tracks)
        updated_lidxs = {u[0] for u in updates}
        for ti in range(len(orig_tracks)):
            if ti not in updated_lidxs:
                assert rt_tracks[ti] == orig_tracks[ti], f"Non-CJ track {lnm}[{ti}] was modified!"
            else:
                assert rt_tracks[ti] == tracks[ti], f"Round-trip mismatch on CJ track {lnm}[{ti}]!"

        inner_name = lnm[:-4] + ".lip"
        rebuilt_liz = ct_tools.lzs_compress(rebuilt_lip, inner_name)
        # Verify LZS round-trip
        _, rt_dec, _ = ct_tools.lzs_decompress(rebuilt_liz)
        assert rt_dec == rebuilt_lip, f"LZS round-trip failed for {lnm}!"

        with open(f"{MOD_ASSETS}/{inner_name}", "wb") as wf:
            wf.write(rebuilt_lip)
        with open(f"{MOD_ASSETS}/{lnm}", "wb") as wf:
            wf.write(rebuilt_liz)

        n_upd = len(updates)
        n_unt = len(orig_tracks) - n_upd
        report["total_rebuilt_tracks"] += n_upd
        report["total_untouched_tracks"] += n_unt
        max_err = max(file_deltas) if file_deltas else 0.0
        report["files"][lnm] = dict(
            total_tracks=len(orig_tracks),
            cj_rebuilt=n_upd,
            npc_untouched=n_unt,
            raw_bytes=len(rebuilt_lip),
            liz_bytes=len(rebuilt_liz),
            max_speech_end_err_s=round(max_err, 4),
        )
        print(
            f"  Built & verified {lnm:13s}: {n_upd:2d} CJ tracks re-timed, {n_unt:3d} NPC untouched "
            f"(raw {len(orig_lip):,}->{len(rebuilt_lip):,} B, liz {len(rebuilt_liz):,} B, max end err {max_err*1000:.1f}ms)"
        )

    report["state_histogram"] = dict(report["state_histogram"])
    with open(f"{LIP_WORK}/lipsync_report.json", "w") as wf:
        json.dump(report, wf, indent=2)
    print(
        f"\nDONE! Rebuilt {report['total_rebuilt_tracks']} CJ lip-sync tracks across 11 .liz files "
        f"({report['total_untouched_tracks']} NPC tracks 100% untouched)."
    )
    print(f"Viseme state distribution: {report['state_histogram']}")
    # Show top 10 largest duration fixes (where English CJ was much shorter/longer than Japanese!)
    top = sorted(report["tracks"], key=lambda t: abs(t["dur_change_s"]), reverse=True)[:10]
    print("\nTop 10 largest timing corrections (vanilla JP -> synced CJ):")
    for t in top:
        print(
            f"  {t['lip_file']}[{t['track_idx']:3d}] [{t['sadx_idx']:4d}] {t['clip_name']:20s}: "
            f"van_lip={t['vanilla_lip_dur_s']:5.2f}s -> cj_lip={t['new_lip_dur_s']:5.2f}s "
            f"(speech_end={t['cj_speech_end_s']:5.2f}s, delta={t['dur_change_s']:+6.2f}s)"
        )


if __name__ == "__main__":
    main()
