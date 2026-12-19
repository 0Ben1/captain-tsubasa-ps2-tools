# captain-tsubasa-ps2-tools

Python modding scripts and PS3 `ps2_netemu` debugging utilities for **Captain Tsubasa** on PlayStation 2 (`SLPS_256.91` / `SLUS_219.91`).

## Features

- **Archive & texture tools (`scripts/ct_tools.py`)** — LZS compression/decompression, PAC/AFS inspection and repacking, TIM2 decoding, and PS2 CSM1 CLUT swizzling.
- **3D model & facial animation (`scripts/build_cj_lcv.py`, `scripts/cj_mouth_morphs.py`, `scripts/extract_to_blender.py`, `scripts/blender_fit_cj.py`)** — Blender mesh/rig extraction, fitting, skinned `.lcv` model compilation, and VU1 mouth morph generation.
- **Audio & lip-sync (`scripts/build_cj_lipsync.py`, `scripts/fix_cj_loudness.py`)** — `.liz` lip-sync generation from voice audio and bank loudness normalization.
- **ELF patching & `ps2_netemu` tracing (`scripts/patch_elf.py`, `scripts/patch_elf_debug.py`, `scripts/read_vm2_log.py`)** — ELF patching plus an on-console memory-card trace logger and `.VM2`/`.ps2` decoder for diagnosing PS3 `ps2_netemu` hangs.
- **PS2 DVD ISO mastering (`scripts/iso_patch.py`, `scripts/build_sony_iso.py`)** — In-place ISO9660/UDF sector patching and Sony-format PS2 DVD ISO rebuilding.

## Requirements

- Python 3
- Blender (only for mesh extraction/fitting scripts)
- Your own clean retail Captain Tsubasa PS2 ISO (`SLPS_256.91` or `SLUS_219.91`)

Workspace paths can be configured via `CAPTAIN_MOD_ROOT` and `CAPTAIN_MOD_WORK`.

## Status

Shared **as-is / not maintained**. No game assets, ISOs, audio banks, or copyrighted files are included.
