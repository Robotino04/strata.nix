#!/usr/bin/env python3
"""Strata prefetch for NixOS: download, verify and prepare the model files, then emit a run config.

    strata-prefetch --family swift --model IQ2_XS --context 32768 --data-dir /var/lib/strata \
        --emit-config /var/lib/strata/config.json --engine /run/current-system/.../bin/strata

Families: the Flash-Next GGUF packs (qwen, swift, abliterated, coder, unsloth, gyro), the
ready-made NVFP4 packs, the own-path q36, Tencent Hy4-Flash, and Inkling-2-Mini.  For
everything upstream knows, this tool imports the packaged setup.py and strata_control and uses
its own tables, fetchers, verifiers, fit rules and tokenizer routes: the pins, shard layouts,
file tables and engine arguments are upstream's, not transcriptions.  The abliterated family
(SC117's re-quant of Swift 1.5, not in upstream's FAMILIES) keeps its own table.

Steps (each skipped when already done):
  1. download the family's files (resumable, size- and SHA-256-verified, at pinned revisions)
  2. build the pack with upstream tools (iq_pack.py), when the family needs one
  3. fetch the DFlash 2 drafter sidecar, when the family uses one
  4. with images on: the picture reader (mmproj for the GGUF families, the Vision .strata for
     Hy4-Flash and Inkling-2-Mini, which the engine reads itself)
  5. build the tokenizer (strata_tokenizer.py, or Section 0 of the .strata file)
  6. write prepared.json and, with --emit-config, the engine run config for serve/server.py

No model weights are installed by nix: they live in --data-dir.  A fully prepared
data dir needs no network (the .done marks short-circuit every download).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import types
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SHARE = Path(os.environ.get("STRATA_SHARE", "")) if os.environ.get("STRATA_SHARE") else None
if SHARE is None:
    sys.exit("strata-prefetch: STRATA_SHARE is not set (run it through the strata package's wrapper)")

TOOLS = SHARE / "tools"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(SHARE))          # strata_control lives beside setup.py in the share

# The packaged setup.py is the source of truth: its FAMILIES/MODELS/revision pins, its
# download/verify functions, its family fetchers, its tokenizer builders, and the fit modules.
_spec = importlib.util.spec_from_file_location("strata_setup", str(SHARE / "setup.py"))
S = importlib.util.module_from_spec(_spec)
try:
    _spec.loader.exec_module(S)
except Exception as e:                  # a broken share must say so plainly
    sys.exit(f"strata-prefetch: the packaged setup.py cannot be loaded ({e})")

from strata_control import hy4_family, hy4_gguf, hy4_flash, inkling_family, hy4_fit, inkling_fit, ling32_family, ling32_fit, qwen4_family, qwen4_fit

HF_TOKEN_ENV = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
CONTEXTS_ALL = [8192, 32768, 65536, 131072, 204800, 262144, 393216, 524288, 786432, 1048576]
ISTA = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"
SC117 = "SC117/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF"
ABLITERATED_REV = "3db919a964b1f0ae0d1000ba7be90b3e38b1f7a3"

# The GGUF-pack families at the revisions setup.py pins; qwen/swift/coder read their revision
# straight from setup.py, so a flake bump updates them. abliterated (SC117's re-quant, not in
# upstream's FAMILIES) keeps its own pins: its picture reader is SC117's own file (same name as
# the original's, 64 bytes shorter, so its sha is ours, not the original's alias). The coder
# family shares the original's picture reader (upstream: its shard 2 and vision encoder are the
# original's files).
def _pack_family(models, **kw):
    return dict(models=models, **kw)

# The models a family ships: the MODELS entries whose families field names it (upstream's own
# rule, the same one unsloth/gyro/nvfp4 use below).
def models_of(family: str) -> list:
    return [m for m, d in S.MODELS.items() if d.get("families") == (family,)]

FAMILIES = {
    "qwen": {
        "repo": ISTA,
        "revision": S.HF_REVISIONS[ISTA],
        "file": "Qwen3.8-Flash-Next-GSQ-RCO-{q}-0000{i}-of-00002.gguf",
        "shards": 2,
        "tag": "",
        "name": "qwen3.8-flash-next",
        "title": "Qwen3.8-Flash-Next",
        "profile": "expert-profile.bin",
        "models": ["Q2_0", "IQ2_XS", "IQ3_XXS", "IQ3_S"],
        "vision_file": "mmproj-Qwen3.8-Flash-Next-BF16.gguf",
        "vision_repo": ISTA,
        "vision_hf": f"https://huggingface.co/{ISTA}/resolve/{S.HF_REVISIONS[ISTA]}/",
    },
    "swift": {
        "repo": "ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
        "revision": S.HF_REVISIONS["ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF"],
        "file": "Swift-Qwen3.8-Flash-Next-GSQ-RCO-{q}-0000{i}-of-00002.gguf",
        "shards": 2,
        "tag": "swift-",
        "name": "swift-1.5",
        "title": "Swift 1.5",
        "profile": "expert-profile.bin",
        # the quants ukisai publishes at the repo root (its tree: Q2_0, IQ2_XS, IQ3_XXS, IQ3_S,
        # IQ3_S_G8; upstream's own catalog names Q2_0/IQ2_XS/IQ3_XXS for swift)
        "models": ["Q2_0", "IQ2_XS", "IQ3_XXS", "IQ3_S"],
        "vision_file": "mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf",
        "vision_repo": "ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
        "vision_hf": ("https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF/"
                      "resolve/" + S.HF_REVISIONS["ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF"] + "/"),
    },
    "abliterated": {
        "repo": SC117,
        "revision": ABLITERATED_REV,
        "file": "Swift-Qwen3.8-Flash-Next-GSQ-RCO-abliterated-{q}-0000{i}-of-00002.gguf",
        "shards": 2,
        "tag": "abliterated-",
        "name": "swift-1.5-abliterated",
        "title": "Swift 1.5 abliterated",
        "profile": "expert-profile.bin",
        # SC117's tree ships Q2_0, IQ2_XS, IQ3_XXS in per-quant folders, IQ3_S at the root, and
        # its own picture reader; the pack route is the same as swift's, at SC117's own pin
        "models": ["Q2_0", "IQ2_XS", "IQ3_XXS", "IQ3_S"],
        # the quants SC117 publishes at the repo root, the rest in their own folder
        "root_models": ["IQ3_S"],
        "vision_file": "mmproj-Qwen3.8-Flash-Next-BF16.gguf",
        "vision_hf": f"https://huggingface.co/{SC117}/resolve/{ABLITERATED_REV}/",
        # SC117 publishes its own picture reader beside the text shards: the same name as the
        # original's, 64 bytes shorter, so its sha is ours. Its exact size is not published in
        # upstream's tables (the repo is not in setup.py), so this file is verified by sha only.
        "vision_pin": (0, "2e788f8c511d8093c7b43cb87b2fd7e14228340318057f8fb20c86df2efe2355"),
    },
    "coder": {
        "repo": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF",
        "revision": S.HF_REVISIONS["ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF"],
        "file": "Qwen3.8-Flash-Next-GSQ-RCO-{q}-0000{i}-of-00002.gguf",
        "shards": 2,
        "tag": "coder-",
        "name": "qwen3.8-flash-next-coder",
        "title": "Qwen3.8-Flash-Next Coder",
        "profile": "expert-profile-coder.bin",
        # the coder repo ships IQ1_M only (its tree has one quant folder); upstream's MODELS
        # table names the same set, so the family's models come from it
        "models": models_of("coder"),
        # the coder's picture reader is the original's file, at the original's pin
        "vision_file": "mmproj-Qwen3.8-Flash-Next-BF16.gguf",
        "vision_repo": ISTA,
        "vision_hf": f"https://huggingface.co/{ISTA}/resolve/{S.HF_REVISIONS[ISTA]}/",
    },
}

# Unsloth, Gyro and NVFP4: upstream's own family tables (hf pattern, shard tables, sha pins,
# pack_args --compat-bf16, the ISTA picture reader in mmproj_hf). The models a family ships are
# the MODELS entries whose families field names it.
def models_of(family: str) -> list:
    return [m for m, d in S.MODELS.items() if d.get("families") == (family,)]

FAMILIES["unsloth"] = dict(S.FAMILIES["unsloth"], profile="expert-profile.bin",
                           models=models_of("unsloth"))
FAMILIES["gyro"] = dict(S.FAMILIES["gyro"], profile="expert-profile.bin",
                        models=models_of("gyro"))
FAMILIES["nvfp4"] = dict(S.FAMILIES["nvfp4"], profile="expert-profile.bin",
                         models=models_of("nvfp4"))

# The own-path q36 and ornith, and the shapes with their own engine binaries. Hy4-Flash is one
# display family with two routes: the .strata builds run on strata-hy4, AngelSlim's GGUF builds
# (0.1.75) run on the main strata binary (STRATA_BUILD_HY4_FLASH), split by the model's "format".
FAMILIES["q36"] = dict(S.OWN_PATH_FAMILIES["qwen36"], models=list(S.OWN_PATH_FAMILIES["qwen36"]["models"]))
FAMILIES["ornith"] = dict(S.OWN_PATH_FAMILIES["ornith"], models=list(S.OWN_PATH_FAMILIES["ornith"]["models"]))
FAMILIES["hy4"] = dict(S.HY4_FAMILIES["hy4-flash"],
                       models=list(S.HY4_FAMILIES["hy4-flash"]["models"]) +
                       [m for m in hy4_gguf.ORDER if m not in S.HY4_FAMILIES["hy4-flash"]["models"]])
FAMILIES["inkling"] = dict(S.INKLING_FAMILIES["inkling-2-mini"],
                           models=list(S.INKLING_FAMILIES["inkling-2-mini"]["models"]))
# Ling-3.2-Air (strata-ling32) and Qwen4-35B-A3B (the qwen4exp engine built into strata) come
# straight from their family modules; the models shipped are the module's own build names.
FAMILIES["ling32"] = {"title": ling32_family.TITLE, "name": ling32_family.FAMILY,
                      "tag": ling32_family.TAG, "arch": ling32_family.ARCH, "vision": True,
                      "models": [ling32_family.BUILD]}
FAMILIES["qwen4"] = {"title": qwen4_family.TITLE, "name": qwen4_family.FAMILY,
                     "tag": qwen4_family.TAG, "arch": qwen4_family.ARCH, "vision": True,
                     "models": list(qwen4_family.GGUF_BUILDS)}

KIND = {
    "qwen": "pack", "swift": "pack", "abliterated": "pack", "coder": "pack",
    "unsloth": "pack", "gyro": "pack", "nvfp4": "ready", "q36": "own", "ornith": "own",
    "hy4": "hy4", "inkling": "inkling", "ling32": "ling32", "qwen4": "q4",
}


def kind_of(family: str, model: str) -> str:
    """The route one model takes: Hy4-Flash splits by the model's format (the .strata builds on
    strata-hy4, AngelSlim's GGUF builds on the main engine), every other family has one route."""
    if family == "hy4" and hy4_gguf.canonical(model):
        return "hy4gguf"
    return KIND[family]

# The GPU image encoder takes about 1.4 GB of VRAM; upstream puts it on cards of 24 GB or more
# (vision_reader's GPU_MIN_VRAM_GB) and reads pictures on the CPU below.
VISION_GPU_MIN_VRAM_MIB = 24064
VISION_MAX_TOKENS = {"gpu": 1024, "cpu": 300}
VISION_THREADS_CAP = 16


# The shard that carries the PLE table. setup scans the GGUF headers after the download
# (shard 2 for qwen and coder, shard 1 for swift; SC117's re-quant keeps Swift's split).  A
# dry run has no files to scan, so the hint drives the printed arguments; in a real run the
# files are on disk before the arguments are built and the scan's answer is authoritative.
PLE_SHARD = {"qwen": 2, "coder": 2, "swift": 1, "abliterated": 1}


def find_ple(family: str, gg: list) -> Path | None:
    """The shard holding per_layer_token_embd.weight, by scanning the headers when the files are
    there, by the published layout when they are not.  4-shard packs get no --ple-gguf: the
    engine finds its table in the shard set itself (upstream writes the flag for 2-shard packs
    only)."""
    if len(gg) > 2:
        return None
    present = [s for s in gg if s.exists()]
    if len(present) == len(gg):
        import gguf_reader as G
        for s in present:
            try:
                if any(t.name == "per_layer_token_embd.weight" for t in G.GGUFFile(s).tensors):
                    return s
            except (ValueError, struct.error):
                pass
        return None
    i = PLE_SHARD.get(family)
    return gg[i - 1] if i and 1 <= i <= len(gg) else None


# What the new routes' build_args add for the run config (the hy4-GGUF launcher's own config
# dict, the ling32 plan tier, the qwen4 MTP/vision pieces); main() merges it into the config.
EXTRA_CFG: dict = {}


def hy4gguf_args(a, folder: Path, pack: Path, data: Path, vision_on: bool, vram, extra: list,
                 dry: bool = False) -> list:
    """AngelSlim's Hy4-Flash GGUF on the main strata engine (built with STRATA_BUILD_HY4_FLASH,
    one CUDA card): mirror the launcher's own path (LaunchSettings -> hy4_flash.defaults ->
    config), so the engine arguments and the expert pool come from the launcher's rules, not a
    copy.  A dry run has neither the files on disk nor a card to measure - defaults() reads the
    model's MTP layout and config() reads the pack - so the plan is composed from the same
    formula's pure parts: upstream's trunk/draft reserves for this context and KV format."""
    from strata_cli.launch import settings as LS
    first = folder / hy4_gguf.first_shard_name(a.model)
    mmproj = folder / hy4_gguf.VISION_FILE
    exe = Path(a.engine) if a.engine else Path("strata")
    gpus = [int(g) for g in (a.gpu or "").split(",") if g.strip()] or [0]
    kv = a.kv if a.kv in hy4_gguf.KV_CHOICES else hy4_gguf.DEFAULT_KV
    mtp = a.mtp != "off" and a.drafter != "off"
    if dry:
        reserve = hy4_flash.trunk_reserve_gib(a.context, kv) \
            + (2.0 if vision_on else 0.0) \
            + (hy4_flash.draft_workspace_gib(a.context, kv) if mtp else 0.0)
        pool = round(max(0.0, vram / 1024 - reserve), 2) if vram else None
        cfg = {"exe": str(exe.parent / engine_bin("", "")), "cwd": str(SHARE),
               "arch": "hy4-flash", "backend": "cuda", "model_name": hy4_gguf.model_key(a.model),
               "tokenizer": str(pack / "tokenizer"),
               "args": ["--native", str(first), "--pack", str(pack), "--context", str(a.context)]
               + (["--expert-vram", str(pool)] if pool is not None else [])
               + (["--vision-shard", str(mmproj)] if vision_on else [])
               + (["--mtp", "--draft-tokens", "3"] if mtp else []),
               "env": {"HY4_FLASH_DIRECT_CONTEXT": str(a.context),
                       "STRATA_HY4_FLASH_KV": hy4_flash.KV_FORMATS[kv]},
               "kv": kv, "gpu": gpus, "parallel": 1, "mtp": mtp,
               "drafting": "mtp" if mtp else "off", "split_engine": "off"}
        EXTRA_CFG["cfg"] = cfg
        if pool is None:
            say("[strata-prefetch] note: no CUDA card measured here; the launcher sizes the expert "
                "pool (--expert-vram) from the card at start, the engine adds the mtp layout checks")
        return list(cfg["args"]) + extra
    s = LS.LaunchSettings(family="hy4-flash", model="Q4_K_M", model_path=str(first),
                          pack_path=str(pack), data_dir=str(data), context=a.context,
                          vision="on" if vision_on else "off", kv=kv, gpus=gpus,
                          engine_path=str(exe))
    if a.mtp == "off" or a.drafter == "off":
        s.mtp, s.drafting = "off", "off"
    elif a.mtp == "on":
        s.mtp, s.drafting = "on", "mtp"
    card = {"vendor": "nvidia", "index": gpus[0], "name": "", "driver": True,
            "vram_gb": (vram / 1024) if vram else 0.0}
    try:
        hy4_flash.defaults(s, types.SimpleNamespace(usable_gpus=[card]), SHARE)
        cfg = hy4_flash.config(s, SHARE)
    except ValueError as e:
        fail(str(e), "hy4-flash GGUF runs on one NVIDIA card with a strata built with "
                     "STRATA_BUILD_HY4_FLASH=ON; both shards, the mmproj and the pack must be there")
    cfg["model_name"] = hy4_gguf.model_key(a.model)
    EXTRA_CFG["cfg"] = cfg
    return list(cfg["args"]) + extra


def engine_shape(exe: str):
    """The model shape a strata binary was compiled for, from its own `--geometry` (the answer is
    the geometry name, cmake/strata_geometry.cmake). None when the binary cannot answer: the gate
    is skipped then, so a binary without the flag is not a reason to stop. The expert kernels take
    their widths from it, so a pack checked against the wrong shape dies at the first request
    ("native experts: expert geometry is not whole blocks")."""
    try:
        out = subprocess.run([exe, "--geometry"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    said = (out.stdout or "").strip().splitlines()
    return said[0].strip() if out.returncode == 0 and said and said[0].strip() else None


def engine_bin(family: str, kind: str = "") -> str:
    """The engine binary a family runs: strata-hy4, strata-inkling and strata-ling32 are their
    own targets, installed beside strata by the flake's engine package; Hy4-Flash's GGUF builds
    run on the main strata binary (it carries the GGUF engine), as does qwen4."""
    if family == "hy4":
        return "strata" if kind == "hy4gguf" else hy4_family.EXE
    if family == "inkling":
        return inkling_family.EXE
    if family == "ling32":
        return ling32_family.EXE
    return "strata"


def contexts_of(family: str, model: str = "") -> list:
    if family == "hy4":
        # the GGUF builds take hy4_gguf's own ladder (a 16K step the .strata ladder lacks)
        return list(hy4_gguf.CONTEXTS) if hy4_gguf.canonical(model) else list(hy4_family.CONTEXTS)
    if family == "inkling":
        return list(inkling_family.CONTEXTS)
    if family == "ling32":
        return list(ling32_family.CONTEXTS)
    if family == "qwen4":
        return list(qwen4_fit.CONTEXTS)
    if family in ("q36", "ornith"):
        return [c for c in CONTEXTS_ALL if c <= 262144]   # trained 262,144: no rope scaling on this path
    return CONTEXTS_ALL


def model_folder(family: str, fam: dict, model: str, data: Path) -> Path:
    """Where the family's files live, in upstream's own layouts: the GGUF packs in
    models/<tag><model>, Hy4-Flash and Inkling in their family folder, the ready packs in the
    repo-named folder."""
    if family == "hy4":
        return data / "models" / hy4_family.FAMILY      # every build and the shared Engram/mmproj
    if family == "inkling":
        return data / "models" / inkling_family.FAMILY
    if family == "ling32":
        return data / "models" / ling32_family.FAMILY
    if family == "qwen4":
        # qwen4_folder(): the family folder, all quant names inside it (trunk40.gguf belongs to
        # the default quant, trunk40-<quant>.gguf to the others); the pack is per quant
        return data / "models" / qwen4_family.FAMILY
    if family == "nvfp4":
        return data / "models" / S.MODELS[model]["repo"].replace("/", "--")
    return data / "models" / (fam["tag"] + model)


def pack_dir(family: str, fam: dict, model: str, data: Path) -> Path:
    if family == "nvfp4":
        return S.ready_paths(model, data / "models")["pack"]
    return data / "packs" / (fam["tag"].lower() + model.lower())


def vision_pin(family: str, fam: dict, model: str, data: Path):
    """(url, file, size, sha) for the family's picture reader, from setup's own tables. None for
    hy4 and inkling: their Vision lives inside the family's .strata files, read by the engine."""
    if family in ("hy4", "inkling", "ling32"):
        return None
    if family == "qwen4":
        # the GGUF build reads pictures through Unsloth's mmproj with strata-vision (the bare
        # --vision flag; the reader runs on the CPU).  GGUF_REMOTE is a per-role relpath table,
        # so the URL comes from setup's own URL builder.
        rel, size, sha = qwen4_family.gguf_files(model)["mmproj"]
        return (S.qwen4_gguf_urls("mmproj", model)[0], rel.rsplit("/", 1)[-1], size, sha)
    if family == "ornith":
        f = fam["mmproj"]
        return (fam["mmproj_hf"] + f, f, *fam["sha256"][f])
    f = fam.get("vision_file", fam.get("mmproj"))
    base = fam.get("vision_hf") or fam.get("mmproj_hf")
    pin = fam.get("vision_pin")
    if pin is None:
        # the pin comes from setup's own table for the repo the picture reader is published in
        repo = fam.get("vision_repo")
        pin = S.REPO_PINS.get(repo, {}).get(f) if repo else None
    if pin is None and family == "q36":
        pin = S.QWEN36_FILES[f]
    if pin is None:
        pin = fam.get("mmproj_sha256")
    if pin is None:
        pin = S.ISTA_FILES[f]
    return (base + f, f, pin[0], pin[1])


def file_plan(family: str, fam: dict, model: str, vision: bool, folder: Path, data: Path,
              drafter: bool = True, mtp: bool = True) -> list:
    """(url, dst, what, sha, size) for every file the family needs, from upstream's own tables.
    `drafter` adds Inkling-2-Mini's DFlash 2 sidecar; the pack routes have no drafter file."""
    out = []
    if family in ("qwen", "swift", "abliterated", "coder"):
        # the layout is per repo, the way setup's own hf template says: qwen and coder publish
        # in a per-quant folder, swift at the repo root. abliterated (SC117's re-quant, not in
        # upstream's FAMILIES) publishes in per-quant folders, the way its repo lays them out.
        up = S.FAMILIES.get(family)
        base = (S.model_hf(up, model) if up
                else f"https://huggingface.co/{SC117}/resolve/{ABLITERATED_REV}/{model}/"
                if model not in fam.get("root_models", [])
                else f"https://huggingface.co/{SC117}/resolve/{ABLITERATED_REV}/")
        for i in range(1, fam["shards"] + 1):
            f = S.model_file(up, model, i) if up else fam["file"].format(q=model, i=i)
            pin = S.REPO_PINS.get(fam["repo"], {}).get(f)
            out.append((base + f, folder / f, f"{fam['title']} {model} shard {i}",
                        pin[1] if pin else None, pin[0] if pin else 0))
        if vision:
            url, f, size, sha = vision_pin(family, fam, model, data)
            out.append((url, data / "models" / f, f"picture reader {f}", sha, size))
    elif family in ("unsloth", "gyro"):
        base = S.model_hf(fam, model)
        for i in range(1, S.model_shards(fam, model) + 1):
            f = S.model_file(fam, model, i)
            size, sha = S.fam_pin(fam, Path(f))
            out.append((base + f, folder / f, f"{fam['title']} {model} shard {i}", sha, size))
        if vision:
            url, f, size, sha = vision_pin(family, fam, model, data)
            out.append((url, data / "models" / f, f"picture reader {f}", sha, size))
    elif family == "nvfp4":
        # ready_files yields (role, repo, rev, path, size, sha); ready_where wants the tuple
        # itself (it lays the file at models_dir/<repo with -- >/<path>)
        for e in S.ready_files(model):
            if e[0] == "src":
                continue                       # a prepare's source checkpoint belongs to the prepare step
            out.append((f"https://huggingface.co/{e[1]}/resolve/{e[2]}/{e[3]}",
                        S.ready_where(data / "models", e),
                        f"{fam['title']} {e[3]}", e[5], e[4]))
        if vision:
            url, f, size, sha = vision_pin(family, fam, model, data)
            out.append((url, data / "models" / f, f"picture reader {f}", sha, size))
    elif family in ("q36", "ornith"):
        # the own-path GGUF families: one file per quant in the family's own repo, the mmproj
        # beside it; q36 pins in QWEN36_FILES, ornith in its model table (fam["sha256"])
        f = fam["file"].format(q=model)
        size, sha = (S.QWEN36_FILES[f] if family == "q36" else fam["sha256"][f])
        out.append((fam["hf"] + f, folder / f, f"{fam['title']} {model}", sha, size))
        if vision:
            url, f, size, sha = vision_pin(family, fam, model, data)
            out.append((url, folder / f, f"picture reader {f}", sha, size))
    elif family == "hy4" and hy4_gguf.canonical(model):
        # AngelSlim's GGUF builds (0.1.75): the two shards and the picture reader, from the
        # pinned commit hy4_gguf.REVISION; hy4_gguf_fetch downloads and verifies each.
        for name in hy4_gguf.files_of(model, vision):
            size, sha = hy4_gguf.size_of(name), hy4_gguf.sha256_of(name)
            out.append((hy4_gguf.url_of(name), folder / name, f"{fam['title']} {name}", sha, size))
    elif family == "hy4":
        src = hy4_family.sources()[0]
        for name in hy4_family.files_of(model, vision):
            urls = hy4_family.urls_for(name, src)
            size, sha = hy4_family.FILES[name]
            out.append((urls[0], folder / name, f"{fam['title']} {name}", sha, size))
            if len(urls) > 1:                # big builds serve as parts; hy4_fetch joins them
                for j, u in enumerate(urls[1:], 2):
                    out.append((u, folder / f"{name}.part-{j:02d}", f"{name} part {j}", None, 0))
    elif family == "ling32":
        src = ling32_family.sources()[0]
        names = [ling32_family.MODEL_FILE] + ([ling32_family.VISION_FILE] if vision else []) \
            + ([ling32_family.MTP_FILE] if mtp else [])
        for name in names:
            urls = ling32_family.urls_for(name, src)
            size, sha = ling32_family.FILES[name]
            out.append((urls[0], folder / name, f"{fam['title']} {name}", sha, size))
            if len(urls) > 1:                # the model is hosted in parts; ling32_fetch joins them
                for j, u in enumerate(urls[1:], 2):
                    out.append((u, folder / f"{name}.part-{j:02d}", f"{name} part {j}", None, 0))
    elif family == "qwen4":
        # Unsloth's quant in two shards + the picture reader (setup's pinned URL builder); the
        # drafter is BUILT at install (mtp_fetch/mtp_pack q8_0/mtp_rt), not downloaded, and the
        # expert profile is written, not fetched.  The fetch loop calls qwen4_gguf_fetch by role.
        files = qwen4_family.gguf_files(model)
        for role in ("shard1", "shard2") + (("mmproj",) if vision else ()):
            rel, size, sha = files[role]
            out.append((S.qwen4_gguf_urls(role, model)[0], folder / rel.rsplit("/", 1)[-1],
                        f"{fam['title']} {model} ({role})", sha, size))
    elif family == "inkling":
        # drafter=True puts upstream's DFlash 2 sidecar (dflash2.safetensors) in the plan; it is
        # optional (a missing one means the model runs without a drafter), so the fetch step gets
        # it through inkling_fetch_dflash2, which never aborts a run.
        for name in inkling_family.files_of(model, vision, drafter=drafter):
            src = inkling_family.sources_for(name)[0]
            pins = inkling_family.pins_for(name)
            size, sha = pins[0] if pins else (0, None)
            out.append((inkling_family.urls_for(name, src)[0], folder / name,
                        f"{fam['title']} {name}", sha, size))
    return out


def say(msg=""):
    print(msg, flush=True)


def fail(msg, hint=None):
    say(f"[strata-prefetch] ERROR: {msg}")
    if hint:
        say(f"  {hint}")
    sys.exit(1)


def ok(msg):
    say(f"[strata-prefetch] ok: {msg}")


def done(path: Path) -> bool:
    return path.with_name(path.name + ".done").exists()


def token_headers(token) -> dict:
    headers = {"User-Agent": "strata-nix"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def verify_file(dst: Path, sha: str, size: int, own: bool) -> None:
    """A downloaded file against its published pin. With a size, through setup's own
    verify_sha256 (which checks size + sha and writes the finish mark); with the sha alone
    (SC117's picture reader: its size is not in upstream's tables), the sha is checked here and
    setup's mark is written. A mismatch deletes the file and stops."""
    if size:
        S.verify_sha256(dst, size, sha, own=own)
        return
    digest = sha256_of(dst)
    if digest != sha:
        dst.unlink()
        fail(f"{dst.name}: the sha256 is {digest}, not the published {sha}", "delete it and run again")
    S.mark(dst, f"sha256 {sha}")


def download(url: str, dst: Path, what: str, token) -> None:
    """Resumable download with a size check (a .done mark short-circuits). The SHA-256 check for
    pinned files runs after, through upstream's own verify_sha256, which writes the finish mark."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and done(dst):
        ok(f"{what} already present")
        return
    headers = token_headers(token)
    total = 0
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, method="HEAD", headers=headers)
            total = int(urllib.request.urlopen(req, timeout=60).headers.get("Content-Length", 0))
            break
        except OSError as e:
            if attempt == 4:
                fail(f"cannot reach {url.split('/')[2]} ({e})", "check the network and run again (everything else is kept)")
            time.sleep(5)
    if dst.exists() and total and dst.stat().st_size == total:
        S.mark(dst)
        ok(f"{what} already present")
        return
    part = dst.with_name(dst.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    for attempt in range(30):
        try:
            req = urllib.request.Request(url, headers={**headers, "Range": f"bytes={have}-"})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have else "wb") as f:
                if have and r.status != 206:
                    f.seek(0)
                    f.truncate()
                    have = 0
                last = 0.0
                while True:
                    b = r.read(8 << 20)
                    if not b:
                        break
                    f.write(b)
                    have += len(b)
                    if time.time() - last > 10:
                        last = time.time()
                        size = f"{have / 1e9:6.2f} / {total / 1e9:.2f} GB ({100 * have / total:.0f}%)" if total else f"{have / 1e6:7.1f} MB"
                        print(f"\r  {what}: {size}   ", end="", flush=True)
            print()
            if not total or have >= total:
                break
        except OSError as e:
            print()
            say(f"  download interrupted ({e}); retrying in 10 s ...")
            time.sleep(10)
    if total and part.stat().st_size != total:
        fail(f"could not finish downloading {dst.name}", "check the network and run again (the download resumes)")
    part.replace(dst)
    ok(f"{what} downloaded")


def check_shard(shard: Path) -> None:
    """The shard is present and whole: its header must not name tensors running past the file's end."""
    import gguf_reader as G
    if not shard.exists():
        fail(f"missing {shard}")
    try:
        g = G.GGUFFile(shard)
    except (ValueError, struct.error) as e:
        fail(f"{shard.name} is not a whole GGUF shard ({e})", "delete it and run again")
    need = g.data_start + max((t.offset + (t.expected_bytes() or 0) for t in g.tensors), default=0)
    if shard.stat().st_size < need:
        fail(f"{shard.name} is short: {shard.stat().st_size:,} of {need:,} bytes",
             "delete it and run again (or put a whole shard into --gguf-dir)")


def run_tool(script: str, *args, env=None) -> None:
    cmd = [sys.executable, str(TOOLS / script), *(str(a) for a in args)]
    say("  > " + " ".join(cmd[2:]))
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        fail(f"{script} failed (exit {r.returncode})")


def mem_total_gb() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemTotal"):
            return int(line.split()[1]) * 1024 / 2**30
    return 0.0


def nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    for cand in (found, "/run/current-system/sw/bin/nvidia-smi", "/usr/bin/nvidia-smi"):
        if cand and os.path.exists(cand):
            return cand
    return None


def vram_mib(gpu: str | None) -> int | None:
    """The card's VRAM as nvidia-smi reports it, in MiB: the --gpu card when one is named, else the
    card with the most (the engine's own pick). None when nvidia-smi cannot be asked: the PC reads
    as a unified-memory machine, as upstream treats an iGPU/UMA box (no VRAM/SSD caps to write)."""
    smi = nvidia_smi()
    if smi is None:
        return None
    cmd = [smi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"]
    if gpu:
        cmd += ["-i", gpu.split(",")[0].strip()]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except OSError:
        return None
    if r.returncode != 0:
        return None
    values = [int(v) for v in r.stdout.splitlines() if v.strip().isdigit()]
    return max(values) if values else None


def resolve_vision(asked: str, gpu: str | None) -> str:
    """'auto' -> the GPU encoder on a card of 24 GB of VRAM or more, the CPU encoder below
    (upstream's rule); what was asked for otherwise, kept as it is."""
    if asked != "auto":
        mib = vram_mib(gpu)
        if asked == "gpu" and mib is not None and 0 < mib < VISION_GPU_MIN_VRAM_MIB:
            say(f"[strata-prefetch] images: the GPU encoder keeps ~1.4 GB of VRAM that a {mib / 1024:.0f} GB card "
                "would use for experts; kept as asked (--vision cpu reads pictures on the CPU instead)")
        return asked
    mib = vram_mib(gpu)
    if mib is None:
        say("[strata-prefetch] images: no nvidia-smi to ask the card's memory; the CPU encoder it is")
        return "cpu"
    mode = "gpu" if mib >= VISION_GPU_MIN_VRAM_MIB else "cpu"
    say(f"[strata-prefetch] images: the {mode} encoder (the card has {mib / 1024:.1f} GB of VRAM)")
    return mode


def vision_threads() -> int:
    return max(1, min((os.cpu_count() or 8) // 2, VISION_THREADS_CAP))


def build_args(a, fam, kind, folder, pack, rt, ram, vram, vision_on, low_ram, mode, data: Path,
               dry: bool = False) -> list:
    """The engine's command line, per family kind. The shapes are setup.py's: pack/ready follow
    strata_control/setup_config, q36/hy4/inkling follow install_own_path / install_hy4_flash /
    install_inkling2. A dry run never reaches the inkling drafter probe (network-free)."""
    ctx = a.context
    extra = a.extra_arg
    if kind in ("pack", "ready"):
        if kind == "ready":
            rp = S.ready_paths(a.model, data / "models")
            dense = str(rp["dense"])
            args = ["--pack", str(rp["pack"]), "--native", dense, "--native-dense-gguf", dense,
                    "--ple-gguf", str(rp["ple"])]
            if "embd" in rp:
                args += ["--embd-gguf", str(rp["embd"])]
            rt_arg = str(S.prepared_dir(a.model, data / "models") / "mtp") \
                if S.prepared_done(a.model, data / "models") else str(rt)
        else:
            gg = [p[1] for p in file_plan(a.family, fam, a.model, False, folder, data)
                  if p[1].suffix == ".gguf"]
            ple = find_ple(a.family, gg)
            args = ["--pack", str(pack), "--native", str(gg[0])]
            if len(gg) <= 2 and ple is not None:
                args += ["--ple-gguf", str(ple)]
            rt_arg = str(rt)
        args += ["--expert-profile", str(SHARE / "data" / fam.get("profile", "expert-profile.bin")),
                 "--expert-cache", "auto", "--prefill", "auto", "--spec", "4", "--spec-min-p", "0.5",
                 "--mtp", rt_arg, "--max-context", str(ctx)]
        # setup's KV rule: from 8K up the cache runs 8-bit; from 64K it streams from RAM when it fits
        kv = "int8" if ctx > 8192 else "fp16"
        if ctx > 8192:
            args += ["--kv", kv]
        kv_gb = S.kv_streaming_ram_gb(ctx, kv)
        stream = ctx >= 65536 and ram >= S.kv_streaming_need_gb(a.model, ctx, kv)
        if stream:
            args += ["--kv-resident", "32768"]
        if S.MODELS[a.model].get("budget"):           # Unsloth / NVFP4: the RAM-budget mode
            rb = S.resident_budget_gib(a.model, ram, kv_gb if stream else 0.0, False)
            if rb <= 0:
                args += ["--ssd-experts"]
                say(f"[strata-prefetch] note: {a.model}'s cold experts stream from the SSD on this PC")
            else:
                args += ["--resident-budget-gib", str(rb)]
        elif low_ram == "on":
            args += ["--mmap-experts"]
        if vision_on:
            args.append("--vision")
            if mode == "gpu" and not any(x == "--vram-reserve-mib" for x in extra):
                args += ["--vram-reserve-mib", "700"]
        return args + extra
    if kind == "hy4gguf":
        # AngelSlim's GGUF build on the main strata engine (built with STRATA_BUILD_HY4_FLASH):
        # the run config comes from the launcher's own rules, so prefetch mirrors its exact path
        # (strata_cli.launch.settings + hy4_flash.defaults/config), one CUDA card, no tuner.
        return hy4gguf_args(a, folder, pack, data, vision_on, vram, extra, dry=dry)
    if kind == "ling32":
        model_file = folder / ling32_family.MODEL_FILE
        device = {"gpu": "gpu", "cpu": "cpu"}.get(a.vision, "auto")
        shim = type("A", (), {"tier": None, "vram_budget_gib": None, "ram_budget_gib": None,
                              "turbo_ssd": False, "expert_skip": None, "cpu_coexec": 0,
                              "gguf_dir": None})()
        unified = vram is None
        fit, adv = S.ling32_engine_args(shim, None if unified else vram / 1024, ram, unified, ctx,
                                        vision_on, device, mtp=a.mtp != "off", backend="cuda",
                                        card_gib=None if unified else vram / 1024)
        args = ["--model", str(model_file)] + list(fit)
        if vision_on:
            args += ["--vision", str(folder / ling32_family.VISION_FILE)]
            if device in ("gpu", "cpu"):
                args += ["--vision-device", device]
            args = ling32_family.with_pixel_cap(args, "", None if device == "auto" else device)
        EXTRA_CFG[ling32_family.PLAN_TIER_KEY] = adv.get("tier")
        return args + extra
    if kind == "q4":
        files = qwen4_family.gguf_files(a.model)
        trunk = folder / qwen4_family.gguf_trunk_view(a.model)
        shard2 = folder / files["shard2"][0].rsplit("/", 1)[-1]
        mmproj = folder / files["mmproj"][0].rsplit("/", 1)[-1]
        rt = folder / qwen4_family.GGUF_MTP_RT
        unified = vram is None
        vram_gib = None if unified else vram / 1024
        mtp_rt = rt if a.mtp != "off" and (rt / "dense.bin").is_file() else None
        kv, _stepped = qwen4_fit.kv_step_down(a.model, ctx, vram_gib, ram, kv=a.kv,
                                              chosen=bool(a.kv), unified=unified,
                                              mtp=mtp_rt is not None, vision=vision_on)
        spec_k = qwen4_fit.mtp_spec_k(None)
        # upstream's own shape (setup.py:12145): the drafter is NOT in the arguments, it is the
        # config key qwen4_mtp, which serve turns into --mtp <rt> --spec K --spec-min-p 0.5 at
        # the start (qwen4_kind.py) - so the args keep the plain GGUF_PLAIN_SPEC --spec 2.
        args = qwen4_family.gguf_engine_args(
            trunk, shard2, pack=pack, profile=folder / qwen4_family.GGUF_PROFILE_FILE,
            vision=mmproj if vision_on else None, ctx=ctx, kv=kv,
            vram_gb=vram_gib, ram_gb=ram, unified=unified, backend="cuda")
        EXTRA_CFG["kv"] = kv
        EXTRA_CFG["q4_mtp_rt"], EXTRA_CFG["q4_spec_k"], EXTRA_CFG["q4_mmproj"] = mtp_rt, spec_k, mmproj
        return list(args) + extra
    if kind == "own":
        gguf = str([p[1] for p in file_plan(a.family, fam, a.model, vision_on, folder, data)
                    if p[1].suffix == ".gguf"][0])
        args = ["--native", gguf, "--max-context", str(ctx), "--prefill", "auto", "--mtp", str(fam["mtp"])]
        if a.kv and a.kv in ("fp32", "fp16", "fp8", "fp4"):
            args += ["--kv", a.kv]
        if vision_on:
            args.append("--vision")
        return args + extra
    if kind == "hy4":
        args = ["--native", str(folder / hy4_family.build_file(a.model)),
                "--engram", str(folder / hy4_family.ENGRAM_FILE),
                "--max-context", str(ctx), "--session-reuse", "1"]
        if vision_on:
            args += ["--vision", str(folder / hy4_family.VISION_FILE)]
        gpus = len([g for g in (a.gpu or "").split(",") if g.strip()])
        unified = vram is None
        if gpus >= 2:
            args += ["--layer-split", "auto"]
        if not unified:
            placed = hy4_fit.place(a.model, vram / 1024, ram, unified, ctx, vision_on, extra_vram_gib=0.0)
            args += ["--vram-experts-gb", f"{placed['vram_gb']:.2f}",
                     "--ram-experts-gb", f"{placed['ram_gb']:.2f}"]
            if placed.get("ssd_gb", 0.0) > 1.0:
                say(f"[strata-prefetch] note: {a.model} spills ~{placed['ssd_gb']:.0f} GB of experts to the SSD; "
                    "a smaller build fits this PC better")
        return args + extra
    # inkling
    args = ["--native", str(folder / inkling_family.build_file(a.model)), "--max-context", str(ctx)]
    if a.kv and a.kv in ("fp16", "fp8", "k8v8", "k8v4"):
        args += ["--kv", a.kv]
    drafter_on = a.drafter != "off"
    if not drafter_on:
        args += ["--draft", "off"]
    if vision_on:
        args += ["--vision", str(folder / inkling_family.VISION_FILE)]
    # DFlash 2 is the one drafter of every Inkling build (0.2.23 on): its sidecar sits beside
    # the model file and the engine picks it up from there; setup passes no drafter flag, so
    # neither do we. "off" above is what turns drafting down.
    gpus = len([g for g in (a.gpu or "").split(",") if g.strip()])
    unified = vram is None
    if gpus >= 2:
        args += inkling_fit.multi_gpu_flags([{"index": i, "vram_gb": 0} for i in range(gpus)], windows=False)
    elif not unified:
        placed = inkling_fit.place(a.model, vram / 1024, ram, unified, ctx, vision_on,
                                   parallel=a.parallel or 1, dspark=drafter_on, backend="cuda")
        args += S.inkling_expert_flags(placed, backend="cuda")
        if placed.get("ssd_gb", 0.0) > 0.05:
            args += ["--ssd-experts"]
            say(f"[strata-prefetch] note: ~{placed['ssd_gb']:.1f} GB of experts stream from the SSD")
    return args + extra


def q4_disk_gb(plan: list, folder: Path, model: str, mtp: bool) -> float:
    """GB still to write for the qwen4 GGUF route, in upstream's units (setup.py:12065): the
    missing bytes of each planned file (a resumable .part counts toward it), plus the trunk view
    and pack the install writes (the quant's extra_gb, already GB), plus the drafter's temporary
    tensors and runtime while it is being built.  File pins are bytes; the install terms are GB,
    so the bytes are converted here, once."""
    left = 0.0
    for _, dst, _, _, sz in plan:
        if sz and not dst.exists():
            part = dst.with_name(dst.name + ".part")
            left += (sz - (part.stat().st_size if part.is_file() else 0)) / 1e9
    if not (folder / qwen4_family.gguf_trunk_view(model)).is_file():
        left += qwen4_fit.gguf_quant(model)["extra_gb"]
    if mtp and not (folder / qwen4_family.GGUF_MTP_RT / "dense.bin").is_file():
        left += (qwen4_fit.GGUF_MTP_FETCH_BYTES + qwen4_fit.GGUF_MTP_BYTES) / 1e9
    return left


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", default="swift", choices=sorted(FAMILIES))
    ap.add_argument("--model", default="IQ2_XS", help="the quant/build; each family has its own set")
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--gguf-dir", help="a directory holding the family's files already downloaded")
    ap.add_argument("--low-ram", choices=["on", "off"], help="default: automatic from the RAM and the model's need")
    ap.add_argument("--vision", choices=["off", "auto", "cpu", "gpu"], default="auto",
                    help="images: auto picks the GPU encoder from 24 GB of VRAM, the CPU one below; "
                         "Hy4-Flash and Inkling-2-Mini read pictures through their own Vision file")
    ap.add_argument("--vision-exe", help="the packaged strata-vision binary (needed for the GGUF families)")
    ap.add_argument("--kv", help="KV cache type: inkling fp16/fp8/k8v8/k8v4, q36 fp32/fp16/fp8/fp4")
    ap.add_argument("--drafter", choices=["dflash2", "on", "off"], default="on",
                    help="Inkling-2-Mini builds: the DFlash 2 sidecar (default) or off")
    ap.add_argument("--mtp", choices=["on", "off"], default="on",
                    help="Ling-3.2-Air: the MTP sidecar beside the model (default) or off")
    ap.add_argument("--parallel", type=int, metavar="N",
                    help="several requests at once; written into the config's 'parallel' key")
    ap.add_argument("--emit-config")
    ap.add_argument("--dry-run", action="store_true",
                    help="print what would be downloaded and built, then stop")
    ap.add_argument("--engine")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int)
    ap.add_argument("--unload-secs", type=int, default=None)
    ap.add_argument("--gpu")
    ap.add_argument("--api-key-file")
    ap.add_argument("--hf-token-file")
    ap.add_argument("--sampling-json")
    ap.add_argument("--mcp-json")
    ap.add_argument("--extra-arg", action="append", default=[])
    a = ap.parse_args()

    fam = FAMILIES[a.family]
    kind = kind_of(a.family, a.model)
    if a.model not in fam["models"]:
        fail(f"{a.family} has no {a.model} model", "choose one of: " + ", ".join(fam["models"]))
    if a.context not in contexts_of(a.family, a.model):
        fail(f"{a.family} does not use context {a.context}",
             "choose one of: " + ", ".join(str(c) for c in contexts_of(a.family, a.model)))
    if kind == "q4" and a.engine:
        # qwen4's pack is written for the q4_lite shape (hidden 2048, expert ff 512), and the CPU
        # expert kernels check its quant rows against the shape the binary was compiled for. An
        # engine of another shape accepts the pack, loads it, and dies at the first request with
        # "native experts: expert geometry is not whole blocks", so the shape is asked now.
        shape = engine_shape(a.engine)
        if shape is not None and shape != qwen4_family.SHAPE:
            fail(f"the engine for qwen4 is compiled for the {shape} shape, not {qwen4_family.SHAPE}",
                 "qwen4 runs on the engine of its own shape: services.strata.package = pkgs.strata "
                 "(the bundle carries it under passthru.engineQ4, built -DSTRATA_GEOMETRY=q4_lite); "
                 f"{a.engine} is the {shape} compile")

    data = Path(a.data_dir)
    pack = pack_dir(a.family, fam, a.model, data)
    mtp = data / "mtp"
    rt = mtp / "rt"
    folder = Path(a.gguf_dir) if a.gguf_dir else model_folder(a.family, fam, a.model, data)
    own = bool(a.gguf_dir)
    ram = mem_total_gb()
    vram = vram_mib(a.gpu)

    vision_on = a.vision != "off"
    mode = None
    vf = None
    if vision_on and kind in ("pack", "ready", "own", "q4"):
        mode = resolve_vision(a.vision, a.gpu)
        vf = vision_pin(a.family, fam, a.model, data)
        if vf is None:
            fail(f"no picture reader file is published for the {a.family} family",
                 'set vision = "off" (text only), or use a family that has one')
        if not a.vision_exe:
            fail("--vision needs --vision-exe (the packaged strata-vision binary)")
    if vision_on and kind in ("hy4", "inkling", "ling32"):
        vf_file = {"hy4": hy4_family.VISION_FILE, "inkling": inkling_family.VISION_FILE,
                   "ling32": ling32_family.VISION_FILE}[kind]
        say(f"[strata-prefetch] images: on, read by the engine ({vf_file})")
    if vision_on and kind == "hy4gguf":
        say(f"[strata-prefetch] images: on, read by the engine from {hy4_gguf.VISION_FILE} (the mmproj, via --vision-shard)")

    token = Path(a.hf_token_file).read_text(encoding="utf-8").strip() if a.hf_token_file else None
    model_meta = S.MODELS.get(a.model, {})

    # low-RAM: GGUF packs map experts from experts.bin; the budget families (Unsloth, NVFP4) run
    # the RAM-budget mode when the RAM cannot hold every expert (setup's own rule).
    low_ram = a.low_ram or "auto"
    if low_ram == "auto":
        if model_meta.get("budget"):
            low_ram = "on" if ram < model_meta["arena_gb"] / 1.073741824 + S.UNSLOTH_RESIDENT_BESIDE_GB else "off"
        else:
            low_ram = "on" if ram < model_meta.get("ram_gb", 48) else "off"

    plan = file_plan(a.family, fam, a.model, vision_on, folder, data, drafter=a.drafter != "off",
                     mtp=a.mtp != "off")
    args = build_args(a, fam, kind, folder, pack, rt, ram, vram, vision_on, low_ram, mode, data,
                      dry=a.dry_run)

    steps = []
    # (in a real run the arguments are built again below, once the files are on disk)
    if kind == "pack":
        pack_args = " ".join(fam.get("pack_args", []))
        steps.append(f"pack: tools/iq_pack.py --gguf shard1 --out {pack} {pack_args}"
                     + (" + --experts-bin (low-RAM mode)" if low_ram == "on" else ""))
        steps.append(f"MTP draft layer: fetch ~5 GB of MTP tensors, pack (mtp_pack.py, mtp_rt.py) into {rt}")
    if kind == "ready":
        steps.append(f"ready pack: setup's ready_fetch downloads {S.MODELS[a.model]['repo']}'s pinned "
                     f"files into {folder}, size- and SHA-256-verified")
        if model_meta.get("prepare"):
            steps.append("prepare: tools/nvfp4_local_pack.py prepare (this PC turns NVIDIA's checkpoint "
                         "into a Strata pack once; needs torch/transformers/safetensors)")
        steps.append(f"MTP draft layer: a prepared pack carries its own draft layer; unprepared packs "
                     f"fetch ~5 GB into {rt}")
    if kind == "own":
        steps.append(f"tokenizer: tools/strata_tokenizer.py --gguf the model file --out {pack}")
    if kind in ("hy4", "inkling"):
        steps.append(f"tokenizer: Section 0 of the model file (Python 3.14 compression.zstd) into {pack}/tokenizer")
    if kind == "hy4gguf":
        steps.append(f"pack: tools/iq_pack.py --gguf {hy4_gguf.first_shard_name(a.model)} --out {pack} "
                     "(the dense weights, the expert index, the tokenizer; the engine reads the pack "
                     "beside the shards, the run config follows the launcher's hy4_flash rules)")
    if kind == "ling32":
        steps.append(f"tokenizer: Section 0 of {ling32_family.MODEL_FILE} (tools/ling32_tokenizer.py, "
                     f"or strata-ling32 --export-tokenizer) into {pack}/tokenizer")
    if kind == "q4":
        steps.append(f"prepare: tools/qwen4_split_gguf.py --gguf shard1 --out {qwen4_family.gguf_trunk_view(a.model)} "
                     f"(the 40-block trunk view), then tools/iq_pack.py --gguf the trunk --out {pack} --compat-bf16")
        steps.append(f"tokenizer: the pinned HF files of Qwen/Qwen4-35B-A3B (tokenizer.json, "
                     f"tokenizer_config.json, chat_template.jinja, generation_config.json) into "
                     f"{pack}/tokenizer-hf, then strata_tokenizer extract_hf into {pack}/tokenizer")
        steps.append(f"profile: {qwen4_family.GGUF_PROFILE_FILE} written beside the files (uniform 40x256)")
        if a.mtp != "off":
            steps.append(f"MTP draft layer: built, not downloaded (mtp_fetch.py --repo Qwen/Qwen4-35B-A3B, "
                         f"mtp_pack.py q8_0, mtp_rt.py) into {folder / qwen4_family.GGUF_MTP_RT}; a step that "
                         "fails leaves MTP off, the model runs")
    if kind == "inkling" and a.drafter != "off":
        steps.append(f"drafter: DFlash 2 sidecar {inkling_family.DFLASH2_FILE} beside the model "
                     f"in {folder} (without it the model runs with no drafter)")
    if kind == "q4":
        steps.append("engine: the qwen4exp engine built into the strata binary (0.1.75 and up); "
                     "pictures run through strata-vision with the mmproj (the --vision-exe file)")

    if a.dry_run:
        exe = str(Path(a.engine).parent / engine_bin(a.family, kind)) if a.engine else engine_bin(a.family, kind)
        say(f"[strata-prefetch] plan for {a.family}/{a.model} (context {a.context}, vision "
            + (str(mode) if mode else str(vision_on)) + f", engine {exe}, low-ram {low_ram}"
            + (f", parallel {a.parallel}" if a.parallel else "") + "):")
        for url, dst, what, sha, size in plan:
            say(f"  {what}\n    {url}\n    into {dst}" + (f"\n    sha256 {sha}" if sha else ""))
        if not plan:
            say("  (nothing to download)")
        for s in steps:
            say("  then: " + s)
        say("  engine args: " + " ".join(args))
        return 0

    # upstream's disk gate for the qwen4 GGUF route (setup.py:12065): the files that must land
    # plus what the install writes beside them - the trunk view and pack (the quant's extra_gb)
    # and, while the drafter is built, its temporary tensors.  A tight box warns, a box without
    # room stops before a gigabyte is downloaded.
    if kind == "q4" and not a.dry_run:
        left = q4_disk_gb(plan, folder, a.model, a.mtp != "off")
        free = S.free_gb(folder) if folder.exists() or folder.parent.exists() else None
        if left and free is not None and free < left:
            fail(f"not enough free disk space in {folder}: need ~{left:.0f} GB, {free:.0f} GB free",
                 "point dataDir at a bigger drive")
        if left and free is not None and free < left + 1:
            say(f"[strata-prefetch] note: little free space in {folder}: {free:.1f} GB free for "
                f"about {left:.1f} GB; the run goes on and should fit")

    # downloads: upstream's own fetchers for the families that have them (they download, verify
    # by SHA-256 and write the finish mark); the resumable downloader plus setup's verify_sha256
    # for the GGUF packs.
    for url, dst, what, sha, size in plan:
        if ".part-" in dst.name:
            continue                           # the fetcher downloads and joins parts itself
        if kind in ("hy4", "hy4gguf", "inkling", "ling32"):
            # upstream's fetcher: a file already in the folder is verified against its pin and
            # kept; with --gguf-dir (own) a missing file is refused, not downloaded. The ling32
            # and hy4 .strata fetchers join a part-hosted file themselves.
            shim = type("A", (), {"gguf_dir": None})()
            fetch = {"hy4": S.hy4_fetch, "hy4gguf": S.hy4_gguf_fetch, "inkling": S.inkling_fetch,
                     "ling32": S.ling32_fetch}[kind]
            fetch(shim, dst.name, folder, own)
            continue
        if kind == "ready":
            continue                           # ready_fetch downloads the whole set below
        marked = S.mark_text(dst) or ""
        if dst.exists() and (sha and f"sha256 {sha}" in marked):
            ok(f"{what} already present")
            continue
        if dst.exists() and done(dst) and not sha:
            ok(f"{what} already present")
            continue
        if own:
            # --gguf-dir: the file was supplied here and is not marked yet. Check it against
            # the pin, write the mark; nothing is downloaded, a missing file stops.
            if not dst.exists():
                fail(f"{what} is not in {folder}", "--gguf-dir must hold the family's files")
            verify_file(dst, sha, size, own) if sha else S.mark(dst)
            ok(f"{what} verified from {folder}")
            continue
        download(url, dst, what, token)
        if sha:
            verify_file(dst, sha, size, own)
        else:
            S.mark(dst)
        ok(f"{what} verified")
    if kind == "ready":
        S.ready_fetch(a.model, data / "models")
        ok("ready pack files present and SHA-256 verified")

    # the files are on disk: build the arguments again, the header scan is authoritative now
    args = build_args(a, fam, kind, folder, pack, rt, ram, vram, vision_on, low_ram, mode, data)

    # pack, draft layer, drafter, tokenizer
    if kind == "pack":
        gg = [p[1] for p in plan if p[1].suffix == ".gguf"]
        for s in gg:
            check_shard(s)
        shard1 = gg[0]
        if not (pack / "native_experts.txt").exists() or not (pack / "tokenizer" / "vocab.json").exists():
            say("[strata-prefetch] building the pack (iq_pack.py, a few minutes) ...")
            run_tool("iq_pack.py", "--gguf", shard1, "--out", pack, *fam.get("pack_args", []))
            ok(f"pack built: {pack}")
        else:
            ok(f"pack already built: {pack}")
        if low_ram == "on" and not (pack / "experts.bin").exists():
            say("[strata-prefetch] writing the experts.bin for the low-RAM mode (a few minutes) ...")
            run_tool("iq_pack.py", "--gguf", shard1, "--out", pack, "--experts-bin", *fam.get("pack_args", []))
        if not (rt / "experts.bin").exists():
            say("[strata-prefetch] fetching and packing the MTP draft layer (~5 GB, once) ...")
            run_tool("mtp_fetch.py", "fetch", "--out", mtp)
            run_tool("mtp_pack.py", "--src", mtp, "--experts", "q2_0", "--out", mtp / "mtp-q2_0.gguf")
            run_tool("mtp_rt.py", "--gguf", mtp / "mtp-q2_0.gguf", "--out", rt)
        if not (rt / "draft_vocab.bin").exists():
            shutil.copyfile(SHARE / "data" / "draft_vocab.bin", rt / "draft_vocab.bin")
        ok(f"MTP ready: {rt}")
    elif kind == "ready":
        if model_meta.get("prepare") and not S.prepared_done(a.model, data / "models"):
            if importlib.util.find_spec("torch") is None:
                fail("preparing NVIDIA's FP4-Local checkpoint needs PyTorch, transformers and safetensors, "
                     "which this NixOS build of the app does not carry",
                     "pick the GPTQ or NVIDIA NVFP4 pack (no prepare needed), or run the prepare from upstream's source setup")
            S.ensure_nvfp4_local_packages()
            src = next(S.ready_where(data / "models", e) for e in S.ready_files(a.model) if e[0] == "src")
            # ready_where wants the tuple intact, e[3] is the file name inside the repo folder
            run_tool("nvfp4_local_pack.py", "prepare", "--model", str(src),
                     "--out", str(S.prepared_dir(a.model, data / "models")))
            ok("NVFP4 pack prepared from NVIDIA's checkpoint")
        if not S.prepared_done(a.model, data / "models") and not (rt / "experts.bin").exists():
            say("[strata-prefetch] fetching and packing the MTP draft layer (~5 GB, once) ...")
            run_tool("mtp_fetch.py", "fetch", "--out", mtp)
            run_tool("mtp_pack.py", "--src", mtp, "--experts", "q2_0", "--out", mtp / "mtp-q2_0.gguf")
            run_tool("mtp_rt.py", "--gguf", mtp / "mtp-q2_0.gguf", "--out", rt)
            if not (rt / "draft_vocab.bin").exists():
                shutil.copyfile(SHARE / "data" / "draft_vocab.bin", rt / "draft_vocab.bin")
            ok(f"MTP ready: {rt}")
    elif kind == "own":
        gguf = next(p[1] for p in plan if p[1].suffix == ".gguf")
        check_shard(gguf)
        if not (pack / "tokenizer" / "vocab.json").exists():
            run_tool("strata_tokenizer.py", "--gguf", gguf, "--out", pack)
        ok(f"tokenizer: {pack / 'tokenizer'}")
    elif kind == "hy4gguf":
        # the pack the engine reads, from the first shard; iq_pack writes its tokenizer too
        first = next(p[1] for p in plan if p[1] == folder / hy4_gguf.first_shard_name(a.model))
        check_shard(first)
        if hy4_flash.missing_pack(pack):
            say("[strata-prefetch] preparing the pack from the first shard (iq_pack.py, a few minutes) ...")
            run_tool("iq_pack.py", "--gguf", first, "--out", pack)
            left = hy4_flash.missing_pack(pack)
            if left:
                fail(f"the pack is incomplete: {', '.join(left)}", "run the prefetch again")
        ok(f"pack: {pack}")
    elif kind == "ling32":
        engine = Path(Path(a.engine).parent / ling32_family.EXE) if a.engine else None
        out = S.ling32_tokenizer_dir(folder / ling32_family.MODEL_FILE, pack / "tokenizer",
                                     engine, folder)
        if out is None:
            fail("the tokenizer cannot be read from the model file",
                 "run again with the engine installed (strata-ling32 --export-tokenizer)")
        ok(f"tokenizer: {out}")
    elif kind == "q4":
        shard1 = next(p[1] for p in plan if p[1].name.endswith("-00001-of-00002.gguf"))
        check_shard(shard1)
        trunk = folder / qwen4_family.gguf_trunk_view(a.model)
        if not (trunk.is_file() and trunk.stat().st_size > 0):
            say(f"[strata-prefetch] preparing the {a.model} trunk view (qwen4_split_gguf.py, a few minutes) ...")
            run_tool("qwen4_split_gguf.py", "--gguf", shard1, "--out", trunk)
        if not (pack / "native_experts.txt").exists() or not (pack / "tokenizer" / "vocab.json").exists():
            say("[strata-prefetch] building the pack from the trunk (iq_pack.py --compat-bf16, a few minutes) ...")
            run_tool("iq_pack.py", "--gguf", trunk, "--out", pack, "--compat-bf16")
        ok(f"pack: {pack}")
        out = S.qwen4_tokenizer_dir(trunk, pack / "tokenizer", None, folder) or (pack / "tokenizer")
        ok(f"tokenizer: {out}")
        profile = folder / qwen4_family.GGUF_PROFILE_FILE
        if not profile.is_file():
            qwen4_family.write_uniform_profile(profile)
            ok(f"profile: {profile.name}")
        if a.mtp != "off" and not (folder / qwen4_family.GGUF_MTP_RT / "dense.bin").is_file():
            # upstream's own soft chain: fetch the pinned mtp.* tensors, pack q8_0, make the runtime;
            # any failing step warns and leaves MTP off, which is how upstream treats it
            rt = S.qwen4_gguf_mtp_rt(folder)
            ok(f"MTP: {rt.name}" if rt is not None else "MTP: off (the draft layer could not be built)")
    elif kind == "hy4":
        shim = type("A", (), {"gguf_dir": None})()
        engine = Path(Path(a.engine).parent / hy4_family.EXE) if a.engine else None
        out = S.hy4_tokenizer_dir(folder / hy4_family.build_file(a.model), pack / "tokenizer",
                                  engine, shim, folder, own, data=data)
        if out is None:
            fail("the tokenizer cannot be built from the model file",
                 "run again once the engine is present (strata-hy4 --export-tokenizer)")
        ok(f"tokenizer: {out}")
    elif kind == "inkling":
        shim = type("A", (), {"gguf_dir": None})()
        engine = Path(Path(a.engine).parent / inkling_family.EXE) if a.engine else None
        model_file = folder / inkling_family.build_file(a.model)
        if a.drafter != "off":
            # DFlash 2 is every Inkling build's one drafter: upstream's fetcher is soft on purpose
            # (no file, no drafter; the next run tries again), so it is never fatal here.
            got = S.inkling_fetch_dflash2(shim, folder, own)
            ok(f"drafter: DFlash 2 ({got.name})" if got is not None
               else "drafter: none (the model runs without one)")
        out = S.inkling_tokenizer_dir(shim, model_file, folder, pack / "tokenizer", engine, own, data=data)
        if out is None:
            fail("the tokenizer cannot be built yet", "run again once the engine is present")
        ok(f"tokenizer: {out}")

    prepared = {"args": args, "tokenizer": str(pack / "tokenizer"),
                "model_name": f"{fam['name']}-{a.model.lower()}", "context": a.context,
                "low_ram": low_ram == "on", "engine": engine_bin(a.family, kind)}
    (data / f"prepared-{fam['tag'].lower()}{a.model.lower()}.json").write_text(
        json.dumps(prepared, indent=1), encoding="utf-8")
    ok(f"prepared: engine args for {a.family}/{a.model}, context {a.context}, vision "
       + str(mode if mode is not None else vision_on))

    if a.emit_config:
        if not a.engine:
            fail("--emit-config needs --engine")
        exe = str(Path(a.engine).parent / engine_bin(a.family, kind))
        if not os.path.exists(exe):
            fail(f"the engine for this family is not installed: {exe}",
                 "the flake's engine package installs strata, strata-device, strata-hy4, strata-inkling and strata-ling32")
        cfg = {"exe": exe, "args": args, "tokenizer": str(pack / "tokenizer"),
               "model_name": f"{fam['name']}-{a.model.lower()}",
               "log": str(data / f"engine-{fam['tag'].lower()}{a.model.lower()}.log")}
        arch = fam.get("arch")
        if arch:
            cfg["arch"] = arch
        if kind == "hy4":
            cfg["drafting"] = hy4_family.DEFAULT_DRAFTER
        if kind == "inkling":
            cfg["drafting"] = "off" if a.drafter == "off" else inkling_family.DEFAULT_DRAFTER
        if a.host:
            cfg["host"] = a.host
        if a.gpu:
            cfg["gpu"] = a.gpu
        if a.api_key_file:
            cfg["api_key"] = Path(a.api_key_file).read_text(encoding="utf-8").strip()
        if a.sampling_json:
            cfg["sampling"] = json.loads(Path(a.sampling_json).read_text(encoding="utf-8"))
        if a.mcp_json:
            cfg["mcp_servers"] = json.loads(Path(a.mcp_json).read_text(encoding="utf-8"))
        if a.parallel is not None:
            cfg["parallel"] = a.parallel
        if a.unload_secs is not None:
            cfg["lazy_load"] = True
            cfg["idle_unload_s"] = a.unload_secs
        if kind == "hy4gguf":
            # the launcher's own config dict (env, the KV format, drafting, one GPU): merged
            # over the common keys, exactly as install_hy4_flash_gguf writes it; Path values
            # (the engine path the launcher resolved) become strings for the JSON
            cfg.update({k: (str(v) if isinstance(v, Path) else v)
                        for k, v in EXTRA_CFG["cfg"].items() if k != "args"})
            cfg["arch"] = "hy4-flash"
        if kind == "ling32":
            cfg["backend"] = "cuda"
            cfg["drafting"] = "off"          # serve turns the keys below into --mtp/--mtp-auto
            if EXTRA_CFG.get(ling32_family.PLAN_TIER_KEY):
                cfg[ling32_family.PLAN_TIER_KEY] = EXTRA_CFG[ling32_family.PLAN_TIER_KEY]
            mtp_file = folder / ling32_family.MTP_FILE
            if a.mtp != "off" and mtp_file.is_file():
                cfg[ling32_family.MTP_CONFIG_KEY] = str(mtp_file)
                cfg[ling32_family.MTP_MODE_KEY] = "auto"
        if kind == "q4":
            cfg["backend"] = "cuda"
            cfg["kv"] = EXTRA_CFG.get("kv", "int8")
            if EXTRA_CFG.get("q4_mtp_rt") is not None:
                cfg[qwen4_family.MTP_CONFIG_KEY] = str(EXTRA_CFG["q4_mtp_rt"])
                cfg[qwen4_family.MTP_MODE_KEY] = "auto"
                cfg[qwen4_family.MTP_SPEC_CONFIG_KEY] = EXTRA_CFG["q4_spec_k"]
        if vf is not None:
            # q36 and qwen4 publish the reader in the model's own folder; the GGUF packs in
            # <data>/models.  qwen4 reads pictures with strata-vision on the CPU (its engine
            # takes the bare --vision flag; the reader is this section), like Flash-Next's rule.
            mmproj = (folder / vf[1]) if a.family in ("q36", "qwen4") else (data / "models" / vf[1])
            gguf_first = (folder / qwen4_family.gguf_trunk_view(a.model)) if kind == "q4" \
                else next(p[1] for p in plan if p[1].suffix == ".gguf" and p[1].name != vf[1])
            cfg["vision"] = {"exe": a.vision_exe, "mmproj": str(mmproj), "model": str(gguf_first),
                             "gpu": mode == "gpu" and kind != "q4", "max_tokens": VISION_MAX_TOKENS[mode]}
            if mode == "cpu" or kind == "q4":
                cfg["vision"]["threads"] = vision_threads()
        out = Path(a.emit_config)
        out.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        if a.api_key_file:
            os.chmod(out, stat.S_IRUSR | stat.S_IWUSR)
        ok(f"config written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
