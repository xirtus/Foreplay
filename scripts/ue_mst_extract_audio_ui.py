#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Headless extractor and offline verifier for Hyper MST Pro V5 Audio & UI/Icons.

Reuses Foreplay's UE5 package/audio/texture decoders (`ue_city_properties`,
`ue_surface_nodes`, `ue_surface_mesh`, `ue_surface_audio`, `ue_extract_pbr_textures`,
and `foreplay-surface-codec`) to extract 100% of:

1. Audio -> `port_mounts/port-archives/hyper-mst/audio/`:
   - All 612 `SoundWave` assets -> PCM16 `.wav` under `audio/waves/`
   - `audio/audio-index.json` with full `SoundWave` metadata, all 85 `SoundCue`
     node graphs & wave bindings, 24 `DialogueWave` mappings, 32 `MetaSoundSource`
     presets, `DefaultFoleyEventAudioBank`, and `PDA_Surface_Impacts_C` mappings.
2. UI & Icons -> `port_mounts/port-archives/hyper-mst/ui/`:
   - All UI/Icon/Prompt/Border/Screen/Example/Screenshot `Texture2D` assets
     (plus every `Texture2D` referenced by `WidgetBlueprint`s, `DataTable`s,
     UI `DataAsset`s/`PaperSprite`s/`Blueprint`s, UI materials, and `TEXTUREGROUP_UI`)
     decoded with UE5 `AdjustMinAlpha`/`AdjustMaxAlpha`/`AdjustBrightness`/
     `AdjustSaturation` & linear-to-sRGB handling -> RGBA8 `.png` under `ui/textures/`
   - `ui/icons-index.json` with full texture provenance + decoded `DT_Items`,
     `DT_Buildables`, `DT_Farmables`, `DT_Fishes`, `DT_Attribute_State_Effects`,
     `DT_Equipment`, `DT_Ammo`, `DT_CraftingRecipes`, `DT_Playable_Maps`,
     `DT_CommonInput_Actions`, `DT_RichText_Icons`, `DT_Status_Effects`, and UI `PDA_*`
     mappings.
   - `ui/widgets-index.json` with all 226 `WidgetBlueprint` schemas (designer trees,
     layout slots, brushes, fonts, text, CDO defaults, animations, subwidgets, and
     resolved texture/audio references).
3. Offline `--verify` verifies SHA-256 digests, PCM16 RIFF/WAVE headers & non-empty
   amplitudes, CRC32/zlib-verified PNG scanlines, widget tree invariants, and
   DataTable icon resolution without requiring the UE project or codec binary.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import wave

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ue_city_deep import read_package  # noqa: E402
from ue_city_properties import (  # noqa: E402
    Reader,
    Unsupported,
    decode as decode_pkg,
    nested,
    object_class,
    properties,
    require,
    table_rows,
    values,
)
from ue_extract_pbr_textures import (  # noqa: E402
    downsample_box_rgba,
    encode_png_rgba,
    verify_png_bytes,
)
from ue_hyper_world import atomic, check, digest, simple  # noqa: E402
from ue_surface_audio import pcm as decode_ue_pcm  # noqa: E402
from ue_surface_mesh import payload as extract_ucb_payload, publish  # noqa: E402
from ue_surface_nodes import SurfaceDecoder, export_range  # noqa: E402

REPO = SCRIPT_DIR.parent
FAB_UE_ROOT = Path(
    "/Users/xmacbookm5/Library/Application Support/com.epicgames.eglv2/FabLibrary/"
    "Hyper Multiplayer Survival Template Pro [MST] V5-b2af9830"
)
PROJECT_UE_ROOT = Path.home() / "Documents/Unreal Projects/HyperMultiplayerSurvivalT"
DEFAULT_UE_ROOT = FAB_UE_ROOT if FAB_UE_ROOT.is_dir() else PROJECT_UE_ROOT
DEFAULT_ARCHIVE = REPO / "port_mounts/port-archives/hyper-mst"
DEFAULT_CODEC = SCRIPT_DIR / "ue_surface_codec/target/release/foreplay-surface-codec"

GUID_SUFFIX_RE = re.compile(r"_\d+_[0-9A-F]{32}$")
REF_TYPES = frozenset({"ObjectProperty", "ClassProperty", "WeakObjectProperty", "InterfaceProperty"})

MAX_ICON_DIM = 1024
MAX_SCREEN_DIM = 2048

UI_PATH_SEGMENTS = frozenset({
    "icons",
    "ui",
    "ui_elements",
    "widgets",
    "commonui",
    "loadingimages",
    "softwarecursors",
    "exampleimages",
    "example_images",
    "example_sprites",
    "screenshots",
})
UI_SUBPATH_FRAGMENTS = (
    "/map/images/",
    "/maps/media/",
    "/map/media/",
    "/map/examples/",
    "/map/example/",
    "/mainmenu/ui/",
    "/ui/foundation/",
)
UI_STEM_TOKENS = (
    "t_icon",
    "icon_",
    "crosshair",
    "reticle",
    "minimap",
    "t_ui_",
    "t_hud_",
)
SCREEN_PATH_TOKENS = (
    "/loadingimages/",
    "/exampleimages/",
    "/example_images/",
    "/screenshots/",
    "/mainmenu/",
    "/screen_effects/",
    "/map/images/",
    "/maps/media/",
    "/map/media/",
)

WIDGET_ATTR_FIELDS = frozenset({
    "WidthOverride", "HeightOverride", "MaxDesiredWidth", "MaxDesiredHeight",
    "MinDesiredWidth", "MinDesiredHeight", "Size", "VerticalAlignment",
    "HorizontalAlignment", "Padding", "bAutoSize", "ZOrder", "LayoutData",
    "Alignment", "Visibility", "RenderOpacity", "Row", "Column", "ColumnSpan",
    "RowSpan", "Stretch", "StretchDirection", "ColorAndOpacity", "Justification",
    "TextTransformPolicy", "Percent", "FillColorAndOpacity", "bIsEnabled",
    "Clipping", "Cursor", "Orientation", "Value", "MinValue", "MaxValue",
    "StepSize", "bShowEffectWhenDisabled", "FlowDirectionPreference",
})

WIDGET_BRUSH_FIELDS = (
    "Brush",
    "Background",
    "Image Brush",
    "Icon",
    "NormalBase",
    "SelectedBase",
    "NormalHovered",
    "NormalPressed",
    "Disabled",
    "BackgroundImage",
    "FillImage",
    "MarqueeImage",
)

AUDIO_EXTRA_CLASSES = frozenset({
    "SoundCue",
    "DialogueWave",
    "MetaSoundSource",
    "SoundClass",
    "SoundAttenuation",
    "SoundConcurrency",
    "DABP_FoleyAudioBank_C",
    "PDA_Surface_Impacts_C",
})


@dataclass(frozen=True)
class AssetEntry:
    id: int
    rel: str
    path: Path
    package: str
    primary_class: str
    pkg: dict


class MstAssetIndex:
    """In-memory package index over all `.uasset` files in the MST project."""

    def __init__(self, root: Path, codec: Path) -> None:
        self.root = root.resolve()
        self.codec = codec.resolve()
        self.by_id: dict[int, AssetEntry] = {}
        self.by_package: dict[str, AssetEntry] = {}
        self.by_rel: dict[str, AssetEntry] = {}
        self._sha_cache: dict[Path, str] = {}

        idx = 1
        for p in sorted((self.root / "Content").rglob("*.uasset")):
            if "__ExternalActors__" in p.parts or "__ExternalObjects__" in p.parts:
                continue
            rel = p.relative_to(self.root).as_posix()
            status, pkg = read_package(p, p.stat().st_size)
            check(pkg is not None, f"Failed to parse UE package ({status}): {rel}")
            pkg_name = ("/game/" + p.relative_to(self.root / "Content").with_suffix("").as_posix()).casefold()
            entry = AssetEntry(
                id=idx,
                rel=rel,
                path=p,
                package=pkg_name,
                primary_class=pkg["primary_class"],
                pkg=pkg,
            )
            self.by_id[idx] = entry
            self.by_package[pkg_name] = entry
            self.by_rel[rel] = entry
            idx += 1

    def sha256_path(self, path: Path) -> str:
        cached = self._sha_cache.get(path)
        if cached is not None:
            return cached
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        self._sha_cache[path] = h
        return h

    def open_surface_package(self, entry: AssetEntry) -> tuple[bytes, SurfaceDecoder, bytes, list[dict], bytes]:
        raw = entry.path.read_bytes()
        pkg = dict(entry.pkg)
        pkg["file_size"] = len(raw)
        d = SurfaceDecoder(pkg)
        h = raw[: pkg["summary"]["header_bytes"]]
        d.header(h)
        idx = next((j for j, e in enumerate(pkg["exports"], 1) if object_class(pkg, e[0]) == entry.primary_class), 0)
        check(idx > 0, f"Missing primary export {entry.primary_class} in {entry.rel}")
        start, a, b, length = export_range(h, d, idx)
        c = Reader(raw, start + a, start + b)
        tags = properties(d, c, point_data=False)
        check(d.version < 1010 or c.remaining() == 0, f"Nonzero properties tail in {entry.rel}")
        return raw, d, h, tags, raw[start + b : start + length]

    def unpack(self, block: bytes, args: tuple[str, ...] = ()) -> bytes:
        res = subprocess.run([str(self.codec), *args], input=block, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        check(res.returncode == 0, f"foreplay-surface-codec failed ({args}): {res.stderr.decode(errors='replace')}")
        return res.stdout


def strip_guid(name: str) -> str:
    return GUID_SUFFIX_RE.sub("", name)


def resolve_import_pkg_chain(imports: list, idx: int | None) -> str | None:
    if not isinstance(idx, int) or idx >= 0:
        return None
    cur = idx
    for _ in range(16):
        i = -cur - 1
        if i < 0 or i >= len(imports):
            return None
        _, cname, outer, obj_name = imports[i]
        if cname == "Package":
            return str(obj_name).casefold()
        if outer >= 0:
            return None
        cur = outer
    return None


def resolve_import_symbol(imports: list, idx: int | None) -> tuple[str | None, str | None]:
    if not isinstance(idx, int) or idx >= 0:
        return None, None
    i = -idx - 1
    if i < 0 or i >= len(imports):
        return None, None
    pkg = resolve_import_pkg_chain(imports, idx)
    return pkg, str(imports[i][3])


def clean_text_val(val):
    if isinstance(val, list) and val and all(isinstance(x, str) for x in val):
        return val[-1].strip()
    if isinstance(val, dict) and "string_table" in val and "key" in val:
        return f"#{val['string_table']}:{val['key']}"
    return val


def clean_props(obj, *, imports: list | None = None, strip_names: bool = True):
    if isinstance(obj, tuple):
        return [clean_props(x, imports=imports, strip_names=strip_names) for x in obj]
    if isinstance(obj, list):
        return [clean_props(x, imports=imports, strip_names=strip_names) for x in obj]
    if isinstance(obj, dict):
        if "properties" in obj:
            out = {}
            for p in obj["properties"]:
                if "value" not in p:
                    continue
                k = strip_guid(p["name"]) if strip_names else p["name"]
                kind = str(p.get("type", ""))
                val = p["value"]
                if imports is not None and kind in REF_TYPES and isinstance(val, int) and val < 0:
                    pkg, sym = resolve_import_symbol(imports, val)
                    out[k] = pkg or sym
                elif kind == "TextProperty":
                    out[k] = clean_text_val(val)
                else:
                    out[k] = clean_props(val, imports=imports, strip_names=strip_names)
            return out
        return {
            (strip_guid(k) if strip_names else k): clean_props(v, imports=imports, strip_names=strip_names)
            for k, v in obj.items()
        }
    return obj


def soft_ref_package(val) -> str | None:
    if isinstance(val, (list, tuple)) and len(val) >= 1 and isinstance(val[0], str) and val[0].startswith("/Game/"):
        return val[0].casefold()
    if isinstance(val, str) and val.startswith(("/Game/", "/game/")):
        return val.casefold()
    return None


# ---------------------------------------------------------------------------
# Audio extraction
# ---------------------------------------------------------------------------

def classify_sound_wave(rel: str) -> str:
    low = rel.casefold()
    if "/sounds/deer/" in low or "deer" in Path(rel).stem.casefold():
        return "creatures_deer"
    if "teuthisan" in low:
        return "creatures_teuthisan"
    if "/locomotion/gasp/audio/foley/" in low or "/sounds/footsteps/" in low or "footstep" in low:
        return "foley_footsteps"
    if "/sounds/ui_sounds/" in low or "/ui/" in low or "ui_" in Path(rel).stem.casefold():
        return "ui"
    if "/dialogue/voices/" in low:
        return "voices"
    if "/sounds/tree/" in low or "/sounds/pickaxe/" in low or "/sounds/destruction/" in low or "wood" in Path(rel).stem.casefold() and "impact" in low:
        return "harvesting"
    if "/sounds/combat/" in low or "/weapons/" in low or "weapon" in low or "gun" in low or "bow" in low or "arrow" in low or "pistol" in low or "rifle" in low or "shotgun" in low or "sword" in low or "explosion" in low or "grenade" in low or "hit" in Path(rel).stem.casefold():
        return "combat_weapons"
    if "/sounds/ambient/" in low or "/sounds/environment/" in low or "ambient" in low or "wind" in low or "fire" in Path(rel).stem.casefold():
        return "ambient"
    if "/sounds/swimming/" in low or "/sounds/splash/" in low or "water" in low or "swim" in low:
        return "swimming"
    if "/sounds/fishing/" in low:
        return "fishing"
    if "/sounds/state_effect_sounds/" in low or "/sounds/choke/" in low:
        return "state_effects"
    if "/sounds/interactions/" in low or "/sounds/sprinkler/" in low:
        return "interactions"
    if "/locomotion/gasp/audio/" in low:
        return "foley_gasp"
    return "sfx_other"


def decode_one_sound_wave(entry: AssetEntry, codec: Path, wav_out: Path, resume: bool, prev: dict | None) -> dict:
    src_sha = hashlib.sha256(entry.path.read_bytes()).hexdigest()
    rel_under_content = Path(entry.rel).relative_to("Content").with_suffix(".wav").as_posix()
    file_rel = f"waves/{rel_under_content}"

    if (
        resume
        and prev is not None
        and prev.get("source_sha256") == src_sha
        and prev.get("sha256")
        and wav_out.is_file()
        and not wav_out.is_symlink()
    ):
        existing = wav_out.read_bytes()
        if hashlib.sha256(existing).hexdigest() == prev["sha256"]:
            tag, rate, ch, samples = decode_ue_pcm(existing)
            check(tag == 1 and rate == prev["sample_rate"] and ch == prev["channels"], f"Resume WAV mismatch: {entry.rel}")
            return prev

    raw = entry.path.read_bytes()
    pkg = dict(entry.pkg)
    pkg["file_size"] = len(raw)
    d = SurfaceDecoder(pkg)
    h = raw[: pkg["summary"]["header_bytes"]]
    d.header(h)
    idx = next((j for j, e in enumerate(pkg["exports"], 1) if object_class(pkg, e[0]) == "SoundWave"), 0)
    check(idx > 0, f"Missing SoundWave export in {entry.rel}")
    start, a, b, length = export_range(h, d, idx)
    tags = properties(d, Reader(raw, start + a, start + b), point_data=False)
    props = values({"properties": tags})
    tail = raw[start + b : start + length]

    blk = extract_ucb_payload(raw, tail)
    res = subprocess.run([str(codec)], input=blk, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    check(res.returncode == 0, f"Codec failed for SoundWave {entry.rel}: {res.stderr.decode(errors='replace')}")
    unpacked = res.stdout

    tag, rate, ch, samples = decode_ue_pcm(unpacked)
    if "SampleRate" in props:
        check(rate == int(props["SampleRate"]), f"SampleRate mismatch in {entry.rel}: {rate} vs {props['SampleRate']}")
    if "NumChannels" in props:
        check(ch == int(props["NumChannels"]), f"NumChannels mismatch in {entry.rel}: {ch} vs {props['NumChannels']}")
    frames = len(samples) // (ch * 2)
    if "Duration" in props:
        check(abs(frames - rate * float(props["Duration"])) <= 2.0, f"Duration mismatch in {entry.rel}")

    signed = memoryview(samples).cast("h")
    lo, hi = min(signed), max(signed)
    peak = max(abs(lo), abs(hi))
    check(hi > 128 and lo < -128, f"Silent SoundWave {entry.rel}: [{lo}, {hi}]")

    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setparams((ch, 2, rate, 0, "NONE", ""))
        wf.writeframes(samples)
    wav_bytes = wav_buf.getvalue()

    wav_out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    publish(wav_out, wav_bytes)

    sound_class_pkg = resolve_import_pkg_chain(pkg["imports"], props.get("SoundClassObject"))
    atten_pkg = resolve_import_pkg_chain(pkg["imports"], props.get("AttenuationSettings"))
    subtitles = clean_props(props.get("Subtitles"), imports=pkg["imports"]) if "Subtitles" in props else None

    return {
        "name": entry.path.stem,
        "category": classify_sound_wave(entry.rel),
        "file": file_rel,
        "package": entry.package,
        "path": entry.rel,
        "source_sha256": src_sha,
        "sha256": hashlib.sha256(wav_bytes).hexdigest(),
        "bytes": len(wav_bytes),
        "sample_rate": rate,
        "channels": ch,
        "bits_per_sample": 16,
        "frames": frames,
        "duration_s": round(frames / rate, 6),
        "source_tag": tag,
        "peak_amplitude": int(peak),
        "looping": bool(props.get("bLooping", False)),
        "volume": float(props.get("Volume", 1.0)),
        "pitch": float(props.get("Pitch", 1.0)),
        "sound_class": sound_class_pkg,
        "attenuation": atten_pkg,
        "subtitles": subtitles,
    }


def extract_sound_cue_record(entry: AssetEntry, wave_by_pkg: dict[str, dict]) -> dict:
    row = decode_pkg(entry.path, Path(entry.rel))
    imps = row.get("imports") or []
    objs = row.get("objects") or []
    sc = next((o for o in objs if o["class"] == "SoundCue"), None)
    check(sc is not None, f"Missing SoundCue export in {entry.rel}")
    pm = values(sc)

    nodes_out = []
    wave_refs = []
    dialogue_refs = []
    seen_waves = set()
    seen_dlgs = set()

    for o in objs:
        cls = o["class"]
        if not cls.startswith("SoundNode"):
            continue
        cp = clean_props(o, imports=imps)
        node_entry = {
            "id": o["id"],
            "name": o["name"],
            "class": cls,
            "child_nodes": [c for c in cp.get("ChildNodes", []) if isinstance(c, int) and c > 0],
        }
        if cls == "SoundNodeWavePlayer":
            wpkg = soft_ref_package(cp.get("SoundWaveAssetPtr")) or cp.get("SoundWave")
            if isinstance(wpkg, str):
                wpkg = wpkg.casefold()
                wmeta = wave_by_pkg.get(wpkg)
                node_entry["sound_wave_package"] = wpkg
                node_entry["sound_wave_file"] = wmeta["file"] if wmeta else None
                node_entry["looping"] = bool(cp.get("bLooping", False))
                if wpkg not in seen_waves:
                    seen_waves.add(wpkg)
                    wave_refs.append({
                        "package": wpkg,
                        "name": wmeta["name"] if wmeta else Path(wpkg).stem,
                        "file": wmeta["file"] if wmeta else None,
                        "looping": bool(cp.get("bLooping", False)),
                    })
        elif cls == "SoundNodeDialoguePlayer":
            dpkg = cp.get("DialogueWaveParameter", {}).get("DialogueWave") if isinstance(cp.get("DialogueWaveParameter"), dict) else None
            if isinstance(dpkg, str):
                dpkg = dpkg.casefold()
                node_entry["dialogue_wave_package"] = dpkg
                if dpkg not in seen_dlgs:
                    seen_dlgs.add(dpkg)
                    dialogue_refs.append(dpkg)
        elif cls == "SoundNodeRandom":
            node_entry["weights"] = cp.get("Weights", [])
            node_entry["randomize_without_replacement"] = cp.get("bRandomizeWithoutReplacement")
        elif cls == "SoundNodeModulator":
            for fld in ("PitchMin", "PitchMax", "VolumeMin", "VolumeMax"):
                if fld in cp:
                    node_entry[fld] = cp[fld]
        elif cls == "SoundNodeLooping":
            node_entry["loop_count"] = cp.get("LoopCount")
            node_entry["loop_indefinitely"] = cp.get("bLoopIndefinitely", True)
        elif cls == "SoundNodeAttenuation":
            node_entry["attenuation_settings"] = cp.get("AttenuationSettings")
            node_entry["override_attenuation"] = cp.get("bOverrideAttenuation", False)
        nodes_out.append(node_entry)

    return {
        "name": entry.path.stem,
        "category": classify_sound_wave(entry.rel),
        "package": entry.package,
        "path": entry.rel,
        "source_sha256": hashlib.sha256(entry.path.read_bytes()).hexdigest(),
        "duration_s": float(pm.get("Duration", 0.0)),
        "max_distance": float(pm.get("MaxDistance", 0.0)),
        "volume_multiplier": float(pm.get("VolumeMultiplier", 1.0)),
        "pitch_multiplier": float(pm.get("PitchMultiplier", 1.0)),
        "sound_class": resolve_import_pkg_chain(imps, pm.get("SoundClassObject")),
        "attenuation": resolve_import_pkg_chain(imps, pm.get("AttenuationSettings")),
        "first_node": pm.get("FirstNode"),
        "wave_refs": wave_refs,
        "dialogue_refs": dialogue_refs,
        "nodes": nodes_out,
    }


def extract_audio_extras(index: MstAssetIndex, wave_by_pkg: dict[str, dict]) -> dict:
    dialogue_waves: dict[str, dict] = {}
    metasound_sources: dict[str, dict] = {}
    foley_banks: dict[str, dict] = {}
    surface_impacts: dict[str, dict] = {}
    sound_classes: dict[str, dict] = {}
    attenuations: dict[str, dict] = {}

    for entry in index.by_id.values():
        k = entry.primary_class
        if k not in AUDIO_EXTRA_CLASSES or k == "SoundCue":
            continue
        row = decode_pkg(entry.path, Path(entry.rel))
        imps = row.get("imports") or []
        objs = row.get("objects") or []
        primary_obj = next((o for o in objs if o["class"] == k), objs[0] if objs else None)
        cp = clean_props(primary_obj, imports=imps) if primary_obj else {}

        if k == "DialogueWave":
            mappings = []
            for m in cp.get("ContextMappings", []):
                if not isinstance(m, dict):
                    continue
                wpkg = m.get("SoundWave")
                wpkg_cf = wpkg.casefold() if isinstance(wpkg, str) else None
                wmeta = wave_by_pkg.get(wpkg_cf or "")
                mappings.append({
                    "speaker": m.get("Context", {}).get("Speaker") if isinstance(m.get("Context"), dict) else None,
                    "sound_wave_package": wpkg_cf,
                    "sound_wave_file": wmeta["file"] if wmeta else None,
                    "localization_key_format": m.get("LocalizationKeyFormat"),
                })
            dialogue_waves[entry.package] = {
                "name": entry.path.stem,
                "package": entry.package,
                "path": entry.rel,
                "spoken_text": cp.get("SpokenText"),
                "context_mappings": mappings,
            }
        elif k == "MetaSoundSource":
            ref_waves = []
            ref_parents = []
            for i in range(1, len(imps) + 1):
                pk = resolve_import_pkg_chain(imps, -i)
                if not pk:
                    continue
                if pk in wave_by_pkg and pk not in ref_waves:
                    ref_waves.append(pk)
                elif pk in index.by_package and index.by_package[pk].primary_class == "MetaSoundSource" and pk not in ref_parents:
                    ref_parents.append(pk)
            metasound_sources[entry.package] = {
                "name": entry.path.stem,
                "package": entry.package,
                "path": entry.rel,
                "parent_presets": ref_parents,
                "sound_waves": [
                    {"package": pk, "name": wave_by_pkg[pk]["name"], "file": wave_by_pkg[pk]["file"]}
                    for pk in ref_waves
                ],
            }
        elif k == "DABP_FoleyAudioBank_C":
            events = {}
            for pair in cp.get("Assets", []):
                if isinstance(pair, list) and len(pair) == 2:
                    tag = pair[0].get("tag") if isinstance(pair[0], dict) else pair[0]
                    target = pair[1]
                    if tag:
                        events[str(tag)] = target
            foley_banks[entry.package] = {
                "name": entry.path.stem,
                "package": entry.package,
                "path": entry.rel,
                "events": events,
            }
        elif k == "PDA_Surface_Impacts_C":
            surface_impacts[entry.package] = {
                "name": entry.path.stem,
                "package": entry.package,
                "path": entry.rel,
                "properties": cp,
            }
        elif k == "SoundClass":
            sound_classes[entry.package] = {"name": entry.path.stem, "path": entry.rel, "properties": cp}
        elif k == "SoundAttenuation":
            attenuations[entry.package] = {"name": entry.path.stem, "path": entry.rel, "properties": cp}

    return {
        "dialogue_waves": dialogue_waves,
        "metasound_sources": metasound_sources,
        "foley_banks": foley_banks,
        "surface_impacts": surface_impacts,
        "sound_classes": sound_classes,
        "attenuations": attenuations,
    }


def extract_all_audio(index: MstAssetIndex, audio_dir: Path, resume: bool) -> dict:
    waves_dir = audio_dir / "waves"
    audio_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    waves_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    idx_path = audio_dir / "audio-index.json"
    prev_waves = {}
    if resume and idx_path.is_file():
        try:
            prev_waves = json.loads(idx_path.read_bytes()).get("sound_waves", {})
        except Exception:
            prev_waves = {}

    sw_entries = [e for e in index.by_id.values() if e.primary_class == "SoundWave"]
    sc_entries = [e for e in index.by_id.values() if e.primary_class == "SoundCue"]
    check(len(sw_entries) >= 612, f"Expected >=612 SoundWaves, found {len(sw_entries)}")

    workers = min(8, os.cpu_count() or 4)
    sound_waves: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = []
        for e in sw_entries:
            rel_under = Path(e.rel).relative_to("Content").with_suffix(".wav").as_posix()
            out_wav = waves_dir / rel_under
            futs.append((e, pool.submit(decode_one_sound_wave, e, index.codec, out_wav, resume, prev_waves.get(e.package))))
        for e, fut in futs:
            sound_waves[e.package] = fut.result()

    # Remove stale files under waves/ not in sound_waves
    expected_wave_files = {(audio_dir / v["file"]).resolve() for v in sound_waves.values()}
    for p in list(waves_dir.rglob("*.wav")):
        if not p.is_symlink() and p.resolve() not in expected_wave_files:
            p.unlink()

    sound_cues: dict[str, dict] = {}
    for e in sc_entries:
        sound_cues[e.package] = extract_sound_cue_record(e, sound_waves)

    extras = extract_audio_extras(index, sound_waves)
    cat_counts = Counter(v["category"] for v in sound_waves.values())
    by_name = {v["name"]: k for k, v in sound_waves.items()}
    cues_by_name = {v["name"]: k for k, v in sound_cues.items()}

    doc = {
        "schema": "foreplay.mst_audio/1",
        "counts": {
            "sound_waves": len(sound_waves),
            "sound_cues": len(sound_cues),
            "dialogue_waves": len(extras["dialogue_waves"]),
            "metasound_sources": len(extras["metasound_sources"]),
            "foley_banks": len(extras["foley_banks"]),
            "surface_impacts": len(extras["surface_impacts"]),
            "sound_classes": len(extras["sound_classes"]),
            "sound_attenuations": len(extras["attenuations"]),
            "total_frames": sum(v["frames"] for v in sound_waves.values()),
            "total_wav_bytes": sum(v["bytes"] for v in sound_waves.values()),
            "stereo_waves": sum(1 for v in sound_waves.values() if v["channels"] == 2),
            "unshuffled_waves": sum(1 for v in sound_waves.values() if v["source_tag"] == 65535),
        },
        "categories": dict(sorted(cat_counts.items())),
        "waves_by_name": by_name,
        "cues_by_name": cues_by_name,
        "sound_waves": dict(sorted(sound_waves.items())),
        "sound_cues": dict(sorted(sound_cues.items())),
        **extras,
    }
    atomic(idx_path, json.dumps(doc, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False).encode() + b"\n")
    print(f"Audio extracted: {doc['counts']}", flush=True)
    return doc


# ---------------------------------------------------------------------------
# UI Textures, DataTables & WidgetBlueprints
# ---------------------------------------------------------------------------

def is_ui_path(rel: str) -> bool:
    low = rel.casefold()
    parts_low = [pt.casefold() for pt in Path(rel).parts]
    if any(seg in parts_low for seg in UI_PATH_SEGMENTS):
        return True
    if any(frag in low for frag in UI_SUBPATH_FRAGMENTS):
        return True
    stem_low = Path(rel).stem.casefold()
    return any(tok in stem_low for tok in UI_STEM_TOKENS)


def classify_ui_texture(rel: str) -> str:
    low = rel.casefold()
    stem = Path(rel).stem.casefold()
    if "_jigsaw" in stem:
        return "jigsaw_icon"
    if "/icons/item_icons/" in low:
        return "item_icon"
    if "/buildingsystem/" in low and "/icons/" in low:
        return "buildable_icon"
    if "/icons/" in low and any(s in low for s in ("health_states", "player_states", "misc_states", "temperature_states", "weather_states")):
        return "status_icon"
    if "/icons/" in low:
        return "ui_icon"
    if "/controllerandkeyboardprompts/" in low or "/commonui/platform/" in low:
        return "input_prompt"
    if "/ui_borders/" in low:
        return "ui_border"
    if "/loadingimages/" in low:
        return "loading_screen"
    if "/screenshots/" in low:
        return "screenshot"
    if "/exampleimages/" in low or "/example_images/" in low or "/example_sprites/" in low or "/map/images/" in low or "/maps/media/" in low or "/map/media/" in low or "/map/examples/" in low:
        return "example_image"
    if "/softwarecursors/" in low:
        return "cursor"
    if "/ui_elements/" in low or "/ui/" in low or "/mainmenu/ui/" in low:
        return "ui_theme"
    return "ui_other"


def collect_refs_in_package(row: dict, index: MstAssetIndex, raw_path: Path | None = None) -> tuple[set[str], set[str]]:
    """Return (texture_packages, material_packages) referenced via imports, properties, or DataTable rows."""
    tex_refs: set[str] = set()
    mat_refs: set[str] = set()
    imps = row.get("imports") or []

    def consider_pkg(pk: str | None) -> None:
        if not pk:
            return
        ent = index.by_package.get(pk)
        if not ent:
            return
        if ent.primary_class == "Texture2D":
            tex_refs.add(pk)
        elif ent.primary_class in ("Material", "MaterialInstanceConstant"):
            mat_refs.add(pk)

    for i in range(1, len(imps) + 1):
        consider_pkg(resolve_import_pkg_chain(imps, -i))

    def scan_nested_props(container) -> None:
        for prop in nested(container):
            val = prop.get("value")
            pk = soft_ref_package(val)
            if pk:
                consider_pkg(pk)
            elif isinstance(val, int) and val < 0:
                consider_pkg(resolve_import_pkg_chain(imps, val))

    for o in row.get("objects") or []:
        scan_nested_props(o)
        if raw_path is not None and o["class"] == "DataTable":
            for dt_row in table_rows(raw_path, o).values():
                scan_nested_props(dt_row)

    return tex_refs, mat_refs


def apply_ue_texture_adjustments(
    rgba: bytearray,
    w: int,
    h: int,
    props: dict,
    fmt: str,
) -> tuple[bool, bool]:
    """Apply UE5 Texture2D AdjustMinAlpha/AdjustMaxAlpha/AdjustBrightness/AdjustSaturation.

    Returns (alpha_adjusted, alpha_inverted_fallback).
    """
    min_a = float(props.get("AdjustMinAlpha", 0.0))
    max_a = float(props.get("AdjustMaxAlpha", 1.0))
    brightness = float(props.get("AdjustBrightness", 1.0))
    saturation = float(props.get("AdjustSaturation", 1.0))
    comp_settings = props.get("CompressionSettings")

    alpha_adjusted = (min_a != 0.0 or max_a != 1.0)
    alpha_inverted_fallback = False

    # Fallback for SceneCapture2D TC_HDR TSF_RGBA16F icons missing AdjustMinAlpha=1/AdjustMaxAlpha=0
    if not alpha_adjusted and fmt == "TSF_RGBA16F" and comp_settings == "TC_HDR":
        # Check if visible pixels have alpha ~0 while black background has alpha ~255
        nz_low_a = 0
        nz_high_a = 0
        bg_high_a = 0
        bg_low_a = 0
        step = max(4, (len(rgba) // 4 // 4096) * 4)
        for i in range(0, len(rgba), step):
            r, g, b, a = rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]
            if r > 4 or g > 4 or b > 4:
                if a < 26:
                    nz_low_a += 1
                elif a > 229:
                    nz_high_a += 1
            else:
                if a > 229:
                    bg_high_a += 1
                elif a < 26:
                    bg_low_a += 1
        if nz_low_a > 0 and nz_high_a == 0 and bg_high_a > 0 and bg_low_a == 0:
            min_a, max_a = 1.0, 0.0
            alpha_adjusted = True
            alpha_inverted_fallback = True

    if alpha_adjusted:
        span_a = max_a - min_a
        lut_a = bytes(
            max(0, min(255, round(255.0 * (min_a + (i / 255.0) * span_a))))
            for i in range(256)
        )
        mv = memoryview(rgba)
        # Map every 4th byte via LUT
        a_bytes = bytes(mv[3::4])
        mv[3::4] = bytes(lut_a[b] for b in a_bytes)

    if brightness != 1.0 or saturation != 1.0:
        for i in range(0, len(rgba), 4):
            r = (rgba[i] / 255.0) * brightness
            g = (rgba[i + 1] / 255.0) * brightness
            b = (rgba[i + 2] / 255.0) * brightness
            if saturation != 1.0:
                lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
                r = lum + (r - lum) * saturation
                g = lum + (g - lum) * saturation
                b = lum + (b - lum) * saturation
            rgba[i] = max(0, min(255, round(r * 255.0)))
            rgba[i + 1] = max(0, min(255, round(g * 255.0)))
            rgba[i + 2] = max(0, min(255, round(b * 255.0)))

    return alpha_adjusted, alpha_inverted_fallback


def decode_one_ui_texture(
    entry: AssetEntry,
    codec: Path,
    png_out: Path,
    resume: bool,
    prev: dict | None,
) -> dict:
    src_sha = hashlib.sha256(entry.path.read_bytes()).hexdigest()
    rel_under_content = Path(entry.rel).relative_to("Content").with_suffix(".png").as_posix()
    file_rel = f"textures/{rel_under_content}"
    low_rel = entry.rel.casefold()
    max_dim = MAX_SCREEN_DIM if any(tok in low_rel for tok in SCREEN_PATH_TOKENS) else MAX_ICON_DIM

    if (
        resume
        and prev is not None
        and prev.get("source_sha256") == src_sha
        and prev.get("sha256")
        and png_out.is_file()
        and not png_out.is_symlink()
    ):
        existing = png_out.read_bytes()
        if hashlib.sha256(existing).hexdigest() == prev["sha256"]:
            verify_png_bytes(existing, MAX_SCREEN_DIM)
            return prev

    raw = entry.path.read_bytes()
    pkg = dict(entry.pkg)
    pkg["file_size"] = len(raw)
    d = SurfaceDecoder(pkg)
    h = raw[: pkg["summary"]["header_bytes"]]
    d.header(h)
    idx = next((j for j, e in enumerate(pkg["exports"], 1) if object_class(pkg, e[0]) == "Texture2D"), 0)
    check(idx > 0, f"Missing Texture2D export in {entry.rel}")
    start, a, b, length = export_range(h, d, idx)
    props = values({"properties": properties(d, Reader(raw, start + a, start + b), point_data=False)})
    src = values(props.get("Source", {}))
    check(bool(src) and src.get("NumSlices", 1) == 1, f"Unsupported Texture2D Source in {entry.rel}")

    src_w = int(src["SizeX"])
    src_h = int(src["SizeY"])
    fmt = src.get("Format", "TSF_BGRA8")
    comp = src.get("CompressionFormat", "TSCF_None")
    tail = raw[start + b : start + length]
    blk = extract_ucb_payload(raw, tail)

    # Decode via foreplay-surface-codec (`screen` caps at 2048px and converts TC_HDR float16 linear -> sRGB)
    res = subprocess.run(
        [str(codec), "screen", str(src_w), str(src_h), fmt, comp],
        input=blk,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    check(res.returncode == 0, f"Codec screen failed for {entry.rel}: {res.stderr.decode(errors='replace')}")
    tex_bin = res.stdout
    magic, w, h_px = struct.unpack_from("<8sII", tex_bin, 0)
    check(magic == b"FPUETEX1" and len(tex_bin) == 16 + w * h_px * 4, f"Bad FPUETEX1 output for {entry.rel}")

    rgba = bytearray(tex_bin[16:])
    alpha_adj, alpha_inv_fallback = apply_ue_texture_adjustments(rgba, w, h_px, props, fmt)
    rgba_bytes, out_w, out_h = downsample_box_rgba(bytes(rgba), w, h_px, max_dim)
    png_bytes = encode_png_rgba(rgba_bytes, out_w, out_h)
    verify_png_bytes(png_bytes, MAX_SCREEN_DIM)

    png_out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    publish(png_out, png_bytes)

    return {
        "name": entry.path.stem,
        "category": classify_ui_texture(entry.rel),
        "file": file_rel,
        "package": entry.package,
        "path": entry.rel,
        "source_sha256": src_sha,
        "sha256": hashlib.sha256(png_bytes).hexdigest(),
        "bytes": len(png_bytes),
        "source_size": [src_w, src_h],
        "size": [out_w, out_h],
        "source_format": fmt,
        "source_compression": comp,
        "compression_settings": props.get("CompressionSettings"),
        "lod_group": props.get("LODGroup"),
        "srgb": props.get("SRGB"),
        "color_space": "srgb" if (fmt == "TSF_RGBA16F" and props.get("CompressionSettings") == "TC_HDR") or props.get("SRGB", True) else "linear",
        "adjustments": {
            "min_alpha": float(props.get("AdjustMinAlpha", 0.0)),
            "max_alpha": float(props.get("AdjustMaxAlpha", 1.0)),
            "brightness": float(props.get("AdjustBrightness", 1.0)),
            "saturation": float(props.get("AdjustSaturation", 1.0)),
            "alpha_adjusted": alpha_adj,
            "alpha_inverted_fallback": alpha_inv_fallback,
        },
    }


def extract_datatables_and_icons(index: MstAssetIndex, tex_by_pkg: dict[str, dict]) -> dict:
    """Decode all 19 DataTables + CompositeDataTable + UI DataAssets & resolve icon mappings."""
    raw_tables: dict[str, dict[str, dict]] = {}
    table_meta: dict[str, dict] = {}
    composite_tables: dict[str, dict] = {}

    def tex_info(ref_val) -> tuple[str | None, str | None]:
        pk = soft_ref_package(ref_val)
        if not pk:
            return None, None
        t = tex_by_pkg.get(pk)
        return pk, (t["file"] if t else None)

    for entry in sorted(index.by_id.values(), key=lambda e: e.rel):
        if entry.primary_class == "DataTable":
            row = decode_pkg(entry.path, Path(entry.rel))
            imps = row.get("imports") or []
            dt_obj = next((o for o in row["objects"] if o["class"] == "DataTable"), None)
            check(dt_obj is not None, f"Missing DataTable export in {entry.rel}")
            rows = table_rows(entry.path, dt_obj)
            cleaned_rows = {k: clean_props(v, imports=imps) for k, v in rows.items()}
            stem = entry.path.stem
            raw_tables[stem] = cleaned_rows
            table_meta[stem] = {
                "package": entry.package,
                "path": entry.rel,
                "row_count": len(cleaned_rows),
                "row_struct": resolve_import_symbol(imps, values(dt_obj).get("RowStruct"))[1],
            }
        elif entry.primary_class == "CompositeDataTable":
            row = decode_pkg(entry.path, Path(entry.rel))
            imps = row.get("imports") or []
            cdt_obj = next((o for o in row["objects"] if o["class"] == "CompositeDataTable"), None)
            if cdt_obj:
                cp = clean_props(cdt_obj, imports=imps)
                composite_tables[entry.path.stem] = {
                    "package": entry.package,
                    "path": entry.rel,
                    "parent_tables": cp.get("ParentTables", []),
                    "row_struct": cp.get("RowStruct"),
                }

    # Build DT_Items
    dt_items_out: dict[str, dict] = {}
    items_ci: dict[str, str] = {}
    tag_to_items: dict[str, list[str]] = defaultdict(list)

    for rname, r in raw_tables.get("DT_Items", {}).items():
        gen = r.get("GenericAttributes", {})
        jig = gen.get("JigsawDetails", {}) if isinstance(gen.get("JigsawDetails"), dict) else {}
        icon_pkg, icon_file = tex_info(gen.get("Icon"))
        jig_pkg, jig_file = tex_info(jig.get("Icon"))
        tag = gen.get("GameplayTag", {}).get("tag") if isinstance(gen.get("GameplayTag"), dict) else None
        if tag:
            tag_to_items[tag.casefold()].append(rname)
        items_ci[rname.casefold()] = rname
        dt_items_out[rname] = {
            "row_name": rname,
            "item_name": gen.get("ItemName"),
            "description": gen.get("Description"),
            "gameplay_tag": tag,
            "icon_package": icon_pkg,
            "icon_file": icon_file,
            "jigsaw_icon_package": jig_pkg,
            "jigsaw_icon_file": jig_file,
            "jigsaw_dimensions": jig.get("Dimension"),
            "mesh_package": soft_ref_package(gen.get("Mesh")),
            "weight": gen.get("Weight"),
            "categories": [c.get("tag") if isinstance(c, dict) else c for c in gen.get("Categories", [])],
            "item_actions": [a.get("tag") if isinstance(a, dict) else a for a in gen.get("ItemActions", [])],
            "stackable": r.get("StackableAttributes", {}).get("Stackable"),
            "max_stack_size": r.get("StackableAttributes", {}).get("Maxstacksize"),
            "consumable": "ConsumeAttributes" in r,
            "durable": r.get("DurabilityAttributes", {}).get("HasDurability"),
            "sellable": r.get("Sellable_Attributes", {}).get("IsSellable"),
        }

    # Build DT_Buildables
    dt_buildables_out: dict[str, dict] = {}
    for rname, r in raw_tables.get("DT_Buildables", {}).items():
        icon_pkg, icon_file = tex_info(r.get("Icon"))
        tag = r.get("BuildableTag", {}).get("tag") if isinstance(r.get("BuildableTag"), dict) else None
        dt_buildables_out[rname] = {
            "row_name": rname,
            "item_name": r.get("Item_Name"),
            "description": r.get("Description"),
            "buildable_tag": tag,
            "categories": r.get("Categories", []),
            "icon_package": icon_pkg,
            "icon_file": icon_file,
            "mesh_package": soft_ref_package(r.get("Mesh")),
            "actor_package": soft_ref_package(r.get("Actor")),
            "max_durability": r.get("MaximumDurability"),
            "can_be_upgraded": r.get("CanbeUpgraded"),
            "required_resources": [
                {
                    "row": x.get("RowHandle", {}).get("RowName") if isinstance(x.get("RowHandle"), dict) else None,
                    "amount": x.get("Amount", 1),
                }
                for x in r.get("RequiredResourcestoBuild", [])
                if isinstance(x, dict)
            ],
        }

    # Build DT_Farmables
    dt_farmables_out: dict[str, dict] = {}
    for rname, r in raw_tables.get("DT_Farmables", {}).items():
        gen = r.get("Generic", {})
        icon_pkg, icon_file = tex_info(gen.get("Icon"))
        tag = gen.get("Identifier", {}).get("tag") if isinstance(gen.get("Identifier"), dict) else None
        dt_farmables_out[rname] = {
            "row_name": rname,
            "name": gen.get("Name"),
            "description": gen.get("Description"),
            "identifier_tag": tag,
            "icon_package": icon_pkg,
            "icon_file": icon_file,
            "actor_package": soft_ref_package(gen.get("Actortospawn")),
            "growth_time_s": r.get("Growing", {}).get("Growth_Time_to_Mature"),
            "regrow_time_s": r.get("Growing", {}).get("Regrow_time"),
            "pluckable_yield": r.get("PluckableYield"),
        }

    # Build DT_Fishes (resolves icon via LinkedItem -> DT_Items)
    dt_fishes_out: dict[str, dict] = {}
    for rname, r in raw_tables.get("DT_Fishes", {}).items():
        linked_raw = (r.get("LinkedItem", {}).get("RowName") or "") if isinstance(r.get("LinkedItem"), dict) else ""
        linked_key = items_ci.get(linked_raw.casefold())
        item_rec = dt_items_out.get(linked_key) if linked_key else None
        dt_fishes_out[rname] = {
            "row_name": rname,
            "fish_name": r.get("FishName"),
            "static_mesh_package": soft_ref_package(r.get("StaticMesh")),
            "linked_item_row": linked_key or linked_raw,
            "icon_package": item_rec["icon_package"] if item_rec else None,
            "icon_file": item_rec["icon_file"] if item_rec else None,
            "jigsaw_icon_package": item_rec["jigsaw_icon_package"] if item_rec else None,
            "jigsaw_icon_file": item_rec["jigsaw_icon_file"] if item_rec else None,
            "catching_difficulty": r.get("CatchingDifficulty"),
            "catching_behaviour": r.get("CatchingBehaviour"),
        }

    # Build DT_Attribute_State_Effects
    dt_effects_out: dict[str, dict] = {}
    for rname, r in raw_tables.get("DT_Attribute_State_Effects", {}).items():
        icon_pkg, icon_file = tex_info(r.get("Icon"))
        tag = r.get("EffectState", {}).get("tag") if isinstance(r.get("EffectState"), dict) else None
        dt_effects_out[rname] = {
            "row_name": rname,
            "effect_state": tag,
            "effect_category": r.get("EffectCatagory"),
            "description": r.get("Description"),
            "icon_package": icon_pkg,
            "icon_file": icon_file,
        }

    # Build DT_Equipment (resolves icon via LinkedInventoryItem -> DT_Items + Crosshair widget)
    dt_equipment_out: dict[str, dict] = {}
    for rname, r in raw_tables.get("DT_Equipment", {}).items():
        gen = r.get("Generic", {})
        linked_raw = (gen.get("LinkedInventoryItem", {}).get("RowName") or "") if isinstance(gen.get("LinkedInventoryItem"), dict) else ""
        linked_key = items_ci.get(linked_raw.casefold())
        item_rec = dt_items_out.get(linked_key) if linked_key else None
        ch_pkg = None
        if isinstance(r.get("Crosshair"), dict):
            ch_pkg = soft_ref_package(r["Crosshair"].get("CrosshairWidget")) or r["Crosshair"].get("CrosshairWidget")
        dt_equipment_out[rname] = {
            "row_name": rname,
            "equipment_type": gen.get("EquipmentType", {}).get("tag") if isinstance(gen.get("EquipmentType"), dict) else None,
            "linked_item_row": linked_key or linked_raw,
            "icon_package": item_rec["icon_package"] if item_rec else None,
            "icon_file": item_rec["icon_file"] if item_rec else None,
            "jigsaw_icon_package": item_rec["jigsaw_icon_package"] if item_rec else None,
            "jigsaw_icon_file": item_rec["jigsaw_icon_file"] if item_rec else None,
            "crosshair_widget": ch_pkg.casefold() if isinstance(ch_pkg, str) else None,
        }

    # Build DT_Playable_Maps & DT_RichText_Icons & DT_CommonInput_Actions & DT_CraftingRecipes & DT_Ammo
    dt_maps_out: dict[str, dict] = {}
    for rname, r in raw_tables.get("DT_Playable_Maps", {}).items():
        cov_pkg = r.get("Cover_Image")
        cov_pkg_cf = cov_pkg.casefold() if isinstance(cov_pkg, str) else soft_ref_package(cov_pkg)
        dt_maps_out[rname] = {
            "row_name": rname,
            "map_name": r.get("MapName"),
            "map_package": soft_ref_package(r.get("Map")),
            "cover_image_package": cov_pkg_cf,
            "cover_image_file": tex_by_pkg[cov_pkg_cf]["file"] if cov_pkg_cf in tex_by_pkg else None,
        }

    dt_rt_icons_out: dict[str, dict] = {}
    for rname, r in raw_tables.get("DT_RichText_Icons", {}).items():
        icon_pkg, icon_file = tex_info(r.get("ResourceObject"))
        dt_rt_icons_out[rname] = {
            "row_name": rname,
            "display_name": r.get("DisplayName"),
            "icon_package": icon_pkg,
            "icon_file": icon_file,
            "image_size": r.get("ImageSize"),
        }

    dt_common_inputs_out: dict[str, dict] = {}
    for rname, r in raw_tables.get("DT_CommonInput_Actions", {}).items():
        kb = r.get("KeyboardInputTypeInfo", {})
        gp = r.get("DefaultGamepadInputTypeInfo", {})
        dt_common_inputs_out[rname] = {
            "row_name": rname,
            "display_name": r.get("DisplayName"),
            "hold_display_name": r.get("HoldDisplayName"),
            "nav_bar_priority": r.get("NavBarPriority"),
            "keyboard_key": kb.get("Key", {}).get("KeyName") if isinstance(kb, dict) else None,
            "gamepad_key": gp.get("Key", {}).get("KeyName") if isinstance(gp, dict) else None,
        }

    dt_ammo_out: dict[str, dict] = {}
    for rname, r in raw_tables.get("DT_Ammo", {}).items():
        linked_raw = (r.get("LinkedInventoryItem", {}).get("RowName") or "") if isinstance(r.get("LinkedInventoryItem"), dict) else ""
        linked_key = items_ci.get(linked_raw.casefold())
        item_rec = dt_items_out.get(linked_key) if linked_key else None
        dt_ammo_out[rname] = {
            "row_name": rname,
            "ammo_name": r.get("AmmoName"),
            "ammo_tag": r.get("AmmoTag", {}).get("tag") if isinstance(r.get("AmmoTag"), dict) else None,
            "linked_item_row": linked_key or linked_raw,
            "icon_package": item_rec["icon_package"] if item_rec else None,
            "icon_file": item_rec["icon_file"] if item_rec else None,
        }

    dt_recipes_out: dict[str, dict] = {}
    for rname, r in raw_tables.get("DT_CraftingRecipes", {}).items():
        out_vals = r.get("Output", {}).get("Values", []) if isinstance(r.get("Output"), dict) else []
        out_tag = None
        out_item_key = None
        if out_vals and isinstance(out_vals[0], dict):
            out_tag = out_vals[0].get("GameplayTag", {}).get("tag")
            if out_tag:
                matches = tag_to_items.get(out_tag.casefold(), [])
                if len(matches) == 1:
                    out_item_key = matches[0]
                elif rname.casefold() in items_ci:
                    out_item_key = items_ci[rname.casefold()]
        item_rec = dt_items_out.get(out_item_key) if out_item_key else None
        dt_recipes_out[rname] = {
            "row_name": rname,
            "recipe_tag": r.get("RecipeTag", {}).get("tag") if isinstance(r.get("RecipeTag"), dict) else None,
            "known_by_default": r.get("CraftingRecipeisknownbydefault"),
            "crafting_time_s": r.get("RequiredCraftingTime"),
            "locations": r.get("CraftingLocations", {}).get("tags", []) if isinstance(r.get("CraftingLocations"), dict) else [],
            "output_tag": out_tag,
            "output_item_row": out_item_key,
            "icon_file": item_rec["icon_file"] if item_rec else None,
        }

    # UI DataAssets (InputActionBrushes, ProgressbarStyles, PaperSprites)
    ui_data_assets: dict[str, dict] = {}
    for entry in sorted(index.by_id.values(), key=lambda e: e.rel):
        if entry.primary_class not in ("PDA_InputActionBrush_C", "PDA_Progressbar_Styles_C", "PDA_DefaultMenuSettings_C", "PDA_Rarity_C", "PaperSprite"):
            continue
        row = decode_pkg(entry.path, Path(entry.rel))
        imps = row.get("imports") or []
        obj = next((o for o in row["objects"] if o["class"] == entry.primary_class), row["objects"][0])
        cp = clean_props(obj, imports=imps)
        t_refs, _ = collect_refs_in_package(row, index)
        ui_data_assets[entry.package] = {
            "name": entry.path.stem,
            "class": entry.primary_class,
            "path": entry.rel,
            "properties": cp,
            "texture_files": sorted(tex_by_pkg[pk]["file"] for pk in t_refs if pk in tex_by_pkg),
        }

    return {
        "table_meta": table_meta,
        "composite_tables": composite_tables,
        "DT_Items": dt_items_out,
        "DT_Buildables": dt_buildables_out,
        "DT_Farmables": dt_farmables_out,
        "DT_Fishes": dt_fishes_out,
        "DT_Attribute_State_Effects": dt_effects_out,
        "DT_Equipment": dt_equipment_out,
        "DT_Ammo": dt_ammo_out,
        "DT_CraftingRecipes": dt_recipes_out,
        "DT_Playable_Maps": dt_maps_out,
        "DT_RichText_Icons": dt_rt_icons_out,
        "DT_CommonInput_Actions": dt_common_inputs_out,
        "ui_data_assets": ui_data_assets,
    }


def extract_widget_blueprint(entry: AssetEntry, index: MstAssetIndex, tex_by_pkg: dict[str, dict]) -> dict:
    """Extract full UMG designer tree, CDO defaults, animations, and resolved refs for a WidgetBlueprint."""
    raw = entry.path.read_bytes()
    pkg = dict(entry.pkg)
    pkg["file_size"] = len(raw)
    d = SurfaceDecoder(pkg)
    h = raw[: pkg["summary"]["header_bytes"]]
    d.header(h)
    imps = pkg["imports"]

    entries: dict[int, tuple[str, str, int, dict]] = {}
    animations: list[str] = []
    wb_props: dict = {}
    cdo_props: dict = {}
    named_slots: list[str] = []

    for j, e in enumerate(pkg["exports"], 1):
        kind = object_class(pkg, e[0])
        if kind == "WidgetAnimation":
            animations.append(e[3])
        if kind.startswith(("K2Node", "MovieScene", "EdGraph")) or kind.endswith("Property"):
            continue
        start, a, z, _ = export_range(h, d, j)
        try:
            raw_props = properties(d, Reader(raw, start + a, start + z), point_data=False)
        except Unsupported:
            continue
        pv_raw = values({"properties": raw_props})
        entries[j] = (kind, e[3], e[2], pv_raw)
        if kind == "WidgetBlueprint" and e[2] == 0:
            wb_props = pv_raw
        elif e[3].startswith("Default__"):
            cdo_props = clean_props({"properties": raw_props}, imports=imps)

    parent_pkg, parent_cls = resolve_import_symbol(imps, wb_props.get("ParentClass"))
    gen_cls = None
    if isinstance(wb_props.get("GeneratedClass"), int) and 0 < wb_props["GeneratedClass"] <= len(pkg["exports"]):
        gen_cls = pkg["exports"][wb_props["GeneratedClass"] - 1][3]

    # Designer WidgetTree (owned directly by WidgetBlueprint export)
    roots = [
        pv["RootWidget"]
        for k, _, o, pv in entries.values()
        if k == "WidgetTree" and o in entries and entries[o][0] == "WidgetBlueprint" and "RootWidget" in pv
    ]
    check(len(roots) <= 1, f"Multiple designer roots in {entry.rel}")

    nodes_out: list[dict] = []
    tree_textures: set[str] = set()
    tree_materials: set[str] = set()
    tree_subwidgets: set[str] = set()
    seen_ids: set[int] = set()

    def resolve_tex_or_mat(ref_idx) -> tuple[str | None, str | None, str | None]:
        pk = resolve_import_pkg_chain(imps, ref_idx) if isinstance(ref_idx, int) else soft_ref_package(ref_idx)
        if not pk:
            return None, None, None
        ent = index.by_package.get(pk)
        if ent is None:
            return pk, None, None
        if ent.primary_class == "Texture2D":
            tree_textures.add(pk)
            return pk, (tex_by_pkg[pk]["file"] if pk in tex_by_pkg else None), None
        if ent.primary_class in ("Material", "MaterialInstanceConstant"):
            tree_materials.add(pk)
            return None, None, pk
        return pk, None, None

    def extract_brush(pv: dict) -> dict | None:
        def inspect_brush_dict(field_name: str, val: dict) -> dict | None:
            br = clean_props(val, imports=imps)
            ro = values(val).get("ResourceObject")
            tpk, tfile, mpk = resolve_tex_or_mat(ro)
            if tpk or mpk or br.get("DrawAs") not in (None, "ESlateBrushDrawType::NoDrawType"):
                return {
                    "field": field_name,
                    "texture_package": tpk,
                    "texture_file": tfile,
                    "material_package": mpk,
                    "draw_as": br.get("DrawAs"),
                    "image_size": br.get("ImageSize"),
                    "tint": br.get("TintColor", {}).get("SpecifiedColor") if isinstance(br.get("TintColor"), dict) else None,
                }
            return None

        for field in WIDGET_BRUSH_FIELDS:
            val = pv.get(field)
            if isinstance(val, dict):
                res = inspect_brush_dict(field, val)
                if res is not None:
                    return res
        ws = pv.get("WidgetStyle")
        if isinstance(ws, dict):
            ws_vals = values(ws)
            for sub in ("Normal", "Hovered", "Pressed", "Disabled", "BackgroundImage", "FillImage", "MarqueeImage", "CheckedImage", "UncheckedImage", "NormalThumbImage"):
                sub_val = ws_vals.get(sub)
                if isinstance(sub_val, dict):
                    res = inspect_brush_dict(f"WidgetStyle.{sub}", sub_val)
                    if res is not None:
                        return res
        for field in ("Icon", "Background Image", "ImageBrush"):
            if field in pv and isinstance(pv[field], (int, list)):
                tpk, tfile, mpk = resolve_tex_or_mat(pv[field])
                if tpk or mpk:
                    return {"field": field, "texture_package": tpk, "texture_file": tfile, "material_package": mpk}
        return None

    if roots:
        def visit(j: int, parent: int, slot_pv: dict) -> None:
            check(j in entries and j not in seen_ids, f"Missing or cyclic widget node {j} in {entry.rel}")
            seen_ids.add(j)
            k, n, _, pv = entries[j]
            if k == "NamedSlot":
                named_slots.append(n)
            ent_cls_pkg = None
            cls_idx = pkg["exports"][j - 1][0]
            if cls_idx < 0:
                ent_cls_pkg = resolve_import_pkg_chain(imps, cls_idx)
                if ent_cls_pkg and ent_cls_pkg in index.by_package and index.by_package[ent_cls_pkg].primary_class == "WidgetBlueprint":
                    tree_subwidgets.add(ent_cls_pkg)

            row_node: dict = {
                "id": j,
                "parent": parent,
                "name": n,
                "kind": k,
                "attrs": {fld: clean_props(pv[fld], imports=imps) for fld in WIDGET_ATTR_FIELDS if fld in pv},
                "slot": {fld: clean_props(slot_pv[fld], imports=imps) for fld in WIDGET_ATTR_FIELDS if fld in slot_pv},
            }
            brush = extract_brush(pv)
            if brush is not None:
                row_node["brush"] = brush
            if "Font" in pv and isinstance(pv["Font"], dict):
                font_clean = clean_props(pv["Font"], imports=imps)
                row_node["font"] = {fk: font_clean[fk] for fk in ("Size", "TypefaceFontName", "FontObject") if fk in font_clean}
            if k in ("TextBlock", "CommonTextBlock", "CommonRichTextBlock", "RichTextBlock") and "Text" in pv:
                tv = pv["Text"]
                if isinstance(tv, (list, str)):
                    row_node["text"] = clean_text_val(tv)
                elif isinstance(tv, dict) and "key" in tv:
                    row_node["text_key"] = tv["key"]
                    row_node["string_table"] = tv.get("string_table")
            nodes_out.append(row_node)

            for ch in pv.get("Slots", []):
                if not ch:
                    continue
                check(ch in entries, f"Missing slot export {ch} in {entry.rel}")
                s_pv = entries[ch][3]
                check(s_pv.get("Parent", j) == j, f"Wrong slot parent in {entry.rel}")
                if s_pv.get("Content"):
                    visit(s_pv["Content"], j, s_pv)

        visit(roots[0], 0, {})

    # Also scan all package imports & properties for textures, materials, subwidgets, and sounds
    sound_refs: set[str] = set()
    for i in range(1, len(imps) + 1):
        pk = resolve_import_pkg_chain(imps, -i)
        if not pk:
            continue
        ent = index.by_package.get(pk)
        if not ent:
            continue
        if ent.primary_class == "Texture2D":
            tree_textures.add(pk)
        elif ent.primary_class in ("Material", "MaterialInstanceConstant"):
            tree_materials.add(pk)
        elif ent.primary_class == "WidgetBlueprint" and pk != entry.package:
            tree_subwidgets.add(pk)
        elif ent.primary_class in ("SoundWave", "SoundCue"):
            sound_refs.add(pk)

    return {
        "name": entry.path.stem,
        "package": entry.package,
        "path": entry.rel,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "generated_class": gen_cls,
        "parent_class": parent_cls,
        "parent_package": parent_pkg,
        "has_designer_tree": bool(roots),
        "node_count": len(nodes_out),
        "named_slots": sorted(set(named_slots)),
        "animations": sorted(set(animations)),
        "texture_refs": sorted(tex_by_pkg[pk]["file"] for pk in tree_textures if pk in tex_by_pkg),
        "texture_packages": sorted(tree_textures),
        "material_refs": sorted(tree_materials),
        "subwidget_refs": sorted(tree_subwidgets),
        "sound_refs": sorted(sound_refs),
        "cdo_properties": cdo_props,
        "nodes": nodes_out,
    }


def extract_all_ui(index: MstAssetIndex, ui_dir: Path, resume: bool) -> tuple[dict, dict]:
    tex_dir = ui_dir / "textures"
    ui_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    tex_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    # 1. Discover 100% of UI/Icon/Prompt/Border/Screen/Example/Screenshot Texture2Ds
    selected_tex: set[str] = set()
    ui_mats: set[str] = set()

    for entry in index.by_id.values():
        k = entry.primary_class
        if k == "Texture2D":
            if is_ui_path(entry.rel):
                selected_tex.add(entry.package)
                continue
            # Also check LODGroup == TEXTUREGROUP_UI regardless of folder
            raw = entry.path.read_bytes()
            pkg = dict(entry.pkg)
            pkg["file_size"] = len(raw)
            d = SurfaceDecoder(pkg)
            h = raw[: pkg["summary"]["header_bytes"]]
            d.header(h)
            tidx = next((j for j, ex in enumerate(pkg["exports"], 1) if object_class(pkg, ex[0]) == "Texture2D"), 0)
            if tidx > 0:
                start, a, b, _ = export_range(h, d, tidx)
                props = values({"properties": properties(d, Reader(raw, start + a, start + b), point_data=False)})
                if props.get("LODGroup") == "TEXTUREGROUP_UI":
                    selected_tex.add(entry.package)
        elif k in (
            "WidgetBlueprint",
            "DataTable",
            "PaperSprite",
            "PDA_InputActionBrush_C",
            "PDA_Progressbar_Styles_C",
            "PDA_DefaultMenuSettings_C",
            "PDA_Rarity_C",
        ) or (
            k == "Blueprint"
            and any(seg in entry.rel.casefold() for seg in ("/ui/", "/ui_elements/", "/mainmenu/", "/icons/", "/commonui/"))
        ):
            row = decode_pkg(entry.path, Path(entry.rel))
            t_refs, m_refs = collect_refs_in_package(row, index, entry.path if k == "DataTable" else None)
            selected_tex |= t_refs
            ui_mats |= m_refs

    # Follow UI Material / MaterialInstanceConstant chains to Texture2Ds
    seen_mats: set[str] = set()
    mat_queue = list(ui_mats)
    while mat_queue:
        mp = mat_queue.pop()
        if mp in seen_mats:
            continue
        seen_mats.add(mp)
        ment = index.by_package.get(mp)
        if ment is None:
            continue
        row = decode_pkg(ment.path, Path(ment.rel))
        t_refs, m_refs = collect_refs_in_package(row, index)
        selected_tex |= t_refs
        for sub_m in m_refs:
            if sub_m not in seen_mats:
                mat_queue.append(sub_m)

    # 2. Decode all selected Texture2Ds to PNG
    icons_idx_path = ui_dir / "icons-index.json"
    prev_textures = {}
    if resume and icons_idx_path.is_file():
        try:
            prev_textures = json.loads(icons_idx_path.read_bytes()).get("textures", {})
        except Exception:
            prev_textures = {}

    tex_by_pkg: dict[str, dict] = {}
    workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = []
        for pk in sorted(selected_tex):
            ent = index.by_package[pk]
            rel_under = Path(ent.rel).relative_to("Content").with_suffix(".png").as_posix()
            out_png = tex_dir / rel_under
            futs.append((pk, pool.submit(decode_one_ui_texture, ent, index.codec, out_png, resume, prev_textures.get(pk))))
        for pk, fut in futs:
            tex_by_pkg[pk] = fut.result()

    # Remove stale PNG files under textures/ not in tex_by_pkg
    expected_pngs = {(ui_dir / v["file"]).resolve() for v in tex_by_pkg.values()}
    for p in list(tex_dir.rglob("*.png")):
        if not p.is_symlink() and p.resolve() not in expected_pngs:
            p.unlink()

    # 3. Extract DataTables & icon mappings
    dt_bundle = extract_datatables_and_icons(index, tex_by_pkg)
    tex_cat_counts = Counter(v["category"] for v in tex_by_pkg.values())

    icons_doc = {
        "schema": "foreplay.mst_ui_icons/1",
        "counts": {
            "textures": len(tex_by_pkg),
            "total_png_bytes": sum(v["bytes"] for v in tex_by_pkg.values()),
            "alpha_adjusted": sum(1 for v in tex_by_pkg.values() if v["adjustments"]["alpha_adjusted"]),
            "alpha_inverted_fallback": sum(1 for v in tex_by_pkg.values() if v["adjustments"]["alpha_inverted_fallback"]),
            "dt_items": len(dt_bundle["DT_Items"]),
            "dt_buildables": len(dt_bundle["DT_Buildables"]),
            "dt_farmables": len(dt_bundle["DT_Farmables"]),
            "dt_fishes": len(dt_bundle["DT_Fishes"]),
            "dt_attribute_state_effects": len(dt_bundle["DT_Attribute_State_Effects"]),
            "dt_equipment": len(dt_bundle["DT_Equipment"]),
            "dt_ammo": len(dt_bundle["DT_Ammo"]),
            "dt_crafting_recipes": len(dt_bundle["DT_CraftingRecipes"]),
            "dt_playable_maps": len(dt_bundle["DT_Playable_Maps"]),
            "dt_common_input_actions": len(dt_bundle["DT_CommonInput_Actions"]),
            "dt_rich_text_icons": len(dt_bundle["DT_RichText_Icons"]),
            "ui_data_assets": len(dt_bundle["ui_data_assets"]),
        },
        "texture_categories": dict(sorted(tex_cat_counts.items())),
        "textures": dict(sorted(tex_by_pkg.items())),
        "datatables": {
            "meta": dt_bundle["table_meta"],
            "composite_tables": dt_bundle["composite_tables"],
            "DT_Items": dt_bundle["DT_Items"],
            "DT_Buildables": dt_bundle["DT_Buildables"],
            "DT_Farmables": dt_bundle["DT_Farmables"],
            "DT_Fishes": dt_bundle["DT_Fishes"],
            "DT_Attribute_State_Effects": dt_bundle["DT_Attribute_State_Effects"],
            "DT_Equipment": dt_bundle["DT_Equipment"],
            "DT_Ammo": dt_bundle["DT_Ammo"],
            "DT_CraftingRecipes": dt_bundle["DT_CraftingRecipes"],
            "DT_Playable_Maps": dt_bundle["DT_Playable_Maps"],
            "DT_RichText_Icons": dt_bundle["DT_RichText_Icons"],
            "DT_CommonInput_Actions": dt_bundle["DT_CommonInput_Actions"],
        },
        "ui_data_assets": dt_bundle["ui_data_assets"],
    }
    atomic(icons_idx_path, json.dumps(icons_doc, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False).encode() + b"\n")

    # 4. Extract all 226 WidgetBlueprints
    wb_entries = [e for e in index.by_id.values() if e.primary_class == "WidgetBlueprint"]
    check(len(wb_entries) == 226, f"Expected 226 WidgetBlueprints, found {len(wb_entries)}")
    widgets: dict[str, dict] = {}
    for e in wb_entries:
        widgets[e.package] = extract_widget_blueprint(e, index, tex_by_pkg)

    widgets_by_name = {v["name"]: k for k, v in widgets.items()}
    total_nodes = sum(w["node_count"] for w in widgets.values())
    with_tree = sum(1 for w in widgets.values() if w["has_designer_tree"])
    brush_refs = sum(1 for w in widgets.values() for n in w["nodes"] if "brush" in n)
    text_blocks = sum(1 for w in widgets.values() for n in w["nodes"] if "text" in n or "text_key" in n)

    widgets_doc = {
        "schema": "foreplay.mst_widgets/1",
        "counts": {
            "widget_blueprints": len(widgets),
            "with_designer_tree": with_tree,
            "inherited_or_style_only": len(widgets) - with_tree,
            "total_tree_nodes": total_nodes,
            "brush_refs": brush_refs,
            "text_blocks": text_blocks,
        },
        "widgets_by_name": widgets_by_name,
        "widgets": dict(sorted(widgets.items())),
    }
    atomic(ui_dir / "widgets-index.json", json.dumps(widgets_doc, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False).encode() + b"\n")
    print(f"UI & Icons extracted: icons={icons_doc['counts']}, widgets={widgets_doc['counts']}", flush=True)
    return icons_doc, widgets_doc


# ---------------------------------------------------------------------------
# Offline verification
# ---------------------------------------------------------------------------

def verify_archive(archive: Path) -> dict:
    audio_dir = archive / "audio"
    ui_dir = archive / "ui"
    waves_dir = audio_dir / "waves"
    tex_dir = ui_dir / "textures"

    audio_idx_path = audio_dir / "audio-index.json"
    icons_idx_path = ui_dir / "icons-index.json"
    widgets_idx_path = ui_dir / "widgets-index.json"

    for p in (audio_idx_path, icons_idx_path, widgets_idx_path):
        check(p.is_file() and not p.is_symlink(), f"Missing index file: {p}")
    check(waves_dir.is_dir() and not waves_dir.is_symlink(), f"Missing waves dir: {waves_dir}")
    check(tex_dir.is_dir() and not tex_dir.is_symlink(), f"Missing textures dir: {tex_dir}")

    # 1. Verify Audio
    audio_doc = json.loads(audio_idx_path.read_bytes())
    check(audio_doc.get("schema") == "foreplay.mst_audio/1", "Wrong audio-index.json schema")
    waves = audio_doc["sound_waves"]
    cues = audio_doc["sound_cues"]
    check(len(waves) >= 612, f"Expected >=612 SoundWaves, got {len(waves)}")
    check(len(cues) >= 85, f"Expected >=85 SoundCues, got {len(cues)}")

    disk_wavs = {
        p.relative_to(audio_dir).as_posix(): p
        for p in waves_dir.rglob("*.wav")
        if not p.name.startswith(".")
    }
    manifest_wavs = {row["file"]: row for row in waves.values()}
    check(set(disk_wavs) == set(manifest_wavs), "Audio disk/manifest WAV file set mismatch")

    def verify_one_wav(item: tuple[str, dict]) -> tuple[int, int]:
        rel_file, meta = item
        p = disk_wavs[rel_file]
        check(p.is_file() and not p.is_symlink(), f"Unsafe WAV file: {rel_file}")
        raw = p.read_bytes()
        check(len(raw) == meta["bytes"], f"WAV byte length mismatch: {rel_file}")
        check(hashlib.sha256(raw).hexdigest() == meta["sha256"], f"WAV SHA-256 mismatch: {rel_file}")
        tag, rate, ch, samples = decode_ue_pcm(raw)
        check(tag == 1, f"Output WAV must be PCM tag=1: {rel_file}")
        check(rate == meta["sample_rate"] and ch == meta["channels"], f"WAV header mismatch: {rel_file}")
        check(len(samples) == meta["frames"] * ch * 2, f"WAV sample frame mismatch: {rel_file}")
        signed = memoryview(samples).cast("h")
        check(max(signed) > 128 and min(signed) < -128, f"Silent WAV: {rel_file}")
        return meta["frames"], len(raw)

    workers = min(8, os.cpu_count() or 4)
    total_frames = 0
    total_wav_bytes = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fr, sz in pool.map(verify_one_wav, manifest_wavs.items()):
            total_frames += fr
            total_wav_bytes += sz
    check(total_frames == audio_doc["counts"]["total_frames"], "Audio total_frames mismatch")
    check(total_wav_bytes == audio_doc["counts"]["total_wav_bytes"], "Audio total_wav_bytes mismatch")

    # Verify SoundCue, DialogueWave, and MetaSound wave links resolve
    for cpkg, crow in cues.items():
        for wr in crow.get("wave_refs", []):
            check(wr["package"] in waves, f"SoundCue {cpkg} references missing SoundWave {wr['package']}")
            check(wr["file"] in disk_wavs, f"SoundCue {cpkg} references missing WAV file {wr['file']}")
    for dpkg, drow in audio_doc.get("dialogue_waves", {}).items():
        for m in drow.get("context_mappings", []):
            if m.get("sound_wave_package"):
                check(m["sound_wave_package"] in waves, f"DialogueWave {dpkg} references missing wave")
    for mpkg, mrow in audio_doc.get("metasound_sources", {}).items():
        for sw in mrow.get("sound_waves", []):
            check(sw["package"] in waves, f"MetaSound {mpkg} references missing wave {sw['package']}")

    # 2. Verify UI & Icons PNGs + DataTables
    icons_doc = json.loads(icons_idx_path.read_bytes())
    check(icons_doc.get("schema") == "foreplay.mst_ui_icons/1", "Wrong icons-index.json schema")
    textures = icons_doc["textures"]
    check(len(textures) > 0, "No UI textures in icons-index.json")

    disk_pngs = {
        p.relative_to(ui_dir).as_posix(): p
        for p in tex_dir.rglob("*.png")
        if not p.name.startswith(".")
    }
    manifest_pngs = {row["file"]: row for row in textures.values()}
    check(set(disk_pngs) == set(manifest_pngs), "UI texture disk/manifest PNG set mismatch")

    def verify_one_png(item: tuple[str, dict]) -> int:
        rel_file, meta = item
        p = disk_pngs[rel_file]
        check(p.is_file() and not p.is_symlink(), f"Unsafe PNG file: {rel_file}")
        raw = p.read_bytes()
        check(len(raw) == meta["bytes"], f"PNG byte length mismatch: {rel_file}")
        check(hashlib.sha256(raw).hexdigest() == meta["sha256"], f"PNG SHA-256 mismatch: {rel_file}")
        w, h = verify_png_bytes(raw, MAX_SCREEN_DIM)
        check([w, h] == meta["size"], f"PNG dimension mismatch: {rel_file}")
        return len(raw)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        total_png_bytes = sum(pool.map(verify_one_png, manifest_pngs.items()))
    check(total_png_bytes == icons_doc["counts"]["total_png_bytes"], "UI total_png_bytes mismatch")

    dts = icons_doc["datatables"]
    check(len(dts["DT_Items"]) == 331, f"Expected 331 DT_Items rows, got {len(dts['DT_Items'])}")
    check(len(dts["DT_Buildables"]) == 135, f"Expected 135 DT_Buildables rows, got {len(dts['DT_Buildables'])}")
    check(len(dts["DT_Farmables"]) == 28, f"Expected 28 DT_Farmables rows, got {len(dts['DT_Farmables'])}")
    check(len(dts["DT_Fishes"]) == 20, f"Expected 20 DT_Fishes rows, got {len(dts['DT_Fishes'])}")
    check(len(dts["DT_Equipment"]) == 86, f"Expected 86 DT_Equipment rows, got {len(dts['DT_Equipment'])}")
    check(len(dts["DT_Attribute_State_Effects"]) == 31, f"Expected 31 DT_Attribute_State_Effects rows")

    for tbl_name in ("DT_Items", "DT_Buildables", "DT_Farmables", "DT_Fishes", "DT_Attribute_State_Effects", "DT_Equipment", "DT_RichText_Icons", "DT_Ammo", "DT_CraftingRecipes"):
        for rname, row in dts[tbl_name].items():
            for fld in ("icon_file", "jigsaw_icon_file"):
                f = row.get(fld)
                if f is not None:
                    check(f in disk_pngs, f"{tbl_name}.{rname}.{fld} missing PNG: {f}")
    for rname, row in dts["DT_Playable_Maps"].items():
        if row.get("cover_image_file"):
            check(row["cover_image_file"] in disk_pngs, f"DT_Playable_Maps.{rname} missing cover PNG")

    # 3. Verify all 226 WidgetBlueprints
    widgets_doc = json.loads(widgets_idx_path.read_bytes())
    check(widgets_doc.get("schema") == "foreplay.mst_widgets/1", "Wrong widgets-index.json schema")
    widgets = widgets_doc["widgets"]
    check(len(widgets) == 226, f"Expected 226 WidgetBlueprints, got {len(widgets)}")
    with_tree = 0
    total_nodes = 0
    for wpkg, wrow in widgets.items():
        for tf in wrow.get("texture_refs", []):
            check(tf in disk_pngs, f"Widget {wpkg} references missing PNG {tf}")
        nodes = wrow.get("nodes", [])
        if wrow.get("has_designer_tree"):
            with_tree += 1
            check(len(nodes) > 0, f"Widget {wpkg} has_designer_tree=True but empty nodes")
        ids = set()
        for n in nodes:
            check(n["id"] not in ids, f"Duplicate node id in {wpkg}")
            if ids:
                check(n["parent"] in ids, f"Missing parent {n['parent']} in {wpkg}")
            else:
                check(n["parent"] == 0, f"Non-zero root parent in {wpkg}")
            ids.add(n["id"])
            total_nodes += 1
            br = n.get("brush")
            if br and br.get("texture_file"):
                check(br["texture_file"] in disk_pngs, f"Widget {wpkg} node brush missing PNG {br['texture_file']}")
    check(with_tree == 186, f"Expected 186 designer widget trees, got {with_tree}")
    check(total_nodes == widgets_doc["counts"]["total_tree_nodes"], "Widget node count mismatch")

    return {
        "audio": audio_doc["counts"],
        "audio_categories": audio_doc["categories"],
        "ui_icons": icons_doc["counts"],
        "ui_texture_categories": icons_doc["texture_categories"],
        "ui_widgets": widgets_doc["counts"],
    }


def main() -> None:
    require(sys.byteorder == "little", "little_endian_required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_UE_ROOT)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--codec", type=Path, default=DEFAULT_CODEC)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    archive = args.archive.resolve()
    if not args.verify:
        root = args.root.resolve()
        check(
            root.is_dir() and any(root.glob("*.uproject")),
            f"Invalid MST UE root (expected directory with .uproject): {root}",
        )
        check(args.codec.is_file(), f"Missing foreplay-surface-codec at {args.codec}")
        index = MstAssetIndex(root, args.codec)
        extract_all_audio(index, archive / "audio", resume=args.resume)
        extract_all_ui(index, archive / "ui", resume=args.resume)

    summary = verify_archive(archive)
    print("Verified MST Audio & UI:", json.dumps(summary, sort_keys=True, indent=2), flush=True)


if __name__ == "__main__":
    main()
