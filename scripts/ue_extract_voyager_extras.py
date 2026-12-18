#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Extract Voyager FPS missing motion montages/blendspaces, SoundWave/SoundCue catalog,
Niagara/Cascade VFX catalog, and LevelGASP Landscape (.fpl) from the verified local archive.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ue_extract_fluidflux_scene import extract_landscape  # noqa: E402
from ue_extract_voyager_scene import DEFAULT_CODEC, VoyagerBundle  # noqa: E402


def prop_map(obj: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p in obj.get("properties") or []:
        name = p.get("name")
        if name is not None:
            out[name] = p.get("value")
    return out


def resolve_import_path(row: dict[str, Any], idx: int | None) -> str | None:
    if not isinstance(idx, int) or idx >= 0:
        return None
    imports = row.get("imports") or []
    i = -idx - 1
    if i < 0 or i >= len(imports):
        return None
    imp = imports[i]
    # Import tuple is [class_pkg, class_name, outer_index, object_name]
    def _imp_outer(entry: Any) -> int | None:
        if isinstance(entry, list) and len(entry) >= 3:
            return entry[2]
        if isinstance(entry, dict):
            return entry.get("outer")
        return None

    def _imp_name(entry: Any) -> str:
        if isinstance(entry, list) and len(entry) >= 4:
            return str(entry[3])
        if isinstance(entry, dict):
            return str(entry.get("name", ""))
        return ""

    cur = imp
    chain = [_imp_name(cur)]
    seen = 0
    outer = _imp_outer(cur)
    while isinstance(outer, int) and outer < 0 and seen < 8:
        seen += 1
        oi = -outer - 1
        if oi < 0 or oi >= len(imports):
            break
        cur = imports[oi]
        chain.append(_imp_name(cur))
        outer = _imp_outer(cur)
    for part in reversed(chain):
        if isinstance(part, str) and part.startswith("/Game/"):
            return part
    return chain[-1] if chain else None


def resolve_obj_or_import(row: dict[str, Any], val: Any) -> tuple[str | None, int | None]:
    if isinstance(val, int):
        if val < 0:
            return resolve_import_path(row, val), None
        if val > 0:
            objs = row.get("objects") or []
            if 0 < val <= len(objs):
                o = objs[val - 1]
                return o.get("name"), val
    return None, None


def game_to_content_path(pkg: str | None) -> str | None:
    if not pkg or not pkg.startswith("/Game/"):
        return None
    return "Content/" + pkg[6:] + ".uasset"


def extract_all(archive_dir: Path) -> dict[str, Any]:
    props_gz = archive_dir / "properties" / "properties.jsonl.gz"
    cat_path = archive_dir / "motion" / "catalog.json"
    db_path = archive_dir / "reference" / "index.sqlite"

    catalog = json.loads(cat_path.read_bytes())
    clip_by_path: dict[str, dict[str, Any]] = {c["path"]: c for c in catalog.get("clips", [])}

    con = sqlite3.connect(str(db_path))
    id_by_path: dict[str, int] = dict(con.execute("SELECT path, id FROM files").fetchall())
    con.close()

    montages: list[dict[str, Any]] = []
    blendspaces: list[dict[str, Any]] = []
    sound_waves: list[dict[str, Any]] = []
    sound_cues: list[dict[str, Any]] = []
    vfx_systems: list[dict[str, Any]] = []
    gasp_landscape_row: dict[str, Any] | None = None

    wanted_primaries = {
        '"AnimMontage"',
        '"BlendSpace"',
        '"BlendSpace1D"',
        '"AimOffsetBlendSpace1D"',
        '"SoundWave"',
        '"SoundCue"',
        '"NiagaraSystem"',
        '"ParticleSystem"',
    }

    with gzip.open(props_gz, "rt", encoding="utf-8") as f:
        for line in f:
            head = line[:320]
            if "LevelGASP.umap" in head:
                row = json.loads(line)
                if row.get("path") == "Content/Voyager/Addons/GASP/Levels/LevelGASP.umap":
                    gasp_landscape_row = row
                continue

            if not any(tag in head for tag in wanted_primaries):
                continue

            row = json.loads(line)
            primary = row.get("primary")
            path = row.get("path", "")
            file_id = id_by_path.get(path)
            objs = row.get("objects") or []

            if primary == "AnimMontage":
                am_obj = next((o for o in objs if o.get("class") == "AnimMontage"), None)
                if not am_obj:
                    continue
                pm = prop_map(am_obj)
                skel_pkg, _ = resolve_obj_or_import(row, pm.get("Skeleton"))

                sections = []
                for s in pm.get("CompositeSections") or []:
                    sp = prop_map(s) if isinstance(s, dict) else {}
                    sections.append({
                        "name": sp.get("SectionName"),
                        "next": sp.get("NextSectionName"),
                        "slot_index": sp.get("SlotIndex", 0),
                        "segment_index": sp.get("SegmentIndex", 0),
                        "begin_time": sp.get("SegmentBeginTime", 0.0),
                    })

                slots = []
                for sl in pm.get("SlotAnimTracks") or []:
                    slp = prop_map(sl) if isinstance(sl, dict) else {}
                    track = slp.get("AnimTrack")
                    tp = prop_map(track) if isinstance(track, dict) else {}
                    segs = []
                    for seg in tp.get("AnimSegments") or []:
                        sgp = prop_map(seg) if isinstance(seg, dict) else {}
                        anim_pkg, _ = resolve_obj_or_import(row, sgp.get("AnimReference"))
                        anim_path = game_to_content_path(anim_pkg)
                        clip = clip_by_path.get(anim_path or "")
                        segs.append({
                            "anim_pkg": anim_pkg,
                            "anim_path": anim_path,
                            "clip_file_id": clip["file_id"] if clip else None,
                            "clip_index": clip["index"] if clip else None,
                            "start_pos": sgp.get("StartPos", 0.0),
                            "anim_start": sgp.get("AnimStartTime", 0.0),
                            "anim_end": sgp.get("AnimEndTime", 0.0),
                            "play_rate": sgp.get("AnimPlayRate", 1.0),
                            "loop_count": sgp.get("LoopingCount", 1),
                        })
                    slots.append({
                        "slot_name": slp.get("SlotName"),
                        "segments": segs,
                    })

                notifies = []
                for n in pm.get("Notifies") or []:
                    np = prop_map(n) if isinstance(n, dict) else {}
                    _, n_obj_idx = resolve_obj_or_import(row, np.get("Notify"))
                    n_cls = None
                    n_sound = None
                    if n_obj_idx and 0 < n_obj_idx <= len(objs):
                        no = objs[n_obj_idx - 1]
                        n_cls = no.get("class")
                        nop = prop_map(no)
                        if "Sound" in nop:
                            n_sound, _ = resolve_obj_or_import(row, nop.get("Sound"))
                    notifies.append({
                        "name": np.get("NotifyName"),
                        "trigger_time": np.get("TriggerTimeOffset", 0.0),
                        "segment_begin_time": np.get("SegmentBeginTime", 0.0),
                        "slot_index": np.get("SlotIndex", 0),
                        "notify_class": n_cls,
                        "sound_pkg": n_sound,
                    })

                montages.append({
                    "file_id": file_id,
                    "path": path,
                    "name": am_obj.get("name"),
                    "skeleton": skel_pkg,
                    "sequence_length": pm.get("SequenceLength"),
                    "sections": sections,
                    "slots": slots,
                    "notifies": notifies,
                })

            elif primary in ("BlendSpace", "BlendSpace1D", "AimOffsetBlendSpace1D"):
                bs_obj = next((o for o in objs if o.get("class") == primary), None)
                if not bs_obj:
                    continue
                pm = prop_map(bs_obj)
                skel_pkg, _ = resolve_obj_or_import(row, pm.get("Skeleton"))
                axes = []
                for bp in pm.get("BlendParameters") or []:
                    bpp = prop_map(bp) if isinstance(bp, dict) else {}
                    axes.append({
                        "name": bpp.get("DisplayName"),
                        "min": bpp.get("Min", 0.0),
                        "max": bpp.get("Max", 100.0),
                    })
                samples = []
                for sd in pm.get("SampleData") or []:
                    sdp = prop_map(sd) if isinstance(sd, dict) else {}
                    anim_pkg, _ = resolve_obj_or_import(row, sdp.get("Animation"))
                    anim_path = game_to_content_path(anim_pkg)
                    clip = clip_by_path.get(anim_path or "")
                    samples.append({
                        "anim_pkg": anim_pkg,
                        "clip_file_id": clip["file_id"] if clip else None,
                        "sample_value": sdp.get("SampleValue"),
                        "rate_scale": sdp.get("RateScale", 1.0),
                    })
                blendspaces.append({
                    "file_id": file_id,
                    "path": path,
                    "kind": primary,
                    "name": bs_obj.get("name"),
                    "skeleton": skel_pkg,
                    "axes": axes,
                    "samples": samples,
                })

            elif primary == "SoundWave":
                sw_obj = next((o for o in objs if o.get("class") == "SoundWave"), None)
                if not sw_obj:
                    continue
                pm = prop_map(sw_obj)
                sound_waves.append({
                    "file_id": file_id,
                    "path": path,
                    "name": sw_obj.get("name"),
                    "duration": pm.get("Duration"),
                    "sample_rate": pm.get("SampleRate"),
                    "num_channels": pm.get("NumChannels"),
                    "looping": bool(pm.get("bLooping", False)),
                    "volume": pm.get("Volume", 1.0),
                    "pitch": pm.get("Pitch", 1.0),
                })

            elif primary == "SoundCue":
                sc_obj = next((o for o in objs if o.get("class") == "SoundCue"), None)
                if not sc_obj:
                    continue
                pm = prop_map(sc_obj)
                atten_pkg, _ = resolve_obj_or_import(row, pm.get("AttenuationSettings"))
                wave_refs = []
                for o in objs:
                    if o.get("class") == "SoundNodeWavePlayer":
                        op = prop_map(o)
                        wpkg, _ = resolve_obj_or_import(row, op.get("SoundWaveAssetPtr") or op.get("SoundWave"))
                        if wpkg:
                            wave_refs.append(wpkg)
                sound_cues.append({
                    "file_id": file_id,
                    "path": path,
                    "name": sc_obj.get("name"),
                    "volume_multiplier": pm.get("VolumeMultiplier", 1.0),
                    "pitch_multiplier": pm.get("PitchMultiplier", 1.0),
                    "attenuation": atten_pkg,
                    "wave_refs": sorted(set(wave_refs)),
                })

            elif primary in ("NiagaraSystem", "ParticleSystem"):
                sys_obj = next((o for o in objs if o.get("class") == primary), None)
                if not sys_obj:
                    continue
                imports_game = []
                for i in range(1, len(row.get("imports") or []) + 1):
                    p = resolve_import_path(row, -i)
                    if p and p.startswith("/Game/"):
                        imports_game.append(p)
                emitter_names = [
                    o.get("name")
                    for o in objs
                    if o.get("class") in ("NiagaraEmitter", "ParticleEmitter")
                ]
                vfx_systems.append({
                    "file_id": file_id,
                    "path": path,
                    "kind": primary,
                    "name": sys_obj.get("name"),
                    "emitters": emitter_names,
                    "game_refs": sorted(set(imports_game)),
                })

    # Write motion/montages.json
    montages_out = archive_dir / "motion" / "montages.json"
    montages_out.write_text(
        json.dumps(
            {
                "schema": "foreplay.voyager_montages/1",
                "montage_count": len(montages),
                "blendspace_count": len(blendspaces),
                "montages": montages,
                "blendspaces": blendspaces,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Write audio/sound_catalog.json
    audio_dir = archive_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    (audio_dir / "sound_catalog.json").write_text(
        json.dumps(
            {
                "schema": "foreplay.voyager_audio/1",
                "sound_wave_count": len(sound_waves),
                "sound_cue_count": len(sound_cues),
                "sound_waves": sound_waves,
                "sound_cues": sound_cues,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Write scene/vfx_catalog.json
    scene_dir = archive_dir / "scene"
    (scene_dir / "vfx_catalog.json").write_text(
        json.dumps(
            {
                "schema": "foreplay.voyager_vfx/1",
                "vfx_count": len(vfx_systems),
                "systems": vfx_systems,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Extract LevelGASP Landscape (.fpl)
    gasp_summary = None
    ue_root = Path("/Users/xmacbookm5/Documents/Unreal Projects/VoyagerThirdPersonShooter")
    if gasp_landscape_row is not None and ue_root.exists():
        gasp_id = id_by_path.get("Content/Voyager/Addons/GASP/Levels/LevelGASP.umap")
        if gasp_id is not None:
            con = sqlite3.connect(str(db_path))
            try:
                bundle = VoyagerBundle(ue_root, DEFAULT_CODEC.expanduser().resolve(), con)
                gasp_res = extract_landscape(bundle, gasp_id, gasp_landscape_row)
            finally:
                con.close()
            fpl_bytes = gasp_res.pop("fpl_bytes")
            gasp_res.pop("field", None)
            gasp_res.pop("valid", None)
            (scene_dir / "terrain_gasp.fpl").write_bytes(fpl_bytes)
            (scene_dir / "terrain_gasp.json").write_text(
                json.dumps(gasp_res, indent=2), encoding="utf-8"
            )
            gasp_summary = {
                "fpl_bytes": len(fpl_bytes),
                "width": gasp_res.get("width"),
                "height": gasp_res.get("height"),
                "bounds_fp_m": gasp_res.get("bounds_fp_m"),
                "seam_errors": gasp_res.get("seam_errors"),
            }

    return {
        "montages": len(montages),
        "blendspaces": len(blendspaces),
        "sound_waves": len(sound_waves),
        "sound_cues": len(sound_cues),
        "vfx_systems": len(vfx_systems),
        "gasp_landscape": gasp_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("port_mounts/port-archives/voyager-fps"),
    )
    args = parser.parse_args()
    summary = extract_all(args.archive)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
