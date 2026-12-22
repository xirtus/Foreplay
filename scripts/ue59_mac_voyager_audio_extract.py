#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""UE 5.9 Headless Python Extractor for Voyager SoundWaves -> WAV files.

Run inside UnrealEditor-Cmd:
  "/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor-Cmd" \
    "/Users/xmacbookm5/Documents/Unreal Projects/VoyagerThirdPersonShooter/VoyagerThirdPersonShooter.uproject" \
    -run=pythonscript -script="/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/scripts/ue59_mac_voyager_audio_extract.py" \
    -nosplash -unattended -nop4 -nullrhi
"""
import json
import os
from pathlib import Path
import unreal

OUT_DIR = Path("/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/port_mounts/port-archives/voyager-fps/audio")
WAVES_DIR = OUT_DIR / "waves"


def main():
    WAVES_DIR.mkdir(parents=True, exist_ok=True)
    registry = unreal.AssetRegistryHelpers.get_asset_registry()
    ar_filter = unreal.ARFilter(
        package_paths=["/Game/Voyager"],
        recursive_paths=True,
        class_names=["SoundWave"],
    )
    assets = registry.get_assets(ar_filter)
    unreal.log(f"[VoyagerAudio] Found {len(assets)} SoundWave assets")

    exported = []
    errors = []
    for ad in assets:
        pkg = str(ad.package_name)
        rel = pkg.replace("/Game/Voyager/", "").replace("/", "__")
        out_wav = str(WAVES_DIR / f"{rel}.wav")
        if os.path.exists(out_wav) and os.path.getsize(out_wav) > 44:
            exported.append({"package": pkg, "wav": f"waves/{rel}.wav", "bytes": os.path.getsize(out_wav)})
            continue
        try:
            sw = ad.get_asset()
            if sw is None:
                errors.append({"package": pkg, "error": "load_failed"})
                continue
            task = unreal.AssetExportTask()
            task.set_editor_property("object", sw)
            task.set_editor_property("filename", out_wav)
            task.set_editor_property("automated", True)
            task.set_editor_property("prompt", False)
            task.set_editor_property("replace_identical", True)
            ok = unreal.Exporter.run_asset_export_task(task)
            if ok and os.path.exists(out_wav) and os.path.getsize(out_wav) > 44:
                exported.append({"package": pkg, "wav": f"waves/{rel}.wav", "bytes": os.path.getsize(out_wav)})
            else:
                errors.append({"package": pkg, "error": f"export_failed ok={ok}"})
        except Exception as exc:
            errors.append({"package": pkg, "error": str(exc)})

    manifest = {
        "schema": "foreplay.voyager_audio_waves/1",
        "total": len(assets),
        "exported_count": len(exported),
        "error_count": len(errors),
        "waves": exported,
        "errors": errors,
    }
    (OUT_DIR / "waves_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    unreal.log(f"[VoyagerAudio] DONE: exported={len(exported)}/{len(assets)}, errors={len(errors)}")


if __name__ == "__main__":
    main()
