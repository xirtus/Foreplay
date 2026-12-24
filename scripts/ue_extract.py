#!/usr/bin/env python3
"""Offline Unreal Engine 4-5.9 project extractor for Foreplay.

Scans a `.uproject` directory WITHOUT opening Unreal Editor, extracting:
  - Engine version & enabled plugins from `.uproject`
  - GameplayTags, Enhanced Input / Action mappings, and physics settings from `Config/*.ini`
  - C++ UPROPERTY / UFUNCTION / GAS class signatures from `Source/` (if present)
  - Full `Content/` `.uasset` / `.umap` category & disk-size breakdown (Dual-Tier Asset Manifest)
  - Starter `FeelSpecKnob` JSON definitions compatible with `foreplay-ir`

Optionally invokes headless `UnrealEditor-Cmd -run=ExportText` when `--export-t3d` is passed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HEAVY_ASSET_PREFIXES = ("T_", "Tex_", "SM_", "SK_", "SKM_", "M_", "MI_", "S_", "A_")
LOGIC_PREFIXES = ("BP_", "BPC_", "BPI_", "BFL_", "WBP_", "ABP_", "GA_", "GE_", "GC_", "DT_", "DA_", "E_", "S_", "BT_", "BB_", "EQS_", "IA_", "IMC_")

TAG_RE = re.compile(r'Tag="([^"]+)"')
ACTION_MAPPING_RE = re.compile(r'ActionName="([^"]+)"[^)]*Key=([A-Za-z0-9_]+)')
AXIS_MAPPING_RE = re.compile(r'AxisName="([^"]+)"[^)]*Key=([A-Za-z0-9_]+)[^)]*Scale=([-\d.]+)')
UPROPERTY_RE = re.compile(
    r'UPROPERTY\s*\(([^)]*)\)\s*(?:[\w:<>,*\s]+?)\s+(\w+)\s*(?:=\s*([^;]+))?;',
    re.MULTILINE,
)
UCLASS_RE = re.compile(
    r'class\s+(?:\w+_API\s+)?(U\w+|A\w+|F\w+)\s*:\s*public\s+([\w:]+)',
    re.MULTILINE,
)


def classify_asset(rel_path: Path) -> str:
    stem = rel_path.stem
    parts_lower = [p.lower() for p in rel_path.parts]
    if rel_path.suffix.lower() == ".umap":
        return "level"
    if any(k in parts_lower for k in ("textures", "texture")) or stem.startswith(("T_", "Tex_")):
        return "texture"
    if any(k in parts_lower for k in ("materials", "material")) or stem.startswith(("M_", "MI_", "MF_", "MPC_")):
        return "material"
    if any(k in parts_lower for k in ("staticmeshes", "meshes")) or stem.startswith("SM_"):
        return "static_mesh"
    if any(k in parts_lower for k in ("skeletalmeshes", "metahuman")) or stem.startswith(("SK_", "SKM_")):
        return "skeletal_mesh"
    if any(k in parts_lower for k in ("animation", "animations", "retargeting")) or stem.startswith(("A_", "AM_", "AO_", "BS_", "ABP_", "Montage_")):
        return "animation"
    if any(k in parts_lower for k in ("audio", "sound", "sounds")) or stem.startswith(("S_", "SC_", "SW_", "MSS_")):
        return "audio"
    if any(k in parts_lower for k in ("input",)) or stem.startswith(("IA_", "IMC_")):
        return "input"
    if any(k in parts_lower for k in ("ai", "artificialintelligence")) or stem.startswith(("BT_", "BB_", "EQS_", "AIC_")):
        return "ai"
    if any(k in parts_lower for k in ("ui", "userinterface", "widgets")) or stem.startswith(("WBP_", "W_")):
        return "ui"
    if stem.startswith(("DT_", "DA_", "CT_", "Curve_")):
        return "data"
    if stem.startswith(("GA_", "GE_", "GC_")):
        return "ability_gas"
    if any(k in parts_lower for k in ("blueprints", "blueprint")) or stem.startswith(("BP_", "BPC_", "BPI_", "BFL_", "AC_", "GM_", "PC_", "PS_", "GS_")):
        return "blueprint"
    if any(k in parts_lower for k in ("fx", "vfx", "niagara")) or stem.startswith(("NS_", "NE_", "P_")):
        return "vfx"
    return "other"


def parse_uproject(project_dir: Path) -> dict[str, Any]:
    uprojects = sorted(project_dir.glob("*.uproject"))
    if not uprojects:
        raise FileNotFoundError(f"No .uproject found in {project_dir}")
    uproject_path = uprojects[0]
    data = json.loads(uproject_path.read_text(encoding="utf-8", errors="replace"))
    enabled_plugins = [
        p["Name"] for p in data.get("Plugins", []) if p.get("Enabled", False)
    ]
    return {
        "name": uproject_path.stem,
        "uproject_file": str(uproject_path),
        "engine_association": data.get("EngineAssociation", "unknown"),
        "enabled_plugins": enabled_plugins,
        "modules": [m.get("Name") for m in data.get("Modules", [])],
    }


def parse_configs(project_dir: Path) -> dict[str, Any]:
    config_dir = project_dir / "Config"
    tags: set[str] = set()
    actions: list[dict[str, str]] = []
    axes: list[dict[str, Any]] = []
    physics_settings: dict[str, str] = {}

    if not config_dir.is_dir():
        return {"gameplay_tags": [], "input_actions": [], "input_axes": [], "physics": {}}

    for ini in sorted(config_dir.glob("*.ini")):
        text = ini.read_text(encoding="utf-8", errors="replace")
        for m in TAG_RE.finditer(text):
            tags.add(m.group(1))
        for m in ACTION_MAPPING_RE.finditer(text):
            actions.append({"action": m.group(1), "key": m.group(2)})
        for m in AXIS_MAPPING_RE.finditer(text):
            axes.append({"axis": m.group(1), "key": m.group(2), "scale": float(m.group(3))})
        if ini.name == "DefaultEngine.ini":
            for line in text.splitlines():
                if any(k in line for k in ("DefaultGravityZ", "MaxSubsteps", "MaxSubstepDeltaTime", "bSubstepping")):
                    if "=" in line:
                        k, v = line.split("=", 1)
                        physics_settings[k.strip()] = v.strip()

    return {
        "gameplay_tags": sorted(tags),
        "input_actions": actions,
        "input_axes": axes,
        "physics": physics_settings,
    }


def parse_cpp_source(project_dir: Path) -> dict[str, Any]:
    source_dir = project_dir / "Source"
    if not source_dir.is_dir():
        return {"has_cpp": False, "file_count": 0, "classes": [], "feel_spec_knobs": []}

    classes: list[dict[str, str]] = []
    knobs: list[dict[str, Any]] = []
    file_count = 0

    for path in sorted(source_dir.rglob("*")):
        if path.suffix.lower() not in (".h", ".hpp", ".cpp"):
            continue
        file_count += 1
        text = path.read_text(encoding="utf-8", errors="replace")
        for m in UCLASS_RE.finditer(text):
            classes.append({
                "name": m.group(1),
                "base": m.group(2),
                "file": str(path.relative_to(project_dir)),
            })
        if path.suffix.lower() in (".h", ".hpp"):
            for m in UPROPERTY_RE.finditer(text):
                spec, prop_name, default_raw = m.group(1), m.group(2), (m.group(3) or "").strip()
                if "EditAnywhere" not in spec and "EditDefaultsOnly" not in spec:
                    continue
                val_match = re.match(r"^(-?\d+(?:\.\d+)?)f?$", default_raw)
                if val_match:
                    default_val = float(val_match.group(1))
                    knobs.append({
                        "key": prop_name,
                        "intent": f"Extracted from UE C++ {path.name}",
                        "unit": "ue_unit",
                        "min": min(0.0, default_val * 2.0) if default_val < 0 else 0.0,
                        "max": max(1.0, abs(default_val) * 3.0),
                        "default_value": default_val,
                    })

    return {
        "has_cpp": file_count > 0,
        "file_count": file_count,
        "classes": classes,
        "feel_spec_knobs": knobs,
    }


def scan_content(project_dir: Path) -> dict[str, Any]:
    content_dir = project_dir / "Content"
    if not content_dir.is_dir():
        return {"total_files": 0, "total_bytes": 0, "by_category": {}, "top_dirs": {}}

    cat_counts: Counter[str] = Counter()
    cat_bytes: Counter[int | str] = Counter()
    top_dir_bytes: Counter[str] = Counter()
    top_dir_files: Counter[str] = Counter()
    logic_assets: list[str] = []
    total_files = 0
    total_bytes = 0

    for path in content_dir.rglob("*"):
        if not path.is_file():
            continue
        size = path.stat().st_size
        rel = path.relative_to(content_dir)
        cat = classify_asset(rel)
        top = rel.parts[0] if rel.parts else "."
        total_files += 1
        total_bytes += size
        cat_counts[cat] += 1
        cat_bytes[cat] += size
        top_dir_bytes[top] += size
        top_dir_files[top] += 1
        if cat in ("blueprint", "ability_gas", "ai", "data", "input", "ui"):
            logic_assets.append(str(rel))

    by_category = {
        cat: {
            "count": cat_counts[cat],
            "megabytes": round(cat_bytes[cat] / (1024 * 1024), 2),
        }
        for cat in sorted(cat_counts.keys())
    }
    top_dirs = {
        d: {
            "count": top_dir_files[d],
            "megabytes": round(top_dir_bytes[d] / (1024 * 1024), 2),
        }
        for d in sorted(top_dir_bytes.keys())
    }
    tier0_bytes = sum(
        cat_bytes[c] for c in ("blueprint", "ability_gas", "ai", "data", "input", "ui", "level")
    )
    tier1_bytes = total_bytes - tier0_bytes

    return {
        "total_files": total_files,
        "total_megabytes": round(total_bytes / (1024 * 1024), 2),
        "dual_tier_estimate": {
            "tier0_logic_data_mb": round(tier0_bytes / (1024 * 1024), 2),
            "tier1_heavy_media_mb": round(tier1_bytes / (1024 * 1024), 2),
        },
        "by_category": by_category,
        "top_dirs": top_dirs,
        "logic_asset_sample": sorted(logic_assets)[:150],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline UE 4-5.9 extractor for Foreplay")
    parser.add_argument("project_dir", type=Path, help="Path to UE project directory containing .uproject")
    parser.add_argument("--out", "-o", type=Path, help="Optional JSON output path")
    parser.add_argument(
        "--export-t3d",
        type=Path,
        default=None,
        help="Optional directory to export T3D text via headless UnrealEditor-Cmd",
    )
    args = parser.parse_args()

    project_dir = args.project_dir.expanduser().resolve()
    uproject = parse_uproject(project_dir)
    configs = parse_configs(project_dir)
    cpp = parse_cpp_source(project_dir)
    content = scan_content(project_dir)

    report = {
        "schema": "foreplay.ue_extract/0.1",
        "project": uproject,
        "configs": configs,
        "cpp": cpp,
        "content": content,
    }

    if args.export_t3d is not None:
        eng = str(uproject["engine_association"])
        cmd_bin = Path(f"/Users/Shared/Epic Games/UE_{eng}/Engine/Binaries/Mac/UnrealEditor-Cmd")
        if cmd_bin.exists():
            args.export_t3d.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    str(cmd_bin),
                    uproject["uproject_file"],
                    "-run=ExportText",
                    f"-out={args.export_t3d}",
                    "-unattended",
                    "-nop4",
                    "-nosplash",
                ],
                check=False,
            )
            report["t3d_export_dir"] = str(args.export_t3d)
        else:
            report["t3d_export_warning"] = f"UnrealEditor-Cmd not found at {cmd_bin}"

    rendered = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote UE extraction manifest to {args.out}")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
