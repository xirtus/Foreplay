#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Read-only preflight for a separate run of the original Hyper project."""

import argparse
import json
from pathlib import Path
import platform
import sys


def has_module(entry, folder: Path) -> bool:
    if not isinstance(entry, str) or not entry:
        return False
    name = Path(entry)
    return name.parts == (entry,) and (folder / name).is_file()


def inspect(project: Path, engine: Path, target: str) -> dict:
    descriptor = json.loads(project.read_bytes())
    association = str(descriptor["EngineAssociation"])
    engine_version_file = engine / "Engine/Build/Build.version"
    version = None
    if engine_version_file.is_file():
        build = json.loads(engine_version_file.read_bytes())
        version = f"{build['MajorVersion']}.{build['MinorVersion']}"
    entry = {
        "Mac": "Mac/UnrealEditor.app/Contents/MacOS/UnrealEditor",
        "Win64": "Win64/UnrealEditor.exe",
        "Linux": "Linux/UnrealEditor",
    }[target]
    binaries = engine / "Engine/Binaries"
    editor_present = (binaries / entry).is_file()
    editor_manifest = binaries / target / "UnrealEditor.modules"
    editor_build = (
        json.loads(editor_manifest.read_bytes()).get("BuildId")
        if editor_manifest.is_file()
        else None
    )
    enabled = {p["Name"] for p in descriptor.get("Plugins", []) if p.get("Enabled")}
    local = {}
    for path in sorted((project.parent / "Plugins").glob("*/*.uplugin")):
        if path.stem not in enabled:
            continue
        plugin = json.loads(path.read_bytes())
        denied = []
        for module in plugin.get("Modules", []):
            if target in module.get("PlatformDenyList", []) or (
                module.get("PlatformAllowList")
                and target not in module["PlatformAllowList"]
            ):
                denied.append(module["Name"])
        plugin_binaries = path.parent / "Binaries" / target
        manifest = plugin_binaries / "UnrealEditor.modules"
        data = json.loads(manifest.read_bytes()) if manifest.is_file() else {}
        declared = {module["Name"] for module in plugin.get("Modules", [])}
        local[path.stem] = {
            "disallowed_modules": denied,
            "has_target_binaries": plugin_binaries.is_dir(),
            "build_id": data.get("BuildId"),
            "missing_modules": [
                name
                for name in sorted(declared - set(denied))
                if not has_module(data.get("Modules", {}).get(name), plugin_binaries)
            ],
        }
    issues = []
    if version != association:
        issues.append(
            f"Project requires engine {association}; found {version or 'no version record'}"
        )
    if not editor_present:
        issues.append(f"Missing {target} editor executable")
    elif not editor_build:
        issues.append("Missing editor build ID")
    for name, info in local.items():
        if info["disallowed_modules"]:
            issues.append(f"{name} has modules disabled on {target}")
        elif not info["has_target_binaries"]:
            issues.append(f"{name} has no supplied {target} binary directory")
        elif info["missing_modules"]:
            missing = ", ".join(info["missing_modules"])
            issues.append(f"{name} has no matching editor library for {missing}")
        elif editor_build and info["build_id"] != editor_build:
            issues.append(
                f"{name} build ID {info['build_id']} differs from editor ID {editor_build}"
            )
    return {
        "project": project.name,
        "target": target,
        "required_engine": association,
        "observed_engine": version,
        "editor_present": editor_present,
        "editor_build_id": editor_build,
        "project_plugins": local,
        "blockers": issues,
        "preflight_passed": not issues,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", required=True, type=Path)
    p.add_argument("--engine", required=True, type=Path)
    p.add_argument(
        "--target",
        choices=("Mac", "Win64", "Linux"),
        default={"Darwin": "Mac", "Windows": "Win64", "Linux": "Linux"}.get(
            platform.system()
        ),
    )
    args = p.parse_args()
    try:
        result = inspect(args.project, args.engine, args.target)
    except (OSError, ValueError, KeyError) as e:
        print(f"Could not inspect source project: {e}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result["preflight_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
