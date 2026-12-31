#!/usr/bin/env python3
"""Check that the agent field guide still matches this checkout.

Run from any directory:
    python3 scripts/verify_ai_harness.py
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "ai"

REQUIRED_DOCS = [
    "README.md",
    "CHARACTERS.md",
    "LOCOMOTION.md",
    "WATER_NEPTUNE.md",
    "WATERFALLS.md",
    "COMBAT_SISKO.md",
    "OXIDE.md",
    "DRIVING.md",
    "GAUSSIAN_CAUSAL_FIELD.md",
    "SNOW_WEATHER.md",
    "FERNBANK_RAINLINE.md",
]

# Multiple consumers can pin different releases. Check every locked copy.
PINS = {
    ("neptune", "0.3.0"): "#0d57c00959f6259fcd6a71a59f65233d08a516ee",
    ("neptune", "0.4.0"): "#3fa867bb203f1cdae2bf841da6ea8ba9fe8938e2",
    ("sisko-core", "0.1.0"): "#8a31ead46aae55685357b1c3754d027ca76272cf",
    ("oxide-mst", "0.1.0"): "#d2a367d8fb910e78f68eb4c4631d47ad7859f365",
    ("causeway", "0.1.0"): "#c80c625058bd0dc9a9bfb993293d008b5255885e",
}


def main() -> int:
    errors: list[str] = []
    for name in REQUIRED_DOCS:
        path = DOCS / name
        if not path.is_file() or path.stat().st_size < 200:
            errors.append(f"missing or too short: {path.relative_to(ROOT)}")

    try:
        lock = tomllib.loads((ROOT / "Cargo.lock").read_text())
        packages = lock["package"]
    except Exception as exc:  # noqa: BLE001 - report a useful failure
        print(f"AI harness check failed: cannot read Cargo.lock: {exc}")
        return 1

    tracked = {name for name, _ in PINS}
    missing = set(PINS)
    for pkg in packages:
        name, version = pkg["name"], pkg["version"]
        if name == "kotor-drive":
            errors.append("Kotor is now in Cargo.lock. Update DRIVING and this check.")
        if name not in tracked:
            continue
        key = (name, version)
        if key not in missing:
            errors.append(f"unexpected {name} {version} in Cargo.lock")
            continue
        missing.remove(key)
        if not pkg.get("source", "").endswith(PINS[key]):
            errors.append(f"{name} {version} lock source does not end in {PINS[key]}")
    for name, version in sorted(missing):
        errors.append(f"{name} {version} is missing from Cargo.lock")

    player = tomllib.loads(
        (ROOT / "crates" / "foreplay-player" / "Cargo.toml").read_text()
    )["dependencies"]
    neptune = player.get("neptune", {})
    if neptune.get("tag") != "v0.3.0":
        errors.append("foreplay-player no longer declares Neptune tag v0.3.0")
    if neptune.get("default-features") is not False or neptune.get("features") != ["vapor"]:
        errors.append("foreplay-player Neptune feature pin changed; update WATER_NEPTUNE.md")
    if player.get("oxide-mst", {}).get("tag") != "v0.1.0":
        errors.append("foreplay-player Oxide pin changed; update OXIDE.md")

    terrain = tomllib.loads(
        (ROOT / "crates" / "foreplay-terrain" / "Cargo.toml").read_text()
    )["dependencies"]
    if terrain.get("causeway", {}).get("rev") != (
        "c80c625058bd0dc9a9bfb993293d008b5255885e"
    ):
        errors.append("Causeway pin changed; update DRIVING.md")

    agents = (ROOT / "AGENTS.md").read_text()
    if "docs/ai/README.md" not in agents:
        errors.append("AGENTS.md does not point at docs/ai/README.md")

    starter = (
        ROOT / "crates" / "foreplay-physics" / "examples" / "agent_starter.rs"
    )
    if not starter.is_file():
        errors.append("headless agent starter example is missing")
    else:
        starter_text = starter.read_text()
        for needle in ("Avatar", "WorldQuery", "WorldField", "SnowpackField", "SIM_DT"):
            if needle not in starter_text:
                errors.append(f"agent starter no longer mentions {needle}")

    guide = DOCS / "CHARACTERS.md"
    if guide.is_file():
        text = guide.read_text()
        if "Meshy" not in text or "Persona" not in text:
            errors.append("character guide must cover both Persona and Meshy")

    # Validate relative Markdown links inside docs/ai. External URLs and pure
    # anchors are not filesystem references.
    link_re = re.compile(r"\]\(([^)]+)\)")
    for md in sorted(DOCS.glob("*.md")):
        text = md.read_text()
        for raw in link_re.findall(text):
            link = raw.strip().strip("<>").split("#", 1)[0]
            if not link or link.startswith(("http://", "https://", "mailto:")):
                continue
            target = (md.parent / link).resolve()
            if not target.exists():
                errors.append(
                    f"broken link in {md.relative_to(ROOT)}: {raw} -> {target}"
                )

    if errors:
        print("AI harness check FAILED:")
        for error in errors:
            print(f"  - {error}")
        return 1

    print(
        "AI harness OK: "
        f"{len(REQUIRED_DOCS)} guides, {len(PINS)} locked releases, "
        "AGENTS entry point, starter example and relative links."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
