#!/usr/bin/env python3
"""Create a local macOS Persona sandbox preview from a built Foreplay editor."""

import argparse
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import tempfile


def port(value):
    number = int(value)
    if not 1 <= number <= 65535:
        raise argparse.ArgumentTypeError("Use a port between 1 and 65535.")
    return number


def build_disk_image(bundle, destination):
    with tempfile.TemporaryDirectory(prefix="persona-dmg-", dir=destination.parent) as directory:
        work = Path(directory)
        payload = work / "payload"
        payload.mkdir()
        subprocess.run(["ditto", str(bundle), str(payload / bundle.name)], check=True)
        (payload / "Applications").symlink_to("/Applications")
        image = work / destination.name
        subprocess.run([
            "hdiutil", "create", "-volname", bundle.stem, "-srcfolder", str(payload),
            "-format", "UDZO", str(image),
        ], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["hdiutil", "verify", str(image)], check=True, stdout=subprocess.DEVNULL)
        with destination.open("xb") as output:
            try:
                with image.open("rb") as source:
                    shutil.copyfileobj(source, output)
            except OSError:
                output.close()
                destination.unlink()
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("editor", type=Path)
    parser.add_argument("app", type=Path)
    parser.add_argument("--starter", type=Path)
    parser.add_argument("--embed-starter", action="store_true")
    parser.add_argument("--starter-license", type=Path)
    parser.add_argument("--allow-uncleared-starter", action="store_true",
                        help="Local research only: skip the release-asset allowlist check when embedding a starter.")
    parser.add_argument("--studio", action="store_true", help="Open a dedicated Persona Studio workspace.")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--sculpt-tool", type=Path)
    parser.add_argument("--disk-image", type=Path, help="Create a local read-only .dmg installer.")
    parser.add_argument("--bundle-id", default="dev.sexos.foreplay.persona.preview")
    parser.add_argument("--osc-port", type=port, default=17470)
    parser.add_argument("--mcp-port", type=port, default=17471)
    args = parser.parse_args()
    editor = args.editor.resolve(strict=True)
    if not editor.is_file():
        parser.error("The editor must be a built Foreplay binary.")
    if args.app.suffix != ".app" or args.app.exists() or args.app.is_symlink():
        parser.error("Choose a new .app bundle path.")
    if args.disk_image and (args.disk_image.suffix != ".dmg" or
                            args.disk_image.exists() or args.disk_image.is_symlink()):
        parser.error("Choose a new .dmg disk image path.")
    environment = {
        "FOREPLAY_PERSONA_LIVE": "1",
        "FOREPLAY_PERSONA_OSC_PORT": str(args.osc_port),
        "FOREPLAY_PERSONA_MCP_PORT": str(args.mcp_port),
    }
    if args.studio:
        environment["FOREPLAY_PERSONA_STUDIO_ID"] = args.bundle_id
    if args.starter:
        starter = args.starter.resolve(strict=True)
        if not starter.is_file() or starter.suffix.lower() != ".glb":
            parser.error("The starter must be a character GLB.")
        if not args.embed_starter:
            environment["FOREPLAY_PERSONA_CHARACTER"] = str(starter)
    if args.embed_starter and (not args.starter or not args.starter_license):
        parser.error("Embedding the starter requires a GLB and its license file.")
    if args.starter_license and not args.embed_starter:
        parser.error("Use --starter-license with --embed-starter.")
    if args.allow_uncleared_starter and not args.embed_starter:
        parser.error("--allow-uncleared-starter is only meaningful with --embed-starter.")
    if args.library:
        library = args.library.resolve(strict=True)
        if not library.is_dir():
            parser.error("The character library must be a folder.")
        environment["FOREPLAY_PERSONA_LIBRARY"] = str(library)
        print("warning: --library bakes an absolute local library path into Info.plist; "
              "this is a local preview, not a cleared distribution.", file=sys.stderr)
    destination = args.app.absolute()
    with tempfile.TemporaryDirectory(prefix="persona-preview-", dir=destination.parent) as directory:
        staging = Path(directory) / destination.name
        contents = staging / "Contents"
        binaries = contents / "MacOS"
        binaries.mkdir(parents=True)
        shutil.copy2(editor, binaries / "ForeplaySandbox")
        if args.embed_starter:
            resources = contents / "Resources" / "PersonaStarter"
            resources.mkdir(parents=True)
            shutil.copy2(starter, resources / "Starter.glb")
            shutil.copy2(args.starter_license.resolve(strict=True), resources / "LICENSE.txt")
            if not args.allow_uncleared_starter:
                verifier = Path(__file__).with_name("verify_super_persona_release_clearance.py")
                gate = subprocess.run(
                    [sys.executable, "-B", str(verifier), "--bundle-only", "--bundle", str(staging)],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                )
                if gate.returncode != 0:
                    print(gate.stdout, file=sys.stderr, end="")
                    parser.error(
                        "the embedded starter did not pass the release-asset allowlist; "
                        "use --allow-uncleared-starter only for a local non-release preview."
                    )
        if args.sculpt_tool:
            shutil.copy2(args.sculpt_tool.resolve(strict=True), binaries / "persona-sculpt")
        with (contents / "Info.plist").open("wb") as file:
            plistlib.dump({
                "CFBundleDisplayName": destination.stem,
                "CFBundleName": destination.stem,
                "CFBundleIdentifier": args.bundle_id,
                "CFBundleExecutable": "ForeplaySandbox",
                "CFBundlePackageType": "APPL",
                "CFBundleShortVersionString": "0.1.0",
                "CFBundleVersion": "1",
                "NSHighResolutionCapable": True,
                "LSEnvironment": environment,
            }, file)
        subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(staging)], check=True)
        subprocess.run(["codesign", "--verify", "--deep", "--strict", str(staging)], check=True)
        staging.rename(destination)
    print(destination)
    if args.disk_image:
        image_path = args.disk_image.absolute()
        build_disk_image(destination, image_path)
        print(image_path)


if __name__ == "__main__":
    main()
