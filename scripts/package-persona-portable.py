#!/usr/bin/env python3
"""Build or verify a local Persona Studio portable preview for Linux or Windows."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import platform
import runpy
import shutil
import stat
import struct
import subprocess
import tarfile
import tempfile
import zipfile


ARCHIVE_ROOT = "Persona Studio"
MANIFEST = "Preview.json"
STARTER = "Resources/PersonaStarter/Starter.glb"
LICENSE = "Resources/PersonaStarter/LICENSE.txt"
NOTICE = "Resources/PersonaStarter/NOTICE.txt"
STARTER_SHA256 = "e20b0c2301121889e4773b84468a8ecc8b8d718636a78e0e65c6295c1aab8708"
LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
MAX_MEMBER_BYTES = 1024 * 1024 * 1024
MHR_NOTICE = """Momentum Human Rig v1.2.2
Copyright Meta Platforms, Inc. and affiliates.
https://github.com/facebookresearch/MHR/releases/tag/v1.2.2

Persona Starter converts MHR LOD 1 to a self-contained glTF 2.0 binary,
reorients coordinates, preserves character controls as morph targets and adds
a project-authored forearm demonstration clip. See LICENSE.txt.
"""


def executable_name(system):
    return "Persona-Studio.exe" if system == "windows" else "Persona-Studio"


def native_target(binary):
    with binary.open("rb") as file:
        header = file.read(64)
        if len(header) == 64 and header.startswith(b"\x7fELF\x02\x01\x01") and header[7] in (0, 3):
            kind, machine, version, entry = struct.unpack_from("<HHIQ", header, 16)
            arch = {62: "x86_64", 183: "aarch64"}.get(machine)
            if kind in (2, 3) and version == 1 and entry and arch:
                return "linux", arch
        if len(header) == 64 and header.startswith(b"MZ"):
            offset, = struct.unpack_from("<I", header, 60)
            file.seek(offset)
            header = file.read(26)
            if len(header) == 26 and header.startswith(b"PE\x00\x00"):
                machine, = struct.unpack_from("<H", header, 4)
                size, flags, magic = struct.unpack_from("<HHH", header, 20)
                arch = {0x8664: "x86_64", 0xAA64: "aarch64"}.get(machine)
                if size >= 112 and flags & 0x0002 and not flags & 0x2000 and magic == 0x20B and arch:
                    return "windows", arch
    raise ValueError("Supply a Linux ELF or Windows PE executable for x86_64 or aarch64.")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_starter(starter, license_file):
    if digest(starter) != STARTER_SHA256 or digest(license_file) != LICENSE_SHA256:
        raise ValueError("The preview requires the pinned MHR Full Body Starter.glb and its original LICENSE-MHR.txt.")


def archive_kind(path):
    if path.name.endswith(".tar.gz"):
        return "linux"
    if path.suffix.lower() == ".zip":
        return "windows"
    raise ValueError("Use a .tar.gz for Linux or a .zip for Windows.")


def expected_files(system):
    return (executable_name(system), STARTER, LICENSE, NOTICE, "README.txt", MANIFEST)


def build(args):
    system = archive_kind(args.archive)
    if native_target(args.editor) != (system, args.arch):
        raise ValueError("The editor binary does not match the archive platform and --arch.")
    check_starter(args.starter, args.starter_license)
    with tempfile.TemporaryDirectory(prefix="persona-portable-", dir=args.archive.absolute().parent) as temp:
        folder = Path(temp) / ARCHIVE_ROOT
        (folder / STARTER).parent.mkdir(parents=True)
        binary = executable_name(system)
        shutil.copyfile(args.editor, folder / binary)
        (folder / binary).chmod(0o755)
        shutil.copyfile(args.starter, folder / STARTER)
        shutil.copyfile(args.starter_license, folder / LICENSE)
        check_starter(folder / STARTER, folder / LICENSE)
        (folder / NOTICE).write_text(MHR_NOTICE, encoding="utf-8")
        (folder / "README.txt").write_text(
            f"Persona Studio local preview for {system} {args.arch}\n\n"
            f"Extract the entire folder and open {binary}. Keep Resources beside it.\n"
            "The workspace opens with the embedded MHR character.\n"
            f"Run {binary} --persona-mcp 17471 to connect a local MCP client.\n",
            encoding="utf-8",
        )
        members = expected_files(system)
        payload = {
            "platform": system, "arch": args.arch,
            "sha256": {name: digest(folder / name) for name in members if name != MANIFEST},
        }
        (folder / MANIFEST).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        staged = Path(temp) / args.archive.name
        if system == "windows":
            with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for name in members:
                    archive.write(folder / name, f"{ARCHIVE_ROOT}/{name}")
        else:
            with tarfile.open(staged, "w:gz") as archive:
                for name in members:
                    archive.add(folder / name, f"{ARCHIVE_ROOT}/{name}")
        with staged.open("rb") as source, args.archive.open("xb") as destination:
            try:
                shutil.copyfileobj(source, destination)
            except OSError:
                destination.close()
                args.archive.unlink()
                raise
    print(args.archive.absolute())


@contextmanager
def open_archive(path, system):
    if system == "windows":
        with zipfile.ZipFile(path) as archive:
            yield ((item.filename, item.file_size, item.external_attr >> 16,
                    stat.S_ISREG(item.external_attr >> 16), item)
                   for item in archive.infolist()), archive.open
    else:
        with tarfile.open(path, "r:gz") as archive:
            yield ((item.name, item.size, item.mode, item.isfile(), item)
                   for item in archive), archive.extractfile


def install_copy(path, system, folder):
    expected = {f"{ARCHIVE_ROOT}/{name}": name for name in expected_files(system)}
    binary = f"{ARCHIVE_ROOT}/{executable_name(system)}"
    seen = set()
    with open_archive(path, system) as (items, open_item):
        for key, size, mode, regular, info in items:
            if key not in expected or key in seen or not regular or not 0 < size <= MAX_MEMBER_BYTES:
                raise ValueError(f"Unexpected archive entry {key!r}.")
            if key == binary and system == "linux" and mode & 0o111 == 0:
                raise ValueError("The Linux archive does not make Persona-Studio executable.")
            seen.add(key)
            destination = folder / expected[key]
            destination.parent.mkdir(parents=True, exist_ok=True)
            with open_item(info) as source, destination.open("xb") as output:
                shutil.copyfileobj(source, output)
            if key == binary:
                destination.chmod(0o755)
    if seen != set(expected):
        raise ValueError("The portable package is missing required files.")


def verify(args):
    system = archive_kind(args.archive)
    with tempfile.TemporaryDirectory(prefix="persona-portable-install-") as temp:
        folder = Path(temp) / "Moved Persona Studio"
        install_copy(args.archive, system, folder)
        binary = folder / executable_name(system)
        launch = args.boot_installed or args.edit_installed or args.roundtrip_installed or args.take_installed
        if launch:
            host_arch = platform.machine().lower()
            host_arch = {"amd64": "x86_64", "arm64": "aarch64"}.get(host_arch, host_arch)
            if native_target(binary) != (platform.system().lower(), host_arch):
                raise ValueError("Installed startup verification requires the native OS and architecture of this package.")
            if args.player is not None and native_target(args.player) != (system, host_arch):
                raise ValueError("The Player must match the preview's native OS and architecture.")
        check_starter(folder / STARTER, folder / LICENSE)
        if (folder / NOTICE).read_text(encoding="utf-8") != MHR_NOTICE:
            raise ValueError("The packaged MHR attribution or modification notice changed.")
        target, arch = native_target(binary)
        payload = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
        hashes = {name: digest(folder / name) for name in expected_files(system) if name != MANIFEST}
        if target != system or payload != {"platform": system, "arch": arch, "sha256": hashes}:
            raise ValueError("The installed payload does not match the preview manifest.")
        receipt = {"platform": system, "arch": arch, "relocated_copy": True,
                   "starter_sha256": STARTER_SHA256, "installed_startup": None}
        if launch:
            smoke = runpy.run_path(str(Path(__file__).with_name("verify-persona-preview.py")))
            if not smoke["run"](binary, "--version").startswith("Persona Studio v"):
                raise ValueError("The supplied executable does not recognize the Persona Studio launcher.")
            bridge = smoke["verify_mcp"](binary, 17471, False)
            receipt["mcp_tools"] = bridge[0]
            receipt["installed_startup"] = smoke["verify_installed_startup"](
                binary, {}, args.edit_installed, startup_args=(),
                roundtrip_starter=folder / STARTER if args.roundtrip_installed else None,
                take_starter=folder / STARTER if args.take_installed else None,
                player=args.player.resolve() if args.player is not None else None,
            )
    print(json.dumps(receipt, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    package = commands.add_parser("build", help="Package a previously built, target-native editor.")
    package.add_argument("editor", type=Path)
    package.add_argument("archive", type=Path)
    package.add_argument("--arch", required=True, choices=("x86_64", "aarch64"))
    package.add_argument("--starter", type=Path, required=True)
    package.add_argument("--starter-license", type=Path, required=True)
    check = commands.add_parser("verify", help="Verify the archived bytes and optionally boot locally.")
    check.add_argument("archive", type=Path)
    check.add_argument("--boot-installed", action="store_true")
    check.add_argument("--edit-installed", action="store_true")
    scenarios = check.add_mutually_exclusive_group()
    scenarios.add_argument("--roundtrip-installed", action="store_true",
                           help="Edit the installed starter, export and move the scene, then reopen and recover the asset.")
    scenarios.add_argument("--take-installed", action="store_true",
                           help="Record one OSC-driven frame on the packaged starter and reopen the moved take scene.")
    check.add_argument("--player", type=Path, help="Run the moved scene with a target-native Foreplay Player.")
    args = parser.parse_args()
    if args.command == "verify" and args.player is not None and not (args.roundtrip_installed or args.take_installed):
        check.error("--player requires --roundtrip-installed or --take-installed")
    try:
        (build if args.command == "build" else verify)(args)
    except (OSError, ValueError, TypeError, tarfile.TarError, zipfile.BadZipFile, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Persona portable preview failed: {error}\n")


if __name__ == "__main__":
    main()
