#!/usr/bin/env python3
"""Check 1,000 Temple locomotion ticks on Apple Silicon and emulated x86-64."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import elftools
import unicorn as uc
from elftools.elf.elffile import ELFFile
from unicorn.x86_const import (
    UC_X86_REG_RDI, UC_X86_REG_RIP, UC_X86_REG_RSI, UC_X86_REG_RSP,
)

HERE = Path(__file__).resolve().parent
KERNEL = HERE.parents[1] / "crates/foreplay-verifier/examples/temple/walk.rs"
NATIVE = "aarch64-apple-darwin"
EMULATED = "x86_64-unknown-linux-gnu"
TICKS, WIDTH = 1000, 8
INPUT_BYTES = 2048 * 4
OUTPUT_BYTES = TICKS * WIDTH * 4


def sha(data):
    return hashlib.sha256(data).hexdigest()


def exact(path, size):
    if path.stat().st_size != size:
        raise ValueError(f"{path.name} must be exactly {size} bytes")
    data = path.read_bytes()
    if len(data) != size:
        raise ValueError(f"{path.name} changed while reading")
    return data


def emulate(binary, inputs):
    """Map only the static ELF load segments, then call replay_entry with no OS."""
    cpu = uc.Uc(uc.UC_ARCH_X86, uc.UC_MODE_64)
    page = 4096
    with binary.open("rb") as stream:
        elf = ELFFile(stream)
        if elf["e_machine"] != "EM_X86_64" or elf["e_type"] != "ET_EXEC":
            raise ValueError("Expected an x86-64 static executable")
        entry = elf["e_entry"]
        for seg in elf.iter_segments():
            if seg["p_type"] in ("PT_INTERP", "PT_DYNAMIC"):
                raise ValueError("Dynamic loading is unsupported")
            if seg["p_type"] != "PT_LOAD" or not seg["p_memsz"]:
                continue
            addr = seg["p_vaddr"]
            base = addr & -page
            size = (addr + seg["p_memsz"] - base + page - 1) & -page
            flags = seg["p_flags"]
            perms = uc.UC_PROT_READ
            if flags & 1:
                perms |= uc.UC_PROT_EXEC
            if flags & 2:
                perms |= uc.UC_PROT_WRITE
            cpu.mem_map(base, size, perms)
            cpu.mem_write(addr, seg.data())

    source, dest, stop = 0x10000000, 0x20000000, 0x30000000
    stack, stack_size = 0x40000000, 2 * 1024 * 1024
    rw = uc.UC_PROT_READ | uc.UC_PROT_WRITE
    cpu.mem_map(source, INPUT_BYTES, uc.UC_PROT_READ)
    cpu.mem_write(source, inputs)
    cpu.mem_map(dest, (OUTPUT_BYTES + page - 1) & -page, rw)
    cpu.mem_map(stack, stack_size, rw)
    cpu.mem_map(stop, page, uc.UC_PROT_EXEC)
    # At SysV function entry the stack holds the return address and RSP % 16 == 8.
    sp = stack + stack_size - 8
    cpu.mem_write(sp, struct.pack("<Q", stop))
    cpu.reg_write(UC_X86_REG_RSP, sp)
    cpu.reg_write(UC_X86_REG_RDI, source)
    cpu.reg_write(UC_X86_REG_RSI, dest)
    cpu.emu_start(entry, stop, timeout=15_000_000, count=200_000_000)
    if cpu.reg_read(UC_X86_REG_RIP) != stop or cpu.reg_read(UC_X86_REG_RSP) != sp + 8:
        raise RuntimeError("Emulated replay did not return within its execution budget")
    return bytes(cpu.mem_read(dest, OUTPUT_BYTES))


def compare(actual, expected):
    if len(actual) != OUTPUT_BYTES or len(expected) != OUTPUT_BYTES:
        raise ValueError(f"Replay needs {OUTPUT_BYTES} bytes per output")
    first = None
    differences = 0
    for i, (a, b) in enumerate(zip(struct.iter_unpack("<i", actual), struct.iter_unpack("<i", expected))):
        if a != b:
            differences += 1
            if first is None:
                tick, field = divmod(i, WIDTH)
                first = {"tick_index": tick, "field_index": field, "actual": a[0], "expected": b[0]}
    return {"passed": differences == 0, "mismatched_fields": differences, "first_mismatch": first}


def replay(bundle, kernel=KERNEL):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("This harness requires native Apple Silicon execution")
    inputs = exact(bundle / "walk.bin", INPUT_BYTES)
    expected = exact(bundle / "walk.expected", OUTPUT_BYTES)
    source = kernel.read_bytes()
    driver = (HERE / "driver.rs").read_bytes()
    rustc = subprocess.check_output(["rustc", "-vV"], text=True).strip()
    lld = subprocess.check_output(["ld.lld", "--version"], text=True).strip()
    common = ["rustc", "--edition=2024", "-O", "-C", "panic=abort"]
    arm_cmd = common + ["--target", NATIVE, "driver.rs", "-o", "arm"]
    x86_cmd = common + [
        "--target", EMULATED, "-C", "linker=ld.lld", "-C", "linker-flavor=ld.lld",
        "-C", "relocation-model=static", "-C", "link-arg=-ereplay_entry", "driver.rs", "-o", "x86.elf",
    ]
    with tempfile.TemporaryDirectory(prefix="temple-replay-") as tmp:
        work = Path(tmp)
        # Both compilers see the same immutable source snapshot. The bundle supplies data only.
        (work / "walk.rs").write_bytes(source)
        (work / "driver.rs").write_bytes(driver)
        for cmd in (arm_cmd, x86_cmd):
            subprocess.run(cmd, cwd=work, check=True, timeout=120)
        arm = subprocess.check_output([str(work / "arm")], cwd=work, input=inputs, timeout=15)
        x86 = emulate(work / "x86.elf", inputs)
        runs = {}
        for target, mode, cmd, exe, result in (
            (NATIVE, "native", arm_cmd, "arm", arm),
            (EMULATED, "unicorn-x86_64", x86_cmd, "x86.elf", x86),
        ):
            runs[target] = {
                "execution": mode, "compile": cmd,
                "binary_sha256": sha((work / exe).read_bytes()),
                "output_sha256": sha(result), "vs_expected": compare(result, expected),
            }

    return {
        "schema": "foreplay.temple_walk_cpu/1", "ticks": TICKS, "fields_per_tick": WIDTH,
        "format": "little-endian i32", "compared_fields_per_run": TICKS * WIDTH,
        "tools": {"rustc": rustc, "ld.lld": lld, "python": platform.python_version(),
                  "unicorn": uc.__version__, "pyelftools": elftools.__version__},
        "kernel_sha256": sha(source), "driver_sha256": sha(driver),
        "input_sha256": sha(inputs), "expected_sha256": sha(expected),
        "runs": runs, "x86_64_vs_arm64": compare(x86, arm),
        "passed": arm == expected == x86,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Directory containing walk.bin and walk.expected")
    args = parser.parse_args()
    output = args.bundle / "walk-cpu.json"
    try:
        report = replay(args.bundle)
        # Never follow a preexisting report symlink or destroy earlier evidence.
        with output.open("x", encoding="utf-8") as stream:
            print(json.dumps(report, sort_keys=True, indent=2), file=stream)
        print(f"native arm64 + Unicorn x86_64, {TICKS * WIDTH} fields each, "
              f"passed={report['passed']}, expected SHA-256={report['expected_sha256']}")
        return 0 if report["passed"] else 1
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError, uc.UcError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
