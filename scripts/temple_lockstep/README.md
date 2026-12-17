# Temple CPU replay

Run on an Apple Silicon Mac with native Rust, the `x86_64-unknown-linux-gnu` Rust target and LLVM `ld.lld` already available. From the repository root, point `bundle` at a Temple export with `walk.bin` and `walk.expected`.

```sh
work=$(mktemp -d)
uv venv "$work/venv" --python 3.13
uv pip install --python "$work/venv/bin/python" --only-binary :all: unicorn==2.1.4 pyelftools==0.33
"$work/venv/bin/python" scripts/temple_lockstep/check.py "$bundle"
```

The harness compiles one snapshot of [walk.rs](../../crates/foreplay-verifier/examples/temple/walk.rs) with the [Rust driver](driver.rs) twice. The ARM64 binary runs natively. Unicorn runs the x86-64 instructions of a freestanding ELF in memory with no guest operating system. The bundle supplies data only.

The input is 2,048 little-endian signed 32-bit integers. Each execution returns 1,000 ticks of eight signed 32-bit integers, in order X, Y, Z, stride, wood steps, stone steps, wall stops and unsupported moves. Each 32,000-byte trace is compared to the expected trace and to its counterpart. A successful run covers the fixed-point locomotion kernel only. Physical x86 hardware, GPU execution, the full player and timing performance require separate evidence.

The command writes a new `walk-cpu.json` with tool versions, compiler commands, hashes and the zero-based first mismatch if present. Exit 0 means all fields agree. Exit 1 records a mismatch. Exit 2 indicates invalid input or an execution or output error. Use a fresh export directory to preserve earlier reports.
