#!/usr/bin/env python3
"""Headless Google Colab cargo/build/test/bench/training farm CLI.

Zero-dependency Python 3 wrapper around `/Users/xmacbookm5/.local/bin/colab`
(`google-colab-cli`). Never uses `colab-mcp` browser tabs or
`google.colab.files.download()`.

Subcommands:
  probe     Measure Colab hardware specs, optional rustup bootstrap, and CU/hr.
  run       Package/clone a repo, run a shell command on Colab, pull artifacts
            with SHA-256 verification, and stop the VM in `finally:` unless
            `--keep` is passed.
  status    Show Colab compute-unit usage and active sessions.
  stop-all  Stop all active Colab sessions and verify `Active assignments: 0`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

DEFAULT_COLAB_BIN = "/Users/xmacbookm5/.local/bin/colab"
SUPPORTED_TIERS = ("cpu", "t4", "l4", "a100")
GPU_TIERS = {
    "t4": "T4",
    "l4": "L4",
    "a100": "A100",
}
SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
TOOLCHAIN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
RESULT_MARKER = "__COLAB_CARGO_RESULT__:"
REMOTE_WORK_ROOT = "/content/work"
REMOTE_META_ROOT = "/content/.colab_cargo"
REMOTE_CARGO_HOME = "/content/.cargo"
REMOTE_RUSTUP_HOME = "/content/.rustup"
REMOTE_CARGO_TARGET = "/content/cargo-target"

SECRET_ENV_NAMES = (
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "GIT_TOKEN",
    "COLAB_GIT_TOKEN",
    "HF_TOKEN",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "AWS_SECRET_ACCESS_KEY",
)

_TOKEN_PATTERNS = (
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{10,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{10,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"(?i)(authorization:\s*(?:bearer|token|basic)\s+)[^\s\"']+"),
    re.compile(
        r"(?i)(\b(?:GITHUB_TOKEN|GH_TOKEN|GIT_TOKEN|COLAB_GIT_TOKEN|HF_TOKEN|"
        r"OPENAI_API_KEY|ANTHROPIC_API_KEY|AWS_SECRET_ACCESS_KEY)\s*=\s*)[^\s\"'&;]+"
    ),
    re.compile(r"(https?://)([^/@\s]+@)"),
)


class ColabCargoError(RuntimeError):
    """Base error raised by colab_cargo operations."""


class Sha256MismatchError(ColabCargoError):
    """Raised when an uploaded or downloaded artifact fails SHA-256 verification."""


@dataclass
class UsageInfo:
    balance: Optional[float] = None
    rate_per_hr: Optional[float] = None
    active_assignments: Optional[int] = None
    raw: str = ""

    def to_dict(self) -> dict:
        return {
            "balance": self.balance,
            "rate_per_hr": self.rate_per_hr,
            "active_assignments": self.active_assignments,
        }


@dataclass
class PullSpec:
    remote_path: str
    local_path: str


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


RunnerFn = Callable[..., CommandResult]


@dataclass
class Redactor:
    extra_secrets: list[str] = field(default_factory=list)

    def add(self, value: Optional[str]) -> None:
        if value and len(value) >= 8 and value not in self.extra_secrets:
            self.extra_secrets.append(value)

    def add_from_env(self, env: dict[str, str] | os._Environ[str]) -> None:
        for name in SECRET_ENV_NAMES:
            self.add(env.get(name))

    def scrub(self, text: str) -> str:
        if not text:
            return text
        out = text
        for secret in sorted(self.extra_secrets, key=len, reverse=True):
            out = out.replace(secret, "[REDACTED]")
        for pattern in _TOKEN_PATTERNS:
            if pattern.groups == 2:
                out = pattern.sub(lambda m: f"{m.group(1)}[REDACTED]", out)
            else:
                out = pattern.sub("[REDACTED]", out)
        return out


def default_runner(
    cmd: Sequence[str],
    *,
    timeout: Optional[float] = None,
    env: Optional[dict[str, str]] = None,
    stream: bool = False,
    redactor: Optional[Redactor] = None,
) -> CommandResult:
    """Execute a subprocess and capture stdout/stderr (optionally echoing live)."""
    if not stream:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
        return CommandResult(proc.returncode, proc.stdout or "", proc.stderr or "")

    proc = subprocess.Popen(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    chunks: list[str] = []
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            safe_line = redactor.scrub(line) if redactor else line
            chunks.append(safe_line)
            sys.stdout.write(safe_line)
            sys.stdout.flush()
        rc = proc.wait(timeout=timeout)
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    return CommandResult(rc, "".join(chunks), "")


def resolve_colab_bin(explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    if os.path.isfile(DEFAULT_COLAB_BIN) and os.access(DEFAULT_COLAB_BIN, os.X_OK):
        return DEFAULT_COLAB_BIN
    found = shutil.which("colab")
    if found:
        return found
    return DEFAULT_COLAB_BIN


def validate_session_name(name: str) -> str:
    if not SESSION_RE.match(name):
        raise ColabCargoError(
            f"Invalid session name {name!r}: must match {SESSION_RE.pattern}"
        )
    return name


def validate_tier(tier: str) -> str:
    norm = tier.strip().lower()
    if norm not in SUPPORTED_TIERS:
        raise ColabCargoError(
            f"Unsupported tier {tier!r}; choose one of: {', '.join(SUPPORTED_TIERS)}"
        )
    return norm


def validate_toolchain(toolchain: str) -> str:
    if not TOOLCHAIN_RE.match(toolchain):
        raise ColabCargoError(
            f"Invalid Rust toolchain {toolchain!r}: must match {TOOLCHAIN_RE.pattern}"
        )
    return toolchain


def parse_pull_spec(raw: str) -> PullSpec:
    remote, sep, local = raw.partition(":")
    if not sep or not remote or not local:
        raise ColabCargoError(
            f"Invalid --pull spec {raw!r}; expected REMOTE_PATH:LOCAL_PATH"
        )
    return PullSpec(remote_path=remote, local_path=local)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_usage(output: str) -> UsageInfo:
    info = UsageInfo(raw=output.strip())
    m_bal = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", output)
    if m_bal:
        info.balance = float(m_bal.group(1))
    m_rate = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr", output)
    if m_rate:
        info.rate_per_hr = float(m_rate.group(1))
    m_act = re.search(r"Active assignments:\s*(\d+)", output)
    if m_act:
        info.active_assignments = int(m_act.group(1))
    return info


def is_git_url(repo: str) -> bool:
    if repo.startswith(("https://", "http://", "ssh://", "git://", "git@")):
        return True
    return False


def sanitize_git_url(repo: str, redactor: Redactor) -> tuple[str, Optional[str]]:
    """Strip credentials from HTTP(S) git URLs and register secrets in redactor.

    Returns (clean_url, basic_auth_header_value_or_None).
    """
    if not repo.startswith(("https://", "http://")):
        return repo, None
    parsed = urllib.parse.urlsplit(repo)
    if parsed.username is None and parsed.password is None:
        return repo, None
    user = urllib.parse.unquote(parsed.username or "")
    pw = urllib.parse.unquote(parsed.password or "")
    redactor.add(user)
    redactor.add(pw)
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parsed.port}" if parsed.port else host
    clean = urllib.parse.urlunsplit(
        (parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment)
    )
    raw_creds = f"{user}:{pw}".encode("utf-8")
    header = "Basic " + base64.b64encode(raw_creds).decode("ascii")
    redactor.add(header)
    return clean, header


def archive_local_repo(
    repo_path: str,
    ref: str,
    out_tar: str,
    *,
    runner: RunnerFn,
    redactor: Redactor,
) -> tuple[str, str]:
    """Archive a local git repo/subdirectory with `git archive`.

    Returns (repo_name, sha256_hex). Only committed tracked files at `ref` are
    archived, keeping `.git`, `target/`, and untracked secret files out of the
    upload.
    """
    resolved = Path(repo_path).expanduser().resolve()
    if not resolved.exists():
        raise ColabCargoError(f"Local repo path does not exist: {resolved}")

    top = runner(
        ["git", "-C", str(resolved), "rev-parse", "--show-toplevel"],
        timeout=30,
    )
    if top.returncode != 0:
        raise ColabCargoError(
            f"Not a git repository: {resolved}: {redactor.scrub(top.stderr.strip())}"
        )
    toplevel = Path(top.stdout.strip()).resolve()
    rel = resolved.relative_to(toplevel)
    cmd = ["git", "-C", str(toplevel), "archive", "--format=tar.gz", "-o", out_tar, ref]
    if str(rel) != ".":
        cmd.extend(["--", str(rel)])
    res = runner(cmd, timeout=180)
    if res.returncode != 0:
        raise ColabCargoError(
            f"git archive failed for {resolved}@{ref}: {redactor.scrub(res.stderr.strip())}"
        )
    digest = sha256_file(out_tar)
    return resolved.name or toplevel.name, digest


def build_remote_script(payload: dict) -> str:
    """Build a self-contained Python 3 driver script for `colab exec -f`."""
    encoded = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    template = textwrap.dedent(
        f"""\
        import base64
        import hashlib
        import json
        import os
        import platform
        import re
        import shutil
        import subprocess
        import sys
        import tarfile
        import time

        MARKER = {RESULT_MARKER!r}
        PAYLOAD = json.loads(base64.b64decode({encoded!r}).decode("utf-8"))

        TOKEN_PATTERNS = [
            re.compile(r"\\bgh[pousr]_[A-Za-z0-9_]{{10,}}\\b"),
            re.compile(r"\\bgithub_pat_[A-Za-z0-9_]{{10,}}\\b"),
            re.compile(r"\\bhf_[A-Za-z0-9]{{10,}}\\b"),
            re.compile(r"\\bsk-[A-Za-z0-9_-]{{16,}}\\b"),
            re.compile(r"(?i)(authorization:\\s*(?:bearer|token|basic)\\s+)[^\\s\\"']+"),
            re.compile(r"(https?://)([^/@\\s]+@)"),
        ]

        _secrets = []
        for _k in ("COLAB_CARGO_AUTH_HEADER", "GITHUB_TOKEN", "GH_TOKEN", "GIT_TOKEN"):
            _v = os.environ.get(_k)
            if _v and len(_v) >= 8:
                _secrets.append(_v)

        def scrub(text):
            out = text or ""
            for _s in sorted(_secrets, key=len, reverse=True):
                out = out.replace(_s, "[REDACTED]")
            for _p in TOKEN_PATTERNS:
                if _p.groups == 2:
                    out = _p.sub(lambda m: m.group(1) + "[REDACTED]", out)
                else:
                    out = _p.sub("[REDACTED]", out)
            return out

        def sha256_path(path):
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                while True:
                    chunk = fh.read(1024 * 1024)
                    if not chunk:
                        break
                    h.update(chunk)
            return h.hexdigest()

        def run_stream(cmd, cwd=None, env=None, timeout=None):
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            deadline = time.monotonic() + timeout if timeout else None
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    sys.stdout.write(scrub(line))
                    sys.stdout.flush()
                    if deadline is not None and time.monotonic() > deadline:
                        proc.kill()
                        proc.wait()
                        return 124
                return proc.wait(timeout=max(1, deadline - time.monotonic()) if deadline else None)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                return 124

        def collect_specs(check_gpu):
            specs = {{
                "platform": platform.platform(),
                "machine": platform.machine(),
                "python": platform.python_version(),
                "cpu_logical": os.cpu_count(),
                "cpu_model": None,
                "ram_gib": None,
                "disk_total_gib": None,
                "disk_free_gib": None,
                "gpu_name": None,
                "gpu_vram_mib": None,
                "torch_cuda_available": None,
                "torch_cuda_device": None,
                "torch_version": None,
                "cc_version": None,
            }}
            try:
                with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        if line.lower().startswith("model name"):
                            specs["cpu_model"] = line.split(":", 1)[1].strip()
                            break
            except OSError:
                pass
            try:
                with open("/proc/meminfo", "r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        if line.startswith("MemTotal:"):
                            kb = int(line.split()[1])
                            specs["ram_gib"] = round(kb / (1024 * 1024), 2)
                            break
            except OSError:
                pass
            try:
                du = shutil.disk_usage("/content")
                specs["disk_total_gib"] = round(du.total / (1024 ** 3), 2)
                specs["disk_free_gib"] = round(du.free / (1024 ** 3), 2)
            except OSError:
                pass
            cc = shutil.which("cc") or shutil.which("gcc")
            if cc:
                r = subprocess.run([cc, "--version"], capture_output=True, text=True, check=False)
                if r.returncode == 0 and r.stdout:
                    specs["cc_version"] = r.stdout.splitlines()[0].strip()
            if check_gpu or shutil.which("nvidia-smi"):
                ns = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if ns.returncode == 0 and ns.stdout.strip():
                    parts = [p.strip() for p in ns.stdout.strip().splitlines()[0].split(",")]
                    specs["gpu_name"] = parts[0]
                    if len(parts) > 1:
                        try:
                            specs["gpu_vram_mib"] = int(float(parts[1]))
                        except ValueError:
                            specs["gpu_vram_mib"] = parts[1]
                try:
                    import torch
                    specs["torch_version"] = torch.__version__
                    specs["torch_cuda_available"] = bool(torch.cuda.is_available())
                    if specs["torch_cuda_available"]:
                        specs["torch_cuda_device"] = torch.cuda.get_device_name(0)
                except Exception as exc:
                    specs["torch_cuda_available"] = False
                    specs["torch_error"] = str(exc)
            return specs

        def ensure_rust(toolchain, base_env):
            cargo_home = PAYLOAD["cargo_home"]
            rustup_home = PAYLOAD["rustup_home"]
            cargo_bin = os.path.join(cargo_home, "bin")
            rustc_bin = os.path.join(cargo_bin, "rustc")
            os.makedirs(cargo_home, exist_ok=True)
            os.makedirs(rustup_home, exist_ok=True)
            os.makedirs(PAYLOAD["cargo_target"], exist_ok=True)
            env = dict(base_env)
            env["CARGO_HOME"] = cargo_home
            env["RUSTUP_HOME"] = rustup_home
            env["CARGO_TARGET_DIR"] = PAYLOAD["cargo_target"]
            env["PATH"] = cargo_bin + os.pathsep + env.get("PATH", "")
            cached = os.path.isfile(rustc_bin)
            t0 = time.monotonic()
            if not cached:
                print(f"[colab-cargo] Installing minimal rustup ({{toolchain}})...", flush=True)
                rc = run_stream(
                    [
                        "bash",
                        "-lc",
                        "set -euo pipefail; curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | "
                        f"sh -s -- -y --profile minimal --default-toolchain {{toolchain}} --no-modify-path",
                    ],
                    env=env,
                    timeout=300,
                )
                if rc != 0:
                    raise RuntimeError(f"rustup install failed with exit code {{rc}}")
            install_s = round(time.monotonic() - t0, 2)
            rv = subprocess.run([rustc_bin, "--version"], env=env, capture_output=True, text=True, check=False)
            cv = subprocess.run([os.path.join(cargo_bin, "cargo"), "--version"], env=env, capture_output=True, text=True, check=False)
            return env, {{
                "cached": cached,
                "install_s": install_s,
                "rustc": rv.stdout.strip(),
                "cargo": cv.stdout.strip(),
            }}

        def main():
            mode = PAYLOAD["mode"]
            result = {{"mode": mode, "ok": False}}
            base_env = dict(os.environ)
            auth_header = base_env.pop("COLAB_CARGO_AUTH_HEADER", None)
            base_env.pop("GITHUB_TOKEN", None)
            base_env.pop("GH_TOKEN", None)
            base_env.pop("GIT_TOKEN", None)

            if mode == "probe":
                result["specs"] = collect_specs(check_gpu=PAYLOAD.get("check_gpu", False))
                if PAYLOAD.get("install_rust"):
                    env, rust_info = ensure_rust(PAYLOAD["rust_toolchain"], base_env)
                    result["rust"] = rust_info
                    if PAYLOAD.get("bench_repo"):
                        t_b = time.monotonic()
                        bench_dir = os.path.join(PAYLOAD["work_root"], "_probe_bench")
                        if os.path.exists(bench_dir):
                            shutil.rmtree(bench_dir)
                        os.makedirs(PAYLOAD["work_root"], exist_ok=True)
                        clone_env = dict(env)
                        clone_env["GIT_TERMINAL_PROMPT"] = "0"
                        rc = run_stream(
                            ["git", "clone", "--depth", "1", PAYLOAD["bench_repo"], bench_dir],
                            env=clone_env,
                            timeout=120,
                        )
                        if rc != 0:
                            result["bench"] = {{"ok": False, "clone_rc": rc}}
                            print(MARKER + json.dumps(result), flush=True)
                            sys.exit(rc)
                        t_test = time.monotonic()
                        rc = run_stream(
                            ["cargo", "test", "--locked"],
                            cwd=bench_dir,
                            env=env,
                            timeout=PAYLOAD.get("timeout", 240),
                        )
                        if rc != 0:
                            result["bench"] = {{"ok": False, "test_rc": rc}}
                            print(MARKER + json.dumps(result), flush=True)
                            sys.exit(rc)
                        result["bench"] = {{
                            "ok": True,
                            "repo": PAYLOAD["bench_repo"],
                            "clone_s": round(t_test - t_b, 2),
                            "cargo_test_s": round(time.monotonic() - t_test, 2),
                            "total_s": round(time.monotonic() - t_b, 2),
                        }}
                result["ok"] = True
                print(MARKER + json.dumps(result), flush=True)
                sys.exit(0)

            repo_info = PAYLOAD["repo"]
            workdir = os.path.join(PAYLOAD["work_root"], repo_info["name"])
            os.makedirs(PAYLOAD["work_root"], exist_ok=True)
            if os.path.exists(workdir):
                shutil.rmtree(workdir)
            os.makedirs(workdir, exist_ok=True)

            if repo_info["kind"] == "archive":
                tar_path = repo_info["remote_archive"]
                actual = sha256_path(tar_path)
                expected = repo_info["sha256"]
                if actual != expected:
                    result["error"] = f"Upload SHA-256 mismatch: expected {{expected}}, got {{actual}}"
                    print(MARKER + json.dumps(result), flush=True)
                    sys.exit(2)
                with tarfile.open(tar_path, "r:gz") as tf:
                    root_abs = os.path.abspath(workdir)
                    for member in tf.getmembers():
                        dest = os.path.abspath(os.path.join(workdir, member.name))
                        if not (dest == root_abs or dest.startswith(root_abs + os.sep)):
                            raise RuntimeError(f"Unsafe tar member path: {{member.name}}")
                    if hasattr(tarfile, "data_filter"):
                        tf.extractall(workdir, filter="data")
                    else:
                        tf.extractall(workdir)
                os.remove(tar_path)
                result["upload_sha256"] = actual
            elif repo_info["kind"] == "git":
                clone_env = dict(base_env)
                clone_env["GIT_TERMINAL_PROMPT"] = "0"
                if auth_header:
                    clone_env["GIT_CONFIG_COUNT"] = "1"
                    clone_env["GIT_CONFIG_KEY_0"] = "http.https://github.com/.extraheader"
                    clone_env["GIT_CONFIG_VALUE_0"] = f"Authorization: {{auth_header}}"
                sparse = repo_info.get("sparse") or []
                clone_cmd = ["git", "clone", "--depth", "1"]
                if repo_info.get("ref"):
                    clone_cmd.extend(["--branch", repo_info["ref"]])
                if sparse:
                    clone_cmd.extend(["--filter=blob:none", "--no-checkout"])
                clone_cmd.extend([repo_info["url"], workdir])
                rc = run_stream(clone_cmd, env=clone_env, timeout=180)
                if rc != 0:
                    result["error"] = f"git clone failed with exit code {{rc}}"
                    print(MARKER + json.dumps(result), flush=True)
                    sys.exit(rc)
                if sparse:
                    rc = run_stream(["git", "-C", workdir, "sparse-checkout", "init", "--cone"], env=clone_env, timeout=60)
                    if rc == 0:
                        rc = run_stream(["git", "-C", workdir, "sparse-checkout", "set", *sparse], env=clone_env, timeout=60)
                    if rc == 0:
                        rc = run_stream(["git", "-C", workdir, "checkout"], env=clone_env, timeout=120)
                    if rc != 0:
                        result["error"] = f"git sparse-checkout failed with exit code {{rc}}"
                        print(MARKER + json.dumps(result), flush=True)
                        sys.exit(rc)
                result["repo_url"] = scrub(repo_info["url"])
            else:
                raise RuntimeError(f"Unknown repo kind: {{repo_info['kind']}}")

            env = base_env
            if PAYLOAD.get("install_rust", True):
                env, rust_info = ensure_rust(PAYLOAD["rust_toolchain"], base_env)
                result["rust"] = rust_info
            else:
                env["CARGO_HOME"] = PAYLOAD["cargo_home"]
                env["RUSTUP_HOME"] = PAYLOAD["rustup_home"]
                env["CARGO_TARGET_DIR"] = PAYLOAD["cargo_target"]

            t0 = time.monotonic()
            rc = run_stream(
                ["bash", "-lc", PAYLOAD["cmd"]],
                cwd=workdir,
                env=env,
                timeout=PAYLOAD.get("timeout", 900),
            )
            result["cmd_rc"] = rc
            result["cmd_s"] = round(time.monotonic() - t0, 2)
            if rc != 0:
                print(MARKER + json.dumps(result), flush=True)
                sys.exit(rc)

            pulls = []
            for remote_path in PAYLOAD.get("pull_paths") or []:
                abs_path = remote_path if os.path.isabs(remote_path) else os.path.join(workdir, remote_path)
                if not os.path.isfile(abs_path):
                    result["error"] = f"Pull path missing or not a file: {{abs_path}}"
                    print(MARKER + json.dumps(result), flush=True)
                    sys.exit(3)
                pulls.append({{
                    "requested": remote_path,
                    "resolved": abs_path,
                    "size": os.path.getsize(abs_path),
                    "sha256": sha256_path(abs_path),
                }})
            result["pulls"] = pulls
            result["ok"] = True
            print(MARKER + json.dumps(result), flush=True)
            sys.exit(0)

        if __name__ == "__main__":
            main()
        """
    )
    return template


def extract_result_marker(output: str) -> Optional[dict]:
    found: Optional[dict] = None
    for line in output.splitlines():
        if line.startswith(RESULT_MARKER):
            raw = line[len(RESULT_MARKER) :].strip()
            found = json.loads(raw)
    return found


class ColabClient:
    def __init__(
        self,
        colab_bin: str,
        *,
        config_path: Optional[str] = None,
        runner: RunnerFn = default_runner,
        redactor: Optional[Redactor] = None,
    ) -> None:
        self.colab_bin = colab_bin
        self.config_path = config_path
        self.runner = runner
        self.redactor = redactor or Redactor()

    def _base_cmd(self) -> list[str]:
        cmd = [self.colab_bin]
        if self.config_path:
            cmd.extend(["--config", self.config_path])
        return cmd

    def _run(
        self,
        args: Sequence[str],
        *,
        timeout: Optional[float] = 120,
        stream: bool = False,
        env: Optional[dict[str, str]] = None,
    ) -> CommandResult:
        cmd = self._base_cmd() + list(args)
        try:
            res = self.runner(
                cmd, timeout=timeout, env=env, stream=stream, redactor=self.redactor
            )
        except TypeError:
            res = self.runner(cmd, timeout=timeout, env=env, stream=stream)
        return CommandResult(
            res.returncode,
            self.redactor.scrub(res.stdout),
            self.redactor.scrub(res.stderr),
        )

    def usage(self) -> UsageInfo:
        res = self._run(["usage"], timeout=60)
        if res.returncode != 0:
            raise ColabCargoError(
                f"colab usage failed (exit {res.returncode}): {res.stderr.strip() or res.stdout.strip()}"
            )
        return parse_usage(res.stdout)

    def sessions(self) -> str:
        res = self._run(["sessions"], timeout=60)
        if res.returncode != 0:
            raise ColabCargoError(
                f"colab sessions failed (exit {res.returncode}): {res.stderr.strip() or res.stdout.strip()}"
            )
        return res.stdout

    def session_exists(self, session: str) -> bool:
        out = self.sessions()
        # Match session name as a standalone token on a line (not a substring of another name).
        pat = re.compile(rf"(^|[\s\[])({re.escape(session)})([\s\]:]|$)", re.MULTILINE)
        return bool(pat.search(out))

    def status(self, session: Optional[str] = None) -> str:
        args = ["status"]
        if session:
            args.extend(["-s", session])
        res = self._run(args, timeout=60)
        if res.returncode != 0:
            raise ColabCargoError(
                f"colab status failed (exit {res.returncode}): {res.stderr.strip() or res.stdout.strip()}"
            )
        return res.stdout

    def new_session(
        self,
        session: str,
        tier: str,
        *,
        high_mem: bool = False,
        timeout: float = 180,
    ) -> None:
        args = ["new", "-s", session]
        if tier in GPU_TIERS:
            args.extend(["--gpu", GPU_TIERS[tier]])
        if high_mem:
            args.append("--high-mem")
        res = self._run(args, timeout=timeout)
        if res.returncode != 0:
            raise ColabCargoError(
                f"colab new failed for {session!r} ({tier}, exit {res.returncode}): "
                f"{res.stderr.strip() or res.stdout.strip()}"
            )

    def upload(self, session: str, local_path: str, remote_path: str, timeout: float = 300) -> None:
        res = self._run(["upload", "-s", session, local_path, remote_path], timeout=timeout)
        if res.returncode != 0:
            raise ColabCargoError(
                f"colab upload failed ({local_path} -> {remote_path}, exit {res.returncode}): "
                f"{res.stderr.strip() or res.stdout.strip()}"
            )

    def exec_file(
        self,
        session: str,
        script_path: str,
        *,
        timeout: float = 900,
        env_vars: Optional[dict[str, str]] = None,
        stream: bool = True,
    ) -> CommandResult:
        args = ["exec", "-s", session, "--timeout", str(int(timeout))]
        for k, v in (env_vars or {}).items():
            args.extend(["--env", f"{k}={v}"])
        args.extend(["-f", script_path])
        return self._run(args, timeout=timeout + 60, stream=stream)

    def download_verified(
        self,
        session: str,
        remote_path: str,
        local_path: str,
        expected_sha256: str,
        timeout: float = 300,
    ) -> str:
        dest = Path(local_path).expanduser()
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".colab-part")
        try:
            if part.exists():
                part.unlink()
            res = self._run(["download", "-s", session, remote_path, str(part)], timeout=timeout)
            if res.returncode != 0:
                raise ColabCargoError(
                    f"colab download failed ({remote_path} -> {local_path}, exit {res.returncode}): "
                    f"{res.stderr.strip() or res.stdout.strip()}"
                )
            if not part.is_file():
                raise ColabCargoError(f"colab download produced no file at {part}")
            actual = sha256_file(part)
            if actual != expected_sha256:
                raise Sha256MismatchError(
                    f"SHA-256 mismatch for {remote_path} -> {local_path}: "
                    f"expected {expected_sha256}, got {actual}"
                )
            os.replace(part, dest)
            return actual
        finally:
            if part.exists():
                try:
                    part.unlink()
                except OSError:
                    pass

    def stop(self, session: str, timeout: float = 90) -> CommandResult:
        return self._run(["stop", "-s", session], timeout=timeout)

    def stop_all(self, timeout: float = 120) -> CommandResult:
        return self._run(["stop", "--all"], timeout=timeout)


def _derive_repo_name_from_url(url: str) -> str:
    tail = url.rstrip("/").rsplit("/", 1)[-1]
    if tail.endswith(".git"):
        tail = tail[:-4]
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", tail)
    return cleaned or "repo"


def _emit(msg: str, redactor: Redactor, *, to_stderr: bool = False) -> None:
    stream = sys.stderr if to_stderr else sys.stdout
    stream.write(redactor.scrub(msg) + "\n")
    stream.flush()


def cmd_status(args: argparse.Namespace, client: ColabClient) -> int:
    usage = client.usage()
    sessions = client.sessions()
    session_status = client.status(args.session) if args.session else None
    if args.json:
        payload = {
            "usage": usage.to_dict(),
            "sessions": sessions.strip(),
        }
        if session_status is not None:
            payload["status"] = session_status.strip()
        _emit(json.dumps(payload, indent=2), client.redactor)
        return 0
    _emit(usage.raw, client.redactor)
    _emit(sessions.rstrip(), client.redactor)
    if session_status is not None:
        _emit(session_status.rstrip(), client.redactor)
    return 0


def cmd_stop_all(args: argparse.Namespace, client: ColabClient) -> int:
    res = client.stop_all()
    if res.returncode != 0:
        _emit(
            f"colab stop --all failed (exit {res.returncode}): "
            f"{res.stderr.strip() or res.stdout.strip()}",
            client.redactor,
            to_stderr=True,
        )
        return res.returncode or 1
    usage = client.usage()
    if args.json:
        _emit(
            json.dumps(
                {
                    "stopped": True,
                    "output": res.stdout.strip(),
                    "usage": usage.to_dict(),
                },
                indent=2,
            ),
            client.redactor,
        )
    else:
        if res.stdout.strip():
            _emit(res.stdout.strip(), client.redactor)
        _emit(usage.raw, client.redactor)
    if usage.active_assignments is not None and usage.active_assignments > 0:
        _emit(
            f"WARNING: Active assignments still {usage.active_assignments}",
            client.redactor,
            to_stderr=True,
        )
        return 1
    return 0


def cmd_probe(args: argparse.Namespace, client: ColabClient) -> int:
    session = validate_session_name(args.session)
    tier = validate_tier(args.tier)
    rust_toolchain = validate_toolchain(args.rust_toolchain)
    redactor = client.redactor
    usage_before = client.usage()
    usage_active: Optional[UsageInfo] = None
    usage_after: Optional[UsageInfo] = None
    result_data: dict = {}
    stop_failed = False
    should_stop = False
    new_succeeded = False
    exit_code = 0

    try:
        already_exists = client.session_exists(session)
        if not already_exists:
            should_stop = True
            _emit(f"[colab-cargo] Allocating {session} ({tier})...", redactor, to_stderr=True)
            client.new_session(session, tier, high_mem=args.high_mem)
        else:
            should_stop = True
            _emit(f"[colab-cargo] Reusing active session {session}", redactor, to_stderr=True)
        new_succeeded = True

        usage_active = client.usage()
        bench_repo = None
        if args.bench_repo:
            bench_repo, _ = sanitize_git_url(args.bench_repo, redactor)
            if not is_git_url(bench_repo):
                raise ColabCargoError("--bench-repo must be a public git URL")

        payload = {
            "mode": "probe",
            "check_gpu": tier != "cpu",
            "install_rust": bool(args.rust or args.bench_repo),
            "rust_toolchain": rust_toolchain,
            "bench_repo": bench_repo,
            "timeout": args.timeout,
            "work_root": REMOTE_WORK_ROOT,
            "cargo_home": REMOTE_CARGO_HOME,
            "rustup_home": REMOTE_RUSTUP_HOME,
            "cargo_target": REMOTE_CARGO_TARGET,
        }
        with tempfile.TemporaryDirectory(prefix="colab-cargo-probe-") as tmpdir:
            driver = Path(tmpdir) / "probe.py"
            driver.write_text(build_remote_script(payload), encoding="utf-8")
            exec_res = client.exec_file(
                session,
                str(driver),
                timeout=args.timeout,
                stream=not args.json,
            )
            parsed = extract_result_marker(exec_res.stdout)
            if parsed is not None:
                result_data = parsed
            if exec_res.returncode != 0:
                exit_code = exec_res.returncode
    finally:
        if should_stop and not args.keep:
            _emit(f"[colab-cargo] Stopping {session}...", redactor, to_stderr=True)
            sres = client.stop(session)
            combined_stop = (sres.stderr + "\n" + sres.stdout).strip()
            if sres.returncode != 0:
                if not new_succeeded and "not found" in combined_stop.lower():
                    pass
                else:
                    stop_failed = True
                    _emit(
                        f"ERROR: failed to stop {session} (exit {sres.returncode}): "
                        f"{combined_stop}",
                        redactor,
                        to_stderr=True,
                    )
        try:
            usage_after = client.usage()
        except Exception as exc:
            _emit(f"WARNING: post-stop usage check failed: {exc}", redactor, to_stderr=True)

    rate_delta = None
    active_delta = None
    if (
        usage_active is not None
        and usage_before.rate_per_hr is not None
        and usage_active.rate_per_hr is not None
    ):
        rate_delta = round(usage_active.rate_per_hr - usage_before.rate_per_hr, 4)
    if (
        usage_active is not None
        and usage_before.active_assignments is not None
        and usage_active.active_assignments is not None
    ):
        active_delta = usage_active.active_assignments - usage_before.active_assignments

    summary = {
        "session": session,
        "tier": tier,
        "kept": bool(args.keep),
        "usage_before": usage_before.to_dict(),
        "usage_active": usage_active.to_dict() if usage_active else None,
        "usage_after": usage_after.to_dict() if usage_after else None,
        "rate_delta_per_hr": rate_delta,
        "active_delta": active_delta,
        "probe": result_data,
        "stop_failed": stop_failed,
    }
    if args.json:
        _emit(json.dumps(summary, indent=2), redactor)
    else:
        _emit(
            "[colab-cargo] SUMMARY " + json.dumps(summary),
            redactor,
            to_stderr=True,
        )
    if exit_code != 0:
        return exit_code
    if stop_failed:
        return 1
    return 0


def cmd_run(args: argparse.Namespace, client: ColabClient) -> int:
    session = validate_session_name(args.session)
    tier = validate_tier(args.tier)
    rust_toolchain = validate_toolchain(args.rust_toolchain)
    pulls = [parse_pull_spec(p) for p in (args.pull or [])]
    redactor = client.redactor
    stop_failed = False
    should_stop = False
    new_succeeded = False
    exit_code = 0
    pulled_verified: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="colab-cargo-run-") as tmpdir:
        repo_payload: dict
        auth_header: Optional[str] = None
        local_tar: Optional[str] = None

        if is_git_url(args.repo):
            clean_url, auth_header = sanitize_git_url(args.repo, redactor)
            if auth_header is None:
                env_token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
                if env_token and "github.com" in clean_url and args.use_env_token:
                    redactor.add(env_token)
                    raw_creds = f"x-access-token:{env_token}".encode("utf-8")
                    auth_header = "Basic " + base64.b64encode(raw_creds).decode("ascii")
                    redactor.add(auth_header)
            repo_payload = {
                "kind": "git",
                "url": clean_url,
                "name": _derive_repo_name_from_url(clean_url),
                "ref": args.ref,
                "sparse": args.sparse or [],
            }
        else:
            local_tar = str(Path(tmpdir) / "repo.tar.gz")
            repo_name, digest = archive_local_repo(
                args.repo,
                args.ref or "HEAD",
                local_tar,
                runner=client.runner,
                redactor=redactor,
            )
            repo_payload = {
                "kind": "archive",
                "name": repo_name,
                "remote_archive": f"{REMOTE_META_ROOT}/{session}.tar.gz",
                "sha256": digest,
            }

        try:
            already_exists = client.session_exists(session)
            if not already_exists:
                should_stop = True
                _emit(f"[colab-cargo] Allocating {session} ({tier})...", redactor, to_stderr=True)
                client.new_session(session, tier, high_mem=args.high_mem)
            else:
                should_stop = True
                _emit(f"[colab-cargo] Reusing active session {session}", redactor, to_stderr=True)
            new_succeeded = True

            if local_tar is not None:
                # Ensure remote staging directory exists before upload.
                mkdir_script = Path(tmpdir) / "mkdir.py"
                mkdir_script.write_text(
                    f"import os; os.makedirs({REMOTE_META_ROOT!r}, exist_ok=True)\n",
                    encoding="utf-8",
                )
                mr = client.exec_file(session, str(mkdir_script), timeout=60, stream=False)
                if mr.returncode != 0:
                    raise ColabCargoError(
                        f"Failed to prepare {REMOTE_META_ROOT}: {mr.stderr.strip() or mr.stdout.strip()}"
                    )
                _emit(
                    f"[colab-cargo] Uploading archive (sha256={repo_payload['sha256'][:12]}...)...",
                    redactor,
                    to_stderr=True,
                )
                client.upload(session, local_tar, repo_payload["remote_archive"])

            payload = {
                "mode": "run",
                "repo": repo_payload,
                "cmd": args.cmd,
                "install_rust": not args.no_rust,
                "rust_toolchain": rust_toolchain,
                "pull_paths": [p.remote_path for p in pulls],
                "timeout": args.timeout,
                "work_root": REMOTE_WORK_ROOT,
                "cargo_home": REMOTE_CARGO_HOME,
                "rustup_home": REMOTE_RUSTUP_HOME,
                "cargo_target": REMOTE_CARGO_TARGET,
            }
            driver = Path(tmpdir) / "driver.py"
            driver.write_text(build_remote_script(payload), encoding="utf-8")
            env_vars = {"COLAB_CARGO_AUTH_HEADER": auth_header} if auth_header else None
            exec_res = client.exec_file(
                session,
                str(driver),
                timeout=args.timeout,
                env_vars=env_vars,
                stream=not args.json,
            )
            parsed = extract_result_marker(exec_res.stdout)
            if exec_res.returncode != 0:
                exit_code = exec_res.returncode
                if parsed and parsed.get("error"):
                    _emit(f"[colab-cargo] ERROR: {parsed['error']}", redactor, to_stderr=True)
            elif pulls:
                if not parsed or "pulls" not in parsed:
                    raise ColabCargoError(
                        "Remote run completed without SHA-256 pull metadata"
                    )
                by_req = {item["requested"]: item for item in parsed["pulls"]}
                for spec in pulls:
                    meta = by_req.get(spec.remote_path)
                    if not meta:
                        raise ColabCargoError(f"Missing pull metadata for {spec.remote_path}")
                    digest = client.download_verified(
                        session,
                        meta["resolved"],
                        spec.local_path,
                        meta["sha256"],
                    )
                    pulled_verified.append(
                        {
                            "remote": meta["resolved"],
                            "local": spec.local_path,
                            "size": meta["size"],
                            "sha256": digest,
                        }
                    )
                    _emit(
                        f"[colab-cargo] Verified {spec.local_path} (sha256={digest[:12]}...)",
                        redactor,
                        to_stderr=True,
                    )

            if args.json:
                _emit(
                    json.dumps(
                        {
                            "session": session,
                            "tier": tier,
                            "kept": bool(args.keep),
                            "exit_code": exit_code,
                            "remote": parsed,
                            "pulled": pulled_verified,
                        },
                        indent=2,
                    ),
                    redactor,
                )
        finally:
            if should_stop and not args.keep:
                _emit(f"[colab-cargo] Stopping {session}...", redactor, to_stderr=True)
                sres = client.stop(session)
                combined_stop = (sres.stderr + "\n" + sres.stdout).strip()
                if sres.returncode != 0:
                    if not new_succeeded and "not found" in combined_stop.lower():
                        pass
                    else:
                        stop_failed = True
                        _emit(
                            f"ERROR: failed to stop {session} (exit {sres.returncode}): "
                            f"{combined_stop}",
                            redactor,
                            to_stderr=True,
                        )

    if exit_code != 0:
        return exit_code
    if stop_failed:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--colab-bin",
        default=argparse.SUPPRESS,
        help=f"Path to colab CLI (default: {DEFAULT_COLAB_BIN} or PATH)",
    )
    common.add_argument(
        "--config",
        default=argparse.SUPPRESS,
        help="Optional colab --config state file path to isolate parallel runs",
    )
    common.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Emit machine-readable JSON output",
    )

    parser = argparse.ArgumentParser(
        prog="colab_cargo.py",
        description="Headless Google Colab cargo/build/test/bench/training farm CLI.",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_probe = sub.add_parser(
        "probe",
        help="Allocate a VM, inspect hardware & CU/hr, then stop",
        parents=[common],
    )
    p_probe.add_argument("--session", required=True, help="Colab session name")
    p_probe.add_argument("--tier", required=True, choices=SUPPORTED_TIERS, help="cpu|t4|l4|a100")
    p_probe.add_argument("--high-mem", action="store_true", help="Request high-RAM shape")
    p_probe.add_argument("--rust", action="store_true", help="Install minimal rustup and time it")
    p_probe.add_argument("--rust-toolchain", default="stable", help="Rust toolchain channel")
    p_probe.add_argument("--bench-repo", default=None, help="Public git URL to clone and cargo test")
    p_probe.add_argument("--keep", action="store_true", help="Keep session running after probe")
    p_probe.add_argument("--timeout", type=int, default=300, help="Exec timeout in seconds")

    p_run = sub.add_parser(
        "run",
        help="Ship a repo to Colab, run command, verify pulls, stop",
        parents=[common],
    )
    p_run.add_argument("--session", required=True, help="Colab session name")
    p_run.add_argument("--tier", required=True, choices=SUPPORTED_TIERS, help="cpu|t4|l4|a100")
    p_run.add_argument("--high-mem", action="store_true", help="Request high-RAM shape")
    p_run.add_argument("--repo", required=True, help="Local git repo path or git URL")
    p_run.add_argument("--ref", default=None, help="Git ref (local default HEAD, remote default branch)")
    p_run.add_argument("--sparse", action="append", default=[], help="Sparse checkout path (git URL only)")
    p_run.add_argument("--cmd", required=True, help="Shell command to execute inside repo")
    p_run.add_argument(
        "--pull",
        action="append",
        default=[],
        metavar="REMOTE:LOCAL",
        help="Artifact to download with SHA-256 verification (repeatable)",
    )
    p_run.add_argument("--rust-toolchain", default="stable", help="Rust toolchain channel")
    p_run.add_argument("--no-rust", action="store_true", help="Skip rustup bootstrap")
    p_run.add_argument(
        "--use-env-token",
        action="store_true",
        help="Send GITHUB_TOKEN/GH_TOKEN for private github.com HTTPS clones",
    )
    p_run.add_argument("--keep", action="store_true", help="Keep session alive for reuse")
    p_run.add_argument("--timeout", type=int, default=900, help="Exec timeout in seconds")

    p_status = sub.add_parser(
        "status",
        help="Show Colab usage and active sessions",
        parents=[common],
    )
    p_status.add_argument("--session", default=None, help="Optional session name to inspect")

    sub.add_parser(
        "stop-all",
        help="Stop all active Colab sessions",
        parents=[common],
    )
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    runner: RunnerFn = default_runner,
) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not hasattr(args, "colab_bin"):
        args.colab_bin = None
    if not hasattr(args, "config"):
        args.config = None
    if not hasattr(args, "json"):
        args.json = False
    redactor = Redactor()
    redactor.add_from_env(os.environ)
    client = ColabClient(
        resolve_colab_bin(args.colab_bin),
        config_path=args.config,
        runner=runner,
        redactor=redactor,
    )
    try:
        if args.subcommand == "status":
            return cmd_status(args, client)
        if args.subcommand == "stop-all":
            return cmd_stop_all(args, client)
        if args.subcommand == "probe":
            return cmd_probe(args, client)
        if args.subcommand == "run":
            return cmd_run(args, client)
        raise ColabCargoError(f"Unknown subcommand: {args.subcommand}")
    except KeyboardInterrupt:
        _emit("[colab-cargo] Interrupted.", redactor, to_stderr=True)
        return 130
    except ColabCargoError as exc:
        _emit(f"[colab-cargo] ERROR: {exc}", redactor, to_stderr=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
