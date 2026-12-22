#!/usr/bin/env python3
"""One-shot: move the old sexlife/Foreplay DSH sessions into the fp-engine workspace.

Run this ONLY while DeepSeek Harness (the `dsh web` / DSH host) is fully quit.
It rewrites each old session header's `cwd` to the new repo location, moves the
session folders into the fp-engine project directory under ~/.dsh/sessions, and
adds those session ids to the fp-engine workspace record in
~/.dsh/storages/workspace.json.

Everything is backed up first under ~/.dsh/backups/foreplay-workspace-migration-*.
Re-running is safe: already-migrated sessions are left alone.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

OLD_CWD = "/Users/xmacbookm5/Projects/sexlife/Foreplay"
NEW_CWD = "/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine"
DEFAULT_PORT = 3080


def project_key(cwd: str) -> str:
    """Mirror dsh-session-persistence-jsonl projectKey()."""
    if not cwd:
        raise ValueError("empty cwd")
    readable = ""
    separator_run = False
    for ch in cwd:
        if ch in "/\\:":
            if not separator_run:
                readable += "-"
            separator_run = True
        elif ch != "~" and (ch.isascii() and (ch.isalnum() or ch in "._-")):
            readable += ch
            separator_run = False
        else:
            readable += "~" + format(ord(ch), "04X")
            separator_run = False
    slug = readable.lstrip("-") or "root"
    return f"--{slug[:251]}--"


def find_zstd() -> str:
    for candidate in (shutil.which("zstd"), "/opt/homebrew/bin/zstd", "/usr/local/bin/zstd", "/usr/bin/zstd"):
        if candidate and Path(candidate).exists():
            return candidate
    raise SystemExit("zstd not found in PATH; install it or add it to PATH")


def port_is_listening(port: int) -> bool:
    if shutil.which("lsof") is None:
        return False
    result = subprocess.run(
        ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0 and bool(result.stdout.strip())


def decode_log(path: Path, zstd: str) -> bytes:
    if path.name.endswith(".zstd"):
        result = subprocess.run([zstd, "-q", "-d", "-c", str(path)], capture_output=True, check=True)
        return result.stdout
    return path.read_bytes()


def encode_log(raw: bytes, zstd: str) -> bytes:
    result = subprocess.run([zstd, "-q", "-c", "-"], input=raw, capture_output=True, check=True)
    return result.stdout


def rewrite_header(raw: bytes) -> tuple[bytes, bool, str | None]:
    """Replace cwd in the first (session header) JSON line. Returns (bytes, changed, skip_reason)."""
    newline = raw.find(b"\n")
    line = raw if newline == -1 else raw[:newline]
    rest = b"" if newline == -1 else raw[newline:]
    try:
        header = json.loads(line)
    except json.JSONDecodeError:
        return raw, False, "first line is not JSON"
    if header.get("type") != "session":
        return raw, False, "first line is not a session header"
    cwd = header.get("cwd")
    if cwd == NEW_CWD:
        return raw, False, None
    if cwd != OLD_CWD:
        return raw, False, f"header cwd is {cwd!r}, not the old path"
    header["cwd"] = NEW_CWD
    new_line = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return new_line + rest, True, None


def session_logs(session_dir: Path) -> list[Path]:
    logs = sorted(session_dir.glob("session.*.jsonl.zstd")) + sorted(session_dir.glob("session.*.jsonl"))
    return logs


def read_session_created_at(session_dir: Path, zstd: str) -> int:
    for log in session_logs(session_dir):
        try:
            raw = decode_log(log, zstd)
        except subprocess.CalledProcessError:
            continue
        newline = raw.find(b"\n")
        line = raw if newline == -1 else raw[:newline]
        try:
            header = json.loads(line)
        except json.JSONDecodeError:
            continue
        if header.get("type") == "session":
            return int(header.get("createdAt", 0))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsh-home", default=os.environ.get("DSH_HOME") or str(Path.home() / ".dsh"))
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="DSH web port to check for a live host")
    parser.add_argument("--force", action="store_true", help="skip the live-host port check")
    parser.add_argument("--dry-run", action="store_true", help="print the plan without changing anything")
    args = parser.parse_args()

    dsh_home = Path(args.dsh_home).expanduser()
    workspace_file = dsh_home / "storages" / "workspace.json"
    sessions_root = dsh_home / "sessions"
    old_dir = sessions_root / project_key(OLD_CWD)
    new_dir = sessions_root / project_key(NEW_CWD)

    if not args.force and port_is_listening(args.port):
        print(f"Found a listener on port {args.port}: DSH appears to be running.")
        print("Quit DeepSeek Harness completely, then run this script again (or pass --force).")
        return 2
    if not workspace_file.is_file():
        print(f"Missing {workspace_file}")
        return 1
    if not Path(NEW_CWD).is_dir():
        print(f"New repo directory does not exist: {NEW_CWD}")
        return 1

    workspace = json.loads(workspace_file.read_text())
    workspaces = workspace["tables"]["workspaces"]
    target_ids = [wid for wid, rec in workspaces.items()
                  if os.path.realpath(rec.get("path", "")) == os.path.realpath(NEW_CWD)]
    if not target_ids:
        print(f"No DSH workspace is registered for {NEW_CWD}; open that folder as a workspace first.")
        return 1
    target_id = target_ids[0]
    target = workspaces[target_id]

    old_workspace_ids = [wid for wid, rec in workspaces.items()
                         if os.path.realpath(rec.get("path", "")) == os.path.realpath(OLD_CWD)]

    zstd = find_zstd()
    session_dirs = sorted(p for p in old_dir.iterdir() if p.is_dir()) if old_dir.is_dir() else []
    planned: list[tuple[Path, Path, str, int, list[Path]]] = []
    for src in session_dirs:
        logs = session_logs(src)
        if not logs:
            continue
        created = read_session_created_at(src, zstd)
        dst = new_dir / src.name
        planned.append((src, dst, src.name, created, logs))

    migrated_ids = [sid for (_, dst, sid, _, _) in planned]

    print(f"DSH home:          {dsh_home}")
    print(f"Old project dir:   {old_dir} ({len(planned)} session folders)")
    print(f"New project dir:   {new_dir}")
    print(f"Target workspace:  {target_id} -> {target.get('path')} (existing sessions: {len(target.get('sessionIds', []))})")
    if old_workspace_ids:
        print(f"Old workspace record(s) to merge/remove: {old_workspace_ids}")
    for src, dst, sid, created, logs in planned:
        conflict = dst.exists()
        print(f"  {'CONFLICT ' if conflict else ''}{sid} -> {dst.name} (logs: {len(logs)}, createdAt: {created})")
    if args.dry_run:
        print("Dry run only; nothing changed.")
        return 0

    collisions = [str(dst) for (_, dst, _, _, _) in planned if dst.exists()]
    if collisions:
        print("Destination already exists; refusing to overwrite:")
        for c in collisions:
            print("  " + c)
        return 1

    backup_root = dsh_home / "backups" / time.strftime("foreplay-workspace-migration-%Y%m%d-%H%M%S")
    backup_root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(workspace_file, backup_root / "workspace.json")
    if old_dir.is_dir():
        shutil.copytree(old_dir, backup_root / "sessions" / old_dir.name)
    print(f"Backup written to {backup_root}")

    moved: list[tuple[Path, Path]] = []
    try:
        new_dir.mkdir(parents=True, exist_ok=True)
        # 1. Rewrite cwd in each log's header while the folders are still in place.
        for src, dst, sid, created, logs in planned:
            for log in logs:
                raw = decode_log(log, zstd)
                new_raw, changed, skip = rewrite_header(raw)
                if skip:
                    print(f"  WARNING {log}: {skip}; leaving its header untouched")
                if changed:
                    tmp = log.with_name(log.name + ".migrating")
                    if log.name.endswith(".zstd"):
                        tmp.write_bytes(encode_log(new_raw, zstd))
                    else:
                        tmp.write_bytes(new_raw)
                    shutil.copymode(log, tmp)
                    tmp.replace(log)
        # 2. Move each session folder into the fp-engine project dir.
        for src, dst, sid, created, logs in planned:
            shutil.move(str(src), str(dst))
            moved.append((src, dst))

        # 3. Add the migrated sessions to the fp-engine workspace record and drop the old one.
        target_sessions = list(target.get("sessionIds", []))
        for sid in sorted(migrated_ids, key=lambda s: next(c for (_, _, i, c, _) in planned if i == s), reverse=True):
            if sid not in target_sessions:
                target_sessions.append(sid)
        target["sessionIds"] = target_sessions
        target["updatedAt"] = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime())
        for wid in old_workspace_ids:
            workspaces.pop(wid, None)
            workspace["global"]["workspaceIds"] = [x for x in workspace["global"]["workspaceIds"] if x != wid]
        if old_workspace_ids and target_id not in workspace["global"]["workspaceIds"]:
            workspace["global"]["workspaceIds"].append(target_id)

        tmp_ws = workspace_file.with_name(workspace_file.name + ".migrating")
        tmp_ws.write_text(json.dumps(workspace, indent=2) + "\n")
        os.chmod(tmp_ws, workspace_file.stat().st_mode & 0o777)
        tmp_ws.replace(workspace_file)
    except Exception as exc:  # best-effort rollback from the backup
        print(f"ERROR: {exc}\nRolling back from {backup_root} ...")
        for (src, dst) in reversed(moved):
            if dst.exists() and not src.exists():
                src.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(dst), str(src))
        # Restore every old session folder from the full pre-run backup copy.
        backup_sessions = backup_root / "sessions" / old_dir.name
        if backup_sessions.is_dir():
            for backup_src in backup_sessions.iterdir():
                restored = old_dir / backup_src.name
                if restored.exists():
                    shutil.rmtree(restored)
                shutil.copytree(backup_src, restored)
        shutil.copy2(backup_root / "workspace.json", workspace_file)
        print("Rollback done. No workspace changes remain.")
        return 1

    # Verify.
    check = json.loads(workspace_file.read_text())
    check_sessions = check["tables"]["workspaces"][target_id]["sessionIds"]
    missing = [sid for sid in migrated_ids if sid not in check_sessions]
    if missing:
        print(f"Verification failed: workspace is missing {missing}")
        return 1
    for _, dst, sid, _, logs in planned:
        for log in session_logs(dst):
            raw = decode_log(log, zstd)
            header = json.loads(raw[: raw.find(b"\n")])
            if header.get("cwd") != NEW_CWD:
                print(f"Verification failed: {dst.name} still has cwd {header.get('cwd')!r}")
                return 1
    print(f"Migrated {len(planned)} sessions into workspace '{target.get('title')}' ({target_id}).")
    print("Old project dir is now empty: " + (str(old_dir) if old_dir.exists() else "(removed)"))
    print("Backup: " + str(backup_root))
    print("Relaunch DeepSeek Harness now.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
