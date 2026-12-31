#!/usr/bin/env python3
"""Which of our own repositories does this one use, and how old are they?

  scripts/roll.py                 list every one, with how many versions are used
  scripts/roll.py --check         fail when one is used in two versions at once
  scripts/roll.py --to mapsynth   move every use of it to its newest version
  scripts/roll.py --ecosystem     read-only status across sibling repositories

One repository, one version: two versions of the same one in a game are built
twice, and a person's skin then doesn't get what the island's rock already has.
Entries marked `# hold: why` stay where they are.
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
ECOSYSTEM_REPOS = [
    "xirtus/savile",
    "xirtus/mapsynth",
    "xirtus/neptune",
    "xirtus/causeway",
    "xirtus/genny",
    "xirtus/Zebra",
    "xirtus/ursula",
    "xirtus/Moan",
    "xirtus/soma",
    "xirtus/vox",
]
USE = re.compile(
    r'git = "https://github\.com/(?P<repo>xirtus/[\w.-]+?)(?:\.git)?"'
    r'(?P<between>[^}\n]*?)(?P<kind>rev|tag) = "(?P<at>[^"]+)"'
)


def uses():
    """Every pinned use of one of our repositories: (file, line number, match, held)."""
    names = subprocess.run(
        ["git", "ls-files", "Cargo.toml", "*/Cargo.toml"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout.split()
    skipped = 0
    for name in names:
        path = ROOT / name
        if not path.is_file():
            skipped += 1
            continue
        for n, line in enumerate(path.read_text().splitlines()):
            if line.lstrip().startswith("#"):
                continue
            for m in USE.finditer(line):
                yield name, n, m, "# hold:" in line
    if skipped:
        print(f"note: skipped {skipped} Cargo.toml file(s) not present in this checkout.", file=sys.stderr)


def newest(repo):
    out = subprocess.run(
        ["git", "ls-remote", f"https://github.com/{repo}", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.split()
    return out[0]


def tag_commit(repo, tag):
    out = subprocess.run(
        ["git", "ls-remote", f"https://github.com/{repo}", f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}"],
        check=True, capture_output=True, text=True,
    ).stdout.split()
    return out[-2] if out else None


def gh_json(path):
    run = subprocess.run(
        ["gh", "api", path],
        capture_output=True, text=True,
    )
    if run.returncode or not run.stdout.strip():
        return None
    return json.loads(run.stdout)


def format_compare(info):
    if not info:
        return "unknown"
    status = info.get("status")
    ahead = int(info.get("ahead_by", 0))
    behind = int(info.get("behind_by", 0))
    if status == "identical" or (ahead == 0 and behind == 0):
        return "newest"
    if status == "behind":
        return f"behind {behind}"
    if status == "ahead":
        return f"ahead {ahead}"
    if status == "diverged":
        return f"diverged +{ahead}/-{behind}"
    return status or "unknown"


def compare_commits(repo, head, commit):
    if not commit:
        return "unknown"
    if head and head.startswith(commit):
        return "newest"
    info = gh_json(f"repos/{repo}/compare/{head}...{commit}")
    return format_compare(info)


def show_ecosystem(by_repo):
    print(f"{'REPO':<18} {'BRANCH':<8} {'HEAD':<12} {'PUSHED':<12} {'PINNED':<14} STATE")
    errors = 0
    for repo in ECOSYSTEM_REPOS:
        meta = gh_json(f"repos/{repo}")
        if not meta:
            print(f"{repo:<18} {'?':<8} {'?':<12} {'?':<12} {'-':<14} unreachable")
            errors += 1
            continue
        full_name = meta.get("full_name", repo)
        branch = meta.get("default_branch", "main")
        pushed = (meta.get("pushed_at") or "")[:10] or "?"
        commit_info = gh_json(f"repos/{full_name}/commits/{branch}")
        head = (commit_info or {}).get("sha", "")
        short_head = head[:10] if head else "?"
        archived = " (archived)" if meta.get("archived") else ""

        pinned = by_repo.get(repo.lower(), [])
        if not pinned:
            print(f"{full_name:<18} {branch:<8} {short_head:<12} {pushed:<12} {'-':<14} standalone{archived}")
            continue
        versions = sorted({u[2]["at"] for u in pinned})
        for version in versions:
            commit = version if re.fullmatch(r"[0-9a-f]{7,40}", version) else tag_commit(full_name, version)
            state = compare_commits(full_name, head, commit) if head else "unknown"
            print(f"{full_name:<18} {branch:<8} {short_head:<12} {pushed:<12} {version[:12]:<14} {state}{archived}")
    return 1 if errors else 0


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--check", action="store_true")
    ask.add_argument("--to", metavar="REPO")
    ask.add_argument("--ecosystem", action="store_true", help="read-only status across sibling repositories")
    args = ask.parse_args()

    by_repo = {}
    for use in uses():
        by_repo.setdefault(use[2]["repo"].lower(), []).append(use)

    if args.ecosystem:
        sys.exit(show_ecosystem(by_repo))

    if args.to:
        wanted = [r for r in by_repo if r.split("/")[1] == args.to.lower()]
        if not wanted:
            sys.exit(f"Nothing here uses {args.to}.")
        head = newest(wanted[0])
        moved = 0
        for name in {u[0] for u in by_repo[wanted[0]]}:
            lines = (ROOT / name).read_text().splitlines(keepends=True)
            for where, n, m, held in by_repo[wanted[0]]:
                if where != name or held or m["at"] == head:
                    continue
                old = m[0]
                lines[n] = lines[n].replace(old, old[: old.rindex(m["kind"])] + f'rev = "{head}"')
                moved += 1
            (ROOT / name).write_text("".join(lines))
        print(f"{args.to}: {moved} moved to {head[:10]}. Build and test before you push.")
        return

    split = []
    for repo, found in sorted(by_repo.items()):
        at = {}
        for name, _, m, held in found:
            at.setdefault(m["at"], []).append((name, held))
        free = {v for v, where in at.items() if not all(h for _, h in where)}
        if len(free) > 1:
            split.append(repo)
        if args.check:
            continue
        head = newest(repo)
        print(repo)
        for version, where in at.items():
            commit = version if re.fullmatch(r"[0-9a-f]{7,40}", version) else tag_commit(repo, version)
            state = compare_commits(repo, head, commit)
            held = " (held)" if all(h for _, h in where) else ""
            print(f"  {version[:12]:12}  {state:18}{held}  {', '.join(n for n, _ in where)}")
    if split:
        print("Used in more than one version: " + ", ".join(split), file=sys.stderr)
        if args.check:
            sys.exit(1)


if __name__ == "__main__":
    main()
