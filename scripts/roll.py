#!/usr/bin/env python3
"""Which of our own repositories does this one use, and how old are they?

  scripts/roll.py                 list every one, with how many versions are used
  scripts/roll.py --check         fail when one is used in two versions at once
  scripts/roll.py --to matsynth   move every use of it to its newest version

One repository, one version: two versions of the same one in a game are built
twice, and a person's skin then doesn't get what the island's rock already has.
Entries marked `# hold: why` stay where they are.
"""
import argparse
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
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
    for name in names:
        for n, line in enumerate((ROOT / name).read_text().splitlines()):
            if line.lstrip().startswith("#"):
                continue
            for m in USE.finditer(line):
                yield name, n, m, "# hold:" in line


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


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--check", action="store_true")
    ask.add_argument("--to", metavar="REPO")
    args = ask.parse_args()

    by_repo = {}
    for use in uses():
        by_repo.setdefault(use[2]["repo"].lower(), []).append(use)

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
            state = "newest" if commit and head.startswith(commit) else "older"
            held = " (held)" if all(h for _, h in where) else ""
            print(f"  {version[:12]:12}  {state:6}{held}  {', '.join(n for n, _ in where)}")
    if split:
        print("Used in more than one version: " + ", ".join(split), file=sys.stderr)
        if args.check:
            sys.exit(1)


if __name__ == "__main__":
    main()
