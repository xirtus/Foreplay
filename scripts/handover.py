#!/usr/bin/env python3
"""Where every piece of work stands, so that anybody can go on with it.

One piece of work is one GitHub issue in xirtus/foreplay with the label
"handover". Its text is the newest position: what works, what is unfinished,
the exact next step. Work in all of our repositories is listed there.

  scripts/handover.py                       list every piece, and which are free
  scripts/handover.py show 950              read one
  scripts/handover.py take 950 --as "Codex, GPT-5"
                                            it's yours, unless somebody has it
  scripts/handover.py save 950 --as "Codex, GPT-5" --file position.md
                                            write the newest position
  scripts/handover.py free 950 --as "Codex, GPT-5" [--file position.md]
                                            stop: anybody may go on with it
  scripts/handover.py done 950 --as "Codex, GPT-5" --note "merged as PR 960"
  scripts/handover.py new --as "Codex, GPT-5" --title "Fix the river" --file position.md
                                            a new piece, held by you
  scripts/handover.py template              an empty position to fill in

Tokens run out without a warning, so save after every push, not at the end.
Who has not saved for 3 hours no longer holds the piece, and anybody may take
it. Needs Python 3.9 and the gh command. The guide is docs/HANDOVER.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = "xirtus/foreplay"
LABEL = "handover"
STALE = dt.timedelta(hours=3)
FREE = "free"

SECTIONS = [
    "Goal",
    "Where the code is",
    "Works now",
    "Not finished",
    "Next step",
    "How to test",
    "Do not touch",
    "Waiting for Andreas",
]

TEMPLATE = """\
## Goal
What Andreas wants, in one or two sentences.

## Where the code is
Repository, branch, last pushed commit, pull request. Everything is pushed.

## Works now
What was checked, and how.

## Not finished
What is missing or broken, and what was tried and did not work.

## Next step
The one thing to do first: file, function, command.

## How to test
The exact commands, and which failures are already on master.

## Do not touch
What belongs to others, and what must not change.

## Waiting for Andreas
Nothing.
"""

# The repository is public. These never belong in an entry.
PRIVATE = [
    (re.compile(r"[\w.+-]+@(?!users\.noreply\.github\.com)[\w-]+\.[\w.-]+"), "an email address"),
    (re.compile(r"\b(?:gh[pousr]_\w{20,}|github_pat_\w{20,}|sk-[\w-]{20,})"), "a key"),
    (re.compile(r"/mnt/project-files|\bcmsg_\w+"), "a place only Claude can open"),
]


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def api(path: str, method: str = "GET", data: dict | None = None):
    command = ["gh", "api", "-X", method, path]
    if data is not None:
        command += ["--input", "-"]
    run = subprocess.run(
        command,
        input=json.dumps(data) if data is not None else None,
        capture_output=True,
        text=True,
    )
    if run.returncode:
        sys.exit(f"GitHub refused {method} {path}: {run.stderr.strip() or run.stdout.strip()}")
    return json.loads(run.stdout) if run.stdout.strip() else None


def split(body: str) -> tuple[str, dt.datetime | None, str]:
    """The holder, when they last saved, and the position itself."""
    body = (body or "").replace("\r\n", "\n")
    holder = re.search(r"^\*\*Holder:\*\* (.+)$", body, re.M)
    saved = re.search(r"^\*\*Saved:\*\* (\S+)", body, re.M)
    when = None
    if saved:
        try:
            when = dt.datetime.strptime(saved[1], "%Y-%m-%dT%H:%MZ").replace(tzinfo=dt.timezone.utc)
        except ValueError:
            pass
    start = body.find("\n## ")
    if body.startswith("## "):
        position = body
    else:
        position = body[start + 1 :] if start >= 0 else ""
    return (holder[1].strip() if holder else FREE), when, position


def join(holder: str, position: str) -> str:
    stamp = now().strftime("%Y-%m-%dT%H:%MZ")
    return f"**Holder:** {holder}\n**Saved:** {stamp}\n\n{position.strip()}\n"


def holds(body: str) -> str | None:
    """Who holds a piece right now. None when it is free or its holder went quiet."""
    holder, when, _ = split(body)
    if holder == FREE or when is None or now() - when > STALE:
        return None
    return holder


def problems(position: str) -> list[str]:
    found = [f"it holds {what}, and this repository is public" for rule, what in PRIVATE if rule.search(position)]
    for name in SECTIONS:
        part = re.search(rf"^## {re.escape(name)}\s*\n(.*?)(?=^## |\Z)", position, re.M | re.S)
        if part is None or not part[1].strip():
            found.append(f"the part '## {name}' is missing or empty")
    return found


def read_position(path: str) -> str:
    text = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
    wrong = problems(text)
    if wrong:
        sys.exit("Not saved:\n  " + "\n  ".join(wrong))
    return text


def issue(number: int) -> dict:
    found = api(f"repos/{REPO}/issues/{number}")
    if LABEL not in [label["name"] for label in found["labels"]]:
        sys.exit(f"#{number} is not a handover entry.")
    return found


def pieces() -> list[dict]:
    found, page = [], 1
    while True:
        part = api(f"repos/{REPO}/issues?labels={LABEL}&state=open&per_page=100&page={page}")
        found += [item for item in part if "pull_request" not in item]
        if len(part) < 100:
            return found
        page += 1


def ago(when: dt.datetime | None) -> str:
    if when is None:
        return "never saved"
    minutes = int((now() - when).total_seconds() // 60)
    if minutes < 90:
        return f"saved {minutes} min ago"
    return f"saved {minutes // 60} h ago"


def show_list() -> None:
    found = pieces()
    free = [item for item in found if holds(item["body"]) is None]
    held = [item for item in found if holds(item["body"]) is not None]
    for title, items in (("FREE, take one", free), ("HELD", held)):
        print(f"{title}: {len(items)}")
        for item in items:
            holder, when, position = split(item["body"])
            who = "" if holder == FREE else f", {'was ' if items is free else ''}{holder}"
            print(f"  #{item['number']} {item['title']}  ({ago(when)}{who})")
            step = re.search(r"^## Next step\s*\n+(.+)$", position, re.M)
            if step:
                print(f"      next: {step[1][:150]}")


def must_hold(found: dict, me: str) -> None:
    holder, _, _ = split(found["body"])
    if holder != me:
        sys.exit(f"#{found['number']} is held by: {holder}. Take it first.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="?", default="list",
                        choices=["list", "show", "take", "save", "free", "done", "new", "template"])
    parser.add_argument("number", nargs="?", type=int)
    parser.add_argument("--as", dest="me", help="your tool and model")
    parser.add_argument("--file", help="the position, or - to read it from the input")
    parser.add_argument("--title")
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    if args.what == "list":
        return show_list()
    if args.what == "template":
        return print(TEMPLATE, end="")
    if args.what != "new" and args.number is None:
        parser.error("give the number of the piece")
    if args.what == "show":
        found = issue(args.number)
        return print(f"# {found['title']}\n{found['html_url']}\n\n{found['body']}")

    me = " ".join((args.me or "").split())
    if not me or me == FREE:
        parser.error('say who you are: --as "Codex, GPT-5"')

    if args.what == "new":
        if not args.title or not args.file:
            parser.error("a new piece needs --title and --file")
        made = api(f"repos/{REPO}/issues", "POST",
                   {"title": args.title, "body": join(me, read_position(args.file)), "labels": [LABEL]})
        return print(made["html_url"])

    found = issue(args.number)
    path = f"repos/{REPO}/issues/{args.number}"
    _, _, position = split(found["body"])

    if args.what == "take":
        other = holds(found["body"])
        if other and other != me:
            sys.exit(f"#{args.number} is held by: {other}. Choose another one.")
        api(path, "PATCH", {"body": join(me, position)})
        time.sleep(4)  # two agents can take the same piece in the same moment
        if split(issue(args.number)["body"])[0] != me:
            sys.exit("Somebody else took it in the same moment. Choose another one.")
        api(f"{path}/comments", "POST", {"body": f"**{me}** goes on with this from here."})
        return print(f"#{args.number} is yours.\n\n{position}")

    must_hold(found, me)
    if args.what == "save":
        if not args.file:
            parser.error("save needs --file")
        api(path, "PATCH", {"body": join(me, read_position(args.file))})
        return print(f"Saved #{args.number}.")
    if args.what == "free":
        if args.file:
            position = read_position(args.file)
        api(path, "PATCH", {"body": join(FREE, position)})
        return print(f"#{args.number} is free.")
    if not args.note:
        parser.error("done needs --note: what came of it, with the pull request")
    api(f"{path}/comments", "POST", {"body": f"**{me}**: done. {args.note}"})
    api(path, "PATCH", {"state": "closed"})
    print(f"#{args.number} is done.")


if __name__ == "__main__":
    main()
