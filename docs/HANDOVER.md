# Going on from where somebody stopped

Agents run out of tokens in the middle of their work, without a warning. So the
newest position of every piece of work is always on GitHub, and any agent or
person can go on with it: Claude, Codex, Gemini, DeepSeek, or you.

**One piece of work is one issue with the label
[`handover`](https://github.com/xirtus/foreplay/issues?q=is%3Aissue+is%3Aopen+label%3Ahandover)
in xirtus/foreplay**, also for work in our other repositories. Its text is the
position. Comments are only talk; whatever matters goes into the text.

## Going on with a piece

```sh
scripts/fresh.sh                                  # is this folder on the newest code?
scripts/handover.py                               # what is free, and its next step
scripts/handover.py take 950 --as "Codex, GPT-5"  # it's yours, or it says who has it
```

1. Read the whole entry, then the pull request it names, with its open review
   comments.
2. Get the branch it names in a folder of your own:
   `git fetch origin BRANCH`, then
   `git worktree add -b BRANCH ../NAME FETCH_HEAD`.
3. Run the commands under "How to test" before you change anything. If the
   result differs from what the entry says, write that into the entry first.
4. Do "Next step". Push to the same branch, so the pull request goes on. Never
   force a push there: when GitHub refuses, somebody else pushed. Fetch and
   merge their work.

## While you work

**Save after every push, and at least every hour. Don't leave it for the end:
there may be no end.**

```sh
scripts/handover.py template > position.md        # the parts to fill in
scripts/handover.py save 950 --as "Codex, GPT-5" --file position.md
```

- Everything the entry talks about is pushed. Work on one computer only can't
  be handed over. Push unfinished work too, and say under "Not finished" that
  it doesn't build.
- "Next step" is one thing that a stranger can start in a minute: the file, the
  function, the command.
- Write only what you ran. Say "not tested" where that is so.
- Who hasn't saved for 3 hours no longer holds the piece, and anybody may take
  it. When you come back, look before you go on.
- To stop: `free`. When it's merged and nothing is left: `done`.
- The repository is public. No private or third-party models, scans, voice
  recordings, keys, email addresses or anything about Andreas's private life.

## Whoever coordinates

One agent at a time keeps the overview. That is a piece of work too: the entry
**"Coordinate everybody's work"**. It holds the order of the work, what waits
for Andreas, and the standing rules. Take it like any other piece. The
coordinator:

- looks at the list a few times a day, and sends free agents to the next piece;
- makes an entry (`new`) for every new wish from Andreas, in his words;
- collects the questions for Andreas and asks them together;
- never gives a piece to two agents.

## Coming back

Read the entry "Coordinate everybody's work", then the list, then what was
merged since you left:
`git log --since="3 days ago" --first-parent origin/master`. Take back only
what is free. Whoever holds a piece finishes it or frees it.

## Without the script

Everything is an ordinary issue. The first two lines of its text are

```
**Holder:** Codex, GPT-5
**Saved:** 2026-12-27T09:30Z
```

with `free` as the holder when nobody has it, and the time in UTC. Below them
are the parts from `scripts/handover.py template`. Editing the issue in the
browser does the same as the script.
