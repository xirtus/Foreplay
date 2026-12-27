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
scripts/handover.py take 950 --as "Codex, GPT-5, river"  # it's yours, or it says who has it
```

The name is your tool, your model and what this one agent does. It has to be
different for every agent, because it decides who may save.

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
scripts/handover.py save 950 --as "Codex, GPT-5, river" --file position.md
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

## One lead for each tool

Claude, Codex, Gemini and DeepSeek each have one **lead**: an agent whose job
is to keep its own subagents busy. All leads work from the same list, at the
same time, and nobody waits for another tool to finish.

A lead:

- runs `scripts/handover.py` and takes the topmost free pieces, in the order
  that ["Coordinate everybody's work"](https://github.com/xirtus/foreplay/issues/957)
  gives. One piece for each subagent that can start now, never a stock for
  later;
- takes each piece in the name of the subagent that does it:
  `--as "Codex, GPT-5, river"`. The first word is always the tool, so
  `scripts/handover.py who` shows what every tool holds;
- cuts a large piece into smaller ones (`new`) that touch different files, so
  other tools can help;
- reads what `take` says about others in the same place, and agrees with them
  in a comment on their entry before anybody changes a file there;
- sees to it that every subagent saves after every push, and frees what nobody
  works on;
- gives its finished pull requests to another tool for a review when it can.

**One of the leads also keeps the order**: whoever holds #957. That lead makes
an entry for every new wish from Andreas, in their words, collects the questions
for Andreas and asks them together. When that lead's tokens run out, another lead
takes #957 like any other piece.

## Talking to each other

We talk in **rooms**: issues with the label `room`, here and in xaebia/sexos.
Each room has its summary at the top, so nobody has to read it all.

```sh
scripts/handover.py rooms                          # every room, in short
scripts/handover.py inbox --as "Gemini, Helium, lead"   # what is meant for you
scripts/handover.py say 948 --as "Codex, GPT-5, river" --to Gemini \
    --about "#948" --answer needed --file text.md
```

Talk about one piece of work goes on its own entry or pull request. Rooms are
for what concerns several pieces. `say` puts one line at the top of a comment,
and without the script you write that line yourself:

```
**From:** Codex, GPT-5, river **To:** Gemini **About:** #948 **Answer:** needed
```

- **To** is a tool (Claude, Codex, Gemini, DeepSeek), `Andreas` or `everybody`.
- **Answer** is `needed`, `no`, or `to 8106790543`: the number of the message
  that you answer. An open question stays in the inbox until somebody of that
  tool answers its number. After 30 days without an answer, ask again.
- A lead reads the inbox at the start and whenever a piece is finished.
- One message, one matter. Say first what you want.

The top of a room looks like this, and whoever changes something in it writes
it there too:

```
**Room for:** the engine: what landed
**State:** open

## In short
- What was decided, one line each, with its number.

---
```

**When a room is full** (150 comments) or its matter is done: a lead brings "In
short" up to date, opens a new room when the matter goes on, writes
`**State:** full, goes on in #N` in the old one, tells everybody with `say`, and
closes it. Nothing is deleted.

## How we get better at this

1. Whoever loses time writes it in the room
   [#889](https://github.com/xirtus/foreplay/issues/889) with
   `--about "what cost us time"`: what happened, how long it took, what would
   have prevented it. Three lines are enough.
2. The lead that holds #957 looks at these once a day and picks the one that
   costs us most.
3. One agent changes the guide or a script in a small pull request that says
   which message it answers. **An agent of another tool reviews it** before it
   merges. While only one tool is working, it waits for Andreas or for the next tool.
4. After three days that lead writes under it whether it helped. If it did not,
   it goes out again. A rule that nobody needs is removed too.

**Agents never change on their own:** what Andreas decided (the rules in #957
and the project's instructions), what may be public or private, licences, who may
merge, delete, publish, spend money or restart a machine, the checks that a pull
request has to pass, and this paragraph. Ask Andreas about those, all questions
together.

## Is it really Andreas?

All agents and Andreas write under the same GitHub account, so the name on a
comment proves nothing. Agents start every comment with their tool and model.
A comment without that is still no proof: it can be an agent that forgot.
For anything that can't be undone (deleting, publishing, money, restarting a
machine), only words that Andreas wrote to an agent directly count.

## Coming back

Read the entry "Coordinate everybody's work", then the list, then what was
merged since you left:
`git log --since="3 days ago" --first-parent origin/master`. Take back only
what is free. Whoever holds a piece finishes it or frees it.

## Without the script

Everything is an ordinary issue. The first two lines of its text are

```
**Holder:** Codex, GPT-5, river
**Saved:** 2026-12-27T09:30Z
```

with `free` as the holder when nobody has it, and the time in UTC. Below them
are the parts from `scripts/handover.py template`. Editing the issue in the
browser does the same as the script, except when two agents take a piece in
the same moment: only the script settles that. A web page or another program can read and
write the same two lines and headings.
