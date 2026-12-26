#!/usr/bin/env bash
# Are you working on the newest code?
#
#   scripts/fresh.sh          how far this copy is behind, and whether somebody
#                             changed a file you are working on
#   scripts/fresh.sh --take   bring the newest code in, if nothing collides
#
# Run it before you start, every few hours, and before you push. It never
# throws work away: when something would collide it changes nothing and names
# the files. Works in any git repository, on Linux and on macOS.
#
# Exit status: 0 up to date, 1 behind, 2 behind and somebody changed the same
# files, 3 GitHub could not be reached.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 3

take=
case "${1:-}" in
    --take) take=1 ;;
    "") ;;
    *) sed -n '2,15p' "$0"; exit 64 ;;
esac

# The branch everybody works from. Asked for each time, as it can change.
trunk="$(git ls-remote --symref origin HEAD 2>/dev/null | awk '$1 == "ref:" { sub("refs/heads/", "", $2); print $2 }')"
if [ -z "$trunk" ] || ! git fetch -q origin "+refs/heads/$trunk:refs/remotes/origin/$trunk"; then
    echo "Could not reach GitHub, so nobody knows how old this copy is." >&2
    exit 3
fi
new="origin/$trunk"
# A short clone, as the cloud makes them, can't see where the two last met.
if [ "$(git rev-parse --is-shallow-repository)" = true ] && ! git merge-base HEAD "$new" >/dev/null; then
    git fetch -q --unshallow origin "+refs/heads/$trunk:refs/remotes/origin/$trunk" || exit 3
fi
here="$(git branch --show-current)"
here="${here:-no branch}"
behind="$(git rev-list --count "HEAD..$new")"
dirty="$(git status --porcelain --untracked-files=no | wc -l | tr -d ' ')"

if [ "$behind" = 0 ]; then
    echo "Up to date: your copy ($here) has everything on $trunk."
    exit 0
fi

base="$(git merge-base HEAD "$new")" || {
    echo "$here shares no history with $trunk." >&2
    exit 2
}
echo "Your copy ($here) is $behind commits behind the newest $trunk; they last met on $(git log -1 --format=%cd --date=short "$base")."

# Files changed on both sides: here (committed or not) and on the trunk.
both="$(comm -12 \
    <({ git diff --name-only "$base"; git ls-files --others --exclude-standard; } | sort -u) \
    <(git diff --name-only "$base" "$new" | sort -u))"
if [ -n "$both" ]; then
    echo "Changed here and on $trunk too:"
    echo "$both" | head -20 | sed 's/^/  /'
    more=$(($(echo "$both" | wc -l) - 20))
    [ "$more" -gt 0 ] && echo "  and $more more"
fi

if [ -z "$take" ]; then
    echo "Bring it in: scripts/fresh.sh --take"
    [ -n "$both" ] && exit 2
    exit 1
fi

# A trial merge that touches no file, then the real one.
if ! trial="$(git merge-tree --write-tree --name-only --no-messages HEAD "$new" 2>/dev/null)"; then
    echo "Nothing changed. These files need a person or an agent to join them:" >&2
    echo "$trial" | sed 1d | sed 's/^/  /' >&2
    echo "Do it with: git merge $new" >&2
    exit 2
fi
if ! said="$(git merge --no-edit "$new" 2>&1)"; then
    # Git refuses by itself, before it changes anything, when a file with
    # unsaved work would be overwritten.
    echo "$said" >&2
    echo "Nothing changed. Commit your work first ($dirty files), then run this again." >&2
    exit 2
fi
echo "Done: your copy ($here) now has everything on $trunk."
