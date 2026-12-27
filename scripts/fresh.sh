#!/usr/bin/env bash
# Are you working on the newest code?
#
#   scripts/fresh.sh          how far this copy is behind, and whether somebody
#                             changed a file you are working on
#   scripts/fresh.sh --take   bring the newest code in, if nothing collides
#   scripts/fresh.sh --new [--with-docs] codex/water-foam
#                             a clean folder of your own on the newest code
#                             (sparse-checkout excluding docs/ by default; pass
#                             --with-docs to include docs/)
#   scripts/fresh.sh --reap [--dry-run] [--yes]
#                             list merged/clean worktrees and /tmp/target-*
#                             older than 6h with exact reclaimable GiB
#                             (dry-run by default; never deletes without --yes)
#   scripts/fresh.sh --who [path ...]
#                             who else works on these paths, or on the files
#                             you changed: open pull requests, what landed
#                             lately, which pieces of work name it, and what
#                             was said about it
#                             (needs the gh command)
#   scripts/fresh.sh --done   remove the folder --new made, once it is pushed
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
with_docs=
reap_dry_run=
reap_yes=
branch_arg=
ask="${1:-}"
[ $# -gt 0 ] && shift
case "$ask" in
    --take) take=1 ;;
    "" | --who | --done) ;;
    --new)
        while [ $# -gt 0 ]; do
            case "$1" in
                --with-docs) with_docs=1 ;;
                -*) echo "Unknown option for --new: $1" >&2; exit 64 ;;
                *)
                    if [ -n "$branch_arg" ]; then
                        echo "Name only one branch: scripts/fresh.sh --new [--with-docs] <your name>/<what you do>" >&2
                        exit 64
                    fi
                    branch_arg="$1" ;;
            esac
            shift
        done
        if ! [[ "$branch_arg" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]]; then
            echo "Name it like this: scripts/fresh.sh --new [--with-docs] <your name>/<what you do>" >&2
            exit 64
        fi ;;
    --reap)
        while [ $# -gt 0 ]; do
            case "$1" in
                --dry-run) reap_dry_run=1 ;;
                --yes) reap_yes=1 ;;
                *) echo "Unknown option for --reap: $1" >&2; exit 64 ;;
            esac
            shift
        done
        # Dry-run always wins and is also the default when --yes is omitted.
        [ -z "$reap_yes" ] && reap_dry_run=1 ;;
    *) sed -n '2,/^set /p' "$0" | sed '$d'; exit 64 ;;
esac

# Remove a folder made by --new. Nothing that is only here may be lost, so
# every change has to be committed and every commit has to be on GitHub.
if [ "$ask" = --done ]; then
    here="$PWD"
    main="$(git worktree list --porcelain | awk 'NR == 1 { sub("worktree ", ""); print }')"
    if [ "$here" = "$main" ]; then
        echo "This is the main folder, not one made by --new. It stays." >&2
        exit 2
    fi
    if [ -n "$(git status --porcelain)" ]; then
        echo "Not removed: this folder has work that isn't committed." >&2
        git status --short | head -20 >&2
        exit 2
    fi
    if ! git fetch -q origin; then
        echo "Not removed: GitHub could not be reached, so nobody knows if your work is there." >&2
        exit 3
    fi
    if [ -z "$(git branch -r --contains HEAD)" ]; then
        echo "Not removed: your last commits aren't on GitHub yet. Push them first." >&2
        exit 2
    fi
    branch="$(git branch --show-current)"
    cd "$main" && git worktree remove "$here" || exit
    # Every commit of it is on GitHub, as checked above. Without this the same
    # name could not be used again.
    [ -n "$branch" ] && git branch -q -D "$branch"
    echo "Removed $here. Its work is on GitHub."
    exit 0
fi

# Reap merged/clean worktrees and stale /tmp/target-* directories older than 6h.
# Dry-run is purely read-only (no git fetch, no git worktree prune, no deletions).
if [ "$ask" = --reap ]; then
    trunk=""
    if [ -z "$reap_dry_run" ]; then
        trunk="$(git ls-remote --symref origin HEAD 2>/dev/null | awk '$1 == "ref:" { sub("refs/heads/", "", $2); print $2 }')"
        if [ -z "$trunk" ] || ! git fetch -q origin "+refs/heads/$trunk:refs/remotes/origin/$trunk"; then
            echo "Could not reach GitHub; refusing to delete without fresh origin/$trunk." >&2
            exit 3
        fi
    else
        trunk="$(git symbolic-ref --short refs/remotes/origin/HEAD 2>/dev/null | sed 's|^origin/||')"
        if [ -z "$trunk" ]; then
            if git show-ref --verify --quiet refs/remotes/origin/master; then
                trunk="master"
            elif git show-ref --verify --quiet refs/remotes/origin/main; then
                trunk="main"
            fi
        fi
    fi

    ref=""
    [ -n "$trunk" ] && git show-ref --verify --quiet "refs/remotes/origin/$trunk" && ref="origin/$trunk"
    here="$PWD"
    wt_candidates=()
    wt_kib=()
    wt_total_kib=0
    main_wt=""
    wt_path=""
    wt_head=""
    wt_locked=0

    process_wt() {
        [ -z "$wt_path" ] && return
        if [ -z "$main_wt" ]; then
            main_wt="$wt_path"
            return
        fi
        [ "$wt_path" = "$here" ] && return
        [ "$wt_locked" -eq 1 ] && return
        [ ! -d "$wt_path" ] && return
        [ -z "$ref" ] || [ -z "$wt_head" ] && return
        if ! git merge-base --is-ancestor "$wt_head" "$ref" 2>/dev/null; then
            return
        fi
        if [ -n "$(git -C "$wt_path" status --porcelain 2>/dev/null)" ]; then
            return
        fi
        kib="$(du -sk "$wt_path" 2>/dev/null | awk '{print $1}')"
        kib="${kib:-0}"
        wt_candidates+=("$wt_path")
        wt_kib+=("$kib")
        wt_total_kib=$((wt_total_kib + kib))
    }

    while IFS= read -r line || [ -n "$line" ]; do
        case "$line" in
            "worktree "*)
                process_wt
                wt_path="${line#worktree }"
                wt_head=""
                wt_locked=0 ;;
            "HEAD "*) wt_head="${line#HEAD }" ;;
            locked*) wt_locked=1 ;;
            "")
                process_wt
                wt_path=""
                wt_head=""
                wt_locked=0 ;;
        esac
    done < <(git worktree list --porcelain)
    process_wt

    target_candidates=()
    target_kib=()
    target_age_h=()
    target_total_kib=0
    while IFS=$'\t' read -r path age_h; do
        [ -z "$path" ] && continue
        kib="$(du -sk "$path" 2>/dev/null | awk '{print $1}')"
        kib="${kib:-0}"
        target_candidates+=("$path")
        target_kib+=("$kib")
        target_age_h+=("$age_h")
        target_total_kib=$((target_total_kib + kib))
    done < <(python3 - <<'PY'
import glob
import os
import time

cutoff = 6 * 3600
now = time.time()
for path in sorted(glob.glob("/tmp/target-*")):
    if os.path.islink(path) or not os.path.isdir(path):
        continue
    newest = os.lstat(path).st_mtime
    try:
        with os.scandir(path) as it:
            for entry in it:
                try:
                    newest = max(newest, entry.stat(follow_symlinks=False).st_mtime)
                    if entry.is_dir(follow_symlinks=False):
                        with os.scandir(entry.path) as sub:
                            for child in sub:
                                try:
                                    newest = max(newest, child.stat(follow_symlinks=False).st_mtime)
                                except OSError:
                                    pass
                except OSError:
                    pass
    except OSError:
        continue
    age = now - newest
    if age > cutoff:
        print(f"{path}\t{age / 3600:.2f}")
PY
    )

    fmt_gib() {
        awk -v k="$1" 'BEGIN { printf "%.3f", k / 1048576 }'
    }

    echo "Reap scan (ref: ${ref:-none}):"
    if [ "${#wt_candidates[@]}" -eq 0 ]; then
        echo "  Merged/clean worktrees: 0"
    else
        echo "  Merged/clean worktrees: ${#wt_candidates[@]}"
        for i in "${!wt_candidates[@]}"; do
            echo "    [worktree] $(fmt_gib "${wt_kib[$i]}") GiB  merged+clean  ${wt_candidates[$i]}"
        done
    fi
    if [ "${#target_candidates[@]}" -eq 0 ]; then
        echo "  Stale /tmp/target-* (>6h): 0"
    else
        echo "  Stale /tmp/target-* (>6h): ${#target_candidates[@]}"
        for i in "${!target_candidates[@]}"; do
            echo "    [tmp-target] $(fmt_gib "${target_kib[$i]}") GiB  age=${target_age_h[$i]}h  ${target_candidates[$i]}"
        done
    fi
    total_kib=$((wt_total_kib + target_total_kib))
    echo "Summary:"
    echo "  Worktrees: $(fmt_gib "$wt_total_kib") GiB (${#wt_candidates[@]})"
    echo "  /tmp/target-* (>6h): $(fmt_gib "$target_total_kib") GiB (${#target_candidates[@]})"
    echo "  Total reclaimable: $(fmt_gib "$total_kib") GiB"

    if [ -n "$reap_dry_run" ]; then
        echo "Dry run: nothing deleted. Re-run with --reap --yes to delete listed items."
        exit 0
    fi

    for wt in "${wt_candidates[@]}"; do
        echo "Removing worktree: $wt"
        git worktree remove "$wt" || echo "  skipped (failed to remove cleanly): $wt" >&2
    done
    for path in "${target_candidates[@]}"; do
        case "$path" in
            /tmp/target-*)
                if [ ! -L "$path" ] && [ -d "$path" ]; then
                    echo "Removing stale target: $path"
                    rm -rf -- "$path"
                fi ;;
        esac
    done
    exit 0
fi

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

# A folder of your own beside the main one. What the main folder has open, or
# how old it is, doesn't matter: this one starts from GitHub's newest code.
if [ "$ask" = --new ]; then
    main="$(git worktree list --porcelain | awk 'NR == 1 { sub("worktree ", ""); print }')"
    home="$main-work"
    dir="$home/${branch_arg//\//-}"
    if [ -n "$with_docs" ]; then
        if ! git worktree add -q --no-track -b "$branch_arg" "$dir" "$new"; then
            exit 2
        fi
    else
        if ! git worktree add -q --no-track --no-checkout -b "$branch_arg" "$dir" "$new"; then
            exit 2
        fi
        if ! git config extensions.worktreeConfig true \
            || ! git -C "$dir" config --worktree core.sparseCheckout true \
            || ! git -C "$dir" sparse-checkout set --no-cone '/*' '!/docs/' \
            || ! git -C "$dir" checkout -q "$branch_arg"; then
            echo "Could not configure sparse checkout for $dir." >&2
            exit 2
        fi
    fi
    # Each folder builds into its own target/. One shared build folder looks
    # quicker, but Cargo judges by file times: it then hands you the program
    # another folder built from other code, and says nothing. sccache goes by
    # what is in the files, so that one is safe to share.
    has_sccache=
    if command -v sccache >/dev/null 2>&1 && sccache --version >/dev/null 2>&1; then
        has_sccache=1
    fi
    if [ -n "$has_sccache" ] && [ ! -e "$home/.cargo/config.toml" ]; then
        mkdir -p "$home/.cargo"
        printf '[build]\nrustc-wrapper = "sccache"\nincremental = false\n' >"$home/.cargo/config.toml"
    elif [ -z "$has_sccache" ] && [ -e "$home/.cargo/config.toml" ] && grep -q 'rustc-wrapper *= *"sccache"' "$home/.cargo/config.toml"; then
        echo "WARNING: $home/.cargo/config.toml enables sccache, but sccache is not installed or runnable." >&2
    fi
    echo "Your folder: $dir"
    echo "It is on branch $branch_arg, on the newest $trunk. Work only there: cd \"$dir\""
    if [ -z "$with_docs" ]; then
        echo "Sparse checkout active: docs/ excluded (pass --with-docs to include docs/, or run: git sparse-checkout disable)."
    fi
    [ -n "${CARGO_TARGET_DIR:-}" ] && echo "Run this first, or you may test another folder's program: unset CARGO_TARGET_DIR"
    [ -z "$has_sccache" ] && echo "SLOW FIRST BUILD: sccache is not installed. With it new folders share what is already built: brew install sccache (macOS) or cargo install sccache --locked"
    echo "When it is pushed and you are finished: scripts/fresh.sh --done"
    exit 0
fi

# Who else has these files open right now?
if [ "$ask" = --who ]; then
    if [ $# -gt 0 ]; then
        mine="$(printf '%s\n' "$@" | sed 's|/*$||')"
    else
        mine="$({ git diff --name-only "$(git merge-base HEAD "$new")"; git ls-files --others --exclude-standard; } | sort -u)"
    fi
    if [ -z "$mine" ]; then
        echo "You haven't changed anything yet. Name what you plan to touch: scripts/fresh.sh --who crates/foreplay-render"
        exit 0
    fi
    repo="$(git remote get-url origin | sed -E 's|\.git$||; s|.*[:/]([^/]+/[^/]+)$|\1|')"
    me="$(git branch --show-current)"
    if ! open="$(gh api "repos/$repo/pulls?state=open&per_page=100" --jq '.[] | "\(.number)\t\(.head.ref)\t\(.title)"')"; then
        echo "Could not ask GitHub for the open pull requests (is gh signed in?)." >&2
        exit 3
    fi
    found=
    while IFS=$'\t' read -r number branch title; do
        [ -z "$number" ] || [ "$branch" = "$me" ] && continue
        files="$(gh api "repos/$repo/pulls/$number/files?per_page=100" --jq '.[].filename' </dev/null)" || continue
        same="$(printf '%s\n' "$files" | mine="$mine" awk '
            BEGIN { n = split(ENVIRON["mine"], m, "\n") }
            { for (i = 1; i <= n; i++) if ($0 == m[i] || index($0, m[i] "/") == 1) { print; next } }')"
        [ -z "$same" ] && continue
        found=1
        echo "#$number $title ($branch)"
        echo "$same" | head -5 | sed 's/^/  /'
        [ "$(echo "$same" | wc -l)" -gt 5 ] && echo "  and $(($(echo "$same" | wc -l) - 5)) more"
    done <<<"$open"
    [ -z "$found" ] && echo "No open pull request touches them."

    # What landed there that this copy doesn't have, or else in the last days.
    paths=()
    while IFS= read -r p; do paths+=(":(top)$p"); done <<<"$mine"
    landed="$(git log --format='  %h %cd %s' --date=short "HEAD..$new" -- "${paths[@]}")"
    if [ -n "$landed" ]; then
        echo "Landed on $trunk, and you don't have it yet:"
    else
        landed="$(git log --format='  %h %cd %s' --date=short --since='3 days ago' "$new" -- "${paths[@]}")"
        [ -n "$landed" ] && echo "Landed in the last three days (you have it):"
    fi
    if [ -n "$landed" ]; then
        echo "$landed" | head -8
        [ "$(echo "$landed" | wc -l)" -gt 8 ] && echo "  and $(($(echo "$landed" | wc -l) - 8)) more"
    fi

    # Who works on it (issues with the label "handover"), and what was said about
    # it this week in the rooms whose numbers are in scripts/hub-issue. Both name
    # the crate or folder, seldom the file.
    names="$(echo "$mine" | awk -F/ 'NF > 1 { print (($1 ~ /^(crates|apps|templates)$/) ? $2 : $1 "/" $2); next } { print }' | sort -u | head -12)"
    held="$(names="$names" gh api "repos/$repo/issues?labels=handover&state=open&per_page=100" --jq '
        (env.names | split("\n")) as $n | .[] | .body as $b | [$n[] | select(. as $x | $x != "" and ($b | contains($x)))] as $hit | select($hit | length > 0)
        | "  #\(.number) \(.title)\n    \($b | split("\n")[0:2] | join(" ") | gsub("[*\\r]"; ""))"')"
    if [ -n "$held" ]; then
        echo "Pieces of work that name it (scripts/handover.py show NUMBER):"
        echo "$held" | head -24
    fi
    week="$(date -u -d '7 days ago' +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u -v-7d +%Y-%m-%dT%H:%M:%SZ)"
    for hub in $(cat scripts/hub-issue 2>/dev/null); do
        said="$(for page in 1 2 3; do names="$names" gh api "repos/$repo/issues/$hub/comments?since=$week&per_page=100&page=$page" --jq '
            (env.names | split("\n")) as $n | .[] | .body as $b | [$n[] | select(. as $x | $x != "" and ($b | contains($x)))] as $hit | select($hit | length > 0)
            | "  \(.created_at[0:10]) \($hit | join(", ")): \($b | gsub("[*#`]"; "") | gsub("\\s+"; " ") | .[0:110])\n    \(.html_url)"'; done)"
        if [ -n "$said" ]; then
            echo "Said about it in room #$hub this week:"
            echo "$said" | tail -12
        fi
    done
    exit 0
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
    if [ "$behind" -gt 300 ]; then
        echo "That is too old to build on. Leave this folder as it is and start a clean one: scripts/fresh.sh --new <your name>/<what you do>"
    else
        echo "Bring it in: scripts/fresh.sh --take"
    fi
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
if ! said="$(git -c merge.autostash=false merge --no-edit "$new" 2>&1)"; then
    # Git refuses by itself, before it changes anything, when a file with
    # unsaved work would be overwritten.
    echo "$said" >&2
    echo "Nothing changed. Commit your work first ($dirty files), then run this again." >&2
    exit 2
fi
echo "Done: your copy ($here) now has everything on $trunk."
