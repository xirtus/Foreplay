"""Build the project review index from the working checkout and local evidence."""

from collections import Counter
from datetime import datetime, timezone
from hashlib import blake2s
import json
import os
from pathlib import Path
import re
import stat
import subprocess
from tempfile import gettempdir
from threading import Lock

IMAGE = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".avif", ".bmp", ".svg", ".tiff", ".tif", ".exr", ".heic",
         ".heif", ".apng"}
VIDEO = {".mp4", ".webm", ".mov", ".m4v", ".ogv", ".mkv", ".avi", ".mpeg", ".mpg", ".mts", ".m2ts",
         ".wmv", ".flv", ".3gp", ".mxf"}
AUDIO = {".mp3", ".ogg", ".wav", ".m4a", ".flac", ".opus"}
TEXT = {".md", ".markdown", ".mdx", ".rst", ".adoc", ".txt", ".log", ".json", ".jsonl", ".csv",
        ".tsv", ".yaml", ".yml", ".pdf", ".html", ".htm", ".vtt", ".srt", ".rtf"}
SOURCE = {".rs", ".wgsl", ".py", ".js", ".mjs", ".cjs", ".ts", ".css", ".gd", ".toml",
          ".sh", ".yml", ".yaml", ".json", ".tscn", ".fscn", ".tres", ".c", ".h", ".cpp"}
MEDIA = IMAGE | VIDEO | AUDIO
REVIEW_SUFFIXES = tuple(sorted(MEDIA | TEXT))
MOUNT_SUFFIXES = tuple(sorted(MEDIA | {".md", ".markdown", ".pdf"}))
TEMP_SUFFIXES = tuple(sorted(MEDIA | {".md", ".txt", ".log", ".pdf", ".html"}))
MEDIA_SUFFIXES = tuple(sorted(MEDIA))
SKIP = {"target", "node_modules", "__pycache__", "DerivedDataCache", "Intermediate",
        "Binaries", "Content", "Saved", "saves", "wip-bench", ".git"}
PROJECT_MEDIA_SKIP = (SKIP - {"Content", "Saved"}) | {
    "Autosaves", "Cooked", "StagedBuilds", "Pods", "site-packages", "venv", "vendor", "obj",
}
PROJECT_COLLECTIONS = {"deluxesoftware", "rustgames", "j3games", "sex-worktrees"}
TEMP_NAME = re.compile(
    r"^(?:fp|foreplay|fernbank|oxide|neptune|persona|arbor|voyager|rainline|causeway|flora|"
    r"worldforge|rockforge|kotor)[_-]", re.I,
)
PRIVATE_NAMES = {"release-secret.txt", "online-config.json", "controller_config.json", "config.json"}
HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)(?:\s+#+)?\s*$")
CHECKBOX = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+\[([ xX])\]\s+(.+)")
HERO = (
    "docs/ports/nanite-houdini-architecture/renders/city_sample_dusk_1080p.png",
    "docs/ports/nanite-houdini-architecture/renders/city_sample_boulevard_1080p.png",
    "docs/design/rooftop.png",
)
LEDGER = "docs/trajectories/episodes.jsonl"
REGISTERS = (
    ("Gap register", "docs/gaps.json", "gaps", "id", "title", "track"),
    ("Hyper parity", "docs/ports/hyper-gamedev-suite/parity.json", "rows", "id", "name", "domain"),
)


def utc_stamp(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="seconds")


def file_id(path):
    return blake2s(path.encode("utf-8", "surrogateescape"), digest_size=12).hexdigest()


def plain(value):
    value = re.sub(r"!?\[([^\]]+)\]\([^)]*\)", r"\1", value)
    return re.sub(r"[*`]+|(?<!\w)_(?!\w)", "", value).strip()


def humanize(value):
    value = re.sub(r"^\d{4}-\d\d-\d\dT\d\d-\d\d-\d\dZ[_-]", "", value)
    value = re.sub(r"[_-]+", " ", value).strip()
    return value[:1].upper() + value[1:]


def bounded_text(path, limit):
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    return data[:limit].decode("utf-8", "replace"), len(data) > limit


def inspect_markdown(content):
    title = group = ""
    fence = ""
    tasks = []
    for line in content.splitlines():
        block = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if block:
            marker = block[1]
            if not fence:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence) and not line[block.end():].strip():
                fence = ""
            continue
        if fence:
            continue
        heading = HEADING.match(line)
        if heading:
            group = plain(heading[2])
            if not title and heading[1] == "#":
                title = group
        checkbox = CHECKBOX.match(line)
        if checkbox:
            tasks.append({"done": checkbox[1].lower() == "x", "title": plain(checkbox[2]),
                          "group": group})
    return title, tasks


def classify(path):
    ext = path.suffix.lower()
    name = path.stem.lower()
    if ext in IMAGE:
        return "Image"
    if ext in VIDEO:
        return "Video"
    if ext in AUDIO:
        return "Audio"
    if "docs/trajectories/notes/" in path.as_posix() or path.name == "episodes.jsonl":
        return "Trajectory"
    if re.search(r"(^|[-_ ])(plan|planning|roadmap|milestones?|checklist)([-_ .]|$)", name):
        return "Plan"
    if "reports" in path.parts or re.search(r"report|audit|scorecard|coverage|benchmark|(^gaps$)|(^parity$)", name):
        return "Report"
    if ext in {".json", ".jsonl", ".csv", ".tsv", ".yml", ".yaml"}:
        return "Data"
    if ext == ".log":
        return "Log"
    return "Document"


def area_for(path, origin):
    parts = path.parts
    if origin == "Local captures":
        name = parts[1] if len(parts) > 2 else path.name
        name = name.lower().replace("_", "-")
        match = re.search(
            r"\b(oxide|neptune|persona|arbor|voyager|fernbank|bmx|florapreview|coastal|ctpreview|"
            r"temple|harbor|rainline|causeway|flora|worldforge|rockforge|kotor)\b", name
        )
        return humanize(match[1]) if match else "Foreplay"
    if origin == "Added folder":
        return humanize(parts[1])
    if parts[:2] in {("docs", "ports"), ("port_mounts", "port-archives")} and len(parts) > 2:
        return humanize(parts[2])
    if parts[:2] == ("port_mounts", "oracle-runs"):
        return humanize(parts[2]) if len(parts) > 3 else "Oracle evidence"
    if parts[:2] == ("port_mounts", "fernbank"):
        return "Fernbank"
    if len(parts) > 2 and parts[0] == "crates":
        return humanize(parts[1].removeprefix("foreplay-"))
    if len(parts) > 2 and parts[0] == "templates":
        return humanize(parts[1])
    if parts[:2] == ("docs", "design"):
        return "Studio design"
    if parts[:2] == ("docs", "persona"):
        return "Persona"
    if parts[:2] == ("docs", "trajectories"):
        return "Trajectories"
    return "Foreplay"


def directory_entries(root, *, skip=SKIP, exclude=(), depth=None):
    for base, dirs, files in os.walk(root):
        base = Path(base)
        checkout = ".git" in dirs or ".git" in files or "project.godot" in files
        dirs[:] = [name for name in sorted(dirs) if name not in skip and name not in exclude
                   and (not name.startswith(".") or name == ".github")]
        if depth is not None and len(base.relative_to(root).parts) >= depth:
            dirs.clear()
        yield base, files, checkout


def matching_files(base, files, suffixes):
    for name in files:
        lowered = name.lower()
        if lowered.endswith(suffixes) and not lowered.startswith(".") and lowered not in PRIVATE_NAMES:
            yield base / name


def descend(root, suffixes, *, exclude=(), depth=None):
    for base, files, _ in directory_entries(root, exclude=exclude, depth=depth):
        yield from matching_files(base, files, suffixes)


def git(root, *args):
    try:
        return subprocess.run(["git", "--no-optional-locks", "-C", str(root), *args],
                              capture_output=True, check=True, timeout=8).stdout.decode("utf-8", "replace").strip("\n")
    except (OSError, subprocess.SubprocessError):
        return ""


def worktree(root):
    state = git(root, "status", "--porcelain=v1", "-z", "--untracked-files=all").split("\0")
    changes = []
    group_counts = Counter()
    positions = iter(state)
    for entry in positions:
        if len(entry) < 4:
            continue
        status, path = entry[:2], entry[3:]
        if "R" in status or "C" in status:
            next(positions, None)
        path_parts = Path(path).parts
        if any(part in SKIP for part in path_parts):
            continue
        group = path_parts[1] if len(path_parts) > 2 and path_parts[0] == "crates" else (
            path_parts[0] if len(path_parts) > 1 else "Repository root")
        group_counts[group] += 1
        changes.append({"path": path, "status": status, "group": group})
    commits = []
    for line in git(root, "log", "-40", "--format=%h%x1f%aI%x1f%an%x1f%s").splitlines():
        fields = line.split("\x1f", 3)
        if len(fields) == 4:
            sha, time, author, title = fields
            commits.append(dict(sha=sha, time=time, author=author, title=title))
    branch = git(root, "branch", "--show-current")
    return {"branch": branch or ("Detached HEAD" if commits else "Git unavailable"),
            "changes": changes, "groups": group_counts.most_common(), "commits": commits}


class ProjectIndex:
    def __init__(self, root, extra=(), temp=None, *, local=True, projects=None, visualizations=None):
        self.root = root.resolve()
        self.extra = dict(extra)
        self.temp = Path(temp or ("/tmp" if Path("/tmp").is_dir() else gettempdir())).resolve()
        self.projects = Path(projects or Path.home() / "Projects").resolve()
        self.visualizations = Path(visualizations or Path.home() / ".codex" / "visualizations").resolve()
        self.local = local
        self.lock = Lock()
        self.cache = {}
        self.episode_cache = None
        self.revision = 0
        self.state = {}
        self.files = {}
        self.repo_files = {}
        self.absolute_files = {}
        self.episodes = {}
        self.scan_error = None

    def candidates(self):
        for path in descend(self.root, REVIEW_SUFFIXES, exclude={"port_mounts", "dist", "vendor"}):
            relative = path.relative_to(self.root)
            if relative.parts[:2] == ("scripts", "review") and path.name != "README.md":
                continue
            if path.suffix.lower() in {".json", ".jsonl", ".csv", ".yaml", ".yml", ".tsv"} and (
                relative.parts[0] not in {"docs", "templates", ".github"} and len(relative.parts) > 1
            ):
                continue
            yield path, self.root, relative, "Repository", None
        for path in descend(self.root / "dist", REVIEW_SUFFIXES, depth=5):
            yield path, self.root, path.relative_to(self.root), "Build evidence", None
        mounts = self.root / "port_mounts"
        for path in descend(mounts, MOUNT_SUFFIXES):
            relative = path.relative_to(self.root)
            ext = path.suffix.lower()
            if relative.parts[1] == "port-archives" and ext in IMAGE | AUDIO and not any(
                re.match(r"^(?:reference|captures?|renders?|screenshots?|previews?|measurements)(?:$|[_-])", part)
                for part in relative.parts[3:-1]
            ):
                continue
            yield path, self.root, relative, "Local mount", None
        if self.local:
            yield from self.temp_candidates()
        for name, base in self.extra.items():
            for path in descend(base, REVIEW_SUFFIXES):
                yield path, base, Path("linked") / name / path.relative_to(base), "Added folder", None
        if self.local:
            yield from self.workspace_media()

    def workspace_media(self):
        for path in descend(self.visualizations, MEDIA_SUFFIXES):
            relative = path.relative_to(self.visualizations)
            # Codex places each capture inside date/session/collection folders.
            area = humanize(re.split(r"[-_ ]", relative.parts[4], maxsplit=1)[0]) if len(relative.parts) > 5 else "Codex"
            yield path, self.visualizations, Path("codex") / relative, "Codex captures", area

        project_areas = {self.projects: "Project workspace"}
        for folder, files, checkout in directory_entries(self.projects, skip=PROJECT_MEDIA_SKIP):
            collection_child = (folder.parent.parent == self.projects
                                and folder.parent.name.casefold() in PROJECT_COLLECTIONS)
            if folder == self.projects:
                area = project_areas[folder]
            elif checkout or collection_child or folder.parent == self.projects:
                area = humanize(folder.name)
            else:
                area = project_areas[folder.parent]
            project_areas[folder] = area
            for path in matching_files(folder, files, MEDIA_SUFFIXES):
                yield path, self.projects, Path("projects") / path.relative_to(self.projects), "Project media", area

    def temp_candidates(self):
        try:
            with os.scandir(self.temp) as entries:
                for entry in entries:
                    if not TEMP_NAME.match(entry.name) or entry.is_symlink():
                        continue
                    path = Path(entry.path)
                    if entry.is_dir(follow_symlinks=False):
                        candidates = descend(path, TEMP_SUFFIXES, depth=5)
                    elif entry.name.lower().endswith(TEMP_SUFFIXES):
                        candidates = [path]
                    else:
                        continue
                    for item in candidates:
                        relative = Path("tmp") / item.relative_to(self.temp)
                        yield item, self.temp, relative, "Local captures", None
        except OSError:
            return

    def record(self, path, base, relative, origin, area=None):
        try:
            info = path.stat(follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode):
                return None
        except OSError:
            return None
        display_path = relative.as_posix()
        signature = (info.st_mtime_ns, info.st_size, info.st_ino)
        cached = self.cache.get(display_path)
        if cached and cached[0] == signature:
            return cached
        try:
            if not path.resolve().is_relative_to(base):
                return None
        except (OSError, RuntimeError):
            return None
        kind = classify(relative)
        if kind in {"Image", "Video", "Audio"} and (
            not info.st_size or re.search(r"(?:^|[._-])partial(?:$|[._-])", path.stem, flags=re.I)
        ):
            return None
        title = humanize(path.stem)
        tasks = []
        searchable = ""
        if kind not in {"Image", "Video", "Audio"} and path.suffix.lower() != ".pdf":
            try:
                searchable, _ = bounded_text(path, 256_000)
                if path.suffix.lower() in {".md", ".markdown", ".mdx"}:
                    heading, tasks = inspect_markdown(searchable)
                    title = heading or title
            except OSError:
                pass
        collection = relative.parent.as_posix()
        record = dict(id=file_id(display_path), path=display_path, title=title, kind=kind,
                      area=area or area_for(relative, origin), origin=origin, collection=collection,
                      ext=path.suffix.lower(), size=info.st_size, time=utc_stamp(info.st_mtime),
                      version=f"{info.st_mtime_ns:x}-{info.st_size:x}-{info.st_ino:x}")
        return signature, record, searchable.casefold(), tasks

    def read_episodes(self, by_path):
        path = self.root / LEDGER
        try:
            info = path.stat()
            signature = (info.st_mtime_ns, info.st_size, info.st_ino)
            if not self.episode_cache or self.episode_cache[0] != signature:
                episodes = {}
                ignored = 0
                with path.open(encoding="utf-8", errors="replace") as stream:
                    for line in stream:
                        if not line.strip():
                            continue
                        try:
                            row = json.loads(line)
                            if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                                raise ValueError("missing episode id")
                            key = row["id"]
                            if key in episodes:
                                if episodes[key] == row:
                                    continue
                                # Preserve distinct receipts when writers reused an episode ID.
                                key += "-" + file_id(json.dumps(row, sort_keys=True))
                            episodes[key] = row
                        except ValueError:
                            ignored += 1
                self.episode_cache = signature, episodes, ignored
            _, episodes, ignored = self.episode_cache
        except OSError:
            return [], {}, 0
        summary = []
        for key, row in episodes.items():
            verifier = row.get("verifier")
            verifier = verifier if isinstance(verifier, dict) else {}
            passed = verifier.get("passed")
            note = by_path.get(f"docs/trajectories/notes/{row['id']}.md")
            tags = row.get("tags", [])
            summary.append({
                "id": key, "title": humanize(row["id"]), "time": str(row.get("timestamp") or ""),
                "task": str(row.get("task") or ""), "domain": str(row.get("domain") or ""),
                "status": "Passed" if passed is True else "Failed" if passed is False else "Unreported",
                "repaired": verifier.get("repaired") is True, "gate": str(verifier.get("gate") or ""),
                "notes": str(verifier.get("notes") or ""), "tags": tags if isinstance(tags, list) else [],
                "note": note["id"] if note else None,
            })
        summary.sort(key=lambda row: (row["time"], row["id"]), reverse=True)
        return summary, episodes, ignored

    def registers(self, by_path):
        result = []
        for title, path, list_key, id_key, title_key, area_key in REGISTERS:
            try:
                data = json.loads((self.root / path).read_text(encoding="utf-8"))
                entries = [dict(id=row[id_key], title=row[title_key], area=row.get(area_key),
                                status=row.get("status", "unknown"), details=row)
                           for row in data[list_key]]
            except (OSError, ValueError, KeyError, TypeError):
                continue
            result.append(dict(title=title, path=path, source=by_path[path]["id"] if path in by_path else None,
                               entries=entries, counts=dict(Counter(row["status"] for row in entries))))
        return result

    def scan(self):
        cache, files, by_path, absolute_files = {}, {}, {}, {}
        plans = []
        for path, base, relative, origin, area in self.candidates():
            if path in absolute_files:
                continue
            parsed = self.record(path, base, relative, origin, area)
            if parsed is None:
                continue
            signature, record, searchable, tasks = parsed
            display_path = record["path"]
            if display_path in cache:
                continue
            cache[display_path] = parsed
            files[record["id"]] = (path, base, record)
            absolute_files[path] = record
            by_path[display_path] = record
            if tasks and record["kind"] in {"Plan", "Report", "Document"} and origin == "Repository":
                if record["kind"] == "Plan" or len(tasks) > 1:
                    plans.append(dict(id=record["id"], title=record["title"], area=record["area"],
                                      time=record["time"], path=display_path, items=tasks,
                                      done=sum(row["done"] for row in tasks)))
        self.cache = cache
        episodes, raw_episodes, ignored = self.read_episodes(by_path)
        records = sorted(by_path.values(), key=lambda row: (row["time"], row["path"]), reverse=True)
        plans.sort(key=lambda plan: (plan["path"] != "PLAN.md", plan["path"]))
        data = dict(records=records, plans=plans, episodes=episodes, skipped_lines=ignored,
                    registers=self.registers(by_path), git=worktree(self.root),
                    hero=next((by_path[path]["id"] for path in HERO if path in by_path), None),
                    added_sources=list(self.extra), temp_enabled=self.local)
        with self.lock:
            if data != self.state:
                self.revision += 1
                self.state = data
            self.files = files
            self.repo_files = {path: record for path, record in by_path.items()}
            self.absolute_files = absolute_files
            self.episodes = raw_episodes
            self.scan_error = None

    def document(self, key):
        with self.lock:
            entry = self.files.get(key)
        if entry:
            path, base, record = entry
            if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(base):
                return path, record
        return None

    def resolve(self, source, value):
        proposed = Path(value)
        source_file = self.document(source)
        if proposed.is_absolute():
            target = proposed.resolve()
        elif source_file:
            target = (source_file[0].parent / proposed).resolve()
        else:
            target = (self.root / proposed).resolve()
        relative = target.relative_to(self.root).as_posix() if target.is_relative_to(self.root) else None
        with self.lock:
            indexed = self.absolute_files.get(target)
        if indexed:
            return {"id": indexed["id"], "kind": indexed["kind"]}
        if relative is not None and target.is_dir() and not any(part in SKIP for part in Path(relative).parts):
            return {"directory": relative.rstrip("/") + "/"}
        if relative is not None and self.code_path(relative):
            return {"code": relative}
        return None

    def code_path(self, value):
        relative = Path(value)
        if relative.is_absolute() or relative.name.lower() in PRIVATE_NAMES or any(
                                        part in SKIP or part.startswith(".") or part == ".."
                                        for part in relative.parts):
            return None
        path = self.root / relative
        if path.suffix.lower() in SOURCE and path.is_file() and not path.is_symlink() and path.resolve() == path:
            return path
        return None

    def search(self, query):
        tokens = query.casefold().split()[:12]
        if not tokens:
            return {}
        results = {}
        cache = self.cache
        for _, record, content, _ in cache.values():
            key = f'{record["title"]} {record["path"]} {record["area"]} {record["kind"]}'.casefold()
            if all(token in key or token in content for token in tokens):
                results[record["id"]] = sum(2 if token in key else 1 for token in tokens)
        return results
