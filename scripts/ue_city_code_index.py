#!/usr/bin/env python3
"""Local source navigation for the installed City Sample. Python 3.11+.

  python3 -B scripts/ue_city_code_index.py PROJECT
  python3 -B scripts/ue_city_code_index.py --key other-project PROJECT
  python3 -B scripts/ue_city_code_index.py --key other-project --verify

City Sample uses its pinned placement totals and nested archive. Other keys
inventory the supplied project, optionally checking --expected-files and
--expected-bytes. Non-City ZIP files are fingerprinted only.

  python3 -B scripts/ue_city_code_index.py --verify
  python3 -B scripts/ue_city_code_index.py --find MassTraffic
  python3 -B scripts/ue_city_code_index.py --find Execute --kind definition

SQLite tables: files(path,module,kind,bytes,sha256,lines), symbols(file,line,
kind,name,owner), members(path,kind,bytes,compressed,crc32,sha256). The lookup
view joins symbols to file paths. Names, paths and exact line numbers stay in
the ignored private directory. No comments, bodies, config values or ZIP
payloads are saved. This is lexical evidence, not a compiler or call graph.
"""
import argparse
from bisect import bisect_right
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import stat
import tempfile
import unicodedata
import zipfile
import zlib

from ue_city_deep import parse_descriptor

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / "port_mounts/port-archives/city-sample-5.9/code"
RECEIPT = ROOT / "docs/ports/city-sample/code-index.json"
ARCHIVE = "CitySample_HoudiniFiles.zip"
EXPECTED = (149283, 110499536778)
MIB = 1 << 20
MAX_TEXT = 16 * MIB
MAX_MEMBER = 512 * MIB
MAX_TOTAL = 2048 * MIB
MAX_ENTRIES = 10000
SYSTEMS = ("MassTraffic", "MassCrowd", "MassEntity", "MassAI", "MassRepresentation",
           "MassSpawner", "MassMovement", "MassNavigation", "MassSimulation", "ZoneGraph",
           "Traffic", "Crowd", "RuleProcessor", "CitySamplePCG", "PCG", "WorldPartition",
           "DataLayer", "HLOD", "StateTree", "SmartObject", "Chaos", "Vehicle", "Niagara",
           "MetaHuman", "AnimToTexture", "MetaSound", "EnhancedInput", "ControlRig", "Nanite",
           "Lumen", "GeometryCollection", "MotionWarping", "GameplayAbilities", "PointCloud",
           "SensorGrid", "Audio", "Camera", "Animation", "Experience",
           "GameFeatures", "Team", "InputAction", "GameplayCue", "GameplayEffect",
           "AbilitySystem", "PawnData", "AbilitySet", "GameplayTag", "GameMode")
TYPES = {
    "header": "h hpp inl hxx", "cpp": "cpp cc cxx c mm", "csharp": "cs", "shader": "ush usf hlsl",
    "config": "ini", "plugin": "uplugin", "project": "uproject", "classes": "uclasses",
    "modules": "modules", "receipt": "target", "script": "bat sh py", "metadata": "csproj xml tps json",
    "building": "bdf", "table": "csv psv", "localization": "archive locres locmeta po manifest",
    "image": "png bmp", "notes": "txt", "zip": "zip",
}
BY_EXT = {"." + ext: kind for kind, exts in TYPES.items() for ext in exts.split()}
SCHEMA = """
CREATE TABLE files(id INTEGER PRIMARY KEY, path TEXT UNIQUE, module TEXT, kind TEXT,
                   bytes INTEGER, sha256 TEXT, lines INTEGER);
CREATE TABLE symbols(file INTEGER REFERENCES files(id), line INTEGER CHECK(line>0),
                     kind TEXT, name TEXT, owner TEXT,
                     PRIMARY KEY(file,line,kind,name,owner)) WITHOUT ROWID;
CREATE TABLE members(path TEXT PRIMARY KEY, kind TEXT, bytes INTEGER, compressed INTEGER,
                     crc32 TEXT, sha256 TEXT) WITHOUT ROWID;
CREATE TABLE hints(path TEXT, kind TEXT, name TEXT,
                   PRIMARY KEY(path,kind,name)) WITHOUT ROWID;
CREATE TABLE building_stats(path TEXT PRIMARY KEY, levels INTEGER, modules INTEGER,
                   prop_groups INTEGER, anchors INTEGER, repeat_levels INTEGER, toppers INTEGER);
CREATE VIEW lookup AS SELECT path,module,line,symbols.kind AS kind,name,owner
                      FROM symbols JOIN files ON files.id=symbols.file;
"""


def check(condition, why):
    if not condition:
        raise ValueError(why)


def safe_path(path):
    check(".." not in path.parts, "Parent traversal refused")
    for p in (*reversed(path.parents), path):
        check(not p.is_symlink(), "Symlink refused")


def entries(root):
    check(not root.is_symlink(),"Symlinked directory")
    with os.scandir(root) as scan:
        for item in sorted(scan, key=lambda x: x.name):
            p = Path(item.path)
            info = item.stat(follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                yield from entries(p)
            else:
                check(stat.S_ISREG(info.st_mode), "Non-regular file or symlink")
                yield p, info


def open_read(path):
    safe_path(path)
    return os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb")


def zip_inventory(db, stream):
    """Inspect every member without materializing it. CRCs refer to uncompressed bytes."""
    with zipfile.ZipFile(stream) as archive:
        infos = archive.infolist()
        check(0 < len(infos) <= MAX_ENTRIES, "ZIP entry count")
        seen = set()
        total = 0
        for item in infos:
            name = item.filename
            key = unicodedata.normalize("NFC", name.rstrip("/")).casefold()
            check(name == item.orig_filename and key not in seen and "\\" not in name
                  and ":" not in name and not any(ord(c) < 32 for c in name)
                  and not set(name.removesuffix("/").split("/")) & {"", ".", ".."},
                  "Unsafe or duplicate archive member")
            seen.add(key)
            mode = stat.S_IFMT(item.external_attr >> 16)
            check(mode in (0, stat.S_IFDIR if item.is_dir() else stat.S_IFREG)
                  and item.flag_bits & 1 == 0 and (not item.is_dir() or item.file_size == 0)
                  and item.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
                  "Unsupported ZIP member")
            total += item.file_size
            check(item.file_size <= MAX_MEMBER and total <= MAX_TOTAL and
                  item.file_size <= 200 * max(1, item.compress_size), "ZIP size or ratio limit")
        for item in infos:
            name = item.filename
            ext = PurePosixPath(name).suffix.lower()
            kind = "directory" if item.is_dir() else {
                ".fbx": "mesh", ".bgeo": "geometry", ".sc": "compressed_cache",
                ".pbc": "point_cache", ".hda": "houdini_asset", ".hip": "houdini_scene",
                ".jpg": "image", ".py": "python", ".txt": "text", ".tps": "metadata",
            }.get(ext, "other")
            crc = size = 0
            digest = hashlib.sha256()
            script = bytearray()
            head = tail = b""
            with archive.open(item) as f:
                while block := f.read(MIB):
                    size += len(block)
                    check(size <= item.file_size, "ZIP size overflow")
                    if ext in (".hda",".pbc") and len(head)<65536:
                        head += block[:65536-len(head)]
                    if ext==".pbc":
                        tail = (tail+block[-65536:])[-65536:]
                    crc = zlib.crc32(block, crc)
                    digest.update(block)
                    if kind == "python":
                        check(size <= MAX_TEXT, "Oversize script")
                        script.extend(block)
            check(size == item.file_size and crc == item.CRC, "ZIP size or CRC mismatch")
            sha = digest.hexdigest()
            db.execute("INSERT INTO members VALUES(?,?,?,?,?,?)",
                       (name, kind, size, item.compress_size, f"{crc:08x}", sha))
            if ext==".hda" and head.startswith(b"INDX"):
                # Operator-label candidates from directory strings only. No scripts or network bodies.
                labels = set(re.findall(rb"(?:[A-Za-z_0-9]+::)?Sop/[A-Za-z_][A-Za-z_0-9:.]{1,120}",head))
                db.executemany("INSERT INTO hints VALUES(?,?,?)",[
                    (name,"sop_label",word.decode("ascii")) for word in sorted(labels)])
            if ext==".pbc" and head.startswith(b"Ogawa"):
                db.execute("INSERT INTO hints VALUES(?,?,?)",(name,"ogawa","Ogawa"))
                for term in ("orient","scale","Building_ID","lot_ID","FloorIndex","unreal_instance",
                             "CollisionEnabled","unreal_material","unreal_type","primitive_data",
                             "super_ID","pointIds","arbGeomParams","sub_type"):
                    if term.encode() in tail:
                        db.execute("INSERT INTO hints VALUES(?,?,?)",(name,"pbc_marker",term))
            if kind == "python":
                code = bytes(script).decode("utf-8-sig")
                index_text(db, ARCHIVE + "!/" + name, "", "zip_python", size, sha, code)


# Preserve character and newline positions when hiding comments and quoted strings.
LEX = re.compile(r'//[^\n]*|/\*.*?\*/|R"([^\s()]{0,16})\(.*?\)\1"|"(?:[^"\\]|\\.)*"|'
                 r"'(?:[^'\\]|\\.)*'", re.S)
IDENT = r"[A-Za-z_]\w*"
TYPE = re.compile(r"\b(enum(?:\s+class)?|class|struct|interface)\s+(?:\w+_API\s+)?("
                  + IDENT + r")\s*(?:final\s*)?(?::(?!:)([^;{}]*))?\s*\{")
CALL = re.compile(r"\b((?:\w+::)*~?\w+)\s*\(")
CONTROL = {"if", "for", "while", "do", "sizeof", "switch", "catch", "return", "decltype",
           "alignof", "defined", "static_assert", "noexcept", "throw", "new", "delete"}
MODULE_CALL = re.compile(r"\b(\w*(?:Modules?|ModuleNames|Dependencies|ModuleNamesList))"
                         r"\s*(?:\.Add(?:Range)?\s*\(|[+]?=)[^;]*;", re.S)
TOUCH = re.compile("|".join(sorted(SYSTEMS, key=len, reverse=True)), re.I)
CANON = {s.lower(): s for s in SYSTEMS}


def source_marks(text, mark):
    """Function definitions use paired delimiters. Declarations and references are candidates."""
    comments = LEX.sub(lambda m: re.sub(r"[^\n]", " ", m[0]) if m[0].startswith("/") else m[0], text)
    code = LEX.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), text)
    for m in re.finditer(r'(?m)^[ \t]*#[ \t]*include\s*[<"]([^"<>\n]+)[>"]', comments):
        mark(m.start(1), "include", m[1])
    for m in re.finditer(r"(?m)^[ \t]*#[ \t]*define\s+(\w+)", code):
        mark(m.start(1), "define", m[1])
    for m in re.finditer(r"(?m)^\s*using\s+([\w.]+)\s*;", code):
        mark(m.start(1), "using", m[1])
    for m in MODULE_CALL.finditer(comments):
        for dep in re.finditer(r'"([A-Za-z_]\w*)"', m[0]):
            mark(m.start()+dep.start(1), "module_reference", dep[1], m[1])
    for m in re.finditer(r"\bIMPLEMENT_(?:PRIMARY_)?(?:GAME_)?MODULE\s*\(\s*(\w+)\s*,\s*(\w+)", code):
        mark(m.start(2), "module", m[2], m[1])

    stacks = {"(": [], "{": []}
    pairs = {}
    for m in re.finditer(r"[(){}]", code):
        token = m[0]
        if token in stacks:
            stacks[token].append(m.start())
        else:
            stack = stacks["(" if token == ")" else "{"]
            if stack:
                pairs[stack.pop()] = m.start()
    scopes = []
    for m in TYPE.finditer(code):
        kind = m[1].split()[0]
        mark(m.start(2), kind, m[2])
        scopes.append((m.end(), pairs.get(m.end()-1, m.end()), m[2]))
        if m[3] and kind != "enum":
            for base in re.finditer(r"(?:^|,)\s*(?:(?:public|virtual|private|protected)\s+)*([\w:]+)", m[3]):
                mark(m.start(3)+base.start(1), "inherits", base[1], m[2])

    def owner(pos):
        return next((name for start,end,name in reversed(scopes) if start <= pos < end), "")

    for m in CALL.finditer(code):
        full = m[1]
        prefix, _, name = full.rpartition("::")
        if name in CONTROL:
            continue
        pos = m.start(1)
        if name.isupper() or name.startswith(("DECLARE_", "IMPLEMENT_", "DEFINE_")):
            mark(pos, "macro", name, owner(pos))
            continue
        closing = pairs.get(m.end()-1)
        if closing is None:
            mark(pos, "unpaired", full)
            continue
        after = code[closing+1:closing+241]
        terminator = re.match(r"\s*(?:(?:const|final|override|noexcept|sealed|mutable)\s*)*"
                              r"(?:=\s*(?:default|delete|0)\s*)?([;{:])", after)
        before = code[max(0,pos-256):pos].split("\n")[-1].strip()
        cls = owner(pos)
        declared = (name.lstrip("~") == cls or
                    bool(re.fullmatch(r"[\w:<>*&?,\[\] \t]+", before))
                    and before.split()[0] not in CONTROL)
        if terminator and (declared or (prefix and terminator[1] in "{:")):
            kind = "declaration" if terminator[1]==";" else "definition"
            mark(pos, kind, name, prefix or cls)
        else:
            mark(pos, "call_reference", name, prefix)
    for m in re.finditer(r"\bUPROPERTY\s*\(",code):
        end = pairs.get(m.end()-1)
        if end is not None:
            field = re.match(r"[^;{}()=]{1,360}?(\b\w+)\s*(?:[:=;{]|\[)",code[end+1:])
            if field:
                mark(end+1+field.start(1),"reflected_field",field[1],owner(m.start()))
    for m in re.finditer(r"\b[UAFETIS][A-Z]\w{2,}\b", code):
        mark(m.start(), "type_reference", m[0])
    for m in TOUCH.finditer(code):
        mark(m.start(), "subsystem", CANON[m[0].lower()])


def index_text(db, path, module, kind, size, sha, text):
    starts = [0] + [m.end() for m in re.finditer("\n", text)]
    file_id = db.execute("INSERT INTO files(path,module,kind,bytes,sha256,lines) VALUES(?,?,?,?,?,?)",
                         (path,module,kind,size,sha,len(text.splitlines()))).lastrowid
    rows = set()

    def put(line, tag, name, owner=""):
        rows.add((file_id,line,tag,name,owner))

    def mark(pos, tag, name, owner=""):
        put(bisect_right(starts,pos),tag,name,owner)

    if kind in ("cpp","header","shader","csharp"):
        source_marks(text,mark)
    elif kind == "config":
        section = ""
        for line,s in enumerate(text.splitlines(),1):
            s = s.strip()
            if s.startswith("[") and "]" in s:
                section = s[1:s.index("]")]
                put(line,"section",section)
            elif "=" in s and not s.startswith((";","#","//")):
                key = s.split("=",1)[0].strip().lstrip("+!-.")
                if key:
                    put(line,"property",key,section)
            else:
                continue
            for m in TOUCH.finditer(s):
                put(line,"subsystem",CANON[m[0].lower()])
    elif kind in ("project","plugin","modules","classes","receipt","metadata","building"):
        if kind!="metadata" or path.endswith(".json"):
            body,_ = parse_descriptor(text.encode())
            for m in re.finditer(r'"([\w.]+)"\s*:',text):
                mark(m.start(1),"json_key",m[1])
            if kind=="building" and "Building" in body:
                spec = body["Building"]
                levels = list(spec["Levels"].values())
                modules = [m for row in spec["Modules"].values() for m in row.values()]
                groups = [g for m in modules for g in m.get("Props",{}).values()]
                db.execute("INSERT INTO building_stats VALUES(?,?,?,?,?,?,?)",
                           (path,len(levels),len(modules),len(groups),sum(len(g["Anchors"]) for g in groups),
                            sum("Repeat" in l for l in levels),sum("Topper" in l for l in levels)))
            if kind in ("project","plugin","modules","classes","receipt"):
                refs = {}
                for tag in ("Modules","Plugins"):
                    values = body.get(tag,[])
                    for v in values:
                        name = v if isinstance(v,str) else v.get("Name","")
                        if name:
                            refs[name] = ("module" if tag=="Modules" else "plugin_reference","")
                if kind=="classes":
                    for mod, groups in body["Modules"].items():
                        for group in ("Classes","Structs","Enums","Delegates"):
                            for name in groups.get(group,[]):
                                refs[name] = ("manifest_type",mod)
                for m in re.finditer(r'"([^"\\\n]+)"',text):
                    if m[1] in refs:
                        tag,owner = refs[m[1]]
                        mark(m.start(1),tag,m[1],owner)
                    for hit in TOUCH.finditer(m[1]):
                        mark(m.start(1),"subsystem",CANON[hit[0].lower()])
        else:
            for m in re.finditer(r"<([\w:.-]+)(?:\s|/?>)",text):
                mark(m.start(1),"xml_tag",m[1])
    elif kind=="table":
        for key in re.split(r"[,|]",text.partition("\n")[0]):
            if re.fullmatch(IDENT,key.strip()):
                put(1,"column",key.strip())
    elif kind=="zip_python":
        # Legacy Houdini scripts can use Python 2 syntax. Match declarations only.
        for m in re.finditer(r"(?m)^[ \t]*(def|class|import|from)\s+([\w.]+)",text):
            mark(m.start(2),"python_"+m[1],m[2])
    elif kind=="script":
        for m in re.finditer(r"(?mi)^(?:set\s+|export\s+|:)(\w+)", text):
            mark(m.start(1),"script_binding",m[1])
    db.executemany("INSERT INTO symbols VALUES(?,?,?,?,?)",sorted(rows))


def index_project(db, root, expected, key=None):
    safe_path(root)
    db.executescript(SCHEMA)
    leaves = []
    modules = {}
    files = size = packages = 0
    for p, info in entries(root):
        files += 1
        size += info.st_size
        if p.suffix.lower() in (".uasset",".umap"):
            packages += 1
            continue
        leaves.append((p,info))
        if p.name.lower().endswith(".build.cs"):
            modules[p.parent] = p.name[:-len(".build.cs")]
    if expected is not None:
        check((files, size) == expected, "Installed totals differ from expected")
    if key is None:
        check(sum(p.name == ARCHIVE for p, _ in leaves) == 1, "Missing or duplicate Houdini archive")
    else:
        check(any(p.suffix.lower() in (".uproject", ".uplugin") for p, _ in leaves),
              "Missing project or plugin descriptor")
        db.execute("CREATE TABLE project_key(name TEXT, totals_checked INTEGER)")
        db.execute("INSERT INTO project_key VALUES(?,?)", (key, int(expected is not None)))
    for p,info in leaves:
        path = p.relative_to(root).as_posix()
        module = next((modules[d] for d in p.parents if d in modules), "")
        kind = BY_EXT.get(p.suffix.lower(),"binary")
        if key is not None and kind in ("zip", "building"):
            kind = "opaque_archive" if kind == "zip" else "opaque_data"
        if kind=="binary":
            db.execute("INSERT INTO files(path,module,kind,bytes) VALUES(?,?,?,?)",
                       (path,module,kind,info.st_size))
            continue
        with open_read(p) as f:
            before = os.fstat(f.fileno())
            check(os.path.samestat(before,info) and info.st_size==before.st_size,
                  "File changed before indexing")
            if kind in ("zip","localization","image","notes","opaque_archive","opaque_data"):
                sha = hashlib.file_digest(f,"sha256").hexdigest()
                if kind=="zip":
                    check(p.name==ARCHIVE and info.st_size<=1024*MIB,"Unexpected ZIP")
                    f.seek(0)
                    zip_inventory(db,f)
                db.execute("INSERT INTO files(path,module,kind,bytes,sha256) VALUES(?,?,?,?,?)",
                           (path,module,kind,info.st_size,sha))
            else:
                check(info.st_size<=MAX_TEXT,"Source size limit")
                data = f.read(MAX_TEXT+1)
                check(len(data)==info.st_size,"Unexpected source size")
                encoding = "utf-16" if data.startswith((b"\xff\xfe",b"\xfe\xff")) else "utf-8-sig"
                try:
                    text = data.decode(encoding)
                    index_text(db,path,module,kind,len(data),hashlib.sha256(data).hexdigest(),text)
                except (ValueError,KeyError) as e:
                    raise ValueError(f"Invalid {kind} file {path}: {e}") from e
            after = os.fstat(f.fileno())
            check((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),
                  "Changed during scan")
    db.execute("CREATE INDEX by_name ON symbols(name COLLATE NOCASE,kind)")
    db.execute("CREATE INDEX by_kind ON symbols(kind,name)")
    db.execute("CREATE INDEX by_module ON files(module)")
    db.execute("CREATE TABLE placement(files INTEGER,bytes INTEGER,packages INTEGER)")
    db.execute("INSERT INTO placement VALUES(?,?,?)",(files,size,packages))
    db.commit()


def aggregate(db):
    def value(sql):
        return db.execute(sql).fetchone()[0]

    check(value("PRAGMA integrity_check")=="ok" and not db.execute("PRAGMA foreign_key_check").fetchall(),
          "Index integrity error")
    check(not value("SELECT COUNT(*) FROM files JOIN symbols ON id=file WHERE line>lines OR lines IS NULL"),
          "Out-of-range source position")
    files,size,packages = db.execute("SELECT * FROM placement").fetchone()
    check(value("SELECT COUNT(*) FROM files WHERE kind!='zip_python'")==files-packages,
          "File coverage mismatch")
    check(not value("SELECT COUNT(*) FROM members WHERE length(sha256)!=64 OR length(crc32)!=8"),
          "Archive integrity metadata")
    result = {"schema":"foreplay.city_code_index/1","placement":{"files":files,"bytes":size,
              "packages_excluded":packages},"index_scope":"Local lexical names and line references. "
              "Non-package binary rows are inventory only; ZIP member CRC32 checked and SHA256 computed.",
              "file_kinds":dict(db.execute("SELECT kind,count(*) FROM files GROUP BY kind")),
              "indexed_lines":value("SELECT SUM(lines) FROM files"),
              "indexed_files":value("SELECT count(lines) FROM files"),
              "symbols":dict(db.execute("SELECT kind,count(*) FROM symbols GROUP BY kind")),
              "subsystem_files":dict(db.execute("SELECT name,count(DISTINCT file) FROM symbols "
                                                  "WHERE kind='subsystem' GROUP BY name")),
              "zip":{"sha256":value("SELECT MAX(sha256) FROM files WHERE kind='zip'"),
                     "entries":value("SELECT COUNT(*) FROM members"),
                     "uncompressed_bytes":value("SELECT SUM(bytes) FROM members"),
                     "types":dict(db.execute("SELECT kind,count(*) FROM members GROUP BY kind"))}}
    result["building_definitions"]={"specs":value("SELECT count(*) FROM building_stats")}
    for field in ("levels","modules","prop_groups","anchors","repeat_levels","toppers"):
        result["building_definitions"][field] = value(f"SELECT coalesce(sum({field}),0) FROM building_stats")
    result["zip"]["marker_rows"]=dict(db.execute("SELECT kind,count(*) FROM hints GROUP BY kind"))
    check(set(result["subsystem_files"]) <= set(SYSTEMS),"Unexpected subsystem label")
    if value("SELECT count(*) FROM sqlite_master WHERE type='table' AND name='project_key'"):
        key, checked = db.execute("SELECT * FROM project_key").fetchone()
        result["schema"] = "foreplay.ue_code_index/1"
        result["key"] = key
        result["placement"]["expected_totals_checked"] = bool(checked)
        result["index_scope"] = ("Local lexical names and line references. Non-package binary rows "
                                 "are inventory only. Any ZIP is hashed as a file, without member inspection.")
        result.pop("building_definitions")
        result.pop("zip")
    return result


def atomic(path, data, mode):
    safe_path(path)
    check(not path.exists(), "Destination exists, refusing replacement")
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        os.fchmod(f.fileno(),mode)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.rename(f.name,path)


def read_db(folder):
    path = folder/"reference.sqlite3"
    safe_path(path)
    check(not (folder.stat().st_mode & 0o077 or path.stat().st_mode & 0o077),
          "Private file permissions required")
    with open_read(path) as f:
        raw = f.read()
    db = sqlite3.connect(":memory:")
    db.deserialize(raw)
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA query_only=ON")
    return db,hashlib.sha256(raw).hexdigest()


def publish(db, folder, receipt):
    expected = aggregate(db)
    safe_path(folder)
    safe_path(receipt)
    check(not receipt.exists(),"Public receipt exists")
    receipt.parent.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True,mode=0o700)
    raw = db.serialize()
    atomic(folder/"reference.sqlite3",raw,0o600)
    checkdb,digest = read_db(folder)
    check(hashlib.sha256(raw).hexdigest()==digest and expected==aggregate(checkdb),"Readback failed")
    checkdb.close()
    expected["database_sha256"] = digest
    atomic(receipt,(json.dumps(expected,sort_keys=True,indent=2)+"\n").encode(),0o644)


def verify(folder,receipt):
    db,digest = read_db(folder)
    with open_read(receipt) as f:
        report = json.load(f)
    check(report=={**aggregate(db),"database_sha256":digest},"Aggregate or digest mismatch")
    return db,report


def locations(key):
    if key is None:
        return OUT, RECEIPT
    check(re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", key) and key not in ("city-sample", "city-sample-5-9"),
          "Expected a lowercase project slug other than City Sample")
    return (ROOT/"port_mounts/port-archives"/key/"code", ROOT/"docs/ports"/key/"code-index.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("root",nargs="?",type=Path)
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--find",metavar="EXACT_NAME")
    parser.add_argument("--kind")
    parser.add_argument("--key", help="project slug for a non-City project")
    parser.add_argument("--expected-files", type=int)
    parser.add_argument("--expected-bytes", type=int)
    args = parser.parse_args(argv)
    folder, receipt = locations(args.key)
    expected = EXPECTED if args.key is None else None
    if args.expected_files is not None or args.expected_bytes is not None:
        check(args.root and args.key and args.expected_files and args.expected_bytes,
              "Supply both expected totals for a non-City build")
        expected = (args.expected_files, args.expected_bytes)
    if args.root:
        safe_path(folder)
        safe_path(receipt)
        check(not folder.exists() and not receipt.exists(),"Index destination already exists")
        db = sqlite3.connect(":memory:")
        db.execute("PRAGMA temp_store=MEMORY")
        index_project(db, args.root.absolute(), expected, args.key)
        publish(db, folder, receipt)
        db.close()
    db,report = verify(folder, receipt)
    check(report.get("key") == args.key, "Unexpected project key")
    if args.find:
        for path,line,kind,name,owner in db.execute(
            "SELECT path,line,kind,name,owner FROM lookup WHERE name=? COLLATE NOCASE "
            "AND (? IS NULL OR kind=?) ORDER BY path,line,kind", (args.find,args.kind,args.kind)):
            print(f"{path}:{line}\t{kind}\t{owner}\t{name}")
        for path,kind,name in db.execute("SELECT * FROM hints WHERE name=? COLLATE NOCASE "
                                          "AND (? IS NULL OR kind=?) ORDER BY path,kind",
                                          (args.find,args.kind,args.kind)):
            print(f"{path}\t{kind}\t{name}")
    else:
        print(json.dumps(report,sort_keys=True))
    db.close()


if __name__=="__main__":
    main()
