#!/usr/bin/env python3
"""Private, static UE workflow facts supplementing ue_city_code_index.

python3 -B scripts/ue_toolchain.py lyra-starter-game PROJECT
python3 -B scripts/ue_toolchain.py lyra-starter-game --verify

Use city-sample for City. File numbers are files.id in the verified private
code index. List positions in a descriptor correspond to declaration order.
No commands, string defaults, paths, source bodies, node labels or coordinates
are exported. Numeric config values are limited to tuning categories. Results
describe declarations, including disabled branches, never the effective runtime.
"""
from __future__ import annotations
import argparse
from contextlib import closing
import ast
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile
import ue_city_code_index as idx
from ue_city_code_index import atomic, check, open_read, parse_descriptor, safe_path
import ue_toolchain_houdini as houdini

SCHEMA = "foreplay.ue_toolchain/1"
TYPES = {"config","plugin","project","shader","script","csharp","zip_python","zip"}
EXTRA = {".cjs":"javascript", ".xml":"build_xml", ".csproj":"build_xml",
         ".properties":"config", ".entitlements":"build_xml"}
# Keep references into the code index by line number. Values outside a narrow
# set of game tuning controls remain type-only (no arbitrary string hashes).
DENY = re.compile(r"pass|secret|key|token|auth|credential|identity|guid|account|user|certificate|"
                  r"encrypt|signing|login|endpoint|url|analytics|telemetry|apikey|clientid|"
                  r"session|environment|password|service|shippingid|private|network|online", re.I)
SAFE = re.compile(r"^(?:r\.|sg\.|p\.|a\.|au\.|fx\.|foliage\.|grass\.|s\.|t\.|wp\.|gc\.|"
                  r"bUse|bEnable|bDisable|bAllow|bSupport|bGenerate|bCook|MaxFPS|FixedFrameRate|"
                  r"DefaultGravityZ|DefaultTerminalVelocity|AudioSampleRate|AsyncLoading|Physics|"
                  r"DefaultLight|TextureStreaming|Shadow|FrameRate|TextureLOD|Render|"
                  r"DeadZone$|Sensitivity$|Exponent$|bInvert$|MinLODSize$|MaxLODSize$|LODBias$|"
                  r"NumStreamedMips$|bCanModify$|bTraceType$|bStaticObject$|bAutoActivate$)", re.I)
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?f?", re.I)
COMMANDS = {"+":"unique", "-":"remove", ".":"append", "!":"clear"}


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def number(key, value):
    if not SAFE.search(key) or DENY.search(key) or len(value) > 24:
        return None
    if value.lower() in ("true","false"):
        return value.lower() == "true"
    if NUMBER.fullmatch(value):
        v = float(value.rstrip("fF"))
        if math.isfinite(v) and abs(v) <= 1e8:
            return v
    return None


def config(text):
    """[line, section line, array operation, shape, tuning]. Match profiles within one file."""
    section, at, rows, parents, profiles = "", 0, [], [], {}
    for line, raw in enumerate(text.splitlines(), 1):
        s = raw.strip()
        if s.startswith("[") and "]" in s:
            section = s[1:s.index("]")]
            at = line
            if section.endswith(" DeviceProfile"):
                profiles[section[:-14].casefold()] = line
            continue
        if not s or s.startswith((";","#","//")) or "=" not in s:
            continue
        key, v = (p.strip() for p in s.split("=", 1))
        if not key:
            continue
        op = COMMANDS.get(key[0],"assign")
        key = key.lstrip("+!-.")
        tuning = {}
        if DENY.search(key) or DENY.search(section):
            kind = "restricted"
        elif key == "BaseProfileName":
            kind = "profile"
            if v:
                parents.append((at,v.strip('"').casefold()))
        elif key in ("CVars","CVarsArray") and "=" in v:
            kind = "cvar"
            control, val = v.split("=",1)
            control = control.strip()
            x = number(control, val.strip())
            if x is not None and re.fullmatch(r"[A-Za-z][A-Za-z0-9_.]{1,90}", control):
                tuning[control] = x
        elif v.startswith("("):
            kind = "record"
            for k,val in re.findall(r"(?:\(|,)\s*(\w+)\s*=\s*([^,()\s]+)",v):
                x = number(k,val)
                if x is not None:
                    tuning.setdefault(k,[]).append(x)
        else:
            kind = ("empty" if not v else "bool" if v.lower() in ("true","false") else
                    "numeric" if NUMBER.fullmatch(v) else "other")
            x = number(key,v)
            if x is not None:
                tuning["scalar"] = x
        rows.append([line,at,op,kind,tuning])
    return {"settings": rows, "profiles": [[a,profiles.get(b)] for a,b in parents]}


def identifier(v):
    return v if isinstance(v,str) and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,95}",v) and not DENY.search(v) else None


def descriptor(raw):
    data, relaxed = parse_descriptor(raw)
    def entry(v):
        item = {"name":identifier(v.get("Name"))}
        for k in ("Enabled","Optional","ExplicitlyLoaded"):
            if isinstance(v.get(k),bool):
                item[k] = v[k]
        for k in ("LoadingPhase","Type"):
            if k in v:
                item[k] = identifier(v[k])
        for k in ("PlatformAllowList","PlatformDenyList","TargetAllowList","TargetDenyList",
                  "SupportedTargetPlatforms","AdditionalDependencies"):
            if isinstance(v.get(k),list):
                item[k] = [identifier(name) for name in v[k]]
        return item
    return {"relaxed":relaxed, "flags":{k:data[k] for k in
            ("EnabledByDefault","CanContainContent","IsBetaVersion","IsExperimentalVersion",
             "ExplicitlyLoaded","Installed","DisableEnginePluginsByDefault","NoCode")
            if isinstance(data.get(k),bool)},
            "modules":[entry(v) for v in data.get("Modules",[])],
            "plugins":[entry(v) for v in data.get("Plugins",[])],
            "steps":{k:sum(len(commands) for commands in data[k].values())
                     for k in ("PreBuildSteps","PostBuildSteps") if isinstance(data.get(k),dict)}}


STAGES = {
    "automation":r"RunUAT|AutomationTool|Gauntlet|AutoTest|RunUnreal|UnrealEditor|BuildCookRun",
    "cook":r"Cook|CookOnTheFly|Cooked|CookContent|CookAll|CookDir",
    "build":r"Build|Compile|BuildGraph|UnrealBuildTool|TargetRules|ModuleRules|BuildPlugin",
    "package":r"Stage|Packaging|Package|PackageProject|UnrealPak|Pak|IoStore|Archive|StageFiles|Deploy|Copy|CopyFile|CopyTo",
    "localize":r"GatherText|Localize|Localization|LocalizationProvider",
    "report":r"Report|PerfReportTool|CsvToSvg|PerformanceReport|ReportGraphs|ReportTypes",
    "validate":r"Validate|Check|Test|verify|assert|ContentValidation|ValidateAssets|ValidateData",
    "hda_trigger":r"pressButton",
    "hda_graph":r"parm|parmTuple|children|parent|isBypassed|pwd|node|nodeType",
    "host":r"powershell|cmd|call|dotnet|python3?|bash|sh|subprocess|Popen|execFile|execSync",
    "author":r"bpy|hou|bmesh|unreal|scene|mesh|material|camera|animation|keyframe_insert|geometry|node_tree|link",
    "render":r"render|rendering|viewport|capture|screenshot|save_render|frame_set|image_settings|ffmpeg",
    "read":r"read|load|open|readFileSync|read_text|read_bytes|exists|existsSync|glob|loadFromFile",
    "publish":r"write|export|save|write_text|write_bytes|writeFileSync|save_as_mainfile|saveToFile",
    "gpu_storage":r"Buffer|RWBuffer|StructuredBuffer|RWStructuredBuffer|Texture2D|SamplerState|groupshared|ByteAddressBuffer",
    "gpu_compute":r"numthreads|SV_DispatchThreadID|SV_GroupID|SV_GroupIndex|InterlockedAdd|InterlockedMin|InterlockedMax|InterlockedOr|GroupMemoryBarrierWithGroupSync",
    "math":r"normalize|dot|cross|length|mul|lerp|clamp|saturate|transpose|distance|asuint|asfloat|countbits|firstbithigh",
}
MARKS = re.compile(r"\b(?:"+"|".join(f"(?P<{k}>{v})" for k,v in STAGES.items())+r")\b", re.I)


def workflow(text):
    result = []
    for line,s in enumerate(text.splitlines(),1):
        hits = Counter(m.lastgroup for m in MARKS.finditer(s))
        if hits:
            result.append([line,hits])
    return result


def python_facts(text):
    # Preserve line numbers when omitting legacy single-line print statements.
    parser = "ast"
    try:
        tree = ast.parse(text)
    except SyntaxError:
        masked, omitted = re.subn(r"(?m)^([ \t]*)print[ \t]+[^\n]*$", r"\1pass", text)
        try:
            tree = ast.parse(masked)
        except SyntaxError:
            return {"parser":"lexical", "stages":workflow(text)}
        parser = "ast_without_print"
    calls = []
    functions = [n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))]
    freq = Counter(n.name for n in functions)
    local = {n.name:n.lineno for n in functions if freq[n.name]==1}
    for n in ast.walk(tree):
        if isinstance(n,ast.Call):
            name = getattr(n.func,"id",getattr(n.func,"attr",""))
            mark = MARKS.fullmatch(name)
            calls.append([n.lineno,local.get(name) if isinstance(n.func,ast.Name) else None,
                          mark.lastgroup if mark else "other",len(n.args),len(n.keywords)])
    roles = {"export_tile_parser":"tiles","export_mantle":"shell","export_file_cache":"cache",
             "export_fbx":"interchange","export_traffic":"traffic","run":"dispatch"}
    return {"parser":parser,"omitted_prints":omitted if parser=="ast_without_print" else 0,
            "functions":sorted([n.lineno,n.end_lineno,roles.get(n.name,"other")] for n in functions),
            "calls":sorted(calls,key=lambda c:c[0])}


def build_xml(raw):
    check(b"<!ENTITY" not in raw.upper().replace(b"\0",b""), "XML entities refused")
    root = ET.fromstring(raw)
    kind = lambda n: n.tag.rsplit("}",1)[-1]
    # Only explicit within-file references. No variable or include expansion.
    nodes = [n for n in root.iter() if kind(n) in ("Node","Aggregate","Agent","Target","Task")]
    names = {n.get("Name"):i for i,n in enumerate(nodes) if n.get("Name")}
    edges, missing = [], 0
    for i,n in enumerate(nodes):
        for prop in ("Requires","After","DependsOnTargets"):
            for upstream in n.get(prop,"").split(";"):
                if upstream:
                    key = upstream.strip()
                    if key in names:
                        edges.append([names[key],i,prop])
                    else:
                        missing += 1
    actions = Counter(kind(n) for n in root.iter() if kind(n) in
                      ("Compile","Cook","Command","Copy","Report","Test","Spawn","Option","Property",
                       "Include","Import","PackageReference","ProjectReference","Exec","ForEach","Switch"))
    return {"nodes":len(nodes),"edges":edges,"external_or_dynamic":missing,"actions":actions}


def dependencies(code):
    """Attach brace-scoped conditional lines to the module references already
    in the code index. Skip assignments to unrelated booleans. Conditions are
    lexical, do not execute MSBuild or C# expressions."""
    scopes, pending, groups = [], None, []
    masked = idx.LEX.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), code)
    at = 0
    allowed = {"PublicDependencyModuleNames", "PrivateDependencyModuleNames",
               "PublicIncludePathModuleNames", "PrivateIncludePathModuleNames",
               "DynamicallyLoadedModuleNames", "ExtraModuleNames"}
    for m in idx.MODULE_CALL.finditer(code):
        if m[1] not in allowed or not masked.startswith(m[1],m.start()):
            continue
        for mark in re.finditer(r"\b(?:if|else|switch)\b|[{};]", masked[at:m.start()]):
            if mark[0]=="{":
                scopes.append(pending)
                pending=None
            elif mark[0]=="}":
                if scopes:
                    scopes.pop()
                pending=None
            elif mark[0]==";":
                pending=None
            else:
                pending=code.count("\n",0,at+mark.start())+1
        at=m.start()
        refs=[code.count("\n",0,m.start()+ref.start())+1
              for ref in re.finditer(r'"[a-zA-Z_]\w*"',m[0])]
        groups.append([code.count("\n",0,m.start())+1, m[1], refs, [p for p in scopes+[pending] if p]])
    return groups


def compiled(text,kind):
    code = idx.LEX.sub(lambda m: re.sub(r"[^\n]", " ", m[0]) if m[0].startswith("/") else m[0], text)
    result = {"stages":workflow(code)}
    if kind == "shader":
        result["threads"] = [list(map(int,m)) for m in re.findall(
            r"numthreads\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)",code)]
        result["resources"] = Counter(re.findall(
            r"\b(?:RW)?(?:StructuredBuffer|Texture[123]D(?:Array)?|TextureCube|ByteAddressBuffer|Buffer)\b",code))
        result["interfaces"] = [[code.count("\n",0,m.start())+1,m[1],m[2]] for m in re.finditer(
            r"\b((?:RW)?(?:StructuredBuffer|Buffer))\s*<\s*((?:u?int|float|half|bool)(?:[1-4](?:x[1-4])?)?)\s*>",code)]
    else:
        result["gates"] = [[i, sorted(set(re.findall(
            r"\b(?:Platform|Configuration|Type|bBuildEditor|bBuildDeveloperTools|bCompileAgainstEngine|bWithServerCode|bCompileAgainstEditor|bCompileWithPluginSupport)\b",s)))]
            for i,s in enumerate(code.splitlines(),1) if re.search(r"\b(?:if|switch)\s*\(",s)]
        result["dependencies"] = dependencies(code)
        result["settings"] = [[code.count("\n",0,m.start())+1,m[1],m[2]] for m in re.finditer(
            r"\b(bUseUnity|bEnforceIWYU|bUseRTTI|bEnableExceptions|bUsePCHFiles|bBuildAllModules|"
            r"bBuildDeveloperTools|bBuildWithEditorOnlyData|bUseLoggingInShipping|bCompileAgainstEngine)"
            r"\s*=\s*(true|false)\s*;",code)]
    return result


def selected(db):
    files = {}
    for fid, path, kind, size, sha in db.execute("SELECT id,path,kind,bytes,sha256 FROM files ORDER BY id"):
        p = Path(path)
        check(not p.is_absolute() and ".." not in p.parts, "Bad indexed path")
        if kind not in TYPES:
            kind = EXTRA.get(p.suffix.lower())
        if p.suffix.lower()==".json":
            kind = "json"
        if kind == "script":
            kind = "python" if p.suffix==".py" else "launcher"
        if kind:
            files[fid] = (path,kind,size,sha)
    return files


def parse(kind, raw):
    if kind in ("plugin","project"):
        return descriptor(raw)
    if kind == "build_xml":
        return build_xml(raw)
    if kind == "json":
        data, relaxed = parse_descriptor(raw)
        fields = Counter()
        stages = Counter()
        def walk(v):
            fields[type(v).__name__] += 1
            if isinstance(v,dict):
                for k, child in v.items():
                    stages.update(m.lastgroup for m in MARKS.finditer(k))
                    walk(child)
            elif isinstance(v,list):
                for item in v:
                    walk(item)
        walk(data)
        return {"relaxed":relaxed, "types":fields,"key_roles":stages}
    encoding = "utf-16" if raw.startswith((b"\xff\xfe",b"\xfe\xff")) else "utf-8-sig"
    text = raw.decode(encoding)
    if kind == "config":
        return config(text)
    if kind in ("python","zip_python"):
        return python_facts(text)
    if kind in ("shader","csharp"):
        return compiled(text,kind)
    return {"stages":workflow(text)}


def inspect_zip(f, db, files, records):
    embedded = {path.split("!/",1)[1]:fid for fid,(path,k,_,_) in files.items() if k=="zip_python"}
    members = db.execute("SELECT path,kind,bytes,sha256 FROM members WHERE kind IN "
                         "('python','houdini_asset','houdini_scene') ORDER BY path").fetchall()
    result = {}
    with zipfile.ZipFile(f) as z:
        for i,(path,k,size,sha) in enumerate(members):
            info=z.getinfo(path)
            check(size==info.file_size and size<=128*idx.MIB, "Unexpected member size")
            data=z.read(info)
            check(digest(data)==sha, "Member digest mismatch")
            if k=="python":
                fid=embedded[path]
                check(files[fid][2:]==(len(data),sha), "Nested source mismatch")
                records[str(fid)] = {"kind":"zip_python","sha256":sha,**parse("zip_python",data)}
                continue
            group = "scenes" if k=="houdini_scene" else "labs_library" if path.endswith("SideFX_Labs.hda") else "project_libraries"
            networks = ([houdini.network(houdini.records(data))] if group=="scenes" else houdini.library(data))
            result[str(i)]={"category":group,"definitions":networks}
    return {"members":result}


def extract(root, db, files):
    safe_path(root)
    rows={}
    for fid,(path,kind,size,sha) in files.items():
        if kind=="zip_python":
            continue
        with open_read(root/path) as f:
            if kind=="zip":
                check(sha and hashlib.file_digest(f,"sha256").hexdigest()==sha, "ZIP digest mismatch")
                f.seek(0)
                item=inspect_zip(f,db,files,rows)
            else:
                check(size<=idx.MAX_TEXT, "Oversize workflow input")
                raw=f.read(idx.MAX_TEXT+1)
                check(len(raw)==size and (not sha or digest(raw)==sha), "Source differs from index")
                sha=digest(raw)
                item=parse(kind,raw)
        rows[str(fid)]={"kind":kind,"sha256":sha,**item}
    return rows


def summary(records, files):
    check(set(records)=={str(fid) for fid in files}, "Incomplete workflow coverage")
    kinds, counts, stages, shape, ops, script_ops = (Counter() for _ in range(6))
    hda={}
    for fid, row in records.items():
        _,kind,_,sha=files[int(fid)]
        check(row["kind"]==kind and re.fullmatch("[a-f0-9]{64}",row["sha256"]) and
              (not sha or sha==row["sha256"]), "Incorrect file binding")
        kinds[kind]+=1
        if not sha:
            counts["first_content_digest"]+=1
        for _,marks in row.get("stages",[]):
            stages.update(marks)
        if kind=="config":
            for _,_,op,t,tuning in row["settings"]:
                ops[op]+=1
                shape[t]+=1
                counts["tuned_entries"]+=bool(tuning)
            counts["profile_edges_local"]+=sum(p is not None for _,p in row["profiles"])
            counts["profile_edges_external"]+=sum(p is None for _,p in row["profiles"])
        elif kind in ("plugin","project"):
            counts["declared_modules"]+=len(row["modules"])
            counts["explicit_module_phases"]+=sum(bool(x.get("LoadingPhase")) for x in row["modules"])
            for p in row["plugins"]:
                counts["plugin_refs_"+str(p.get("Enabled","implicit")).lower()]+=1
        elif kind=="build_xml":
            counts["xml_nodes"]+=row["nodes"]
            counts["xml_edges"]+=len(row["edges"])
            counts["xml_dynamic_or_external"]+=row["external_or_dynamic"]
        elif kind=="csharp":
            counts["build_gate_candidates"]+=sum(bool(k) for _,k in row["gates"])
            counts["module_dependency_groups"]+=len(row["dependencies"])
            counts["guarded_module_groups"]+=sum(bool(d[3]) for d in row["dependencies"])
            counts["build_bool_switches"]+=len(row["settings"])
        elif kind=="shader":
            counts["shader_thread_declarations_literal"]+=len(row["threads"])
            counts["shader_resource_markers"]+=sum(row["resources"].values())
        elif kind in ("python","zip_python"):
            counts["python_"+row["parser"]]+=1
            counts["omitted_print_statements"]+=row.get("omitted_prints",0)
            for _,_,role in row.get("functions",[]):
                if role!="other":
                    counts["function_"+role]+=1
            for _,target,role,_,_ in row.get("calls",[]):
                counts["python_local_call_candidates"]+=target is not None
                script_ops[role]+=1
        elif kind=="zip":
            for member in row["members"].values():
                group=hda.setdefault(member["category"],{"counts":Counter(),"operations":Counter(),
                        "callbacks":Counter(),"controls":Counter(),"callback_operations":Counter()})
                group["counts"]["members"]+=1
                for d in member["definitions"]:
                    group["counts"]["definitions"]+=1
                    if "counts" in d:
                        group["counts"]["graphs"]+=1
                        group["counts"].update(d["counts"])
                        group["operations"].update(d["operations"])
                        check(sum(e[-1] for e in d["supplementary_edges"])==
                              sum(d["counts"].get(k,0) for k in ("dot_to_operator","dot_to_port","subnet_port")),
                              "Edge totals disagree")
                    group["controls"].update(d.get("controls",{}))
                    group["callbacks"].update(d.get("callbacks",{}).keys())
                    for v in d.get("callbacks",{}).values():
                        group["callback_operations"].update(v)
    if kinds["zip"]:
        with open_read(idx.RECEIPT.with_name("procedural-index.json")) as f:
            old=json.load(f)
        check(set(hda)=={"project_libraries","labs_library","scenes"},"Missing networks")
        for key,v in hda.items():
            c=v["counts"]
            prev=old[key]
            check((c["inputs"],c["empty"],c["direct"],c["graphs"])==
                  (prev["input_records"],prev["empty"],prev["direct_local_connections"],prev["graphs"]),
                  "Previous network counts differ")
            check(c["unresolved"]+c["subnet_port"]+c["dot_to_operator"]+c["dot_to_port"]==
                  prev.get("indirect",0)+prev.get("unresolved",0), "Input totals disagree")
    return {"selected":len(files),"file_kinds":kinds,"metrics":counts,"config_shapes":shape,
            "config_operations":ops,"stage_markers":stages,"python_calls":script_ops,"houdini":hda}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key")
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("project",type=Path,nargs="?")
    mode.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    folder,receipt=idx.locations(None if args.key=="city-sample" else args.key)
    db,base=idx.verify(folder,receipt)
    with closing(db):
        process(args, folder, receipt, db, base)


def process(args, folder, receipt, db, base):
    private=folder.parent/"toolchain.json.gz"
    public=receipt.with_name("toolchain.json")
    files=selected(db)
    excluded = Counter(k for i,k in db.execute("SELECT id,kind FROM files") if i not in files)
    def report(blob):
        payload=json.loads(gzip.decompress(blob))
        check(payload["source_index_sha256"]==base["database_sha256"], "Wrong code index")
        return {"schema":SCHEMA,"key":args.key,"source_index_sha256":payload["source_index_sha256"],
                "private_sha256":digest(blob), "outside_workflow_scope":excluded,
                **summary(payload["records"], files),
                "scope":"Static declarations and selected numeric controls. Lexical markers can include inactive branches. No execution, config merge, code bodies or media."}
    if args.project:
        check(not private.exists() and not public.exists(),"Refusing overwrite")
        records=extract(args.project.absolute(),db,files)
        payload={"source_index_sha256":base["database_sha256"],"records":records}
        blob=gzip.compress(json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode(),mtime=0)
        totals=report(blob)
        atomic(private,blob,0o600)
        atomic(public,(json.dumps(totals,sort_keys=True,indent=2)+"\n").encode(),0o644)
    with open_read(private) as f:
        totals=report(f.read())
    with open_read(public) as f:
        check(totals==json.load(f),"Toolchain receipt mismatch")
    print(json.dumps(totals,sort_keys=True))


if __name__=="__main__":
    main()
