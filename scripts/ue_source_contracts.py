#!/usr/bin/env python3
"""Index source test contracts and packaged Windows module surfaces, offline.

Runs on a local UE placement already recorded by ue_port_archive.py. The private
file holds names and counts, never test bodies, debug streams or asset payloads.
The public receipt contains coverage totals only. No vendor module is executed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import struct
import subprocess
from uuid import UUID

from ue_behavior_index import masked
from ue_city_code_index import atomic
from ue_port_archive import require

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'foreplay.ue_source_contracts/1'
MACRO = re.compile(r'\bIMPLEMENT_(\w*?)AUTOMATION_TEST\s*\(\s*(\w+)\s*,')
CASE_NAME = re.compile(r'\s*(?:TEXT\(\s*)?"([\w. /:+\-]+)"')
BODY = re.compile(r'\b(\w+)::RunTest\s*\([^;{}]*\)\s*(?:const\s*)?\{')
CALL = re.compile(r'\b([A-Za-z_]\w*)\s*\(')
CHECK = re.compile(r'(?:Test(?:True|False|Equal|Not|Null|Valid|Invalid|Nearly)|AddError|AddExpectedError)')
SOURCE = {'.cpp', '.cxx', '.cc', '.h', '.hpp', '.inl'}
NATIVE = {'.dll', '.pdb'}


def automation(text):
    """Keep literal names, lexical calls and locations. Do not evaluate macros."""
    code = masked(text)
    stack, ends = [], {}
    for token in re.finditer('[{}]', code):
        if token[0] == '{':
            stack.append(token.start())
        elif stack:
            ends[stack.pop()] = token.start()
    bodies = {}
    for m in BODY.finditer(code):
        if m.end()-1 in ends:
            calls = Counter(CALL.findall(code[m.end():ends[m.end()-1]]))
            bodies[m[1]] = {k: v for k, v in sorted(calls.items())
                            if k not in {'if', 'for', 'while', 'switch', 'sizeof', 'return'}}
    cases = []
    for m in MACRO.finditer(code):
        name = CASE_NAME.match(text, m.end())
        cases.append(dict(line=text.count('\n', 0, m.start())+1, fixture=m[2],
                          variant=m[1].strip('_'), contract=name[1] if name else None,
                          run_test=bodies.get(m[2])))
    return cases


def module(data):
    """Parse llvm-readobj output without retaining link paths or build addresses."""
    require(re.search(r'^Format: COFF-', data, re.M), 'Expected a PE/COFF library')
    imports, exports = {}, []
    for item in re.finditer(r'^(Import|DelayImport|Export) \{\n(.*?)^\}', data, re.M | re.S):
        name = re.search(r'^  Name: (.*)$', item[2], re.M)
        if item[1] == 'Export':
            exports.append(name[1] if name else '')
        else:
            require(name, 'Missing COFF import name')
            imports.setdefault(name[1], []).extend(re.findall(r'^  Symbol: (.+?) \(\d+\)$', item[2], re.M))
    guid = re.search(r'PDBGUID: \{([A-Fa-f\d-]+)\}', data)
    age = re.search(r'PDBAge: (\d+)', data)
    return dict(format=re.search(r'^Format: (.*)$', data, re.M)[1],
                imports=imports, exports=exports,
                debug=[guid[1].upper(), int(age[1])] if guid and age else None)


def debug(data):
    guid = re.search(r'GUID: \{([A-Fa-f\d-]+)\}', data)
    age = re.search(r'Age: (\d+)', data)
    require(guid and age, 'Missing PDB identity')
    return dict(debug=[guid[1].upper(), int(age[1])],
                types='Has Types: true' in data, globals='Has Globals: true' in data)


def portable_pdb(data):
    """Read the content ID from the ECMA metadata root's #Pdb stream."""
    require(data.startswith(b'BSJB') and len(data) >= 20, 'Bad portable PDB header')
    header = 16 + int.from_bytes(data[12:16], 'little')
    require(header <= len(data)-4, 'Truncated portable PDB version')
    count = int.from_bytes(data[header+2:header+4], 'little')
    cursor = header + 4
    for _ in range(count):
        require(cursor <= len(data)-9, 'Truncated portable PDB stream')
        offset, n = struct.unpack_from('<II', data, cursor)
        require(offset+n <= len(data), 'Truncated stream data')
        end = data.find(b'\0', cursor+8, cursor+40)
        require(end >= 0, 'Unterminated portable PDB stream')
        if data[cursor+8:end] == b'#Pdb':
            require(n >= 20, 'Truncated portable PDB identifier')
            ident = str(UUID(bytes_le=data[offset:offset+16])).upper()
            return dict(debug=[ident, 1], portable=True)
        cursor = (end+4) & ~3
    raise ValueError('Missing #Pdb stream')


def descriptors(vault, receipt):
    index = vault / 'reference/index.sqlite'
    with index.open('rb') as stream:
        require(hashlib.file_digest(stream, 'sha256').hexdigest() == receipt['database']['sha256'],
                'Metadata digest mismatch')
    db = sqlite3.connect(index.as_uri()+'?mode=ro&immutable=1', uri=True)
    try:
        return {key: (size, sha.hex()) for key, size, sha in
                db.execute('SELECT path,size,sha256 FROM files ORDER BY path')
                if Path(key).suffix.lower() in SOURCE | NATIVE}
    finally:
        db.close()


def collect(root, files):
    root = root.resolve(strict=True)
    result = {}
    for name, (n, digest) in files.items():
        path = (root / name).resolve(strict=True)
        require(path.is_relative_to(root) and path.stat().st_size == n, 'Archive path mismatch')
        with path.open('rb') as stream:
            require(hashlib.file_digest(stream, 'sha256').hexdigest() == digest, 'Source digest mismatch')
        ext = path.suffix.lower()
        if ext == '.pdb':
            with path.open('rb') as stream:
                if stream.read(4) == b'BSJB':
                    stream.seek(0)
                    result[name] = dict(sha256=digest, **portable_pdb(stream.read()))
                    continue
        if ext in SOURCE:
            data = dict(tests=automation(path.read_text(encoding='utf-8-sig', errors='replace')))
        else:
            cmd = (['llvm-readobj', '--file-headers', '--coff-debug-directory', '--coff-exports',
                    '--coff-imports'] if ext == '.dll' else ['llvm-pdbutil', 'dump', '-summary'])
            raw = subprocess.check_output([*cmd, path], timeout=120, text=True, errors='replace')
            data = (module if ext == '.dll' else debug)(raw)
        result[name] = dict(sha256=digest, **data)
    return result


def describe(entries, files):
    require(entries.keys() == files.keys(), 'Unexpected source/native set')
    stats, plugins, types = Counter(), Counter(), Counter()
    debug_ids = {tuple(m['debug']) for k, m in entries.items() if k.lower().endswith('.pdb')}
    for name, entry in entries.items():
        require(entry['sha256'] == files[name][1], 'Source attribution mismatch')
        p = Path(name)
        if p.suffix.lower() == '.dll':
            stats['dlls'] += 1
            stats['export_entries'] += len(entry['exports'])
            stats['observed_import_symbols'] += sum(map(len, entry['imports'].values()))
            stats['modules_matching_packaged_pdb'] += int(tuple(entry['debug'] or ()) in debug_ids)
        elif p.suffix.lower() == '.pdb':
            stats['pdbs'] += 1
            if entry.get('portable'):
                stats['portable_pdbs'] += 1
            else:
                stats['pdbs_with_types'] += int(entry['types'])
        else:
            stats['cpp_files'] += 1
            for t in entry['tests']:
                require(t['line'] > 0 and t['fixture'], 'Invalid declaration')
                stats['declarations'] += 1
                stats['with_literal_contract'] += int(t['contract'] is not None)
                stats['with_local_run_test'] += int(t['run_test'] is not None)
                stats['assertion_calls'] += sum(n for k, n in (t['run_test'] or {}).items() if CHECK.match(k))
                types[t['variant']] += 1
                plugin = p.parts[1] if len(p.parts) > 2 and p.parts[0] == 'Plugins' else 'Project'
                plugins[plugin] += 1
    return dict(counts=dict(stats), test_forms=dict(types), declarations_by_plugin=dict(plugins))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--key', required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--verify', action='store_true')
    mode.add_argument('--root', type=Path)
    args = ap.parse_args()
    require(re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', args.key), 'Bad key')
    vault = ROOT/'port_mounts/port-archives'/args.key
    public = ROOT/'docs/ports'/args.key
    meta = json.loads((public/'port-archive.json').read_text())
    files = descriptors(vault, meta)
    index, report = vault/'contracts.json.gz', public/'source-contracts.json'
    if args.verify:
        blob = index.read_bytes()
        require(index.stat().st_mode & 0o077 == 0, 'Restrict the local contract index')
        require(hashlib.sha256(blob).hexdigest() == json.loads(report.read_text())['sha256'],
                'Contract digest mismatch')
    else:
        require(not index.exists() and not report.exists(), 'Existing archive, use --verify')
        local = collect(args.root, files)
        blob = gzip.compress(json.dumps(local, sort_keys=True, separators=(',', ':')).encode(), mtime=0)
    result = dict(schema=SCHEMA, tree_sha256=meta['tree']['sha256'],
                  sha256=hashlib.sha256(blob).hexdigest(),
                  **describe(json.loads(gzip.decompress(blob)), files))
    if args.verify:
        require(json.loads(report.read_text()) == result, 'Receipt totals mismatch')
    else:
        atomic(index, blob, 0o600)
        atomic(report, (json.dumps(result, sort_keys=True, indent=2)+'\n').encode(), 0o644)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
