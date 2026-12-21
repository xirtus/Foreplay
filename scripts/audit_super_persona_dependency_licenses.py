#!/usr/bin/env python3
"""Reproducible dependency-license audit and CycloneDX SBOM for Super Persona.

Reads the actual workspace with:

    cargo metadata --locked --offline --all-features --format-version 1

and the actual Cargo.lock.  It writes deterministic report files under
docs/persona/ and can verify that those files are current with --check.

This is a license-expression inventory and engineering alert, not a legal
compatibility opinion.  The grouping below is deliberately explicit so a
reviewer can change it without guessing what the script called "ok".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tomllib
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

AUDIT_SCHEMA = "foreplay.super-persona.release-dependency-audit/1"
SBOM_FORMAT = "CycloneDX"
SBOM_SPEC_VERSION = "1.5"
AUDIT_PATH = "docs/persona/super-persona-release-dependency-audit.json"
SBOM_PATH = "docs/persona/super-persona-release-sbom.cdx.json"
REPORT_PATH = "docs/persona/super-persona-release-dependency-licenses.md"
METADATA_COMMAND = ["cargo", "metadata", "--locked", "--offline", "--all-features", "--format-version", "1"]
SCOPE_ROOTS = ("super-persona", "foreplay-persona", "foreplay-player", "foreplay-editor")
RUNTIME_ROOTS = ("super-persona", "foreplay-persona", "foreplay-player")
WORKSPACE_LICENSES = ("MPL-2.0", "GPL-3.0-only")

# Engineering groupings.  They are not a statement that every ID is legally
# interchangeable, nor a compatibility opinion for a particular distribution.
PERMISSIVE_STYLE = {
    "0BSD", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "BSL-1.0",
    "CC0-1.0", "CDLA-Permissive-2.0", "ISC", "MIT", "MIT-0", "Unicode-3.0",
    "Unlicense", "Zlib",
}
FONT_AND_SPECIAL_REVIEW = {"OFL-1.1", "Ubuntu-font-1.0"}
WEAK_COPYLEFT = {"MPL-2.0", "LGPL-2.1-or-later"}
STRONG_COPYLEFT = {"GPL-2.0-only", "GPL-3.0-only", "AGPL-3.0-only"}
KNOWN_EXCEPTIONS = {"LLVM-exception"}
PREFERRED = PERMISSIVE_STYLE | {"MPL-2.0"}
KNOWN_IDS = PREFERRED | FONT_AND_SPECIAL_REVIEW | WEAK_COPYLEFT | STRONG_COPYLEFT

TOKEN_RE = re.compile(r"\(|\)|AND|OR|WITH|[A-Za-z0-9][A-Za-z0-9.+\-]*")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_legacy(expression: str) -> str:
    """Cargo accepts legacy '/', e.g. MIT/Apache-2.0, which meant OR."""
    return expression.replace("/", " OR ")


def tokenize(expression: str) -> list[str]:
    text = normalize_legacy(expression)
    tokens = TOKEN_RE.findall(text)
    remainder = TOKEN_RE.sub(" ", text).strip()
    if remainder:
        raise ValueError(f"unrecognized characters in license expression: {remainder!r}")
    if not tokens:
        raise ValueError("empty license expression")
    return tokens


class ExpressionParser:
    def __init__(self, tokens: list[str]):
        self.tokens = tokens
        self.index = 0

    def peek(self) -> str | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def take(self) -> str:
        token = self.peek()
        if token is None:
            raise ValueError("unexpected end of license expression")
        self.index += 1
        return token

    def parse(self) -> Any:
        node = self.parse_or()
        if self.peek() is not None:
            raise ValueError(f"unexpected token {self.peek()!r}")
        return node

    def parse_or(self) -> Any:
        node = self.parse_and()
        while self.peek() == "OR":
            self.take()
            node = ("or", node, self.parse_and())
        return node

    def parse_and(self) -> Any:
        node = self.parse_atom()
        while self.peek() == "AND":
            self.take()
            node = ("and", node, self.parse_atom())
        return node

    def parse_atom(self) -> Any:
        token = self.take()
        if token == "(":
            node = self.parse_or()
            if self.take() != ")":
                raise ValueError("missing closing parenthesis")
            return node
        if token in {"AND", "OR", "WITH", ")"} or token.startswith(("AND", "OR")):
            raise ValueError(f"unexpected token {token!r}")
        exception = None
        if self.peek() == "WITH":
            self.take()
            exception = self.take()
            if exception in {"AND", "OR", "WITH", "(", ")"}:
                raise ValueError(f"invalid exception {exception!r}")
        return ("license", token, exception)


def parse_expression(expression: str) -> Any:
    return ExpressionParser(tokenize(expression)).parse()


def options(node: Any) -> list[frozenset[str]]:
    """Expand to disjunctive normal form as sets of license/exception leaves."""
    kind = node[0]
    if kind == "license":
        leaf = node[1] if node[2] is None else f"{node[1]} WITH {node[2]}"
        return [frozenset({leaf})]
    if kind == "or":
        return options(node[1]) + options(node[2])
    if kind == "and":
        left, right = options(node[1]), options(node[2])
        return list(dict.fromkeys(a | b for a in left for b in right))
    raise ValueError(f"bad node {kind}")


def split_leaf(leaf: str) -> tuple[str, str | None]:
    if " WITH " in leaf:
        base, exception = leaf.split(" WITH ", 1)
        return base, exception
    return leaf, None


def leaf_ids(node: Any) -> set[str]:
    kind = node[0]
    if kind == "license":
        ids = {node[1]}
        if node[2] is not None:
            ids.add(node[2])
        return ids
    return leaf_ids(node[1]) | leaf_ids(node[2])


def option_is_preferred(option: frozenset[str]) -> bool:
    for leaf in option:
        base, exception = split_leaf(leaf)
        if base not in PREFERRED:
            return False
        if exception is not None and exception not in KNOWN_EXCEPTIONS:
            return False
    return True


def annotation(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def analyse_expression(expression: str | None) -> dict[str, Any]:
    """Return a small stable analysis record for one package license field."""
    if not expression or not expression.strip():
        return {"original": expression, "normalized": None, "parse_error": "missing license", "options": [], "preferred_options": [], "flags": ["missing_license"]}
    try:
        tree = parse_expression(expression)
    except ValueError as error:
        return {"original": expression, "normalized": normalize_legacy(expression), "parse_error": str(error), "options": [], "preferred_options": [], "flags": ["unparseable_expression"]}
    ids = leaf_ids(tree)
    unknown = sorted(value for value in ids if value not in KNOWN_IDS and value not in KNOWN_EXCEPTIONS)
    unknown_exceptions = sorted({exc for opt in options(tree) for leaf in opt for _, exc in [split_leaf(leaf)] if exc and exc not in KNOWN_EXCEPTIONS})
    opts = options(tree)
    preferred = sorted({" AND ".join(sorted(opt)) for opt in opts if option_is_preferred(opt)})
    flags: list[str] = []
    if "/" in expression:
        flags.append("legacy_slash_normalized_to_or")
    if unknown:
        flags.append("unknown_license_id")
    if unknown_exceptions:
        flags.append("unknown_exception")
    if not preferred:
        flags.append("no_preferred_code_license_option")
    bases = {split_leaf(leaf)[0] for opt in opts for leaf in opt}
    if bases & FONT_AND_SPECIAL_REVIEW:
        flags.append("font_or_special_license_review")
    if bases & STRONG_COPYLEFT:
        flags.append("strong_copyleft_alternative")
    if bases & {"LGPL-2.1-or-later"}:
        flags.append("lgpl_alternative")
    return {
        "original": expression,
        "normalized": normalize_legacy(expression),
        "parse_error": None,
        "license_ids": sorted(ids),
        "unknown_license_ids": unknown,
        "unknown_exceptions": unknown_exceptions,
        "options": [" AND ".join(sorted(opt)) for opt in opts],
        "preferred_options": preferred,
        "preferred_license_choice": preferred[0] if preferred else None,
        "flags": flags,
    }


def load_metadata(root: Path) -> tuple[dict[str, Any], bytes]:
    result = subprocess.run(METADATA_COMMAND, cwd=root, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return json.loads(result.stdout), result.stdout


def read_lock(root: Path) -> tuple[dict[str, Any], bytes]:
    data = (root / "Cargo.lock").read_bytes()
    return tomllib.loads(data.decode("utf-8")), data


def closure(root_ids: Iterable[str], nodes: dict[str, Any]) -> set[str]:
    seen: set[str] = set()
    stack = list(root_ids)
    while stack:
        item = stack.pop()
        if item in seen:
            continue
        seen.add(item)
        stack.extend(dep["pkg"] for dep in nodes[item].get("deps", []))
    return seen


def purl(name: str, version: str) -> str:
    # Percent-encode only characters that could break a package URL; leave the
    # common Cargo characters readable.
    from urllib.parse import quote
    return f"pkg:cargo/{quote(name, safe='-._~')}@{quote(version, safe='-._~+')}"


def build_data(root: Path) -> tuple[dict[str, Any], dict[str, Any], str]:
    metadata, metadata_bytes = load_metadata(root)
    lock, lock_bytes = read_lock(root)
    lock_sha = sha256_bytes(lock_bytes)
    packages = sorted(metadata["packages"], key=lambda p: (p["name"].lower(), p["version"], p["id"]))
    by_id = {p["id"]: p for p in packages}
    nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}
    workspace_members = set(metadata["workspace_members"])
    lock_entries = {(p["name"], p["version"]) for p in lock.get("package", [])}
    metadata_entries = {(p["name"], p["version"]) for p in packages}
    lock_checksum = {(p["name"], p["version"]): p.get("checksum") for p in lock.get("package", []) if p.get("checksum")}
    lock_sources = {(p["name"], p["version"]): p.get("source") for p in lock.get("package", [])}

    closure_sets: dict[str, set[str]] = {"workspace": set(by_id)}
    for scope in SCOPE_ROOTS:
        roots = [p["id"] for p in packages if p["name"] == scope and p["id"] in workspace_members]
        if not roots:
            raise ValueError(f"workspace member scope root not found: {scope}")
        closure_sets[scope] = closure(roots, nodes)

    issues: dict[str, Any] = {
        "missing_license": [],
        "unparseable_expression": [],
        "unknown_license_ids": [],
        "workspace_license_field_issue": [],
        "lock_metadata_mismatch": {
            "in_metadata_not_lock": sorted(f"{n}@{v}" for n, v in metadata_entries - lock_entries),
            "in_lock_not_metadata": sorted(f"{n}@{v}" for n, v in lock_entries - metadata_entries),
        },
        "gpl_workspace_crates_reachable_from_runtime_roots": [],
    }

    analyses: dict[str, dict[str, Any]] = {}
    for package in packages:
        item = analyse_expression(package.get("license"))
        analyses[package["id"]] = item
        if item["parse_error"] == "missing license":
            issues["missing_license"].append(f"{package['name']}@{package['version']}")
        elif item["parse_error"]:
            issues["unparseable_expression"].append({"package": f"{package['name']}@{package['version']}", "error": item["parse_error"]})
        elif item["unknown_license_ids"] or item["unknown_exceptions"]:
            issues["unknown_license_ids"].append({"package": f"{package['name']}@{package['version']}", "unknown": item["unknown_license_ids"] + item["unknown_exceptions"]})

    workspace_license_counts: dict[str, list[str]] = defaultdict(list)
    for package in packages:
        if package["id"] not in workspace_members:
            continue
        license_id = package.get("license")
        workspace_license_counts[license_id].append(f"{package['name']}@{package['version']}")
        if license_id not in WORKSPACE_LICENSES:
            issues["workspace_license_field_issue"].append(f"{package['name']}@{package['version']}: {license_id!r}")

    for scope in RUNTIME_ROOTS:
        for item in sorted(closure_sets[scope] & workspace_members, key=lambda i: (by_id[i]["name"], by_id[i]["version"])):
            package = by_id[item]
            if package.get("license") == "GPL-3.0-only":
                issues["gpl_workspace_crates_reachable_from_runtime_roots"].append({"scope": scope, "package": package["name"], "version": package["version"]})

    runtime_scope_checks: dict[str, Any] = {}
    for scope in RUNTIME_ROOTS:
        ext = sorted(
            (i for i in closure_sets[scope] if i not in workspace_members),
            key=lambda i: (by_id[i]["name"].lower(), by_id[i]["version"]),
        )
        no_preferred = []
        font_review = []
        strong_alt = []
        weak_alt = []
        for item in ext:
            package = by_id[item]
            analysis = analyses[item]
            if analysis["parse_error"]:
                continue
            if not analysis["preferred_options"]:
                no_preferred.append({"name": package["name"], "version": package["version"], "license": package.get("license"), "flags": analysis["flags"]})
            if "font_or_special_license_review" in analysis["flags"]:
                font_review.append({"name": package["name"], "version": package["version"], "license": package.get("license")})
            if "strong_copyleft_alternative" in analysis["flags"]:
                strong_alt.append({"name": package["name"], "version": package["version"], "license": package.get("license"), "preferred_license_choice": analysis["preferred_license_choice"]})
            if "lgpl_alternative" in analysis["flags"]:
                weak_alt.append({"name": package["name"], "version": package["version"], "license": package.get("license"), "preferred_license_choice": analysis["preferred_license_choice"]})
        runtime_scope_checks[scope] = {
            "packages": len(closure_sets[scope]),
            "third_party": len(ext),
            "external_with_no_preferred_code_license_option": no_preferred,
            "external_font_or_special_license_review": font_review,
            "external_strong_copyleft_alternative": strong_alt,
            "external_lgpl_alternative": weak_alt,
            "gpl_workspace_crates": [x for x in issues["gpl_workspace_crates_reachable_from_runtime_roots"] if x["scope"] == scope],
        }

    # Flagged third-party packages and aggregate expression counts.
    flagged: list[dict[str, Any]] = []
    for package in packages:
        if package["id"] in workspace_members:
            continue
        analysis = analyses[package["id"]]
        if not analysis["flags"]:
            continue
        scopes = sorted(scope for scope, members in closure_sets.items() if package["id"] in members)
        flagged.append({
            "name": package["name"], "version": package["version"], "bom_ref": purl(package["name"], package["version"]),
            "license": package.get("license"), "license_analysis": analysis, "scopes": scopes,
        })

    expression_counts: Counter[str] = Counter(p.get("license") for p in packages)
    expression_records = []
    for expression, count in sorted(expression_counts.items(), key=lambda item: (-item[1], item[0] or "")):
        sample = next(p for p in packages if p.get("license") == expression)
        analysis = analyse_expression(expression)
        owners = [p["name"] for p in packages if p.get("license") == expression]
        expression_records.append({
            "expression": expression, "packages": count,
            "examples": sorted(owners)[:8],
            "analysis": analysis,
            "all_workspace_members": all(p["id"] in workspace_members for p in packages if p.get("license") == expression),
        })

    license_id_counts: Counter[str] = Counter()
    for package in packages:
        analysis = analyses[package["id"]]
        for license_id in analysis.get("license_ids", []):
            if license_id not in KNOWN_EXCEPTIONS:
                license_id_counts[license_id] += 1

    scopes_summary = {}
    for scope, members in closure_sets.items():
        scopes_summary[scope] = {
            "packages": len(members),
            "workspace_members": len(members & workspace_members),
            "third_party": len(members - workspace_members),
            "license_expressions": dict(sorted(Counter(by_id[i].get("license") for i in members).items(), key=lambda x: (-x[1], x[0] or ""))),
        }

    audit = {
        "schema": AUDIT_SCHEMA,
        "not_legal_advice": True,
        "scope": "Resolved Cargo graph for the current workspace at all features (all-target metadata). Package-level license expressions only; not a file-level copyright or compatibility opinion.",
        "inputs": {
            "cargo_lock_sha256": lock_sha,
            "cargo_lock_package_count": len(lock.get("package", [])),
            "metadata_command": " ".join(METADATA_COMMAND),
            "metadata_package_count": len(packages),
            "metadata_bytes_sha256": sha256_bytes(metadata_bytes),
            "workspace_member_count": len(workspace_members),
            "workspace_version": next((p["version"] for p in packages if p["id"] in workspace_members and p["name"] == "foreplay-ir"), None),
        },
        "policy_groups": {
            "note": "Engineering groupings used only to flag review directions; they are not a legal compatibility determination.",
            "preferred_for_notice_choice": sorted(PREFERRED),
            "permissive_style": sorted(PERMISSIVE_STYLE),
            "font_and_special_review": sorted(FONT_AND_SPECIAL_REVIEW),
            "weak_copyleft": sorted(WEAK_COPYLEFT),
            "strong_copyleft": sorted(STRONG_COPYLEFT),
            "known_exceptions": sorted(KNOWN_EXCEPTIONS),
            "workspace_crate_licenses_allowed": list(WORKSPACE_LICENSES),
        },
        "license_id_counts": dict(sorted(license_id_counts.items(), key=lambda x: (-x[1], x[0]))),
        "license_expression_counts": expression_records,
        "scopes": scopes_summary,
        "flagged_third_party_packages": flagged,
        "issues": issues,
        "runtime_scope_checks": runtime_scope_checks,
        "workspace_crate_licenses": {k: sorted(v) for k, v in sorted(workspace_license_counts.items())},
        "notes": [
            "An OR alternative was selected only to name a preferred notice choice; the copyright/licence holder must confirm it and notices must name it.",
            "The SBOM records every resolved package, its license expression and scope labels; registry checksums come from Cargo.lock.",
            "All-target metadata includes target-specific crates (for example r-efi, wasi and Windows crates) regardless of the host platform.",
            "Package license fields can omit bundled files, vendored code or separately licensed assets; no per-package LICENSE text or file-level audit was performed.",
        ],
    }

    sbom = build_sbom(audit, packages, analyses, closure_sets, workspace_members, nodes, lock_checksum, lock_sha)
    markdown = render_markdown(audit, packages, flagged, expression_records, license_id_counts)
    return audit, sbom, markdown


def build_sbom(audit: dict[str, Any], packages: list[dict[str, Any]], analyses: dict[str, Any],
               closure_sets: dict[str, set[str]], workspace_members: set[str], nodes: dict[str, Any],
               lock_checksum: dict[tuple[str, str], str], lock_sha: str) -> dict[str, Any]:
    refs = {p["id"]: purl(p["name"], p["version"]) for p in packages}
    components = []
    for package in packages:
        pid = package["id"]
        analysis = analyses[pid]
        scopes = sorted(scope for scope, members in closure_sets.items() if pid in members)
        properties = [
            {"name": "foreplay:workspace_member", "value": "true" if pid in workspace_members else "false"},
            {"name": "foreplay:third_party", "value": "false" if pid in workspace_members else "true"},
            {"name": "foreplay:license_source", "value": "Cargo.toml package.license"},
            {"name": "foreplay:preferred_license_choice", "value": analysis.get("preferred_license_choice") or ""},
        ] + [{"name": "foreplay:scope", "value": scope} for scope in scopes]
        if analysis.get("original") and analysis.get("normalized") != analysis.get("original"):
            properties.append({"name": "foreplay:legacy_license_expression", "value": analysis["original"]})
        if analysis.get("preferred_options"):
            properties.append({"name": "foreplay:preferred_license_options", "value": " | ".join(analysis["preferred_options"])})
        if analysis.get("flags"):
            properties.append({"name": "foreplay:license_flags", "value": ", ".join(analysis["flags"])})
        source = package.get("source")
        if source:
            properties.append({"name": "foreplay:source", "value": source})
        component: dict[str, Any] = {
            "type": "library",
            "bom-ref": refs[pid],
            "name": package["name"],
            "version": package["version"],
            "purl": refs[pid],
            "properties": properties,
        }
        checksum = lock_checksum.get((package["name"], package["version"]))
        if checksum:
            component["hashes"] = [{"alg": "SHA-256", "content": checksum}]
        expression = analysis.get("normalized")
        if expression:
            component["licenses"] = [{"expression": expression}]
        components.append(component)

    dependencies = []
    for package in packages:
        pid = package["id"]
        depends_on = sorted({refs[dep["pkg"]] for dep in nodes[pid].get("deps", []) if dep["pkg"] in refs})
        dependencies.append({"ref": refs[pid], "dependsOn": depends_on})

    serial_base = f"https://sexos.dev/sbom/foreplay/super-persona/dependency/{lock_sha}"
    serial = "urn:uuid:" + str(uuid.uuid5(uuid.NAMESPACE_URL, serial_base))
    return {
        "bomFormat": SBOM_FORMAT,
        "specVersion": SBOM_SPEC_VERSION,
        "serialNumber": serial,
        "version": 1,
        "metadata": {
            "properties": [
                {"name": "foreplay:generated_from", "value": "Cargo.lock + cargo metadata --locked --offline --all-features"},
                {"name": "foreplay:cargo_lock_sha256", "value": lock_sha},
                {"name": "foreplay:not_legal_advice", "value": "true"},
                {"name": "foreplay:package_count", "value": str(len(packages))},
            ],
        },
        "components": components,
        "dependencies": dependencies,
    }


def render_markdown(audit: dict[str, Any], packages: list[dict[str, Any]], flagged: list[dict[str, Any]],
                    expressions: list[dict[str, Any]], license_ids: Counter[str]) -> str:
    inputs = audit["inputs"]
    issues = audit["issues"]
    lines: list[str] = []
    add = lines.append
    add("# Super Persona release dependency-license audit")
    add("")
    add("**Generated, do not edit by hand.** Regenerate with:")
    add("")
    add("```sh")
    add("python3 -B scripts/audit_super_persona_dependency_licenses.py --write")
    add("python3 -B scripts/audit_super_persona_dependency_licenses.py --check")
    add("```")
    add("")
    add("This is a license-expression inventory and engineering alert, not legal advice or a compatibility opinion.")
    add("")
    add(f"- `Cargo.lock` SHA-256: `{inputs['cargo_lock_sha256']}`")
    add(f"- Input command: `{inputs['metadata_command']}`")
    add(f"- Resolved packages: **{inputs['metadata_package_count']}**; workspace members: **{inputs['workspace_member_count']}**; third-party: **{inputs['metadata_package_count'] - inputs['workspace_member_count']}**")
    add("- CycloneDX SBOM: [`super-persona-release-sbom.cdx.json`](super-persona-release-sbom.cdx.json)")
    add("- Machine-readable audit: [`super-persona-release-dependency-audit.json`](super-persona-release-dependency-audit.json)")
    add("")
    add("## Result summary")
    add("")
    add("| Check | Count / result |")
    add("| --- | --- |")
    add(f"| Missing package license fields | {len(issues['missing_license'])} |")
    add(f"| Unparseable license expressions | {len(issues['unparseable_expression'])} |")
    add(f"| Unknown license IDs/exceptions | {len(issues['unknown_license_ids'])} |")
    add(f"| Workspace crate license fields outside MPL-2.0 / GPL-3.0-only | {len(issues['workspace_license_field_issue'])} |")
    add(f"| Cargo.lock vs cargo metadata name@version mismatches | {len(issues['lock_metadata_mismatch']['in_metadata_not_lock']) + len(issues['lock_metadata_mismatch']['in_lock_not_metadata'])} |")
    add(f"| GPL-3.0-only workspace crates reachable from MPL runtime roots | {len(issues['gpl_workspace_crates_reachable_from_runtime_roots'])} |")
    add(f"| Third-party packages with strong-copyleft alternative | {sum(1 for p in flagged if 'strong_copyleft_alternative' in p['license_analysis']['flags'])} |")
    add(f"| Third-party packages with LGPL alternative | {sum(1 for p in flagged if 'lgpl_alternative' in p['license_analysis']['flags'])} |")
    add(f"| Third-party packages with font/special licence review | {sum(1 for p in flagged if 'font_or_special_license_review' in p['license_analysis']['flags'])} |")
    add(f"| Legacy-slash expressions normalized to OR | {sum(1 for e in expressions if e['analysis']['original'] and '/' in e['analysis']['original'])} expression rows |")
    add("")
    if not any(issues[k] for k in ("missing_license", "unparseable_expression", "unknown_license_ids", "workspace_license_field_issue", "gpl_workspace_crates_reachable_from_runtime_roots")) and not any(issues["lock_metadata_mismatch"].values()):
        add("No hard issue was found by the checks above. Review findings below are still open.")
    else:
        add("Hard issues are present; see the audit JSON for the exact package list.")
    add("")
    add("## Scope closures")
    add("")
    add("A package is in a scope when it is reachable from that workspace member in the resolved `cargo metadata` graph. The `workspace` row is all 620 resolved packages, not just direct product dependencies.")
    add("")
    add("| Scope | Packages | Workspace members | Third-party |")
    add("| --- | ---: | ---: | ---: |")
    for scope, info in audit["scopes"].items():
        add(f"| `{scope}` | {info['packages']} | {info['workspace_members']} | {info['third_party']} |")
    add("")
    add("### Runtime-root direction checks")
    add("")
    add("MPL runtime roots checked: `super-persona`, `foreplay-persona`, `foreplay-player`.")
    add("")
    add("| Root scope | Packages | No preferred option (third-party) | Font/special review | Strong-copyleft alternative | LGPL alternative | GPL workspace crates |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for scope, info in audit["runtime_scope_checks"].items():
        add(f"| `{scope}` | {info['packages']} | {len(info['external_with_no_preferred_code_license_option'])} | {len(info['external_font_or_special_license_review'])} | {len(info['external_strong_copyleft_alternative'])} | {len(info['external_lgpl_alternative'])} | {len(info['gpl_workspace_crates'])} |")
    add("")
    for scope, info in audit["runtime_scope_checks"].items():
        missing_choice = [x["name"] for x in info["external_with_no_preferred_code_license_option"]]
        font = [x["name"] for x in info["external_font_or_special_license_review"]]
        if missing_choice:
            add(f"- `{scope}` third-party packages without a preferred code-license option: {', '.join(f'`{n}`' for n in missing_choice)}. Review before relying on this grouping.")
        else:
            add(f"- `{scope}` has no third-party package without a preferred code-license option in this grouping.")
        if font:
            add(f"  Font/special-license review items in `{scope}`: {', '.join(f'`{n}`' for n in font)}. `epaint_default_fonts` combines MIT/Apache with OFL-1.1 and Ubuntu-font-1.0; this is a notice-review item, not a compatibility conclusion.")
    add("")
    add("## Flagged third-party packages")
    add("")
    add("| Package | License expression | Scopes | Flags | Preferred option(s) |")
    add("| --- | --- | --- | --- | --- |")
    for package in flagged:
        a = package["license_analysis"]
        flags = ", ".join(a["flags"])
        preferred = ", ".join(a["preferred_options"]) or "—"
        add(f"| `{package['name']}` {package['version']} | `{annotation(a['original'] or '')}` | {', '.join(package['scopes'])} | {flags} | {annotation(preferred)} |")
    add("")
    add("- `self_cell` offers `Apache-2.0 OR GPL-2.0-only`; Apache-2.0 is the preferred choice recorded by this audit. Do not rely on the GPL-2.0-only branch for a GPL-3.0-only product without review (GPL-2.0-only alone is not the same license as GPL-3.0-only).")
    add("- `r-efi` offers `MIT OR Apache-2.0 OR LGPL-2.1-or-later`; choose the MIT/Apache-2.0 branch and record the choice in notices. It is a target-conditional dependency; all-target metadata includes it.")
    add("- `epaint_default_fonts` contains font licences OFL-1.1 and Ubuntu-font-1.0 in addition to MIT/Apache-2.0. Review the font notices/conditions before distribution; it is in the player/editor scope. This audit does not determine compatibility.")
    add("")
    add("## License ID inventory")
    add("")
    add("| License ID | Packages containing the ID | Group |")
    add("| --- | ---: | --- |")
    group = {}
    for value in sorted(PERMISSIVE_STYLE): group[value] = "permissive_style"
    for value in sorted(FONT_AND_SPECIAL_REVIEW): group[value] = "font_and_special_review"
    for value in sorted(WEAK_COPYLEFT): group[value] = "weak_copyleft"
    for value in sorted(STRONG_COPYLEFT): group[value] = "strong_copyleft"
    for value in sorted(KNOWN_EXCEPTIONS): group[value] = "known_exception"
    for value, count in sorted(license_ids.items(), key=lambda x: (-x[1], x[0])):
        add(f"| `{value}` | {count} | {group.get(value, 'UNKNOWN')} |")
    add("")
    add("The count is package occurrences anywhere in an OR expression, not a selected licence. `GPL-3.0-only` is the project's own editor/tool crate license; the third-party strong-copyleft alternative is `self_cell` (Apache-2.0 path preferred).")
    add("")
    add("### All license expressions")
    add("")
    add("| Expression | Packages | Preferred option available | Notes |")
    add("| --- | ---: | --- | --- |")
    for expression in expressions:
        a = expression["analysis"]
        has = bool(a.get("preferred_options"))
        notes = []
        if a.get("original") and "/" in a["original"]:
            notes.append("legacy slash normalized to OR")
        if a.get("flags"):
            notes.append(", ".join(a["flags"]))
        if expression["all_workspace_members"]:
            notes.append("workspace crate(s) only")
        add(f"| `{annotation(a.get('original') or '')}` | {expression['packages']} | {'yes' if has else 'no'} | {annotation('; '.join(notes) or '—')} |")
    add("")
    add("## Scope and limitations")
    add("")
    add("- The audit uses all-target, all-features `cargo metadata` resolution from the locked workspace. It includes target-conditional crates for non-host targets. It does not filter to a final installer package or a platform, and it does not replace a release-specific dependency set.")
    add("- It audits package-level `package.license` expressions only. It does not read every crate's LICENSE files, bundled assets, vendored source, build-script downloads, or file-level copyright headers, and it does not produce the full required third-party notice text bundle.")
    add("- Grouping names (`permissive_style`, etc.) are engineering flags. They are not a legal opinion of GPL/MPL compatibility or notice sufficiency. Owner/legal review remains required, especially for GPL/MPL Larger Work wording, LGPL/GPL-2.0 alternatives, font licences, and the own-vs-third-party notice list.")
    add("- License choices recorded as `preferred_license_choice` are a suggestion for notice collection; confirm them with the copyright/license holder and preserve required notices.")
    add("")
    add("## Reproduce and check")
    add("")
    add("```sh")
    add("cargo metadata --locked --offline --all-features --format-version 1 > /tmp/foreplay-metadata.json")
    add("python3 -B scripts/audit_super_persona_dependency_licenses.py --write")
    add("python3 -B scripts/audit_super_persona_dependency_licenses.py --check")
    add("python3 -B scripts/test_audit_super_persona_dependency_licenses.py")
    add("```")
    add("")
    return "\n".join(lines)


def expected_outputs(root: Path) -> dict[str, bytes]:
    audit, sbom, markdown = build_data(root)
    return {
        AUDIT_PATH: (json.dumps(audit, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"),
        SBOM_PATH: (json.dumps(sbom, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"),
        REPORT_PATH: markdown.encode("utf-8"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--write", action="store_true", help="write the audit JSON, SBOM and markdown report")
    parser.add_argument("--check", action="store_true", help="verify generated files equal a fresh run")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    outputs = expected_outputs(root)
    if args.write and args.check:
        parser.error("--write and --check are mutually exclusive")
    if args.write:
        for relative, data in outputs.items():
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            print(f"wrote {relative} ({len(data)} bytes)")
        return 0
    if args.check:
        stale = []
        for relative, data in outputs.items():
            target = root / relative
            if not target.is_file() or target.read_bytes() != data:
                stale.append(relative)
        if stale:
            print("STALE generated dependency audit/report files:", file=sys.stderr)
            for item in stale:
                print(f"  {item}", file=sys.stderr)
            print("Run python3 -B scripts/audit_super_persona_dependency_licenses.py --write", file=sys.stderr)
            return 1
        print(f"dependency audit/SBOM up to date ({len(outputs)} files)")
        return 0
    audit, _, _ = build_data(root)
    issues = audit["issues"]
    print("Super Persona dependency-license audit summary")
    print(f"  packages={audit['inputs']['metadata_package_count']} workspace={audit['inputs']['workspace_member_count']}")
    print(f"  missing_license={len(issues['missing_license'])} unparseable={len(issues['unparseable_expression'])} unknown_ids={len(issues['unknown_license_ids'])}")
    print(f"  lock/meta mismatch={len(issues['lock_metadata_mismatch']['in_metadata_not_lock']) + len(issues['lock_metadata_mismatch']['in_lock_not_metadata'])}")
    print(f"  runtime GPL workspace crates={len(issues['gpl_workspace_crates_reachable_from_runtime_roots'])}")
    print(f"  flagged third-party packages={len(audit['flagged_third_party_packages'])}")
    for flag in audit["flagged_third_party_packages"]:
        print(f"    {flag['name']} {flag['version']}: {', '.join(flag['license_analysis']['flags'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
