#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Headless UE5 PBR Texture2D & MaterialInstance extractor for Voyager & FluidFlux.

Extracts mip-0 (capped <= 1024px) PBR textures (Albedo, Normal, ORM/Roughness/
Metallic/Mask, Emissive) as PNGs into `scene/textures/` and emits
`scene/materials.json` mapping:
  - `meshes[mesh_id]` -> `[slot_materials]` for every StaticMesh & SkeletalMesh
  - `materials[material_name]` & `materials_by_id[mat_id]` -> PBR maps + tint/scalar params
  - `textures[rel_path]` -> dimensions, color space, SHA-256, and source provenance

Supports offline `--verify` with zero UE source bytes or codec binary required.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import struct
import subprocess
import sys
import zlib

from ue_city_properties import Reader, Unsupported, object_class, properties, require, values
from ue_port_archive import decode
from ue_surface_mesh import payload, publish
from ue_surface_nodes import INPUTS, SurfaceDecoder, export_range, expression

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CODEC = REPO / "scripts/ue_surface_codec/target/release/foreplay-surface-codec"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
MAX_PNG_DIM = 1024

PROJECTS: dict[str, dict] = {
    "voyager": {
        "archive_key": "voyager-fps",
        "archive": REPO / "port_mounts/port-archives/voyager-fps",
        "ue_root": Path.home() / "Documents/Unreal Projects/VoyagerThirdPersonShooter",
        "index_receipt": REPO / "docs/ports/voyager-fps/port-archive.json",
    },
    "fluidflux": {
        "archive_key": "fluid-flux",
        "archive": REPO / "port_mounts/port-archives/fluid-flux",
        "ue_root": Path.home() / "Documents/Unreal Projects/HyperGameDevSuiteCoreGDSC/Content/FluidFlux",
        "index_receipt": REPO / "docs/ports/rewrite-source-audit/indices/fluid-flux.json",
    },
}

# Verified UE5 FMaterialAttributeDefinitionMap GUIDs -> pin names.
ATTRIBUTE_GUID_TO_NAME: dict[str, str] = {
    "69B8D33616ED4D499AA497292F050F7A": "BaseColor",
    "57C3A1617F064296B00B24A5A496F34C": "Metallic",
    "9FDAB39925564CC98CD2D572C12C8FED": "Specular",
    "D1DD967C4CAD47D39E6346FB08ECF210": "Roughness",
    "0FA2821A200F4A4AB719B789C1259C64": "Normal",
    "B8F50FBA2A754EC19EF672CFEB27BF51": "Opacity",
    "679FFB172BB5422CAD520483166E0C75": "OpacityMask",
    "E8EBD0ADB1654CBEB079C3A8B39B9F15": "AmbientOcclusion",
    "0AC97EC3E3D047BAB610167DC4D919FF": "PixelDepthOffset",
    "F905F895D5814314916D24348C40CE9E": "WorldPositionOffset",
    "5B8FC67951CE40829D777BEEF4F72C44": "SubsurfaceColor",
    "D30EC284E13A416087BB52302ED115DC": "CustomizedUV0",
    "0AE36E299E204D8793AA3F06389A993F": "EmissiveColor",
}

LINEAR_COMPRESSION_SETTINGS = frozenset({
    "TC_Normalmap",
    "TC_Masks",
    "TC_Grayscale",
    "TC_Alpha",
    "TC_HDR",
    "TC_HDR_F32",
    "TC_VectorDisplacementmap",
    "TC_Displacementmap",
})

PORT_TO_SLOT = {
    "BaseColor": "albedo",
    "Normal": "normal",
    "Roughness": "orm",
    "Metallic": "orm",
    "AmbientOcclusion": "orm",
    "Specular": "orm",
    "EmissiveColor": "emissive",
}


def norm_key(label: str) -> str:
    return "".join(c for c in label.casefold() if c.isalnum())


def classify_tex_param(name: str) -> tuple[str, int] | None:
    """Map UE TextureParameter name to (pbr_slot, priority) where 0 is strongest."""
    k = norm_key(name)
    if k in ("emissive", "emissivetexture", "emissivemap", "emissivecolor", "emiss"):
        return ("emissive", 0)
    if "emissive" in k or k in ("glow", "glowmap"):
        return ("emissive", 1)

    if k in ("normal", "normalmap", "normaltexture", "normaltex", "normals", "norm", "basenormal", "bakednormal"):
        return ("normal", 0)
    if k in ("normal1", "bnormal", "normalwm1", "teethnormaltexture"):
        return ("normal", 1)
    if k in ("detailnormal", "layer02normal", "layer03normal", "bloodnormal"):
        return ("normal", 2)
    if "normal" in k and "bent" not in k:
        return ("normal", 2)

    if k in (
        "orm", "ormtexture", "arm", "mro", "mrs", "mrstex",
        "metallicroughness", "metallicroughnesstexture", "metallicroughnessmap",
        "roughnessmetallic", "specularroughness", "masksmap", "rgbao", "sr",
    ):
        return ("orm", 0)
    if k in (
        "roughness", "baseroughness", "metallic", "occlusion", "occlusiontexture",
        "occlusionmap", "aomap", "ao", "maskao", "mask", "gloss", "specular",
        "ccccrtex", "anisoaopaintmasktex", "bentnormalao",
    ):
        return ("orm", 1)
    if any(t in k for t in ("roughness", "metallic", "occlusion", "mask")) and not any(
        bad in k for bad in ("flare", "icon", "highlight")
    ):
        return ("orm", 2)

    if k in (
        "basecolor", "basecolortexture", "basecolormap", "albedo", "albedotexture",
        "albedomap", "diffuse", "diff", "diffusetexture", "basetexture", "bc",
    ):
        return ("albedo", 0)
    if k in (
        "diffuse1", "basecolorcm1", "frontdiffuse", "teethdiffusetexture",
        "iriscolor", "irisbasecolor", "scleracolor", "tex", "texture",
        "layer02colortexture", "decalmap", "projectionmap",
    ):
        return ("albedo", 1)
    if any(t in k for t in ("basecolor", "diffuse", "albedo")) and "blood" not in k and "rust" not in k:
        return ("albedo", 2)
    return None


def classify_tex_stem(stem: str) -> str | None:
    """Infer PBR slot from UE Texture2D naming convention (e.g. *_D, *_N, *_ORM, *_E)."""
    parts = [p.casefold() for p in stem.replace("-", "_").split("_") if p]
    if not parts:
        return None
    last = parts[-1]
    if last in ("n", "nrm", "normal", "normals", "norm", "normalgl", "normaldx"):
        return "normal"
    if last in ("d", "bc", "albedo", "diffuse", "basecolor", "diff", "color", "col"):
        return "albedo"
    if last in (
        "orm", "mro", "mrs", "rm", "mr", "m", "r", "a", "ao", "nac",
        "roughness", "metallic", "metal", "occlusion", "mask", "masks",
        "msk", "sr", "g", "s", "gloss", "specular",
    ):
        return "orm"
    if last in ("e", "emissive", "emis", "emit", "glow"):
        return "emissive"
    for tok in reversed(parts[-3:]):
        if tok in ("normal", "nrm"):
            return "normal"
        if tok in ("basecolor", "diffuse", "albedo", "d"):
            return "albedo"
        if tok in ("roughness", "metallic", "rm", "mr", "orm", "mrs", "mro", "occlusion", "mask", "masks"):
            return "orm"
        if tok in ("emissive", "emis"):
            return "emissive"
    low = stem.casefold()
    if "normal" in low:
        return "normal"
    if "roughness" in low or "metallic" in low:
        return "orm"
    if "emissive" in low:
        return "emissive"
    if "basecolor" in low or "diffuse" in low or "albedo" in low:
        return "albedo"
    return None


def classify_extra_orm_subrole(param_name: str, tex_stem: str) -> str:
    k = norm_key(param_name)
    if any(t in k for t in ("orm", "mro", "mrs", "roughnessmetallic", "metallicroughness", "masksmap", "rgbao", "sr")):
        return "orm_tex"
    if "roughness" in k or "gloss" in k:
        return "roughness_tex"
    if "metallic" in k or "metal" in k:
        return "metallic_tex"
    if "occlusion" in k or k in ("ao", "aomap", "maskao", "bentnormalao"):
        return "ao_tex"
    if "mask" in k:
        return "mask_tex"
    inferred = classify_tex_stem(tex_stem)
    if inferred == "orm":
        parts = [p.casefold() for p in tex_stem.replace("-", "_").split("_") if p]
        last = parts[-1] if parts else ""
        if last in ("roughness", "r", "gloss", "g"):
            return "roughness_tex"
        if last in ("metallic", "metal", "m"):
            return "metallic_tex"
        if last in ("ao", "occlusion"):
            return "ao_tex"
    return "orm_tex"


class PbrDecoder(SurfaceDecoder):
    """SurfaceDecoder extension that preserves inline constants inside MaterialInput structs."""

    def value(self, c: Reader, kind: str, args: list, depth: int):
        if kind == "StructProperty" and args and args[0][0] in INPUTS:
            sname = args[0][0]
            if sname in ("ExpressionInput", "MaterialAttributesInput"):
                return super().value(c, kind, args, depth)
            src = self.ref(c)
            output = c.i()
            self.name(c)
            mask = c.unpack("5i")
            require(
                src >= 0
                and (0 <= output <= 65535 or (src == 0 and output == -1))
                and all(x in (0, 1) for x in mask),
                "material_input",
            )
            if src:
                cls = object_class(self.pkg, self.pkg["exports"][src - 1][0])
                require(expression(cls), "non_expression")
            bits = sum(x << i for i, x in enumerate(mask))
            size = c.remaining() + 36
            require(size in INPUTS[sname], "constant_size")
            constant = c.flag()
            const_val = None
            if sname == "ScalarMaterialInput" and c.remaining() == 4:
                const_val = c.floats("f")[0]
            elif sname == "VectorMaterialInput" and c.remaining() == 12:
                const_val = c.floats("3f")
            elif sname == "Vector2MaterialInput" and c.remaining() == 8:
                const_val = c.floats("2f")
            elif sname == "ColorMaterialInput":
                if c.remaining() == 4:
                    b, g, r, a = c.unpack("4B")
                    const_val = (r / 255.0, g / 255.0, b / 255.0, a / 255.0)
                elif c.remaining() == 16:
                    const_val = c.floats("4f")
            c.take(c.remaining())
            return {"socket": [src, output, bits, constant], "const_val": const_val}
        return super().value(c, kind, args, depth)


@dataclass(frozen=True)
class FileInfo:
    id: int
    path: str
    size: int
    sha256: bytes
    cls: str
    package: str


def read_verified_package(
    db: sqlite3.Connection,
    ue_root: Path,
    finfo: FileInfo,
) -> tuple[bytes, PbrDecoder, bytes, list[tuple[str, str, int, str]]]:
    fp = (ue_root / finfo.path).resolve()
    require(
        fp.is_relative_to(ue_root)
        and not fp.is_symlink()
        and fp.is_file()
        and fp.stat().st_size == finfo.size
        and finfo.size <= (256 << 20),
        f"bad_source_file:{finfo.path}",
    )
    raw = fp.read_bytes()
    require(hashlib.sha256(raw).digest() == finfo.sha256, f"sha256_mismatch:{finfo.path}")
    pkg = decode(*db.execute("SELECT metadata, digest FROM objects WHERE id=?", (finfo.id,)).fetchone())
    pkg["file_size"] = finfo.size
    d = PbrDecoder(pkg)
    h = raw[: pkg["summary"]["header_bytes"]]
    d.header(h)

    s = pkg["summary"]
    io, ic, eo = s["import_offset"], s["import_count"], s["export_offset"]
    imps: list[tuple[str, str, int, str]] = []
    if ic:
        stride = (eo - io) // ic
        names = pkg["names"]
        for idx in range(ic):
            cp_i, _, cn_i, cn_n, outer, on_i, on_n = struct.unpack_from("<7i", raw, io + idx * stride)
            cname = names[cn_i] if cn_n == 0 else f"{names[cn_i]}_{cn_n - 1}"
            oname = names[on_i] if on_n == 0 else f"{names[on_i]}_{on_n - 1}"
            imps.append((names[cp_i], cname, outer, oname))
    return raw, d, h, imps


def resolve_import_pkg_id(
    imps: list[tuple[str, str, int, str]],
    by_pkg: dict[str, int],
    ref_idx: object,
) -> int:
    if type(ref_idx) is not int or ref_idx >= 0 or -ref_idx > len(imps):
        return 0
    seen: set[int] = set()
    cur = ref_idx
    while cur < 0:
        if cur in seen or -cur > len(imps):
            return 0
        seen.add(cur)
        _, kind, outer, name = imps[-1 - cur]
        if kind == "Package":
            return by_pkg.get(name.casefold(), 0)
        cur = outer
    return 0


def resolve_import_pkg_name(imps: list[tuple[str, str, int, str]], ref_idx: object) -> str:
    if type(ref_idx) is not int or ref_idx >= 0 or -ref_idx > len(imps):
        return ""
    seen: set[int] = set()
    cur = ref_idx
    while cur < 0:
        if cur in seen or -cur > len(imps):
            return ""
        seen.add(cur)
        _, kind, outer, name = imps[-1 - cur]
        if kind == "Package":
            return name.casefold()
        cur = outer
    return ""


def collect_sockets(val: object) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = []
    if isinstance(val, dict):
        if "socket" in val and isinstance(val["socket"], list) and val["socket"][0]:
            s = val["socket"]
            out.append((s[0], s[1], s[2]))
        for k, v in val.items():
            if k != "socket":
                out.extend(collect_sockets(v))
    elif isinstance(val, list):
        for item in val:
            out.extend(collect_sockets(item))
    return out


def parse_graph_asset(
    raw: bytes,
    d: PbrDecoder,
    h: bytes,
    imps: list[tuple[str, str, int, str]],
    by_pkg: dict[str, int],
    by_id: dict[int, FileInfo],
    primary_class: str,
) -> tuple[dict, dict, dict[int, dict]]:
    """Parse main properties, MaterialEditorOnlyData, and expression nodes."""
    main_props: dict = {}
    ed_props: dict = {}
    nodes: dict[int, dict] = {}
    reroute_decl: dict[int, int] = {}

    for j, exp in enumerate(d.pkg["exports"], 1):
        ec = object_class(d.pkg, exp[0])
        es, ea, eb, _ = export_range(h, d, j)
        ep = values({"properties": properties(d, Reader(raw, es + ea, es + eb), point_data=False)})
        if ec == primary_class:
            main_props = ep
        elif ec == "MaterialEditorOnlyData":
            ed_props = ep
        elif ec.startswith("MaterialExpression") and ec != "MaterialExpressionComment":
            tex_id = resolve_import_pkg_id(imps, by_pkg, ep.get("Texture"))
            if tex_id and (tex_id not in by_id or by_id[tex_id].cls != "Texture2D"):
                tex_id = 0
            mf_id = resolve_import_pkg_id(imps, by_pkg, ep.get("MaterialFunction"))
            if mf_id and (mf_id not in by_id or by_id[mf_id].cls != "MaterialFunction"):
                mf_id = 0

            # Named port sockets for Attribute makers/setters and standard inputs.
            port_sockets: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
            all_inputs: list[tuple[int, int, int]] = []
            if ec == "MaterialExpressionSetMaterialAttributes":
                types = ep.get("AttributeSetTypes", [])
                inps = ep.get("Inputs", [])
                if inps:
                    s0 = collect_sockets(inps[0])
                    if s0:
                        port_sockets["MaterialAttributes"].extend(s0)
                        all_inputs.extend(s0)
                for guid, inp in zip(types, inps[1:]):
                    pname = ATTRIBUTE_GUID_TO_NAME.get(guid, "aux")
                    ss = collect_sockets(inp)
                    if ss:
                        port_sockets[pname].extend(ss)
                        all_inputs.extend(ss)
            else:
                for k, v in ep.items():
                    if k in ("Outputs", "AttributeGetTypes", "AttributeSetTypes"):
                        continue
                    ss = collect_sockets(v)
                    if ss:
                        port_sockets[k].extend(ss)
                        all_inputs.extend(ss)

            if ec == "MaterialExpressionNamedRerouteUsage":
                decl = ep.get("Declaration")
                if isinstance(decl, int) and decl > 0:
                    reroute_decl[j] = decl

            nodes[j] = {
                "class": ec,
                "props": ep,
                "port_sockets": dict(port_sockets),
                "inputs": all_inputs,
                "tex_id": tex_id,
                "mf_id": mf_id,
            }

    for usage_id, decl_id in reroute_decl.items():
        if usage_id in nodes and decl_id in nodes:
            nodes[usage_id]["inputs"].append((decl_id, 0, 0))
            nodes[usage_id]["port_sockets"].setdefault("Declaration", []).append((decl_id, 0, 0))

    return main_props, ed_props, nodes


def extract_rgba(v: object) -> list[float] | None:
    if isinstance(v, (tuple, list)) and len(v) in (3, 4) and all(isinstance(x, (int, float)) and math.isfinite(x) for x in v):
        rgba = [float(v[0]), float(v[1]), float(v[2]), float(v[3]) if len(v) == 4 else 1.0]
        return [min(max(x, 0.0), 64.0) for x in rgba]
    return None


def pick_scalar_channel(rgba: list[float], output_idx: int, mask_bits: int) -> float:
    if output_idx in (1, 2, 3, 4):
        return rgba[output_idx - 1]
    for bit, idx in ((1, 0), (2, 1), (4, 2), (8, 3)):
        if mask_bits == bit:
            return rgba[idx]
    return rgba[0]


def resolve_all_materials(
    db: sqlite3.Connection,
    ue_root: Path,
    by_id: dict[int, FileInfo],
    by_pkg: dict[str, int],
) -> tuple[dict[int, dict], dict[int, dict]]:
    """Parse all MaterialFunctions, Materials, and MaterialInstanceConstants and resolve PBR slots."""
    mfs: dict[int, dict[int, dict]] = {}
    mats: dict[int, tuple[dict, dict, dict[int, dict]]] = {}
    mics: dict[int, dict] = {}

    for fid, finfo in sorted(by_id.items()):
        if finfo.cls not in ("MaterialFunction", "Material", "MaterialInstanceConstant"):
            continue
        raw, d, h, imps = read_verified_package(db, ue_root, finfo)
        if finfo.cls == "MaterialInstanceConstant":
            idx = next((j for j, e in enumerate(d.pkg["exports"], 1) if object_class(d.pkg, e[0]) == finfo.cls), 0)
            require(idx > 0, f"missing_mic_export:{finfo.path}")
            start, a, b, _ = export_range(h, d, idx)
            props = values({"properties": properties(d, Reader(raw, start + a, start + b), point_data=False)})
            parent_id = resolve_import_pkg_id(imps, by_pkg, props.get("Parent"))
            parent_pkg = resolve_import_pkg_name(imps, props.get("Parent"))

            tex_params: dict[str, int] = {}
            vec_params: dict[str, list[float]] = {}
            scl_params: dict[str, float] = {}
            for entry in props.get("TextureParameterValues", []):
                ev = values(entry)
                pname = values(ev.get("ParameterInfo", {})).get("Name", "")
                tid = resolve_import_pkg_id(imps, by_pkg, ev.get("ParameterValue"))
                if pname and tid and tid in by_id and by_id[tid].cls == "Texture2D":
                    tex_params[pname] = tid
            for entry in props.get("VectorParameterValues", []):
                ev = values(entry)
                pname = values(ev.get("ParameterInfo", {})).get("Name", "")
                rgba = extract_rgba(ev.get("ParameterValue"))
                if pname and rgba is not None:
                    vec_params[pname] = rgba
            for entry in props.get("ScalarParameterValues", []):
                ev = values(entry)
                pname = values(ev.get("ParameterInfo", {})).get("Name", "")
                val = ev.get("ParameterValue")
                if pname and isinstance(val, (int, float)) and math.isfinite(val):
                    scl_params[pname] = float(val)

            bpo = values(props.get("BasePropertyOverrides", {})) if "BasePropertyOverrides" in props else {}
            mics[fid] = {
                "parent": parent_id,
                "parent_pkg": parent_pkg,
                "tex_params": tex_params,
                "vec_params": vec_params,
                "scl_params": scl_params,
                "blend_mode": bpo.get("BlendMode") if bpo.get("bOverride_BlendMode") else None,
                "shading_model": bpo.get("ShadingModel") if bpo.get("bOverride_ShadingModel") else None,
                "two_sided": bpo.get("TwoSided") if bpo.get("bOverride_TwoSided") else None,
                "opacity_clip": bpo.get("OpacityMaskClipValue") if bpo.get("bOverride_OpacityMaskClipValue") else None,
            }
        else:
            main_props, ed_props, nodes = parse_graph_asset(raw, d, h, imps, by_pkg, by_id, finfo.cls)
            if finfo.cls == "MaterialFunction":
                mfs[fid] = nodes
            else:
                mats[fid] = (main_props, ed_props, nodes)

    def collect_graph_port(
        root_mat_id: int,
        port_name: str,
        eff_tex_params: dict[str, tuple[str, int]],
    ) -> tuple[list[tuple[int, str, str, int]], list[tuple[int, dict, int, int]]]:
        """Trace graph backwards from `port_name`, returning (tex_hits_with_depth, const_hits)."""
        if root_mat_id not in mats:
            return [], []
        main_props, ed_props, nodes = mats[root_mat_id]
        use_attrs = bool(main_props.get("bUseMaterialAttributes"))

        root_source = ed_props if ed_props else main_props
        # Queue items: (scope, owner_id, node_id, output_idx, mask_bits, depth, ma_mode)
        q: list[tuple[str, int, int, int, int, int, bool]] = []
        if not use_attrs:
            for s in collect_sockets(root_source.get(port_name)):
                q.append(("mat", root_mat_id, s[0], s[1], s[2], 1, False))
        else:
            for s in collect_sockets(root_source.get("MaterialAttributes")):
                q.append(("mat", root_mat_id, s[0], s[1], s[2], 1, True))

        tex_hits: list[tuple[int, str, str, int]] = []
        const_hits: list[tuple[int, dict, int, int]] = []
        visited: set[tuple[str, int, int, bool]] = set()

        while q:
            scope, owner_id, nid, out_idx, mask_bits, depth, ma_mode = q.pop(0)
            vkey = (scope, owner_id, nid, ma_mode)
            if vkey in visited:
                continue
            visited.add(vkey)

            if scope == "mat":
                if nid not in nodes:
                    continue
                node = nodes[nid]
            else:
                if owner_id not in mfs or nid not in mfs[owner_id]:
                    continue
                node = mfs[owner_id][nid]

            ec = node["class"]
            ep = node["props"]

            # In MaterialAttributes mode, only step into the specific `port_name` on attribute builders.
            if ec in ("MaterialExpressionMakeMaterialAttributes", "MaterialExpressionSetMaterialAttributes"):
                for ss in node["port_sockets"].get(port_name, []):
                    q.append((scope, owner_id, ss[0], ss[1], ss[2], depth + 1, False))
                if ec == "MaterialExpressionSetMaterialAttributes":
                    for ss in node["port_sockets"].get("MaterialAttributes", []):
                        q.append((scope, owner_id, ss[0], ss[1], ss[2], depth + 1, True))
                continue

            if ma_mode:
                if ec == "MaterialExpressionMaterialFunctionCall" and node["mf_id"] in mfs:
                    mf_nodes = mfs[node["mf_id"]]
                    for fid_node, fnode in mf_nodes.items():
                        if fnode["class"] == "MaterialExpressionFunctionOutput":
                            q.append(("mf", node["mf_id"], fid_node, 0, 0, depth + 1, True))
                for nxt_id, nxt_out, nxt_mask in node["inputs"]:
                    q.append((scope, owner_id, nxt_id, nxt_out, nxt_mask, depth + 1, True))
                continue

            if ec in (
                "MaterialExpressionTextureSample",
                "MaterialExpressionTextureSampleParameter2D",
                "MaterialExpressionTextureObject",
                "MaterialExpressionTextureObjectParameter",
                "MaterialExpressionTextureSampleParameterSubUV",
                "MaterialExpressionAntialiasedTextureMask",
            ):
                pname = ep.get("ParameterName", "")
                tid = node["tex_id"]
                if pname and norm_key(pname) in eff_tex_params:
                    tid = eff_tex_params[norm_key(pname)][1]
                if tid:
                    tex_hits.append((tid, pname, ep.get("SamplerType", ""), depth))
                continue

            if ec in (
                "MaterialExpressionVectorParameter",
                "MaterialExpressionScalarParameter",
                "MaterialExpressionConstant",
                "MaterialExpressionConstant2Vector",
                "MaterialExpressionConstant3Vector",
                "MaterialExpressionConstant4Vector",
            ):
                const_hits.append((nid, node, out_idx, mask_bits))

            if ec == "MaterialExpressionMaterialFunctionCall" and node["mf_id"] in mfs:
                mf_nodes = mfs[node["mf_id"]]
                for fid_node, fnode in mf_nodes.items():
                    if fnode["class"] == "MaterialExpressionFunctionOutput":
                        oname = fnode["props"].get("OutputName", "")
                        if not oname or oname == "Result" or norm_key(oname) in (norm_key(port_name), "emissive"):
                            q.append(("mf", node["mf_id"], fid_node, 0, 0, depth + 1, False))

            for nxt_id, nxt_out, nxt_mask in node["inputs"]:
                q.append((scope, owner_id, nxt_id, nxt_out, nxt_mask, depth + 1, False))

        return tex_hits, const_hits

    resolved_mats: dict[int, dict] = {}
    used_textures: dict[int, dict] = {}

    def record_tex(tid: int, role: str) -> None:
        if tid not in by_id or by_id[tid].cls != "Texture2D":
            return
        entry = used_textures.setdefault(tid, {"roles": set()})
        entry["roles"].add(role)

    all_mat_ids = sorted(set(mats) | set(mics))
    for mid in all_mat_ids:
        finfo = by_id[mid]
        chain: list[int] = []
        cur = mid
        seen: set[int] = set()
        while cur and cur not in seen and (cur in mats or cur in mics):
            seen.add(cur)
            chain.append(cur)
            cur = mics[cur]["parent"] if cur in mics else 0

        root_mat_id = next((c for c in reversed(chain) if c in mats), 0)
        ext_parent_pkg = ""
        for c in chain:
            if c in mics and not mics[c]["parent"] and mics[c]["parent_pkg"]:
                ext_parent_pkg = mics[c]["parent_pkg"]

        # Effective parameter maps: root Material expression defaults -> parent MIC -> child MIC.
        eff_tex_params: dict[str, tuple[str, int]] = {}  # norm_key -> (orig_name, tex_id)
        eff_vec_params: dict[str, tuple[str, list[float]]] = {}
        eff_scl_params: dict[str, tuple[str, float]] = {}

        if root_mat_id in mats:
            _, _, rnodes = mats[root_mat_id]
            for node in rnodes.values():
                ec = node["class"]
                ep = node["props"]
                pn = ep.get("ParameterName", "")
                if not pn:
                    continue
                nk = norm_key(pn)
                if ec in ("MaterialExpressionTextureSampleParameter2D", "MaterialExpressionTextureObjectParameter", "MaterialExpressionTextureSampleParameterSubUV"):
                    if node["tex_id"]:
                        eff_tex_params[nk] = (pn, node["tex_id"])
                elif ec == "MaterialExpressionVectorParameter":
                    rgba = extract_rgba(ep.get("DefaultValue"))
                    if rgba is not None:
                        eff_vec_params[nk] = (pn, rgba)
                elif ec == "MaterialExpressionScalarParameter":
                    dv = ep.get("DefaultValue")
                    if isinstance(dv, (int, float)) and math.isfinite(dv):
                        eff_scl_params[nk] = (pn, float(dv))

        blend_mode = mats[root_mat_id][0].get("BlendMode", "BLEND_Opaque") if root_mat_id in mats else "BLEND_Opaque"
        shading_model = mats[root_mat_id][0].get("ShadingModel", "MSM_DefaultLit") if root_mat_id in mats else "MSM_DefaultLit"
        two_sided = bool(mats[root_mat_id][0].get("TwoSided", False)) if root_mat_id in mats else False

        for cid in reversed(chain):
            if cid not in mics:
                continue
            mc = mics[cid]
            for pn, tid in mc["tex_params"].items():
                eff_tex_params[norm_key(pn)] = (pn, tid)
            for pn, rgba in mc["vec_params"].items():
                eff_vec_params[norm_key(pn)] = (pn, rgba)
            for pn, val in mc["scl_params"].items():
                eff_scl_params[norm_key(pn)] = (pn, val)
            if mc["blend_mode"] is not None:
                blend_mode = mc["blend_mode"]
            if mc["shading_model"] is not None:
                shading_model = mc["shading_model"]
            if mc["two_sided"] is not None:
                two_sided = bool(mc["two_sided"])

        # Resolve PBR texture slots: Priority 1 = explicit named params, Priority 2 = Material graph.
        # Candidate tuple: (source_rank, param_prio, depth, diff_folder, param_name, tex_id)
        slot_candidates: dict[str, list[tuple[int, int, int, int, str, int]]] = defaultdict(list)
        mat_dir = Path(finfo.path).parent
        root_dir = Path(by_id[root_mat_id].path).parent if root_mat_id in by_id else mat_dir

        def folder_dist(tid: int) -> int:
            tp = Path(by_id[tid].path).parent
            if tp == mat_dir or tp == root_dir:
                return 0
            if tp.parent == mat_dir.parent or tp.parent == root_dir.parent:
                return 1
            return 2

        for nk, (pn, tid) in eff_tex_params.items():
            cls_hit = classify_tex_param(pn)
            if cls_hit is not None:
                slot, prio = cls_hit
                slot_candidates[slot].append((0, prio, 0, folder_dist(tid), pn, tid))

        # Graph trace for all 5 PBR ports.
        port_const_hits: dict[str, list[tuple[int, dict, int, int]]] = {}
        for port_name, target_slot in (
            ("BaseColor", "albedo"),
            ("Normal", "normal"),
            ("Roughness", "orm"),
            ("Metallic", "orm"),
            ("AmbientOcclusion", "orm"),
            ("EmissiveColor", "emissive"),
        ):
            thits, chits = collect_graph_port(root_mat_id, port_name, eff_tex_params)
            port_const_hits[port_name] = chits
            for tid, pname, sampler_type, depth in thits:
                stem = Path(by_id[tid].path).stem
                inferred = classify_tex_stem(stem)
                if sampler_type == "SAMPLERTYPE_Normal":
                    inferred = "normal"
                # Reject clear role mismatches on graph traces (e.g., diffuse alpha reused in Roughness).
                if target_slot in ("orm", "emissive") and inferred == "albedo":
                    continue
                if target_slot in ("albedo", "emissive") and inferred == "normal":
                    continue
                if target_slot == "albedo" and inferred == "orm" and sampler_type == "SAMPLERTYPE_Masks":
                    continue
                if inferred == target_slot:
                    prio = 0
                elif inferred is None:
                    prio = 1
                elif target_slot == "orm" and sampler_type in ("SAMPLERTYPE_Masks", "SAMPLERTYPE_LinearColor"):
                    prio = 1
                else:
                    prio = 2
                slot_candidates[target_slot].append((1, prio, depth, folder_dist(tid), pname or port_name, tid))

        # Unlit fallback: if MSM_Unlit and EmissiveColor has a texture but BaseColor does not, surface it as albedo too.
        if shading_model == "MSM_Unlit" and not slot_candidates["albedo"] and slot_candidates["emissive"]:
            slot_candidates["albedo"].extend(slot_candidates["emissive"])

        chosen: dict[str, int] = {}
        extra_maps: dict[str, int] = {}
        for slot in ("albedo", "normal", "orm", "emissive"):
            cands = slot_candidates.get(slot, [])
            if not cands:
                continue
            cands.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4].casefold(), x[5]))
            # Skip graph-only candidate if already selected as primary albedo unless explicit ORM/emissive param.
            best_tid = 0
            for src_rank, prio, _, _, _, tid in cands:
                if slot in ("orm", "emissive") and tid == chosen.get("albedo") and src_rank == 1:
                    continue
                best_tid = tid
                break
            if not best_tid:
                continue
            chosen[slot] = best_tid
            record_tex(best_tid, slot)
            if slot == "orm":
                for src_rank, _, _, _, pn, tid in cands:
                    if tid == chosen.get("albedo") and src_rank == 1:
                        continue
                    subrole = classify_extra_orm_subrole(pn, Path(by_id[tid].path).stem)
                    if subrole not in extra_maps:
                        extra_maps[subrole] = tid
                        record_tex(tid, "orm")

        # Also record all explicit TextureParameterValues in raw params so no referenced MIC texture is lost.
        named_tex_ids: dict[str, int] = {}
        for _, (pn, tid) in sorted(eff_tex_params.items()):
            named_tex_ids[pn] = tid
            cls_hit = classify_tex_param(pn)
            record_tex(tid, cls_hit[0] if cls_hit else (classify_tex_stem(Path(by_id[tid].path).stem) or "other"))

        # Scalar & Vector PBR parameters.
        base_color: list[float] | None = None
        for key in (
            "basecolor", "basecolorfactor", "diffusecolor", "albedo", "surfacecolor",
            "tintcolor", "tint", "color", "colour", "bodycolor", "maincolor",
            "metalcolour", "colormultiplier",
        ):
            if key in eff_vec_params:
                base_color = eff_vec_params[key][1]
                break
        if base_color is None and root_mat_id in mats:
            for _, node, _, _ in port_const_hits.get("BaseColor", []):
                ec = node["class"]
                ep = node["props"]
                if ec == "MaterialExpressionVectorParameter" and ep.get("ParameterName"):
                    nk = norm_key(ep["ParameterName"])
                    if nk in eff_vec_params:
                        base_color = eff_vec_params[nk][1]
                        break
                elif ec in ("MaterialExpressionConstant3Vector", "MaterialExpressionConstant4Vector"):
                    base_color = extract_rgba(ep.get("Constant"))
                    if base_color is not None:
                        break
                elif ec == "MaterialExpressionConstant" and not chosen.get("albedo"):
                    v = float(ep.get("R", 0.0))
                    base_color = [v, v, v, 1.0]
                    break
        if base_color is None:
            if "albedo" in chosen:
                base_color = [1.0, 1.0, 1.0, 1.0]
            else:
                ed = mats[root_mat_id][1] if root_mat_id in mats else {}
                bc_inp = ed.get("BaseColor")
                if isinstance(bc_inp, dict) and bc_inp.get("const_val") is not None and not mats[root_mat_id][0].get("bUseMaterialAttributes"):
                    base_color = extract_rgba(bc_inp["const_val"])
                if base_color is None:
                    base_color = [0.5, 0.5, 0.5, 1.0]

        def resolve_scalar(names: tuple[str, ...], port: str, default: float) -> float:
            for key in names:
                if key in eff_scl_params:
                    return max(0.0, min(1.0, eff_scl_params[key][1]))
            for _, node, out_idx, mask_bits in port_const_hits.get(port, []):
                ec = node["class"]
                ep = node["props"]
                if ec == "MaterialExpressionScalarParameter" and ep.get("ParameterName"):
                    nk = norm_key(ep["ParameterName"])
                    if nk in eff_scl_params:
                        return max(0.0, min(1.0, eff_scl_params[nk][1]))
                elif ec == "MaterialExpressionVectorParameter" and ep.get("ParameterName"):
                    nk = norm_key(ep["ParameterName"])
                    if nk in eff_vec_params:
                        val = pick_scalar_channel(eff_vec_params[nk][1], out_idx, mask_bits)
                        return max(0.0, min(1.0, val))
                elif ec == "MaterialExpressionConstant":
                    val = float(ep.get("R", 0.0))
                    return max(0.0, min(1.0, val))
            if root_mat_id in mats and not mats[root_mat_id][0].get("bUseMaterialAttributes"):
                ed = mats[root_mat_id][1]
                inp = ed.get(port)
                if isinstance(inp, dict) and isinstance(inp.get("const_val"), (int, float)):
                    # Only use inline fallback when unconnected and finite.
                    return max(0.0, min(1.0, float(inp["const_val"])))
            return default

        roughness = resolve_scalar(("roughness", "roughnessfactor", "roughnessmin", "baseroughness", "hairroughness", "foamroughness"), "Roughness", 0.5)
        metallic = resolve_scalar(("metallic", "metallicfactor", "metalness"), "Metallic", 0.0)

        emissive_color = [0.0, 0.0, 0.0, 1.0]
        for key in ("emissivecolor", "emissivetint", "emissivecolortint", "emissive", "glowcolor"):
            if key in eff_vec_params:
                emissive_color = eff_vec_params[key][1]
                break
        else:
            for _, node, _, _ in port_const_hits.get("EmissiveColor", []):
                ec = node["class"]
                ep = node["props"]
                if ec in ("MaterialExpressionConstant3Vector", "MaterialExpressionConstant4Vector"):
                    cv = extract_rgba(ep.get("Constant"))
                    if cv is not None:
                        emissive_color = cv
                        break

        emissive_mult = 1.0
        for key in ("emissiveint", "emissiveintensity", "emissive"):
            if key in eff_scl_params:
                emissive_mult = max(0.0, eff_scl_params[key][1])
                break

        resolved_mats[mid] = {
            "id": mid,
            "name": Path(finfo.path).stem,
            "path": finfo.path,
            "package": finfo.package,
            "class": finfo.cls,
            "parent_id": mics[mid]["parent"] if mid in mics else 0,
            "parent_package": ext_parent_pkg or None,
            "albedo_id": chosen.get("albedo"),
            "normal_id": chosen.get("normal"),
            "orm_id": chosen.get("orm"),
            "emissive_id": chosen.get("emissive"),
            "extra_map_ids": extra_maps,
            "named_tex_ids": named_tex_ids,
            "base_color": [round(x, 6) for x in base_color],
            "roughness": round(roughness, 6),
            "metallic": round(metallic, 6),
            "emissive_color": [round(x, 6) for x in emissive_color],
            "emissive_intensity": round(emissive_mult, 6),
            "masked": blend_mode == "BLEND_Masked",
            "unlit": shading_model == "MSM_Unlit",
            "two_sided": two_sided,
            "blend_mode": blend_mode,
            "shading_model": shading_model,
            "scalars": {pn: round(val, 6) for _, (pn, val) in sorted(eff_scl_params.items())},
            "vectors": {pn: [round(x, 6) for x in vec] for _, (pn, vec) in sorted(eff_vec_params.items())},
        }

    return resolved_mats, used_textures


# ---------------------------------------------------------------------------
# Texture2D decoding (UE FTextureSource + ImageCoreDelta + SWAR downscale + PNG)
# ---------------------------------------------------------------------------

def restore_uedelta_8bit(buf: bytearray, w: int, h: int, channels: int) -> None:
    row = w * channels
    parts = (row + 4095) // 4096
    step = row if (row <= 4096 or w * h <= 136 * 136) else (((row + parts // 2) // parts + 63) // 64) * 64
    for x in range(0, row, step):
        length = min(step, row - x)
        cuts = max(1, (length // channels) * h // 32768)
        while cuts > 512:
            cuts //= 2
        rows = (h + cuts - 1) // cuts
        for y in range(1, h):
            if y % rows:
                off = y * row + x
                prev = off - row
                for i in range(length):
                    buf[off + i] = (buf[off + i] + buf[prev + i]) & 0xFF


def restore_uedelta_16bit(buf: bytearray, w: int, h: int, channels: int) -> None:
    """Restore 16-bit-per-channel UE5 FImageCoreDelta (bias 0x8080 per u16 sample)."""
    bpp = channels * 2
    row = w * bpp
    parts = (row + 4095) // 4096
    step = row if (row <= 4096 or w * h <= 136 * 136) else (((row + parts // 2) // parts + 63) // 64) * 64
    mv = memoryview(buf)
    for x in range(0, row, step):
        length = min(step, row - x)
        cuts = max(1, (length // bpp) * h // 32768)
        while cuts > 512:
            cuts //= 2
        rows = (h + cuts - 1) // cuts
        for y in range(1, h):
            if y % rows:
                off = y * row + x
                prev = off - row
                cur_u16 = mv[off : off + length].cast("H")
                prv_u16 = mv[prev : prev + length].cast("H")
                for k in range(len(cur_u16)):
                    cur_u16[k] = (prv_u16[k] + cur_u16[k] - 0x8080) & 0xFFFF


def linear_to_srgb_u8(v: float) -> int:
    v = 0.0 if v <= 0.0 else (1.0 if v >= 1.0 else v)
    enc = v * 12.92 if v <= 0.0031308 else 1.055 * (v ** (1.0 / 2.4)) - 0.055
    return min(255, max(0, int(round(enc * 255.0))))


def downsample_2x_rgba(rgba: bytes, w: int, h: int) -> tuple[bytes, int, int]:
    """Fast pure-Python SWAR 2x2 box downscale for even dimensions."""
    nw, nh = w // 2, h // 2
    row_s = w * 4
    use_w = nw * 2 * 4
    out = bytearray(nw * nh * 4)
    m_row = int.from_bytes(b"\x7f" * use_w, "little")
    m_ch = int.from_bytes(b"\x7f" * nw, "little")
    mv = memoryview(rgba)
    out_mv = memoryview(out)
    for y in range(nh):
        r0 = int.from_bytes(mv[2 * y * row_s : 2 * y * row_s + use_w], "little")
        r1 = int.from_bytes(mv[(2 * y + 1) * row_s : (2 * y + 1) * row_s + use_w], "little")
        vb = ((r0 & r1) + (((r0 ^ r1) >> 1) & m_row)).to_bytes(use_w, "little")
        dst_off = y * nw * 4
        dst_end = dst_off + nw * 4
        for ch in range(4):
            e = int.from_bytes(vb[ch::8], "little")
            o = int.from_bytes(vb[ch + 4 :: 8], "little")
            avg = (e & o) + (((e ^ o) >> 1) & m_ch)
            out_mv[dst_off + ch : dst_end : 4] = avg.to_bytes(nw, "little")
    return bytes(out), nw, nh


def downsample_box_rgba(rgba: bytes, w: int, h: int, max_dim: int = MAX_PNG_DIM) -> tuple[bytes, int, int]:
    """Downsample RGBA8 image until max(w, h) <= max_dim."""
    while max(w, h) > max_dim and w >= 2 and h >= 2 and (w % 2 == 0 and h % 2 == 0):
        rgba, w, h = downsample_2x_rgba(rgba, w, h)
    if max(w, h) <= max_dim:
        return rgba, w, h
    scale = max_dim / max(w, h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    out = bytearray(nw * nh * 4)
    src_mv = memoryview(rgba).cast("I")
    dst_mv = memoryview(out).cast("I")
    for y in range(nh):
        sy = min(h - 1, (y * h) // nh)
        srow = sy * w
        drow = y * nw
        for x in range(nw):
            sx = min(w - 1, (x * w) // nw)
            dst_mv[drow + x] = src_mv[srow + sx]
    return bytes(out), nw, nh


def encode_png_rgba(rgba: bytes, w: int, h: int) -> bytes:
    """Encode RGBA8 pixel buffer into a valid CRC-checked PNG file."""
    require(len(rgba) == w * h * 4 and w > 0 and h > 0, "bad_png_buffer_size")
    stride = w * 4
    raw_rows = bytearray((stride + 1) * h)
    mv_src = memoryview(rgba)
    mv_dst = memoryview(raw_rows)
    for y in range(h):
        d = y * (stride + 1)
        mv_dst[d + 1 : d + 1 + stride] = mv_src[y * stride : (y + 1) * stride]
    compressed = zlib.compress(raw_rows, level=4)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return PNG_MAGIC + chunk(b"IHDR", ihdr) + chunk(b"IDAT", compressed) + chunk(b"IEND", b"")


def verify_png_bytes(data: bytes, max_dim: int = MAX_PNG_DIM) -> tuple[int, int]:
    """Validate PNG magic, IHDR, every chunk CRC32, IDAT zlib payload, and pixel byte length."""
    require(len(data) >= 33 and data[:8] == PNG_MAGIC, "bad_png_magic")
    pos = 8
    w = h = 0
    seen_ihdr = False
    seen_iend = False
    idat_parts: list[bytes] = []
    while pos < len(data):
        require(pos + 12 <= len(data), "truncated_png_chunk")
        length, tag = struct.unpack_from(">I4s", data, pos)
        pos += 8
        require(pos + length + 4 <= len(data), "truncated_png_data")
        body = data[pos : pos + length]
        pos += length
        expected_crc = struct.unpack_from(">I", data, pos)[0]
        pos += 4
        actual_crc = zlib.crc32(tag + body) & 0xFFFFFFFF
        require(actual_crc == expected_crc, f"png_crc_mismatch:{tag!r}")
        if tag == b"IHDR":
            require(not seen_ihdr and length == 13, "bad_ihdr")
            w, h, bit_depth, color_type, comp_m, filt_m, interlace = struct.unpack(">IIBBBBB", body)
            require(0 < w <= max_dim and 0 < h <= max_dim, f"png_dim_out_of_range:{w}x{h}")
            require(bit_depth == 8 and color_type == 6 and comp_m == 0 and filt_m == 0 and interlace == 0, "unexpected_png_format")
            seen_ihdr = True
        elif tag == b"IDAT":
            idat_parts.append(body)
        elif tag == b"IEND":
            require(length == 0 and pos == len(data), "bad_iend")
            seen_iend = True
            break
    require(seen_ihdr and seen_iend and idat_parts, "incomplete_png_chunks")
    raw_scanlines = zlib.decompress(b"".join(idat_parts))
    require(len(raw_scanlines) == h * (1 + w * 4), "png_scanline_length_mismatch")
    return w, h


def decode_texture_to_png(
    db_row: tuple[bytes, bytes],
    ue_root: Path,
    codec: Path,
    finfo: FileInfo,
    as_linear: bool,
) -> dict:
    """Decode UE5 Texture2D Source mip-0 into <= 1024px RGBA8 PNG bytes."""
    fp = (ue_root / finfo.path).resolve()
    require(
        fp.is_relative_to(ue_root)
        and not fp.is_symlink()
        and fp.is_file()
        and fp.stat().st_size == finfo.size
        and finfo.size <= (256 << 20),
        f"bad_tex_file:{finfo.path}",
    )
    raw = fp.read_bytes()
    require(hashlib.sha256(raw).digest() == finfo.sha256, f"tex_sha256_mismatch:{finfo.path}")
    pkg = decode(*db_row)
    pkg["file_size"] = finfo.size
    d = SurfaceDecoder(pkg)
    h = raw[: pkg["summary"]["header_bytes"]]
    d.header(h)
    idx = next((j for j, e in enumerate(pkg["exports"], 1) if object_class(pkg, e[0]) == "Texture2D"), 0)
    require(idx > 0, f"missing_tex_export:{finfo.path}")
    start, a, b, length = export_range(h, d, idx)
    props = values({"properties": properties(d, Reader(raw, start + a, start + b), point_data=False)})
    src = values(props.get("Source", {}))
    require(src and src.get("NumSlices", 1) == 1, f"unsupported_texture_source:{finfo.path}")
    src_w = int(src["SizeX"])
    src_h = int(src["SizeY"])
    fmt = src.get("Format", "TSF_BGRA8")
    comp = src.get("CompressionFormat", "TSCF_None")
    comp_settings = props.get("CompressionSettings", "TC_Default")
    srgb_flag = props.get("SRGB")
    if comp_settings in LINEAR_COMPRESSION_SETTINGS or srgb_flag is False:
        as_linear = True

    tail = raw[start + (a if d.version < 1010 else b) : start + length]
    blk = payload(raw, tail)

    # Use Rust foreplay-surface-codec `screen` (<= 2048px) for 8-bit / PNG / JPEG / float16 TSCF_None.
    use_rust_screen = (
        comp in ("TSCF_PNG", "TSCF_JPEG")
        or fmt in ("TSF_BGRA8", "TSF_G8")
        or (fmt in ("TSF_RGBA16", "TSF_RGBA16F") and comp == "TSCF_None" and not as_linear)
    )
    if use_rust_screen:
        res = subprocess.run(
            [str(codec), "screen", str(src_w), str(src_h), fmt, comp],
            input=blk,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        require(res.returncode == 0, f"codec_screen_failed:{finfo.path}:{res.stderr.decode(errors='replace')}")
        tex_bin = res.stdout
        magic, w, cur_h = struct.unpack_from("<8sII", tex_bin, 0)
        require(magic == b"FPUETEX1" and len(tex_bin) == 16 + w * cur_h * 4, f"bad_fpuetex1:{finfo.path}")
        rgba = tex_bin[16:]
    else:
        res = subprocess.run([str(codec)], input=blk, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        require(res.returncode == 0, f"codec_raw_failed:{finfo.path}:{res.stderr.decode(errors='replace')}")
        raw_px = bytearray(res.stdout)
        w, cur_h = src_w, src_h
        if fmt == "TSF_G16":
            require(len(raw_px) >= w * cur_h * 2, f"short_g16:{finfo.path}")
            del raw_px[w * cur_h * 2 :]
            if comp == "TSCF_UEDELTA":
                restore_uedelta_16bit(raw_px, w, cur_h, 1)
            elif comp != "TSCF_None":
                raise Unsupported(f"unsupported_g16_comp:{comp}")
            words = memoryview(raw_px).cast("H")
            out_px = bytearray(w * cur_h * 4)
            out_mv = memoryview(out_px)
            if as_linear:
                g_bytes = bytes(v >> 8 for v in words)
            else:
                lut = bytes(linear_to_srgb_u8(i / 65535.0) for i in range(65536))
                g_bytes = bytes(lut[v] for v in words)
            out_mv[0::4] = g_bytes
            out_mv[1::4] = g_bytes
            out_mv[2::4] = g_bytes
            out_mv[3::4] = b"\xff" * (w * cur_h)
            rgba = bytes(out_px)
        elif fmt in ("TSF_RGBA16", "TSF_RGBA16F"):
            require(len(raw_px) >= w * cur_h * 8, f"short_rgba16:{finfo.path}")
            del raw_px[w * cur_h * 8 :]
            if comp == "TSCF_UEDELTA":
                restore_uedelta_16bit(raw_px, w, cur_h, 4)
            elif comp != "TSCF_None":
                raise Unsupported(f"unsupported_rgba16_comp:{comp}")
            out_px = bytearray(w * cur_h * 4)
            if fmt == "TSF_RGBA16":
                words = memoryview(raw_px).cast("H")
                if as_linear:
                    for idx_p in range(w * cur_h * 4):
                        out_px[idx_p] = words[idx_p] >> 8
                else:
                    lut = bytes(linear_to_srgb_u8(i / 65535.0) for i in range(65536))
                    for idx_p in range(0, w * cur_h * 4, 4):
                        out_px[idx_p] = lut[words[idx_p]]
                        out_px[idx_p + 1] = lut[words[idx_p + 1]]
                        out_px[idx_p + 2] = lut[words[idx_p + 2]]
                        out_px[idx_p + 3] = words[idx_p + 3] >> 8
            else:
                halves = struct.unpack(f"<{w * cur_h * 4}e", raw_px)
                for idx_p in range(0, w * cur_h * 4, 4):
                    for ch in range(4):
                        val = halves[idx_p + ch]
                        if not math.isfinite(val):
                            val = 0.0
                        val = 0.0 if val < 0.0 else (1.0 if val > 1.0 else val)
                        out_px[idx_p + ch] = (
                            int(round(val * 255.0)) if (as_linear or ch == 3) else linear_to_srgb_u8(val)
                        )
            rgba = bytes(out_px)
        else:
            raise Unsupported(f"unsupported_pixel_format:{fmt}")

    rgba, out_w, out_h = downsample_box_rgba(rgba, w, cur_h, MAX_PNG_DIM)
    png_bytes = encode_png_rgba(rgba, out_w, out_h)
    return {
        "png_bytes": png_bytes,
        "source_size": [src_w, src_h],
        "size": [out_w, out_h],
        "format": fmt,
        "compression": comp,
        "color_space": "linear" if as_linear else "srgb",
    }


def load_mesh_indices(scene_dir: Path) -> dict[int, dict]:
    """Load StaticMesh and SkeletalMesh material slot lists from mesh-index.json / skeletal-index.json."""
    mesh_slots: dict[int, dict] = {}
    sm_path = scene_dir / "meshes/mesh-index.json"
    if sm_path.is_file():
        sm = json.loads(sm_path.read_bytes())
        for k, row in sm.items():
            mid = int(k)
            mesh_slots[mid] = {
                "kind": "StaticMesh",
                "file": f"meshes/{mid}.fpm",
                "name": row.get("name", f"SM_{mid}"),
                "materials": [int(m) for m in row.get("materials", [])],
            }
    sk_path = scene_dir / "skeletal/skeletal-index.json"
    if sk_path.is_file():
        sk = json.loads(sk_path.read_bytes())
        for k, row in sk.items():
            sid = int(k)
            mesh_slots[sid] = {
                "kind": "SkeletalMesh",
                "file": row.get("file", f"skeletal/{sid}.fpa"),
                "name": row.get("name", f"SK_{sid}"),
                "materials": [int(m) for m in row.get("materials", [])],
            }
    return mesh_slots


def build_materials_payload(
    proj_cfg: dict,
    db: sqlite3.Connection,
    codec: Path,
    resume: bool,
) -> dict:
    archive = proj_cfg["archive"]
    scene_dir = archive / "scene"
    tex_dir = scene_dir / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    ue_root = proj_cfg["ue_root"].expanduser().resolve()
    require(ue_root.is_dir() and codec.is_file(), f"missing_ue_root_or_codec:{ue_root}")

    by_id: dict[int, FileInfo] = {}
    by_pkg: dict[str, int] = {}
    for row in db.execute("SELECT id, path, size, sha256, class, package FROM files WHERE package IS NOT NULL"):
        fi = FileInfo(row[0], row[1], row[2], row[3], row[4], row[5])
        by_id[fi.id] = fi
        by_pkg[fi.package.casefold()] = fi.id

    print(f"[{proj_cfg['archive_key']}] Resolving Material & MaterialInstance PBR slots...", file=sys.stderr, flush=True)
    resolved_mats, used_textures = resolve_all_materials(db, ue_root, by_id, by_pkg)

    # Check existing manifest for --resume
    mat_json_path = scene_dir / "materials.json"
    prev_textures: dict[str, dict] = {}
    if resume and mat_json_path.is_file():
        try:
            prev_data = json.loads(mat_json_path.read_bytes())
            prev_textures = prev_data.get("textures", {})
        except Exception:
            prev_textures = {}

    tex_files: dict[int, str] = {}
    tex_manifest: dict[str, dict] = {}
    decode_jobs: list[tuple[int, str, FileInfo, bool, tuple[bytes, bytes]]] = []
    reused_count = 0

    for tid in sorted(used_textures):
        finfo = by_id[tid]
        stem = Path(finfo.path).stem
        rel = f"textures/{tid}_{stem}.png"
        tex_files[tid] = rel
        roles = sorted(used_textures[tid]["roles"])
        as_linear = bool(roles) and all(r in ("normal", "orm") for r in roles)
        old = prev_textures.get(rel, {})
        out_path = scene_dir / rel
        if (
            resume
            and old.get("source_sha256") == finfo.sha256.hex()
            and old.get("sha256")
            and out_path.is_file()
            and not out_path.is_symlink()
        ):
            existing = out_path.read_bytes()
            if hashlib.sha256(existing).hexdigest() == old["sha256"]:
                verify_png_bytes(existing, MAX_PNG_DIM)
                tex_manifest[rel] = old
                reused_count += 1
                continue
        db_row = db.execute("SELECT metadata, digest FROM objects WHERE id=?", (tid,)).fetchone()
        decode_jobs.append((tid, rel, finfo, as_linear, db_row))

    print(
        f"[{proj_cfg['archive_key']}] Decoding {len(decode_jobs)} Texture2Ds ({reused_count} reused)...",
        file=sys.stderr,
        flush=True,
    )

    if decode_jobs:
        workers = min(8, os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                (tid, rel, finfo, pool.submit(decode_texture_to_png, db_row, ue_root, codec, finfo, as_linear))
                for tid, rel, finfo, as_linear, db_row in decode_jobs
            ]
            for tid, rel, finfo, fut in futs:
                res = fut.result()
                png_bytes = res["png_bytes"]
                verify_png_bytes(png_bytes, MAX_PNG_DIM)
                publish(scene_dir / rel, png_bytes)
                roles = sorted(used_textures[tid]["roles"])
                primary_role = next((r for r in ("albedo", "normal", "orm", "emissive") if r in roles), roles[0] if roles else "other")
                tex_manifest[rel] = {
                    "id": tid,
                    "name": Path(finfo.path).stem,
                    "path": finfo.path,
                    "package": finfo.package,
                    "source_sha256": finfo.sha256.hex(),
                    "sha256": hashlib.sha256(png_bytes).hexdigest(),
                    "bytes": len(png_bytes),
                    "size": res["size"],
                    "source_size": res["source_size"],
                    "format": res["format"],
                    "compression": res["compression"],
                    "color_space": res["color_space"],
                    "role": primary_role,
                    "roles": roles,
                }

    # Remove any stale PNG files in scene/textures/ not in tex_manifest
    expected_names = {Path(rel).name for rel in tex_manifest}
    for item in tex_dir.iterdir():
        if not item.is_symlink() and item.is_file() and item.name not in expected_names:
            item.unlink()

    # Format materials_by_id and materials[name]
    materials_by_id: dict[str, dict] = {}
    name_groups: dict[str, list[int]] = defaultdict(list)
    for mid, m in sorted(resolved_mats.items()):
        name_groups[m["name"]].append(mid)
        extra_paths = {k: tex_files[tid] for k, tid in sorted(m["extra_map_ids"].items()) if tid in tex_files}
        named_paths = {pn: tex_files[tid] for pn, tid in sorted(m["named_tex_ids"].items()) if tid in tex_files}
        materials_by_id[str(mid)] = {
            "id": mid,
            "name": m["name"],
            "path": m["path"],
            "package": m["package"],
            "class": m["class"],
            "parent_id": m["parent_id"],
            "parent_package": m["parent_package"],
            "albedo_tex": tex_files.get(m["albedo_id"]) if m["albedo_id"] else None,
            "normal_tex": tex_files.get(m["normal_id"]) if m["normal_id"] else None,
            "orm_tex": tex_files.get(m["orm_id"]) if m["orm_id"] else None,
            "emissive_tex": tex_files.get(m["emissive_id"]) if m["emissive_id"] else None,
            "extra_textures": extra_paths,
            "textures": named_paths,
            "base_color": m["base_color"],
            "roughness": m["roughness"],
            "metallic": m["metallic"],
            "emissive_color": m["emissive_color"],
            "emissive_intensity": m["emissive_intensity"],
            "masked": m["masked"],
            "unlit": m["unlit"],
            "two_sided": m["two_sided"],
            "blend_mode": m["blend_mode"],
            "shading_model": m["shading_model"],
            "scalars": m["scalars"],
            "vectors": m["vectors"],
        }

    mesh_slots = load_mesh_indices(scene_dir)
    mesh_referenced_mats = {m for info in mesh_slots.values() for m in info["materials"] if m}

    materials_by_name: dict[str, dict] = {}
    for name, mids in sorted(name_groups.items()):
        if len(mids) == 1:
            materials_by_name[name] = materials_by_id[str(mids[0])]
        else:
            # Prefer a mesh-referenced material for the bare stem alias, and expose all under `<name>@<id>`.
            primary = next((m for m in mids if m in mesh_referenced_mats), mids[0])
            materials_by_name[name] = materials_by_id[str(primary)]
            for mid in mids:
                materials_by_name[f"{name}@{mid}"] = materials_by_id[str(mid)]

    # Build mesh_id -> [slot_materials]
    meshes_out: dict[str, list[dict]] = {}
    slot_stats: Counter = Counter()
    for mesh_id, info in sorted(mesh_slots.items()):
        slots_list: list[dict] = []
        for slot_idx, mat_id in enumerate(info["materials"]):
            slot_stats["total_slots"] += 1
            rec = materials_by_id.get(str(mat_id)) if mat_id else None
            if rec:
                slot_stats["bound_slots"] += 1
                slots_list.append({
                    "slot": slot_idx,
                    "material_id": mat_id,
                    "material_name": rec["name"],
                    "mesh_kind": info["kind"],
                    "mesh_name": info["name"],
                    "mesh_file": info["file"],
                    "albedo_tex": rec["albedo_tex"],
                    "normal_tex": rec["normal_tex"],
                    "orm_tex": rec["orm_tex"],
                    "emissive_tex": rec["emissive_tex"],
                    "base_color": rec["base_color"],
                    "roughness": rec["roughness"],
                    "metallic": rec["metallic"],
                    "emissive_color": rec["emissive_color"],
                    "masked": rec["masked"],
                    "unlit": rec["unlit"],
                })
            else:
                slot_stats["default_slots"] += 1
                slots_list.append({
                    "slot": slot_idx,
                    "material_id": mat_id,
                    "material_name": "WorldGridMaterial",
                    "mesh_kind": info["kind"],
                    "mesh_name": info["name"],
                    "mesh_file": info["file"],
                    "albedo_tex": None,
                    "normal_tex": None,
                    "orm_tex": None,
                    "emissive_tex": None,
                    "base_color": [0.5, 0.5, 0.5, 1.0],
                    "roughness": 0.5,
                    "metallic": 0.0,
                    "emissive_color": [0.0, 0.0, 0.0, 1.0],
                    "masked": False,
                    "unlit": False,
                })
        meshes_out[str(mesh_id)] = slots_list

    expected_db_sha = json.loads(proj_cfg["index_receipt"].read_bytes())["database"]["sha256"]
    counts = {
        "textures_extracted": len(tex_manifest),
        "textures_total_bytes": sum(v["bytes"] for v in tex_manifest.values()),
        "textures_srgb": sum(1 for v in tex_manifest.values() if v["color_space"] == "srgb"),
        "textures_linear": sum(1 for v in tex_manifest.values() if v["color_space"] == "linear"),
        "materials_total": len(materials_by_id),
        "materials_base": sum(1 for v in materials_by_id.values() if v["class"] == "Material"),
        "materials_instances": sum(1 for v in materials_by_id.values() if v["class"] == "MaterialInstanceConstant"),
        "materials_mesh_referenced": len(mesh_referenced_mats),
        "materials_with_albedo": sum(1 for v in materials_by_id.values() if v["albedo_tex"]),
        "materials_with_normal": sum(1 for v in materials_by_id.values() if v["normal_tex"]),
        "materials_with_orm": sum(1 for v in materials_by_id.values() if v["orm_tex"]),
        "materials_with_emissive": sum(1 for v in materials_by_id.values() if v["emissive_tex"]),
        "meshes_total": len(meshes_out),
        "meshes_static": sum(1 for v in mesh_slots.values() if v["kind"] == "StaticMesh"),
        "meshes_skeletal": sum(1 for v in mesh_slots.values() if v["kind"] == "SkeletalMesh"),
        "mesh_slots_total": slot_stats["total_slots"],
        "mesh_slots_bound": slot_stats["bound_slots"],
        "mesh_slots_default": slot_stats["default_slots"],
    }

    out = {
        "schema": "foreplay.pbr_materials/1",
        "project": proj_cfg["archive_key"],
        "database_sha256": expected_db_sha,
        "max_texture_dim": MAX_PNG_DIM,
        "counts": counts,
        "meshes": meshes_out,
        "materials": materials_by_name,
        "materials_by_id": materials_by_id,
        "textures": tex_manifest,
    }
    publish(
        mat_json_path,
        json.dumps(out, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False).encode() + b"\n",
    )
    return out


def verify_project(proj_cfg: dict, db: sqlite3.Connection) -> dict:
    """Offline verification of scene/materials.json and all PNGs in scene/textures/."""
    archive = proj_cfg["archive"]
    scene_dir = archive / "scene"
    tex_dir = scene_dir / "textures"
    mat_json_path = scene_dir / "materials.json"
    require(mat_json_path.is_file() and not mat_json_path.is_symlink(), f"missing_materials_json:{mat_json_path}")
    require(tex_dir.is_dir() and not tex_dir.is_symlink(), f"missing_textures_dir:{tex_dir}")

    data = json.loads(mat_json_path.read_bytes())
    require(data.get("schema") == "foreplay.pbr_materials/1", "bad_materials_schema")
    require(data.get("project") == proj_cfg["archive_key"], "bad_project_key")
    expected_db_sha = json.loads(proj_cfg["index_receipt"].read_bytes())["database"]["sha256"]
    require(data.get("database_sha256") == expected_db_sha, "materials_db_sha_mismatch")

    db_mats = {
        str(i)
        for i, in db.execute(
            "SELECT id FROM files WHERE class IN ('Material', 'MaterialInstanceConstant')"
        )
    }
    materials_by_id = data["materials_by_id"]
    require(set(materials_by_id) == db_mats, f"material_coverage_mismatch:{proj_cfg['archive_key']}")

    mesh_slots = load_mesh_indices(scene_dir)
    meshes_out = data["meshes"]
    require(set(meshes_out) == {str(k) for k in mesh_slots}, f"mesh_coverage_mismatch:{proj_cfg['archive_key']}")
    for mid_str, slots in meshes_out.items():
        expected_mats = mesh_slots[int(mid_str)]["materials"]
        require(len(slots) == len(expected_mats), f"mesh_slot_count_mismatch:{mid_str}")
        for idx, (s, exp_mat) in enumerate(zip(slots, expected_mats)):
            require(s["slot"] == idx and s["material_id"] == exp_mat, f"mesh_slot_id_mismatch:{mid_str}:{idx}")
            for tex_key in ("albedo_tex", "normal_tex", "orm_tex", "emissive_tex"):
                if s[tex_key] is not None:
                    require(s[tex_key] in data["textures"], f"missing_mesh_tex_ref:{s[tex_key]}")

    tex_manifest = data["textures"]
    for mid_str, rec in materials_by_id.items():
        for tex_key in ("albedo_tex", "normal_tex", "orm_tex", "emissive_tex"):
            if rec[tex_key] is not None:
                require(rec[tex_key] in tex_manifest, f"missing_mat_tex_ref:{mid_str}:{rec[tex_key]}")
        for extra_rel in rec.get("extra_textures", {}).values():
            require(extra_rel in tex_manifest, f"missing_extra_tex_ref:{mid_str}:{extra_rel}")
        for named_rel in rec.get("textures", {}).values():
            require(named_rel in tex_manifest, f"missing_named_tex_ref:{mid_str}:{named_rel}")
        require(len(rec["base_color"]) == 4 and all(map(math.isfinite, rec["base_color"])), "bad_base_color")
        require(0.0 <= rec["roughness"] <= 1.0 and 0.0 <= rec["metallic"] <= 1.0, "bad_roughness_metallic")

    disk_pngs = {
        f"textures/{p.name}": p
        for p in tex_dir.iterdir()
        if not p.name.startswith(".")
    }
    require(set(disk_pngs) == set(tex_manifest), f"texture_disk_manifest_mismatch:{proj_cfg['archive_key']}")

    def check_one(item: tuple[str, dict]) -> tuple[str, int]:
        rel, meta = item
        p = disk_pngs[rel]
        require(p.is_file() and not p.is_symlink(), f"unsafe_png:{rel}")
        raw = p.read_bytes()
        require(len(raw) > 33 and len(raw) == meta["bytes"], f"png_byte_len_mismatch:{rel}")
        require(hashlib.sha256(raw).hexdigest() == meta["sha256"], f"png_sha256_mismatch:{rel}")
        w, h = verify_png_bytes(raw, MAX_PNG_DIM)
        require([w, h] == meta["size"], f"png_dim_mismatch:{rel}")
        return meta["role"], len(raw)

    workers = min(8, os.cpu_count() or 4)
    role_counts: Counter = Counter()
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for role, sz in pool.map(check_one, tex_manifest.items()):
            role_counts[role] += 1
            total_bytes += sz

    require(total_bytes == data["counts"]["textures_total_bytes"], "total_bytes_mismatch")
    return {
        "project": proj_cfg["archive_key"],
        "counts": data["counts"],
        "verified_pngs": len(tex_manifest),
        "verified_bytes": total_bytes,
        "role_counts": dict(sorted(role_counts.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project",
        choices=("voyager", "fluidflux", "all"),
        default="all",
        help="Target UE5 project archive(s) to extract/verify.",
    )
    parser.add_argument("--codec", type=Path, default=DEFAULT_CODEC, help="foreplay-surface-codec binary.")
    parser.add_argument("--resume", action="store_true", help="Reuse digest-matched PNGs already on disk.")
    parser.add_argument("--verify", action="store_true", help="Run offline PNG & materials.json verification only.")
    args = parser.parse_args()

    require(sys.byteorder == "little", "little_endian_required")
    targets = list(PROJECTS) if args.project == "all" else [args.project]
    results = {}

    for key in targets:
        cfg = PROJECTS[key]
        db_path = cfg["archive"] / "reference/index.sqlite"
        expected_db_sha = json.loads(cfg["index_receipt"].read_bytes())["database"]["sha256"]
        with db_path.open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == expected_db_sha, f"index_sqlite_digest:{key}")
        with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            if not args.verify:
                build_materials_payload(cfg, db, args.codec.expanduser().resolve(), resume=args.resume)
            results[key] = verify_project(cfg, db)

    print(json.dumps(results, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
