#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""
Fast O(N) verbatim HLSL extractor for UE5 MaterialExpressionCustom & NiagaraScript .uasset files.

Usage:
  python3 scripts/ue_extract_verbatim_hlsl.py \
    "<UE_Content_Dir>" \
    "<output_json>"
"""

import json
import pathlib
import struct
import sys

HLSL_TOKENS = (
    "return ",
    "float2",
    "float3",
    "float4",
    "Texture2D",
    "SampleLevel",
    "lerp(",
    "saturate(",
    "clamp(",
    "ddx(",
    "ddy(",
    "dot(",
    "normalize(",
    "exp(",
    "MaterialFloat",
    "Parameters.",
)


def extract_dir(root: pathlib.Path, out_path: pathlib.Path) -> dict:
    hlsl_hits = []
    niagara_hlsl = []

    for p in sorted(root.rglob("*.uasset")):
        if p.stat().st_size > 4_000_000:
            continue
        if not p.name.startswith(("M_", "MF_", "MI_", "NS_", "NE_", "NMS_", "NMF_", "BP_")):
            continue
        data = p.read_bytes()
        rel = str(p.relative_to(root))
        is_niagara = "Niagara" in rel or p.name.startswith(("NS_", "NE_", "NMS_", "NMF_"))
        found_in_file = []
        seen = set()

        pos = 0
        for chunk in data.split(b"\x00"):
            end = pos + len(chunk) + 1
            if len(chunk) >= 30:
                k = len(chunk) - 1
                while k >= 0 and (32 <= chunk[k] <= 126 or chunk[k] in (9, 10, 13)):
                    k -= 1
                s_start = k + 1
                str_len = len(chunk) - s_start + 1
                abs_start = pos + s_start
                if str_len >= 30 and abs_start >= 4:
                    slen = struct.unpack_from("<i", data, abs_start - 4)[0]
                    if slen == str_len:
                        s = chunk[s_start:].decode("ascii", errors="ignore")
                        score = sum(1 for tok in HLSL_TOKENS if tok in s)
                        if (score >= 2 or (";" in s and ("float" in s or "return" in s))) and s not in seen:
                            seen.add(s)
                            found_in_file.append(s)
            pos = end

        if found_in_file:
            rec = {"file": rel, "blocks": found_in_file}
            if is_niagara:
                niagara_hlsl.append(rec)
            else:
                hlsl_hits.append(rec)

    res = {
        "source_dir": str(root),
        "material_hlsl_files": len(hlsl_hits),
        "material_hlsl_blocks": sum(len(x["blocks"]) for x in hlsl_hits),
        "niagara_hlsl_files": len(niagara_hlsl),
        "niagara_hlsl_blocks": sum(len(x["blocks"]) for x in niagara_hlsl),
        "materials": hlsl_hits,
        "niagara": niagara_hlsl,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> int:
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <UE_Content_Dir> <output_json>")
        return 2
    res = extract_dir(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
    print(
        f"Extracted verbatim HLSL: {res['material_hlsl_files']} material files "
        f"({res['material_hlsl_blocks']} blocks), {res['niagara_hlsl_files']} niagara files "
        f"({res['niagara_hlsl_blocks']} blocks) -> {sys.argv[2]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
