#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""
Offline UE5 .t3d Blueprint & Material Graph Decompiler for FluidFlux (Step 2).

Parses exported .t3d files under:
  port_mounts/oracle-runs/ue59-fluidflux/exports/t3d/
and reconstructs readable exec-flow + data-flow pseudocode for every EdGraph
in core FluidFlux Blueprints (BP_FluxSimulationDomain, BP_FluxCoastlineDomain,
BP_FluxOceanWave, BP_FluxSolverComponent, BP_FluxBuoyancyComponent, modifiers,
Niagara SimStages), plus Material/MaterialFunction parameter bindings.
"""

from __future__ import annotations

import json
import pathlib
import re
from dataclasses import dataclass, field

T3D_ROOT = pathlib.Path(
    "/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/port_mounts/oracle-runs/ue59-fluidflux/exports/t3d"
)
OUT_DIR = pathlib.Path(
    "/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/port_mounts/oracle-runs/ue59-fluidflux/exports/parsed_t3d"
)

KEY_BLUEPRINTS = [
    "Blueprint/Simulation/Blueprints/BP_FluxSimulationDomain.t3d",
    "Blueprint/Simulation/Modifiers/Components/BP_FluxModifierComponent.t3d",
    "Blueprint/Simulation/Modifiers/Components/BP_FluxModifierSourceComponent.t3d",
    "Blueprint/Simulation/Modifiers/Components/BP_FluxModifierForceComponent.t3d",
    "Blueprint/Simulation/Modifiers/Components/BP_FluxModifierWaveComponent.t3d",
    "Blueprint/Coastline/Blueprints/BP_FluxCoastlineDomain.t3d",
    "Blueprint/Waves/Blueprints/BP_FluxOceanWave.t3d",
    "Blueprint/Interaction/Blueprints/BP_FluxSolverComponent.t3d",
    "Blueprint/Interaction/Blueprints/BP_FluxInteractionCapture.t3d",
    "Blueprint/Interaction/Blueprints/BP_FluxInteractionComponent.t3d",
    "Blueprint/Environment/Buoyancy/BP_FluxBuoyancyComponent.t3d",
    "Blueprint/Environment/Swimming/BP_FluxSwimmingComponent.t3d",
    "Blueprint/Environment/Readback/BP_FluxDataComponent.t3d",
    "Blueprint/Environment/Readback/BP_FluxDataAudioComponent.t3d",
    "Blueprint/Tools/DistanceField/Blueprints/BP_FluxJumpFloodComponent.t3d",
    "Blueprint/Tools/Heightmap/Blueprints/BP_FluxHeightMapComponent.t3d",
]

MATH_OPS = {
    "Add": "+",
    "Subtract": "-",
    "Multiply": "*",
    "Divide": "/",
    "Greater": ">",
    "GreaterEqual": ">=",
    "Less": "<",
    "LessEqual": "<=",
    "EqualEqual": "==",
    "NotEqual": "!=",
    "BooleanAND": "&&",
    "BooleanOR": "||",
    "Percent": "%",
}


@dataclass
class Pin:
    pin_id: str
    name: str
    direction: str  # "EGPD_Input" or "EGPD_Output"
    category: str
    default: str
    linked_to: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class Node:
    name: str
    cls: str
    props: dict[str, str] = field(default_factory=dict)
    pins: dict[str, Pin] = field(default_factory=dict)
    pins_by_name: dict[str, Pin] = field(default_factory=dict)


PIN_ID_RE = re.compile(r"PinId=([A-F0-9]+)")
PIN_NAME_RE = re.compile(r'PinName="([^"]*)"')
PIN_DIR_RE = re.compile(r'Direction="([^"]*)"')
PIN_CAT_RE = re.compile(r'PinType\.PinCategory="([^"]*)"')
PIN_DEF_RE = re.compile(r'DefaultValue="([^"]*)"')
PIN_LINK_RE = re.compile(r"LinkedTo=\(([^)]*)\)")
MEMBER_NAME_RE = re.compile(r'MemberName="([^"]+)"')
VAR_NAME_RE = re.compile(r'MemberName="([^"]+)"')
FUNC_REF_RE = re.compile(r"FunctionReference=\(([^)]+)\)")
VAR_REF_RE = re.compile(r"VariableReference=\(([^)]+)\)")


def parse_edgraphs(text: str) -> dict[str, dict[str, Node]]:
    """Extract all EdGraph bodies -> {graph_name: {node_name: Node}}."""
    graphs: dict[str, dict[str, Node]] = {}
    lines = text.splitlines()
    n = len(lines)
    i = 0

    def indent_of(line: str) -> int:
        return len(line) - len(line.lstrip(" "))

    while i < n:
        s = lines[i].strip()
        m_g = re.match(r'^Begin Object Name="([^"]+)" ExportPath="/Script/Engine\.EdGraph\'', s)
        if m_g:
            gname = m_g.group(1)
            g_indent = indent_of(lines[i])
            nodes: dict[str, Node] = {}
            i += 1
            while i < n:
                line = lines[i]
                cur_indent = indent_of(line)
                st = line.strip()
                if st == "End Object" and cur_indent == g_indent:
                    break
                m_node = re.match(r'^Begin Object Name="([^"]+)" ExportPath="([^"]+)"', st)
                if m_node and cur_indent > g_indent:
                    nname = m_node.group(1)
                    epath = m_node.group(2)
                    ncls = epath.split("'")[0].split(".")[-1]
                    n_indent = cur_indent
                    node = Node(name=nname, cls=ncls)
                    i += 1
                    while i < n:
                        nl = lines[i]
                        ns = nl.strip()
                        ni = indent_of(nl)
                        if ns == "End Object" and ni == n_indent:
                            break
                        if ns.startswith("CustomProperties Pin ("):
                            pid_m = PIN_ID_RE.search(ns)
                            pnm_m = PIN_NAME_RE.search(ns)
                            if pid_m and pnm_m:
                                pdir_m = PIN_DIR_RE.search(ns)
                                pcat_m = PIN_CAT_RE.search(ns)
                                pdef_m = PIN_DEF_RE.search(ns)
                                plnk_m = PIN_LINK_RE.search(ns)
                                links: list[tuple[str, str]] = []
                                if plnk_m:
                                    for item in plnk_m.group(1).split(","):
                                        parts = item.strip().split()
                                        if len(parts) == 2:
                                            links.append((parts[0], parts[1]))
                                pin = Pin(
                                    pin_id=pid_m.group(1),
                                    name=pnm_m.group(1),
                                    direction=pdir_m.group(1) if pdir_m else "EGPD_Input",
                                    category=pcat_m.group(1) if pcat_m else "",
                                    default=pdef_m.group(1) if pdef_m else "",
                                    linked_to=links,
                                )
                                node.pins[pin.pin_id] = pin
                                node.pins_by_name[pin.name] = pin
                        elif "=" in ns:
                            k, _, v = ns.partition("=")
                            node.props[k.strip()] = v.strip()
                        i += 1
                    nodes[nname] = node
                i += 1
            graphs[gname] = nodes
        i += 1
    return graphs


def fmt_expr(nodes: dict[str, Node], node_name: str, pin_id: str, depth: int = 0) -> str:
    if depth > 14:
        return "..."
    node = nodes.get(node_name)
    if not node:
        return f"<{node_name}>"
    pin = node.pins.get(pin_id)
    pname = pin.name if pin else ""

    if node.cls == "K2Node_Knot":
        inp = node.pins_by_name.get("InputPin")
        if inp and inp.linked_to:
            return fmt_expr(nodes, inp.linked_to[0][0], inp.linked_to[0][1], depth + 1)
        return "knot?"

    if node.cls == "K2Node_VariableGet":
        vref = node.props.get("VariableReference", "")
        vm = MEMBER_NAME_RE.search(vref)
        vname = vm.group(1) if vm else node.name
        sc = node.pins_by_name.get("self")
        if sc and sc.linked_to:
            owner = fmt_expr(nodes, sc.linked_to[0][0], sc.linked_to[0][1], depth + 1)
            return f"{owner}.{vname}"
        return vname

    if node.cls in ("K2Node_CallFunction", "K2Node_CallMaterialParameterCollectionFunction", "K2Node_PromotableOperator", "K2Node_CommutativeAssociativeBinaryOperator"):
        fref = node.props.get("FunctionReference", "")
        fm = MEMBER_NAME_RE.search(fref)
        fname = fm.group(1) if fm else node.name
        for prefix in ("Add_", "Subtract_", "Multiply_", "Divide_", "Greater_", "GreaterEqual_", "Less_", "LessEqual_", "EqualEqual_", "NotEqual_", "Percent_", "FMax", "FMin", "Max", "Min"):
            if fname.startswith(prefix):
                if prefix in ("FMax", "FMin", "Max", "Min"):
                    args = [read_pin(nodes, p, depth + 1) for p in node.pins.values() if p.direction == "EGPD_Input" and p.name != "self"]
                    return f"{prefix}({', '.join(args)})"
                op = MATH_OPS[prefix[:-1]]
                in_pins = [p for p in node.pins.values() if p.direction == "EGPD_Input" and p.category != "exec" and p.name != "self"]
                if len(in_pins) >= 2:
                    return f"({f' {op} '.join(read_pin(nodes, p, depth + 1) for p in in_pins)})"
        args = []
        for p in node.pins.values():
            if p.direction == "EGPD_Input" and p.category != "exec" and p.name != "self":
                if p.linked_to or (p.default and p.default not in ("0", "0.0", "false", "None", "")):
                    args.append(f"{p.name}={read_pin(nodes, p, depth + 1)}")
        tgt = node.pins_by_name.get("self")
        tgt_s = ""
        if tgt and tgt.linked_to:
            tgt_s = read_pin(nodes, tgt, depth + 1) + "."
        out_sfx = f".{pname}" if pname and pname != "ReturnValue" else ""
        return f"{tgt_s}{fname}({', '.join(args)}){out_sfx}"

    if node.cls == "K2Node_Select":
        idx_p = node.pins_by_name.get("Index")
        idx_s = read_pin(nodes, idx_p, depth + 1) if idx_p else "?"
        opts = [f"{p.name}:{read_pin(nodes, p, depth + 1)}" for p in node.pins.values() if p.direction == "EGPD_Input" and p.name not in ("Index", "self")]
        return f"Select({idx_s}; {', '.join(opts[:4])})"

    if node.cls in ("K2Node_FunctionEntry", "K2Node_Event", "K2Node_CustomEvent"):
        return f"arg.{pname}"

    if node.cls == "K2Node_MakeStruct":
        args = [f"{p.name}={read_pin(nodes, p, depth + 1)}" for p in node.pins.values() if p.direction == "EGPD_Input" and (p.linked_to or p.default)]
        return f"Struct({', '.join(args)})"

    if node.cls == "K2Node_BreakStruct":
        in_p = next((p for p in node.pins.values() if p.direction == "EGPD_Input"), None)
        base = read_pin(nodes, in_p, depth + 1) if in_p else "?"
        return f"{base}.{pname}"

    return f"{node.cls}:{node.name}.{pname}"


def read_pin(nodes: dict[str, Node], pin: Pin, depth: int = 0) -> str:
    if pin.linked_to:
        n2, p2 = pin.linked_to[0]
        return fmt_expr(nodes, n2, p2, depth + 1)
    if pin.default:
        return repr(pin.default) if pin.category in ("string", "name", "text") else pin.default
    return "0"


def walk_exec(nodes: dict[str, Node], start_node: str, lines: list[str], visited: set[str], indent: int = 0):
    cur = start_node
    pad = "  " * indent
    steps = 0
    while cur and steps < 300:
        steps += 1
        if cur in visited:
            lines.append(f"{pad}# -> loop/merge {cur}")
            return
        visited.add(cur)
        node = nodes.get(cur)
        if not node:
            return

        if node.cls in ("K2Node_FunctionEntry", "K2Node_Event", "K2Node_CustomEvent"):
            pass
        elif node.cls == "K2Node_VariableSet":
            vref = node.props.get("VariableReference", "")
            vm = MEMBER_NAME_RE.search(vref)
            vname = vm.group(1) if vm else node.name
            val_p = next((p for p in node.pins.values() if p.direction == "EGPD_Input" and p.category != "exec" and p.name != "self"), None)
            val_s = read_pin(nodes, val_p) if val_p else "?"
            lines.append(f"{pad}{vname} = {val_s}")
        elif node.cls in ("K2Node_CallFunction", "K2Node_CallMaterialParameterCollectionFunction"):
            fref = node.props.get("FunctionReference", "")
            fm = MEMBER_NAME_RE.search(fref)
            fname = fm.group(1) if fm else node.name
            args = []
            for p in node.pins.values():
                if p.direction == "EGPD_Input" and p.category != "exec" and p.name != "self":
                    if p.linked_to or p.default:
                        args.append(f"{p.name}={read_pin(nodes, p)}")
            tgt = node.pins_by_name.get("self")
            tgt_s = (read_pin(nodes, tgt) + ".") if (tgt and tgt.linked_to) else ""
            lines.append(f"{pad}{tgt_s}{fname}({', '.join(args)})")
        elif node.cls == "K2Node_IfThenElse":
            cond_p = node.pins_by_name.get("Condition")
            cond_s = read_pin(nodes, cond_p) if cond_p else "?"
            lines.append(f"{pad}if {cond_s}:")
            t_p = node.pins_by_name.get("then")
            f_p = node.pins_by_name.get("else")
            if t_p and t_p.linked_to:
                walk_exec(nodes, t_p.linked_to[0][0], lines, visited.copy(), indent + 1)
            if f_p and f_p.linked_to:
                lines.append(f"{pad}else:")
                walk_exec(nodes, f_p.linked_to[0][0], lines, visited.copy(), indent + 1)
            return
        elif node.cls == "K2Node_ExecutionSequence":
            out_execs = [p for p in node.pins.values() if p.direction == "EGPD_Output" and p.category == "exec"]
            for op in out_execs:
                if op.linked_to:
                    lines.append(f"{pad}# [{op.name}]")
                    walk_exec(nodes, op.linked_to[0][0], lines, visited.copy(), indent + 1)
            return
        elif node.cls == "K2Node_MacroInstance":
            mref = node.props.get("MacroGraphReference", "")
            mm = re.search(r":([^':\"]+)'", mref)
            mname = mm.group(1) if mm else "Macro"
            args = [f"{p.name}={read_pin(nodes, p)}" for p in node.pins.values() if p.direction == "EGPD_Input" and p.category != "exec"]
            lines.append(f"{pad}MACRO {mname}({', '.join(args)})")
            out_execs = [p for p in node.pins.values() if p.direction == "EGPD_Output" and p.category == "exec"]
            if len(out_execs) > 1:
                for op in out_execs:
                    if op.linked_to:
                        lines.append(f"{pad}  # -> {op.name}")
                        walk_exec(nodes, op.linked_to[0][0], lines, visited.copy(), indent + 1)
                return
        else:
            if node.cls != "K2Node_FunctionResult":
                lines.append(f"{pad}[{node.cls} {node.name}]")

        next_p = next((p for p in node.pins.values() if p.direction == "EGPD_Output" and p.category == "exec" and p.linked_to), None)
        cur = next_p.linked_to[0][0] if next_p else ""


def decompile_blueprint(t3d_path: pathlib.Path) -> dict:
    text = t3d_path.read_text(encoding="utf-8", errors="ignore")
    graphs = parse_edgraphs(text)
    out_graphs = {}
    for gname, nodes in graphs.items():
        entries = [
            n for n in nodes.values()
            if n.cls in ("K2Node_FunctionEntry", "K2Node_Event", "K2Node_CustomEvent")
        ]
        g_lines: list[str] = []
        for ent in entries:
            label = ent.props.get("CustomFunctionName", "") or ent.cls
            g_lines.append(f"### Entry: {ent.name} ({label})")
            walk_exec(nodes, ent.name, g_lines, set(), indent=0)
        if g_lines:
            out_graphs[gname] = g_lines
    return {"file": str(t3d_path.relative_to(T3D_ROOT)), "graphs": out_graphs}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    for rel in KEY_BLUEPRINTS:
        p = T3D_ROOT / rel
        if not p.exists():
            print("MISSING:", rel)
            continue
        res = decompile_blueprint(p)
        stem = p.stem
        (OUT_DIR / f"{stem}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        md_lines = [f"# Decompiled Blueprint: `{stem}`\n"]
        for gname, glines in res["graphs"].items():
            md_lines.append(f"## Graph `{gname}`\n```text")
            md_lines.extend(glines)
            md_lines.append("```\n")
        (OUT_DIR / f"{stem}.md").write_text("\n".join(md_lines), encoding="utf-8")
        summary.append({"bp": stem, "graphs": len(res["graphs"]), "lines": sum(len(v) for v in res["graphs"].values())})
        print(f"Parsed {stem}: {len(res['graphs'])} graphs, {sum(len(v) for v in res['graphs'].values())} lines")
    (OUT_DIR / "index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
