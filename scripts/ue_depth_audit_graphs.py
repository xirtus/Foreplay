"""Offline structural metrics over verified UE property records. Never run a graph."""
from collections import Counter, defaultdict, deque
from ue_city_properties import blueprint_node, values
from ue_city_code_index import check


def topology(edges, roots):
    """Node-pair topology. Parallel pins collapse here, not in raw edge counts."""
    parents = Counter()
    links = defaultdict(set)
    for src, dst in set(edges):
        links[src].add(dst)
        parents[dst] += 1
        parents[src] += 0
    pending = deque(n for n, count in parents.items() if not count)
    removed = 0
    while pending:
        node = pending.popleft()
        removed += 1
        for child in links[node]:
            parents[child] -= 1
            if not parents[child]:
                pending.append(child)
    reachable = set(roots) & parents.keys()
    pending = list(reachable)
    while pending:
        for child in links[pending.pop()]:
            if child not in reachable:
                reachable.add(child)
                pending.append(child)
    return {"connected_nodes":len(parents),"distinct_pairs":sum(map(len,links.values())),
            "branch_nodes":sum(len(ds)>1 for ds in links.values()),
            "reachable_from_explicit_entry":len(reachable),
            "contains_cycle":int(removed<len(parents))}


def pcg_stage(node, by_id):
    """Use direct node settings references. No guessing from names or positions."""
    if node["class"] in ("PCGGraphInputOutputSettings","PCGGraphInputNode","PCGGraphOutputNode"):
        return "boundary"
    ref = values(node).get("SettingsInterface")
    if type(ref) is not int or ref not in by_id:
        return "external_or_missing"
    kind = by_id[ref]["class"]
    for label,markers in (("boundary",("GraphInput","GraphOutput","GraphIO")),
                          ("sample",("Sampler","Sample","Grid","Generate","Scatter")),
                          ("filter",("Filter","Prune","Difference","Intersect","Bounds")),
                          ("place",("Spawner","Spawn","Instance")),
                          ("attribute",("Attribute","Metadata","Tag")),
                          ("subgraph",("Subgraph","Loop")),
                          ("composition",("Merge","Union","Gather","Join")),
                          ("spatial",("Point","Spline","Transform","Projection","Surface"))):
        if any(word in kind for word in markers):
            return label
    return "other_local"


def k2_role(obj):
    kind=obj["class"]
    if not blueprint_node(kind):
        return "non_k2"
    for key, role in (("_Event","event"),("_CustomEvent","event"),("_FunctionEntry","function_entry"),
                     ("_FunctionResult","return"),("_CallFunction","call"),("_VariableSet","write"),
                     ("_IfThenElse","branch"),("_Switch","branch"),("_ExecutionSequence","sequence"),
                     ("_MacroInstance","macro"),("_Async","async"),("_Knot","reroute"),
                     ("_SpawnActor","spawn"),("_DynamicCast","cast")):
        if key in kind:
            return role
    return "other_k2"


def graph_summary(row):
    result=defaultdict(Counter)
    by_id={obj["id"]:obj for obj in row["objects"]}
    check(len(by_id)==len(row["objects"]), "Repeated export")
    pins, pcg_roots, bt_roots, k2_roots = {},set(),set(),set()
    pcg, bt, flow = [],[],[]
    for i,obj in by_id.items():
        kind=obj["class"]
        for pin in obj.get("pins",()):
            pins[i,pin["id"]]=pin
        if blueprint_node(kind):
            summary=result["k2"]
            summary["nodes"]+=1
            summary["tables"]+="pins" in obj
            if k2_role(obj) in ("event","function_entry"):
                k2_roots.add(i)
        if kind=="PCGGraph":
            result["pcg"]["graphs"]+=1
            start=values(obj).get("InputNode")
            if type(start) is int and start in by_id:
                pcg_roots.add(start)
        if kind=="BehaviorTree":
            result["bt"]["trees"]+=1
            root=values(obj).get("RootNode")
            if type(root) is int and root in by_id:
                bt_roots.add(root)
        if kind.startswith("BTComposite_"):
            summary=result["bt"]
            summary["composites"]+=1
            children=values(obj).get("Children")
            if not isinstance(children,list):
                summary["missing_children"]+=1
                continue
            for child in children:
                data=values(child) if isinstance(child,dict) else {}
                refs=[data.get(k) for k in ("ChildTask","ChildComposite")]
                refs=[v for v in refs if type(v) is int and v]
                if len(refs)!=1 or refs[0] not in by_id:
                    summary["unresolved_child"]+=1
                    continue
                node=by_id[refs[0]]
                summary["parent_backlink" if values(node).get("ParentNode")==i else "unconfirmed_parent"]+=1
                bt.append((i,refs[0]))
        if kind in ("EnvQuery","EnvQueryOption"):
            summary=result["eqs"]
            summary["queries" if kind=="EnvQuery" else "options"]+=1
            props=values(obj)
            for key in ("Options","Tests","Generator"):
                refs=props.get(key,[])
                for ref in refs if isinstance(refs,list) else [refs]:
                    target=by_id.get(ref) if type(ref) is int else None
                    summary[key+("_local" if target else "_unresolved")]+=1
                    if target and key=="Tests":
                        test=target["class"]
                        family=next((f for f in ("Distance","Trace","Pathfinding","Overlap","Dot","Project") if f in test),"other")
                        result["eqs_tests"][family]+=1
        if kind.startswith("StateTree"):
            result["state_tree"]["exports"]+=1
            result["state_tree"]["tagged"]+=obj["status"]=="tagged"
    for a,x,b,y in row["pin_links"]:
        src,dst=pins[(a,x)],pins[(b,y)]
        if not (blueprint_node(by_id[a]["class"]) or blueprint_node(by_id[b]["class"])):
            continue
        if src["category"]=="exec" and dst["category"]=="exec":
            result["k2"]["flow_pin_links"]+=1
            result["flow_roles"][k2_role(by_id[a])+"->"+k2_role(by_id[b])]+=1
            flow.append((a,b))
        elif "exec" in (src["category"],dst["category"]):
            result["k2"]["mixed_pin_links"]+=1
        else:
            result["k2"]["data_pin_links"]+=1
    for a,_,_,b,_ in row["pcg_edges"]:
        pcg.append((a,b))
        result["pcg_stages"][pcg_stage(by_id[a],by_id)+"->"+pcg_stage(by_id[b],by_id)]+=1
    for key,edges,roots in (("k2",flow,k2_roots),("pcg",pcg,pcg_roots),("bt",bt,bt_roots)):
        if edges:
            result[key].update(topology(edges,roots))
    return dict(result)
