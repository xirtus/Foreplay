#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Private LI_Pooling timer, payload, lifetime and free-list contract.

Mirrors the two interact pad EventGraphs, BP_PooledActor and
AC_GS_ObjectPool (Content/Hyper/Core/ObjectPool and ObjectPooler).
No compiled objects, source files, or effect assets are redistributed.
"""

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path
from contextlib import closing

from ue_hyper_exhibit import verified_packages, objects
from ue_hyper_ping import pin, member, constant
from ue_hyper_outliner import decode, data
from ue_motion_mount import require, write

NAMES = [
    "LI_Pooling",
    "BP_InteractPad_InitialiseAndSpawn_PooledActor",
    "BP_InteractPad_SpawnPooledActor",
    "BP_InteractionPad_Base",
    "AC_GS_ObjectPool",
    "GS_ObjectPool",
    "BP_PooledActor",
    "BP_Hit_Damage_Text",
]


def contract(records):
    scene, setup, repeat, base, pool, start, actor, text = (
        objects(records[k]) for k in NAMES
    )

    def imported(index, ref):
        require(ref < 0, "import expected")
        return records[NAMES[index]]["imports"][-1 - ref][-1]

    def calls(graph, required):
        require(required <= {member(o) for o, _ in graph.values()}, "pool methods")

    def linked(node, key, target):
        return [v[0] for v in pin(node[0], key)["links"]] == [target]

    calls(
        pool,
        {
            "Array_LastIndex",
            "Array_Remove",
            "Array_RemoveItem",
            "Array_Contains",
            "Array_Add",
            "Map_Add",
            "Array_IsNotEmpty",
            "Get Time To Live",
            "Set Time To Live",
            "Set In Use",
            "Pop First Available Actor",
            "Place Pooled Actor In Inactive Array",
        },
    )
    require(
        pool[50][0]["outer"] == 9
        and member(pool[50][0]) == "Array_LastIndex"
        and member(pool[48][0]) == "Array_Remove",
        "pool stack",
    )
    calls(
        actor,
        {
            "K2_SetTimerDelegate",
            "K2_ClearAndInvalidateTimerHandle",
            "Return Actor To Pool",
            "SetActorHiddenInGame",
            "SetActorEnableCollision",
        },
    )
    require(
        linked(actor[21], "Time", 51)
        and member(actor[51][0]) == "TimeToLive"
        and pin(actor[21][0], "bLooping")["default"] == "false",
        "lifespan",
    )
    for idx, (graph, d, event, flip, set_timer, stop, one) in enumerate(
        [(setup, 3, 22, 29, 17, 19, "false"), (repeat, 4, 19, 25, 15, 17, "true")], 1
    ):
        require(
            graph[event][1]["DelegatePropertyName"] == "OnComponentBeginOverlap"
            and imported(idx, graph[flip][1]["MacroGraphReference"]["MacroGraph"])
            == "FlipFlop"
            and linked(graph[flip], "A", set_timer)
            and linked(graph[flip], "B", flip - 1)
            and linked(graph[flip - 1], "OutputPin", stop)
            and member(graph[stop][0]) == "K2_ClearAndInvalidateTimerHandle"
            and member(graph[set_timer][0]) == "K2_SetTimerDelegate"
            and pin(graph[set_timer][0], "bLooping")["default"] == "true"
            and pin(graph[set_timer][0], "bMaxOncePerFrame")["default"] == one
            and graph[d][1]["Half Size"] == [250, 250, 50],
            "toggle contract",
        )
        calls(
            graph,
            {
                "RandomPointInBoundingBox",
                "Spawn From Pool",
                "MakeTransform",
                "K2_GetActorLocation",
                "Delay Between Spawns",
            },
        )
    require(
        member(setup[14][0]) == "Initialize New Pool"
        and linked(setup[14], "execute", 32)
        and not pin(setup[15][0], "Payload")["links"]
        and linked(repeat[13], "Payload", 32),
        "unpopulated versus typed payload",
    )
    (settings,) = start[1][1]["Objectpools To Initialize"]
    b = scene[29][1]["Actor Pool Settings"]
    require(
        imported(5, settings["ObjectPoolClass"])
        == imported(2, repeat[4][1]["Pooled Actor Type"])
        and imported(0, b["ObjectPoolClass"])
        == imported(0, scene[31][1]["Pooled Actor Type"])
        == NAMES[7] + "_C"
        and settings.get("CreatePoolOnClient") is False,
        "pool families",
    )
    sizes = [[s["AmountToPool"], s["MaxLifetime"]] for s in (b, settings)]
    sphere = base[191][1]
    delays = []
    for i in range(29, 32):
        pad = scene[i][1]
        sensor = scene[pad["Interact_Area_Sphere"]][1]
        require(
            sensor["OnComponentBeginOverlap"][0]["object"] == i
            and not set(sensor).intersection(["RelativeLocation", "SphereRadius"])
            and "Half Size" not in pad,
            "local sensor",
        )
        delays.append(pad["Delay Between Spawns"])
    payload = scene[31][1]["Payload"]
    life = text[98][1]
    require(
        life["FloatTracks"][0]["CurveFloat"] == 4
        and linked(text[76], "Finished", 61)
        and linked(text[61], "OutputPin", 26)
        and member(text[26][0]) == "Return To Pool"
        and linked(text[60], "Valid", 27)
        and linked(text[34], "then", 76),
        "typed label timeline",
    )
    ranges = [[constant(text[i][0], k) for k in ["Min", "Max"]] for i in (36, 37, 35)]
    return dict(
        sizes=sizes,
        sensor=[sphere["RelativeLocation"], sphere["SphereRadius"]],
        half=setup[3][1]["Half Size"],
        delays=delays,
        ranges=ranges,
        label=payload["DamageText"][-1],
        color=payload["DamageColor"],
        animation=life["TimelineLength"],
    )


def build(source=None, save=False):
    root, sha, records = verified_packages(NAMES)
    target = root / "pool.json"
    result = dict(schema=1, property_sha256=sha, **contract(records))
    with closing(
        sqlite3.connect(
            (root / "reference/index.sqlite").as_uri() + "?mode=ro&immutable=1",
            uri=True,
        )
    ) as db:
        path, raw = db.execute("SELECT path,sha256 FROM files WHERE id=127").fetchone()
        require(records[NAMES[7]]["path"] == path, "timeline package")
        if source:
            keys = data(decode(source, db, 127)[4])["FloatCurve"]["Keys"]
            require(
                keys == [(0, 0.0, 0.0, 0.0, 0.0), (0, 1.0, 1.0, 0.0, 0.0)],
                "nonlinear timeline",
            )
        else:
            require(not save, "creating a new curve receipt needs --source")
        result.update(timeline_sha256=raw.hex())
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    if save:
        write(target, encoded)
    require(target.read_bytes() == encoded, "stale pooling contract")
    print(
        "Verified 3 overlap timers, 2 pools, 1 return timeline",
        len(encoded),
        hashlib.sha256(encoded).hexdigest(),
        "original curve" if source else "cached curve receipt",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    build(args.source, args.write)
