#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify traffic connection keys and reapply source tag masks to actual lanes."""
import argparse
from collections import Counter
import json
from ue_city_retention import artifact,digest,inflate,report,require,DOC
from ue_city_retention_clouds import read
from ue_city_retention_lanes import HEAD,ZONE,LANE,LIMIT


def connections(columns,vals):
    def get(name,i):
        return vals[columns[name][i]-1]
    def start(i):
        return get("inter_id_string",i),get("sequence_number",i),get("intersection_user_type",i)
    def end(i):
        return get("connection_to_string",i),get("connection_to_sequence",i),get("intersection_user_type",i)
    n=len(columns["sequence_number"])
    starts={start(i):i for i in range(n)}
    require(len(starts)==n,"ambiguous traffic source")
    pairs=Counter(key[:2] for key in starts)
    stats=Counter(street_rows=n,ambiguous_without_user_type=sum(v>1 for v in pairs.values()))
    for i in range(n):
        dst=end(i)
        require(dst in starts,"missing traffic connection")
        target=starts[dst]
        stats["resolved_targets"]+=1
        stats["self_targets"]+=int(target==i)
        stats["crosswalk_flags"]+=int(get("crosswalk",i)=="1")
        stats["signal_flags"]+=int(get("has_traffic_light",i)=="1")
        stats["mutual_nonself_rows"]+=int(target!=i and end(target)==start(i))
    return stats


def accepts(mask,rules):
    any_of,all_of,exclude=map(int,rules)
    return (not any_of or bool(mask&any_of)) and mask&all_of==all_of and not mask&exclude


def verified(name,receipt):
    blob=artifact(name).read_bytes()
    require(digest(blob)==receipt["sha256"],"mismatched cache")
    return blob


def receipt(part):
    return json.loads((DOC/f"retention-{part}.json").read_bytes())


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write",action="store_true",help="publish aggregate cross-check only")
    args=cli.parse_args()
    stats=Counter()
    for i in ("21383","20234"):
        blob=verified(f"cloud-{i}.bin",receipt("clouds")["files"][i])
        _,_,columns,vals=read(blob)
        stats.update(connections(columns,vals))
    policy=json.loads(inflate(verified("policies.bin",receipt("rules")),8_000_000))["policy"]
    for i,meta in receipt("lanes")["files"].items():
        blob=inflate(verified(f"lanes-{i}.bin",meta),LIMIT)
        _,zones,lanes,*_=HEAD.unpack_from(blob)
        start=HEAD.size+ZONE.size*zones
        seen=Counter()
        for lane in LANE.iter_unpack(memoryview(blob)[start:start+lanes*LANE.size]):
            mask=lane[1]
            for role,setting in [("traffic","Traffic"),("intersections","Intersection"),("crosswalks","Crosswalk"),
                                 ("lane_change","LaneChanging"),("trunk","Trunk")]:
                if accepts(mask,policy[f"traffic.{setting}LaneFilter"][0]):
                    seen[role]+=1
            if mask&(1<<int(policy["crowd.CrowdTag"][0][0])):seen["crowd"]+=1
        for key in ("traffic","intersections","crosswalks","crowd"):
            require(seen[key]==meta["counts"][key],"source policy disagreement")
        require(meta["counts"]["unmatched_lane_pairs"]==0,"nonreciprocal routes")
        stats.update(seen)
    report("joins",{"schema":"foreplay.city-joins/1","counts":dict(stats)},args.write)


if __name__=="__main__":
    main()
