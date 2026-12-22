#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Make a local app that reads an existing private gameplay mount."""
from pathlib import Path
import argparse
import os
import subprocess

from build_coastal_trials import ROOT, assemble

PROFILES={
    "harbor":("harbor_relay","Harbor Relay","Harbor","lyra-starter-game","objectives.bin"),
    "harbor-4":("harbor_relay","Harbor Relay 4v4","Harbor","lyra-starter-game","objectives.bin"),
    "cliff":("cliff_courier","Cliff Courier","Cliff","voyager-fps","ladder.bin"),
    "mill":("tide_mill","Tide Mill","Mill","moores-rpg","story.json"),
    "mill-mh":("tide_mill","Tide Mill MH","Mill","moores-rpg","story-mh.json"),
}

def build(profile,binary,out,style,tests,offscreen):
    executable,title,artwork,project,fixture=PROFILES[profile]
    directory=(ROOT/"port_mounts/port-archives"/project/"gameplay").resolve(strict=True)
    if not (directory/fixture).is_file():
        raise ValueError("Missing mounted gameplay data")
    mounts={"gameplay":str(directory),"style":style}
    if executable=="tide_mill":
        if not (directory/"magic.bin").is_file():
            raise ValueError("Missing Tide Mill spell book")
        mounts["mh"]=profile=="mill-mh"
    if executable=="harbor_relay":
        mounts["crowded"]=profile=="harbor-4"
    if executable=="cliff_courier" and not (directory/"courier.json").is_file():
        raise ValueError("Missing movement curves")
    def smoke(player,work):
        # Exercise the no-argument configuration from outside the checkout.
        env={k:v for k,v in os.environ.items() if not k.startswith("FOREPLAY_")}
        def run(*args):
            return subprocess.run([player,*args],env=env,cwd=work,timeout=90,
                  check=True,text=True,stdout=subprocess.PIPE).stdout
        score=run("--verify").strip()
        reference=run("--mh" if profile=="mill-mh" else "--mounted","--verify").strip()
        if not score or score!=reference:
            raise ValueError("Packaged game differs from the requested mount")
        print(score,flush=True)
        run("--capture",work/"playback")
        images=list((work/"playback").glob("*.png"))
        if len(images)<4 or any(p.stat().st_size<4096 for p in images):
            raise ValueError("Missing template replay frames")
        print(len(images),"captured frames")
        if not offscreen:
            run("--smoke")
    assemble(binary.resolve(),out,executable,title,artwork,"dev.foreplay."+profile,
            mounts,smoke if tests else None)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile",choices=PROFILES)
    parser.add_argument("out",type=Path)
    parser.add_argument("--player",type=Path)
    parser.add_argument("--style",choices=["golden","moan"],default="golden")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--offscreen",action="store_true")
    args=parser.parse_args()
    player=args.player or ROOT/"target/release"/PROFILES[args.profile][0]
    build(args.profile,player,args.out,args.style,args.smoke,args.offscreen)
