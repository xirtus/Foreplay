// SPDX-License-Identifier: GPL-3.0-only
// Cardinal movement and support queries. Matches the walk.rs fixture layout.
@group(0) @binding(0) var<storage,read> course: array<i32,2048>;
@group(0) @binding(1) var<storage,read_write> history: array<i32,8000>;

@compute @workgroup_size(1)
fn walk_main() {
    var p=vec3i(course[0],course[1],course[2]);
    let distance=course[3];
    let count=min(148u,u32(course[7]));
    var stride=0i;
    var events=vec4i(0); // wood contacts, stone contacts, wall stops, drop stops
    for(var tick=0u;tick<1000u;tick++) {
        var candidate=p;
        switch course[1048u+tick] {
            case 1: {candidate.z-=distance;}
            case 2: {candidate.x-=distance;}
            case 3: {candidate.z+=distance;}
            case 4: {candidate.x+=distance;}
            default: {}
        }
        let eye=p.y+course[6];
        let sweep_lo=min(p.xz,candidate.xz);
        let sweep_hi=max(p.xz,candidate.xz);
        var blocked=false;
        var supported=false;
        var timber=false;
        for(var box_id=0u;box_id<count;box_id++) {
            let i=8u+7u*box_id;
            let lo=vec3i(course[i],course[i+1u],course[i+2u]);
            let hi=vec3i(course[i+3u],course[i+4u],course[i+5u]);
            if(eye>=lo.y && eye<=hi.y && all(sweep_hi>=lo.xz) && all(sweep_lo<=hi.xz)){
                blocked=true;
            }
            if(all(candidate.xz>=lo.xz) && all(candidate.xz<=hi.xz)
                && abs(hi.y-p.y)<=course[5] && (!supported || hi.y>candidate.y)) {
                supported=true;
                candidate.y=hi.y;
                timber=course[i+6u]!=0;
            }
        }
        if blocked {
            events.z+=1;
        } else if supported {
            if any(candidate.xz!=p.xz) {stride+=distance;}
            p=candidate;
            if stride>=course[4] {
                stride-=course[4];
                if timber {events.x+=1;} else {events.y+=1;}
            }
        } else {
            events.w+=1;
        }
        let j=tick*8u;
        history[j]=p.x;
        history[j+1u]=p.y;
        history[j+2u]=p.z;
        history[j+3u]=stride;
        history[j+4u]=events.x;
        history[j+5u]=events.y;
        history[j+6u]=events.z;
        history[j+7u]=events.w;
    }
}
