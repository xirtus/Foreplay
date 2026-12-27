"""Writes one bird table of foreplay-fauna from pixels read off a side photograph.
All pictures look left."""
import math
R=lambda v:f"{v:.1f}"
def curve(p): return "&["+", ".join(f"[{a:.1f}, {b:.1f}]" for a,b in p)+"]"
def toe(t,l,f,b,w): return f"Toe {{ turn: {t}, long: {l}, fat: {f}, bones: &{b}, web: {w} }}"
WEB="&["+", ".join([toe(-2.85,0.24,0.70,"[0.62, 0.38]","0.0"),toe(-0.50,0.80,0.92,"[0.55, 0.45]",1.0),toe(-0.04,1.0,1.0,"[0.42, 0.33, 0.25]",0.96),toe(0.42,0.95,0.96,"[0.34, 0.25, 0.21, 0.20]",1.0)])+"]"
FREE="&["+", ".join([toe(-2.85,0.34,0.80,"[0.62, 0.38]","0.0"),toe(-0.50,0.78,0.96,"[0.40, 0.33, 0.27]","0.0"),toe("0.0",1.0,1.0,"[0.36, 0.27, 0.20, 0.17]","0.0"),toe(0.52,0.80,0.92,"[0.32, 0.22, 0.20, 0.26]","0.0")])+"]"
def make(b):
    S,(cx,cy),bow=b['px'],b['corner'],b['bow']
    w=lambda p:((cy-p[1])/S,(cx-p[0])/S)                      # y, z of the world
    c,s=math.cos(bow),math.sin(bow)
    def bill(p):                                              # z, y in the bill's frame
        y,z=w(p); return (z*c-y*s, y*c+z*s)
    ridge,mouth,under=[[bill(p) for p in b[k]] for k in('ridge','mouth','below')]
    for l in(ridge,mouth,under): l.sort()
    lip=[(z,y-0.3) for z,y in mouth[:-1]]+[(mouth[-1][0]-1.5,mouth[-1][1]-0.4)]
    rows=[];arc=[0]
    for i,((t,l),u,wd) in enumerate(zip(b['pairs'],b['under'],b['wide'])):
        T,L=w(t),w(l); n=math.dist(T,L); d=((T[0]-L[0])/n,(T[1]-L[1])/n); r=n/2-u
        m=((T[0]+L[0])/2,(T[1]+L[1])/2)
        k=[1,.75,.45,.2][i] if i<4 else 0
        off=max(-.7*r,min(.7*r,-(m[0]*d[0]+m[1]*d[1])))*k if k else 0
        q=[m[0]+d[0]*off,m[1]+d[1]*off]
        if rows: arc.append(arc[-1]+math.dist(q,rows[-1][:2]))
        rows.append(q+[r-off,r+off,wd])
    y,z=rows[-1][:2]; W=rows[-1][4]; tl,slope=b['tail'][0],b.get('tail_slope',0)
    for f,h in((.09,.8),(.22,.4),(.4,.2),(.62,.15)):
        rows.append([y+slope*tl*f,z-tl*f,rows[len(b['pairs'])-1][2]*h,rows[len(b['pairs'])-1][3]*h,W*(1+f*.3)])
    fmt=lambda rr:"&[\n"+"".join("            ["+", ".join(R(v) for v in r)+"],\n" for r in rr)+"        ]"
    fl=[];zz=rows[0][1]
    for i,r in enumerate(rows):
        if i: zz-=math.dist(r[:2],rows[i-1][:2])*.98
        fl.append([rows[0][0]*math.exp(-i/4)-b.get('sink',9)*math.sin(min(i/12,1)*1.57),zz]+r[2:4]+[r[4]*(1 if i<len(b['pairs']) else 1.4)])

    ne,ru,ta=[arc[i] for i in b['marks']]
    A=b['arm']; sh,el,wr,ti,ch=A['shoulder'],A['elbow'],A['wrist'],A['tips'],A['chord']
    h=b['hand']; hands=[h*k for k in(.72,.76,.81,.87,.93,.98,1,1,.95,.84)]
    ft=b['foot']; col=b['skin_leg']; darker=lambda k:"vec3("+", ".join(f"{v*k:.3f}" for v in col)+")"
    e=bill(b['eye'])
    print(b['const'],'arc',[round(a) for a in arc],'marks',round(ne),round(ru),round(ta),'bill',R(ridge[-1][0]),'eye',e)
    return f'''{b['doc']}
use crate::beak::{{Bill, Lid, clouds, seam, sheets, slit, stubs}};
use crate::coat::smooth;
use crate::owl::{{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT}};
use crate::seabird::{{
    COVERT, Face, Hunt, Kind, Legs, MANTLE, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, THIGH, Tail,
}};
use crate::webfoot::{{Foot, Toe}};
use crate::wing::{{Arm, Manner}};
use bevy_math::{{Vec3, vec2, vec3}};
use foreplay_motion::animal::air;
{b['code']}
static ARM: Arm = Arm {{
    shoulder: vec3({sh[0]:.1f}, {sh[1]:.1f}, {sh[2]:.1f}),
    front: &[[{-.25*el:.1f}, {.13*ch*2:.1f}], [{.4*el:.1f}, {.10*ch:.1f}], [{el:.1f}, 1.0], [{wr:.1f}, {-.03*ch:.1f}], [{(wr+ti)/2:.1f}, {-.06*ch:.1f}], [{ti:.1f}, {-.04*ch:.1f}]],
    thick: &[[{-.25*el:.1f}, {.17*ch:.1f}], [{.4*el:.1f}, {.13*ch:.1f}], [{el:.1f}, {.095*ch:.1f}], [{wr:.1f}, {.055*ch:.1f}], [{ti:.1f}, {.02*ch:.1f}]],
    chord: {ch:.1f},
    elbow: {el:.1f},
    wrist: {wr:.1f},
    tips: {ti:.1f},
    size: {b['shut'][1]/400:.2f},
}};

pub static {b['const']}: Kind = Kind {{
    name: "{b['name']}",
    who: foreplay_eyes::AnimalEye::{b['who']},
    stand: Shape {{
        line: {fmt(rows)},
        marks: [{ne:.1f}, {ru:.1f}, {ta:.1f}],
        bow: {bow},
    }},
    fly: Shape {{
        line: {fmt(fl)},
        marks: [{ne*.98:.1f}, {ru*.98:.1f}, {ta*.98:.1f}],
        bow: {b.get('flybow',0.12)},
    }},
    bill: Bill {{
        ridge: {curve(ridge)},
        mouth: {curve(mouth)},
        lip: {curve(lip)},
        under: {curve(under)},
        gape: {curve(b['gape'])},
        bare: {curve([bill(p) for p in b['bare']])},
        root: {curve(b['root'])},
        wide: {curve(b['bill_wide'])},
        eye: vec2({e[1]:.1f}, {e[0]:.1f}),
        jaw: {b['jaw']},
        horn,
        cut,
        skin,
        clear: 0.06,
        wear: 0.30,
    }},
    ball: {b['ball'][0]},
    open: {b['ball'][1]},
    iris: vec3({b['iris']}),
    pupil: {b.get('pupil',0.45)},
    fleck: (vec3({b['iris']}), 0.2),
    lid: Lid {{
        ring: vec3({b['ring']}),
        bead: vec3({b.get('bead',b['ring'])}),
        beads: 50.0,
        bold: 0.12,
        fat: 0.12,
        corners: [0.22, 0.12],
        shade: 0.14,
    }},
    plumes: {curve(b['plumes'])},
    slim: {b.get('slim',0.42)},
    bare: |_, q| naked(q),
    brow: {b.get('brow',0.4)},
    throat: {b.get('throat',0.0)},
    sleek: {b.get('sleek',0.7)},
    crest: [0.72, 0.0, 0.0],
    shut: Shut {{
        bend: {b['shut'][0]:.1f},
        long: {b['shut'][1]:.1f},
        top: {"&["+", ".join(f"[{x:.2f}, {v:.2f}]" for x,v in b['shut_top'])+"]"},
        low: {"&["+", ".join(f"[{x:.2f}, {v:.2f}]" for x,v in b['shut_low'])+"]"},
        hand: {b['shut'][2]:.1f},
        arm: {b['shut'][3]:.1f},
        lance: 0.0,
        small: {b.get('small',0.9)},
        droop: {b.get('droop',0.2)},
    }},
    arm: &ARM,
    reach: &[[{-.25*el:.1f}, {.92*ch:.1f}], [{el:.1f}, {.84*ch:.1f}], [{wr:.1f}, {.72*ch:.1f}], [{(wr+ti)/2:.1f}, {.54*ch:.1f}], [{ti:.1f}, {.40*ch:.1f}]],
    hand: &[{", ".join(R(v) for v in hands)}],
    arms: ({b.get('arms',14)}, [{hands[0]*1.02:.1f}, {hands[0]*.9:.1f}]),
    fingers: {b.get('fingers',0.1)},
    tail: Tail {{ pairs: {b['tail'][2]}, long: [{b['tail'][0]:.1f}, {b['tail'][1]:.1f}], half: {b['tail'][3]:.1f}, fan: {b.get('fan',0.5)}, rest: {b.get('rest',0.2)} }},
    legs: Legs {{
        hip: vec3({ft[0]:.1f}, {w(b['hip'])[0]:.1f}, {w(b['hip'])[1]:.1f}),
        hock: vec3({ft[1]:.1f}, {w(b['hock'])[0]:.1f}, {w(b['hock'])[1]:.1f}),
        foot: vec3({ft[1]:.1f}, {w(b['sole'])[0]:.1f}, {w(b['sole'])[1]:.1f}),
        thick: {ft[2]:.1f},
        toe: {ft[3]:.1f},
        make: &Foot {{
            toes: {WEB if b['web'] else FREE},
            middle: 2,
            free: {0.10 if b['web'] else 0.0},
            cut: {0.10 if b['web'] else 0.0},
            plates: true,
            deep: 1.08,
            claw: {ft[4]:.1f},
            comb: false,
            grip: 0.10,
            plate: {darker(1)},
            grain: {darker(.8)},
            line: {darker(1.35)},
            worn: {darker(1.4)},
            web: {darker(.85)},
            vein: {darker(.7)},
            sole: {darker(.9)},
            joint: {darker(.75)},
            horn: [vec3(0.050, 0.046, 0.044), vec3(0.016, 0.015, 0.015)],
            blot: (Vec3::ZERO, 0.0),
        }},
        tucked: {ta*.97:.1f},
        boots: {b.get('boots',0.0)},
    }},
    paint,
    manner: Manner {{
        speed: {b['speed']},
        way: &air::{b['way']},
        span: {b['span']},
        tip: [{b['tip'][0]}, {b['tip'][1]}],
        busy: false,
        waves: 0.0,
        bow: 0.0,
        gaze: 0.8,
    }},
    hunt: Hunt::Snatch,
    draft: {b['draft']},
    face: Face {{
        deep: {b.get('deep',0.8)},
        hackle: {b.get('hackle',0.0)},
        sheen: {b.get('sheen',0.0)},
        ..Face::PLAIN
    }},
    flipper: None,
    fowl: None,
}};
'''
