"""bighorn.rs and llama.rs: a Sheet each, legs and head grown from the gazelle's."""
import re
src=open('crates/foreplay-fauna/src/gazelle.rs').read()
def legs(name,f):
    t=re.search(name+r": \[\[f32; 5\]; 11\] = \[\n(.*?)\n\];",src,re.S)[1]
    out=[]
    for l in t.splitlines():
        v=[float(x) for x in re.findall(r'-?[\d.]+',l)]; out.append("    ["+", ".join(f"{a:.4f}" if i==3 else f"{a:.3f}" for i,a in enumerate(f(v)))+"],")
    return f"#[rustfmt::skip]\nconst {name}: [[f32; 5]; 11] = [\n"+"\n".join(out)+"\n];\n"
def rows(which,f,keep=lambda l:True):
    t=re.search(r"const "+which+r": &\[Row\] = &\[\n(.*?)\n\];",src,re.S)[1]; out=[]
    for l in t.splitlines():
        m=re.match(r"    \((\w+\(\w+\)), \[(.*?)\], \[(.*?)\], ([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+)\),",l)
        if not m: out.append(l); continue
        if not keep(l): continue
        g=lambda s:[float(x) for x in s.split(',')]
        r=f(m[1],g(m[2]),g(m[3]),*[float(m[i]) for i in(4,5,6,7)])
        a,b,ra,rb,w,s=r; d=1 if which=='HEAD_ROWS' else 3
        q=lambda v:"["+", ".join(f"{x:.{d}f}" for x in v)+"]"
        out.append(f"    ({m[1]}, {q(a)}, {q(b)}, {ra:.{d}f}, {rb:.{d}f}, {w:.2f}, {s:.{d}f}),")
    return "\n".join(out)
def vec(v,d=3): return "["+", ".join(f"{x:.{d}f}" for x in v)+"]"
def make(c):
    X,Y,Zf,Zh,T=c['x'],c['y'],c['zf'],c['zh'],c['thick']
    F=lambda v:[v[0]*X,v[1]*Y,v[2]*Zf[0]+Zf[1],v[3]*T(v[1]),v[4]]
    H=lambda v:[v[0]*X,v[1]*Y,v[2]*Zh[0]+Zh[1],v[3]*T(v[1]),v[4]]
    limb=lambda on,a,b,ra,rb,w,s:((*((F if 'Fore' in on else H)(a+[0,0])[:3]),),(*((F if 'Fore' in on else H)(b+[0,0])[:3]),),ra*T(a[1]),rb*T(b[1]),w*c['wide'],s*1.5)
    P=lambda v,k:(F if k else H)(v+[0,0])[:3]
    hx,hy,hz,hr=c['head']
    skull=rows('HEAD_ROWS',lambda on,a,b,ra,rb,w,s:([a[0]*hx,a[1]*hz,a[2]*hy],[b[0]*hx,b[1]*hz,b[2]*hy],ra*hr,rb*hr,w,s*hr))
    fore=[P(v,1) for v in([.030,.610,.170],[.075,.446,.322],[.076,.384,.212],[.066,.205,.238],[.063,.066,.230],[.063,0,.285])]
    hind=[P(v,0) for v in([.047,.575,-.290],[.078,.405,-.205],[.063,.262,-.388],[.062,.072,-.354],[.062,0,-.300])]
    fore[0][1]=c['blade']; hind[0][1]=c['hip']
    trunk=c['trunk']
    def bounded(on,a,b,ra,rb,w,s):
        r=limb(on,a,b,ra,rb,w,s); return r
    leg=rows('TRUNK',bounded,lambda l:'Fore(' in l or 'Hind(' in l)
    leg="\n".join(l for l in leg.splitlines() if 'Fore(' in l or 'Hind(' in l)
    h=lambda v:[v[0]*hx,v[1]*hz,v[2]*hy]
    vv=lambda l:"["+", ".join(vec(v) for v in l)+"]"
    n=c['nose']; horn="vec![\n"+"".join(f"                ({vec(p,1)}, {r:.1f}),\n" for p,r in c['horn'])+"            ]" if c['horn'] else "Vec::new()"
    mz=[([3.4,-5,18.5],2),([8,-7,20.5],2.6),([12.5,-13,25],2.4),([15.5,-21,31],1.6)]
    return f'''{c['doc']}
use crate::paws::On::{{Fore, Hind, Mid, Side}};
use crate::paws::{{Row, Skull}};
use crate::plan::{{Lock, Plan, bone::*, dice}};
use crate::stock::{{Hoof, Muzzle, Sheet, gaits}};
use crate::stock_coat::{{Coat, Kind}};
use bevy_math::vec3;
use foreplay_eyes::AnimalEye;

/// Millimetres: out, ahead of the front teeth, up from their line.
#[rustfmt::skip]
const HEAD_ROWS: &[Row] = &[
{skull}
{c['more_head']}];

/// Metres: out, up, ahead.
#[rustfmt::skip]
const TRUNK: &[Row] = &[
{trunk}
    // Shoulder, arm, rump and thigh, and the tendons of the shanks.
{leg}
];

{legs('FORELEG',F)}
{legs('HINDLEG',H)}
{c['locks']}
impl Plan {{
    /// {c['say']}
    pub fn {c['fn']}(seed: u64) -> Self {{
        let skull = Skull {{
            rows: HEAD_ROWS,
            big: 0.00100,
            tip: {vec(c['tip'],1)},
            nose: {vec(n)},
            lean: {c['lean']},
        }};
        let sheet = Sheet {{
            name: "{c['name']}",
            sight: AnimalEye::{c['sight']},
            coat: Coat {{
                kind: Kind::{c['kind']},
                bull: true,
                poll: {vec([-190*hz,74*hy],1)},
                nose: {vec([0,25*hy],1)},
            }},
            spine: {vv(c['spine'])},
            rump: {vec(c['rump'])},
            tail: {vv(c['tail'])},
            fore: {vv(fore)},
            hind: {vv(hind)},
            flesh: TRUNK.to_vec(),
            lines: [FORELEG.to_vec(), HINDLEG.to_vec()],
            joints: [[3.6, 8.0]; 2],
            hooves: [Hoof {{
                half: {c['hoof'][0]:.4f},
                long: {c['hoof'][1]:.3f},
                high: {c['hoof'][2]:.3f},
                apart: {c['hoof'][3]:.3f},
                dew: {c['dew']},
            }}; 2],
            poll: {vec(h([0,-190,74]),1)},
            nose: {vec(h([0,0,25]),1)},
            ear: {"["+", ".join(vec(v,1) for v in c['ear'])+"]"},
            muzzle: Muzzle::Mirror([
{"".join(f"                ({vec(h(p),1)}, {r*c['nostril']:.1f}),{chr(10)}" for p,r in mz)}            ]),
            lips: ([{vec(h([0,-22,7]),1)}, {vec(h([0,-42,5]),1)}], [1.4, 3.0, 4.0]),
            eye: {vec(h([12,-125.5,38]),1)},
            mouth: {vec(h([0,-10,3]),1)},
            whiskers: ({vec(h([0,-16,14]),1)}, 0.025),
            horn: {horn},
            ear_cup: {c['cup']},
            eye_radius: {c['ball']},
            deep: 0.60,
            gaze: [0.90, 0.10, 0.38],
            mass: {c['mass']},
            lean: 0.35,
            ribs: {c['ribs']},
            locks: {c['hair']},
            skull,
            easy: {c['easy']},
            high: {c['high']},
            graze: {c['graze']},
            bow: {c['bow']},
            flag: {c['flag']},
            gaits: gaits({c['gait']}),
            size: {c["size"]} + 0.08 * dice(seed, 5),
        }};
        Self::cloven(seed, sheet)
    }}
}}
'''
TAIL='''fn hair(seed: u64) -> Vec<Lock> {
    let own = |k: u64| dice(seed + 11, k);
    (0..%d)
        .map(|i| {
            let (a, t) = (own(i) * std::f32::consts::TAU, own(600 + i));
            Lock {
                bone: TAIL,
                root: vec3(a.cos() * %s, %s - %s * t, %s - %s * t + a.sin() * %s),
                way: vec3(a.cos() * 0.45, -1.0, a.sin() * 0.45 - 0.10),
                long: %s + %s * own(1200 + i),
                wide: %s,
            }
        })
        .collect()
}
'''
ram=dict(size=0.89,fn='bighorn',name='bighorn ram',kind='Bighorn',sight='Deer',say='A grown ram of the Rocky Mountain bighorn.',
doc='''//! The Rocky Mountain bighorn: a grown ram, 97 cm at the shoulder.
//!
//! Trunk and legs are read off two photographs from the side (iNaturalist
//! 84541399 and 192839804), the curl of the horns off the second. Legs and
//! skull are the gazelle's, drawn out to those sizes. How wide he is, is a guess.
''',
x=1.62,y=1.42,zf=(1.35,.0),zh=(1.35,-.02),wide=1.05,thick=lambda y:1.62+.35*min(1,max(0,(y-.2)/.25)),
head=(1.62,1.50,1.42,1.62),blade=.930,hip=.880,
more_head='''    // The bossed brow that carries the horns, and a deep cheek.
    (Mid(HEAD), [0.0, -190.0, 92.0], [0.0, -262.0, 92.0], 44.0, 46.0, 1.45, 24.0),
    (Side(HEAD), [22.0, -160.0, 10.0], [34.0, -232.0, 14.0], 34.0, 42.0, 0.90, 22.0),
''',
trunk='''    (Mid(CHEST), [0.0, 0.735, 0.300], [0.0, 0.738, 0.100], 0.195, 0.210, 0.70, 0.05),
    (Mid(LOIN), [0.0, 0.738, 0.100], [0.0, 0.762, -0.120], 0.210, 0.205, 0.80, 0.04),
    (Mid(LOIN), [0.0, 0.762, -0.120], [0.0, 0.800, -0.270], 0.205, 0.180, 0.82, 0.04),
    (Mid(PELVIS), [0.0, 0.800, -0.270], [0.0, 0.812, -0.420], 0.180, 0.155, 0.86, 0.04),
    (Mid(PELVIS), [0.0, 0.812, -0.420], [0.0, 0.805, -0.485], 0.155, 0.105, 0.92, 0.04),
    // Withers, back and croup.
    (Mid(CHEST), [0.0, 0.875, 0.330], [0.0, 0.895, 0.140], 0.070, 0.065, 0.80, 0.07),
    (Mid(LOIN), [0.0, 0.895, 0.140], [0.0, 0.925, -0.170], 0.065, 0.065, 1.10, 0.07),
    (Mid(PELVIS), [0.0, 0.925, -0.170], [0.0, 0.905, -0.440], 0.070, 0.055, 1.25, 0.06),
    // Breast.
    (Mid(CHEST), [0.0, 0.735, 0.390], [0.0, 0.610, 0.310], 0.105, 0.085, 0.85, 0.06),
    // A ram's neck is as thick as his head is long.
    (Mid(CHEST), [0.0, 0.810, 0.330], [0.0, 0.880, 0.450], 0.165, 0.140, 0.66, 0.08),
    (Mid(NECK), [0.0, 0.880, 0.450], [0.0, 0.985, 0.530], 0.140, 0.115, 0.74, 0.05),
    (Mid(NAPE), [0.0, 0.985, 0.530], [0.0, 1.085, 0.595], 0.115, 0.085, 0.80, 0.04),
    // The short tail.
    (Mid(TAIL), [0.0, 0.890, -0.520], [0.0, 0.800, -0.575], 0.020, 0.012, 1.10, 0.02),''',
tip=[14,38],nose=[1.000,.900],lean=.33,
spine=[[0,.880,-.250],[0,.870,.060],[0,.880,.440],[0,1.000,.535]],rump=[0,.860,-.460],tail=[[0,.890,-.510],[0,.790,-.580]],
hoof=(.0225,.088,.050,.044),dew=[.070,.085,.008],ear=[[56,-262,92],[128,-300,128]],nostril=1.5,cup=[.110,2.0],ball=.0185,
horn=[([36,-214,78],40),([42,-218,112],50),([50,-244,158],51),([68,-296,184],48),([92,-354,168],44),([116,-398,116],39),([136,-412,48],33),([152,-392,-18],27),([168,-344,-64],21),([184,-284,-72],14),([198,-234,-38],7),([206,-206,-8],2.5)],
mass=125.0,ribs=13,hair='hair(seed)',locks=TAIL%(260,'0.012','0.860','0.070','-0.535','0.040','0.012','0.020','0.025','0.0035'),
easy=[.05,.03,0.0],high=[-.16,-.10,.16],graze=[1.35,.60,-1.20],bow=.9,flag=.4,gait='1.0, 1.0')
llama=dict(size=0.91,fn='llama',name='llama',kind='Llama',sight='Elk',say='A grown llama in a coat of a year.',
doc='''//! The llama, a camel of the Andes: 1.1 m at the shoulder under its wool.
//!
//! The outline is read off a photograph from the side (iNaturalist 420498582,
//! CC0) at that height, less the wool on it. Legs and skull are the gazelle's,
//! drawn out to those sizes, so its two padded toes are still cloven hooves.
//! How wide it is and how thick the wool lies are guesses.
''',
x=1.70,y=1.55,zf=(1.05,.03),zh=(1.05,.04),wide=1.05,thick=lambda y:1.80+.25*min(1,max(0,(y-.2)/.25)),
head=(1.62,1.45,1.52,1.55),blade=1.000,hip=.900,more_head='''    // A deep cheek.
    (Side(HEAD), [20.0, -170.0, 8.0], [30.0, -250.0, 20.0], 28.0, 38.0, 0.90, 22.0),
''',
trunk='''    (Mid(CHEST), [0.0, 0.795, 0.400], [0.0, 0.800, 0.150], 0.205, 0.225, 0.72, 0.05),
    (Mid(LOIN), [0.0, 0.800, 0.150], [0.0, 0.815, -0.100], 0.225, 0.215, 0.80, 0.04),
    (Mid(LOIN), [0.0, 0.815, -0.100], [0.0, 0.850, -0.260], 0.215, 0.185, 0.82, 0.04),
    (Mid(PELVIS), [0.0, 0.850, -0.260], [0.0, 0.850, -0.400], 0.185, 0.155, 0.88, 0.04),
    (Mid(PELVIS), [0.0, 0.850, -0.400], [0.0, 0.830, -0.480], 0.155, 0.105, 0.94, 0.04),
    // A straight back.
    (Mid(CHEST), [0.0, 0.960, 0.420], [0.0, 0.985, 0.150], 0.070, 0.065, 0.80, 0.07),
    (Mid(LOIN), [0.0, 0.985, 0.150], [0.0, 0.990, -0.160], 0.065, 0.065, 1.10, 0.07),
    (Mid(PELVIS), [0.0, 0.990, -0.160], [0.0, 0.940, -0.430], 0.070, 0.055, 1.25, 0.06),
    // Breast.
    (Mid(CHEST), [0.0, 0.800, 0.480], [0.0, 0.680, 0.400], 0.115, 0.090, 0.85, 0.06),
    // The long neck, straight up.
    (Mid(CHEST), [0.0, 0.870, 0.430], [0.0, 0.990, 0.560], 0.170, 0.120, 0.66, 0.08),
    (Mid(NECK), [0.0, 0.990, 0.560], [0.0, 1.210, 0.655], 0.115, 0.080, 0.78, 0.05),
    (Mid(NAPE), [0.0, 1.210, 0.655], [0.0, 1.440, 0.730], 0.080, 0.068, 0.84, 0.04),
    // The tail, carried a little off the rump.
    (Mid(TAIL), [0.0, 0.930, -0.520], [0.0, 0.760, -0.590], 0.026, 0.016, 1.10, 0.02),''',
tip=[14,37],nose=[1.390,1.045],lean=.12,
spine=[[0,.940,-.220],[0,.950,.090],[0,.990,.560],[0,1.210,.655]],rump=[0,.920,-.450],tail=[[0,.930,-.510],[0,.750,-.600]],
hoof=(.0215,.090,.034,.042),dew=[.070,.060,.002],ear=[[44,-276,112],[74,-312,262]],nostril=1.3,cup=[.155,1.7],ball=.0190,horn=[],
mass=130.0,ribs=12,hair='Vec::new()',locks='',
easy=[.04,.02,0.0],high=[-.06,-.04,.06],graze=[1.55,.85,-1.30],bow=.9,flag=.4,gait='1.0, 1.05')
for c,f in((ram,'bighorn'),(llama,'llama')): open(f'crates/foreplay-fauna/src/{f}.rs','w').write(make(c).replace('use crate::plan::{Lock, Plan,','use crate::plan::{Plan,') if not c['locks'] else make(c))
