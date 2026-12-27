import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); os.makedirs('target/first_pass',exist_ok=True)
from bird import make
OUT='crates/foreplay-fauna/src/'
CUT='''
fn cut(q: Vec3, h: f32, upper: bool) -> f32 {
    let edge = 0.25 * smooth(0.10, 0.0, h) + 0.03 * sheets(q);
    if upper { edge + 1.2 * slit(q, HOLE[0], HOLE[1], [1.2, 2.0]) } else { edge + 0.12 * seam(q.y + 0.6, 0.6) }
}
'''
duck=dict(const='MALLARD',thin=1,flybow=0.2,name='mallard drake',who='Mallard',px=3.3,corner=(264,303),bow=0.28,
doc='''//! The mallard drake. Bill, shank and wing are the means of twelve measured
//! ones (AVONET): 41 mm from nostril to tip, a shank of 40.6, a wing of 263,
//! 1.1 kg. Its outline is read off a photograph from the side of one that swims
//! (iNaturalist 262157562, a cross with a pintail, of which only the tail is
//! not a mallard's). Guessed are how wide it is, its eyeball, and its legs.
''',
ridge=[(222,215),(205,238),(190,258),(175,275),(155,295),(135,316),(118,332),(107,344),(104,350)],
mouth=[(272,297),(264,303),(240,318),(200,337),(160,346),(125,352),(104,351)],
below=[(272,322),(255,325),(230,336),(200,346),(165,353),(130,357),(108,354)],
bare=[(212,222),(238,216),(255,216),(262,250),(272,290),(272,300),(255,318),(232,334)],
gape=[(-3,0),(0,0),(4,0.2)],root=[(-3,5),(4,2),(10,1),(18,0)],
bill_wide=[(-3,11.5),(6,10.5),(16,10),(28,10.5),(40,11.5),(46,10),(50,4)],
eye=(330,187),jaw=11.0,ball=(6.6,4.2),iris='0.045, 0.022, 0.010',ring='0.012, 0.016, 0.012',
pairs=[((246,146),(284,338)),((265,125),(298,345)),((295,112),(318,350)),((335,107),(322,358)),((378,120),(322,372)),((412,155),(318,385)),((434,200),(308,400)),((446,250),(294,420)),((470,298),(255,470)),((500,330),(215,530)),((545,346),(180,600)),((600,350),(250,672)),((650,352),(400,704)),((705,360),(560,692)),((765,378),(690,655)),((820,405),(780,610))],
under=[1.5,2,2.5,3,3,3,3,3,3.5,5,6,7,7,7,6,5],
wide=[14,15,16,16,15.5,15,15,17,25,40,54,63,66,62,50,34],
marks=(9,13,15),tail=(92,78,9,14),plumes=[(0,3),(.15,4.5),(.4,6),(.8,9),(1.2,18),(2,26),(3,32),(4,36)],
arm=dict(shoulder=(46,-56,-60),elbow=82,wrist=172,tips=244,chord=112),hand=210,span=0.885,tip=(0.08,0.189),way='MALLARD',speed=18.0,
shut=(118,190,150,120),shut_top=[(0,1.0),(.15,.62),(.5,.42),(1,.40)],shut_low=[(0,1.35),(.2,1.55),(.6,1.50),(1,1.30)],
hip=(480,530),hock=(500,700),sole=(480,835),foot=(30,34,3.6,56,1.8),web=True,skin_leg=(.58,.19,.03),draft=0.42,fan=.4,rest=.25,sleek=1.0,sheen=0.5,slim=0.45,
code='''
const CHESTNUT: Vec3 = Vec3::new(0.125, 0.042, 0.022);
const GREY: Vec3 = Vec3::new(0.430, 0.420, 0.400);
const BROWN: Vec3 = Vec3::new(0.150, 0.112, 0.082);
const BLACK: Vec3 = Vec3::new(0.012, 0.014, 0.014);
const WHITE: Vec3 = Vec3::new(0.780, 0.770, 0.740);

fn paint(s: Spot) -> Vec3 {
    let tone = 0.90 + 0.20 * s.own;
    let odd = s.own - 0.5;
    // Fine dark waves across every grey feather.
    let waves = smooth(-0.2, 0.5, (s.u * 46.0 + 2.2 * (s.v * 5.0 + 9.0 * s.own).sin()).sin());
    let grey = GREY * (0.62 + 0.55 * waves);
    match s.kind {
        COVERT | UPPER_COVERT => BROWN.lerp(GREY, 0.45) * tone,
        TERTIAL => BROWN.lerp(GREY * 0.85, 0.55 + 0.3 * smooth(0.0, 0.8, s.v.abs())) * tone,
        ARM_QUILL => {
            // The mirror: blue between black and white bars.
            let blue = vec3(0.020, 0.040, 0.260);
            let c = blue.lerp(BLACK, smooth(0.86, 0.89, s.u)).lerp(WHITE, smooth(0.94, 0.95, s.u));
            BROWN.lerp(c, smooth(0.40, 0.46, s.u)) * tone
        }
        HAND_QUILL | QUILL => BROWN * (0.85 + 0.25 * s.u) * tone,
        LINING => WHITE * 0.85 * tone,
        TAIL => {
            let mid = smooth(3.0, 1.0, s.count as f32);
            WHITE.lerp(BROWN, 0.35 * smooth(0.5, 0.0, s.v.abs())).lerp(BLACK, 0.9 * mid) * tone
        }
        THIGH => grey * tone,
        _ => {
            let green = vec3(0.004, 0.060, 0.022).lerp(vec3(0.010, 0.020, 0.060), 0.30 * smooth(1.6, 0.4, s.r));
            let ring = smooth(0.60, 0.63, s.q + 0.02 * odd);
            let breast = smooth(0.72, 0.76, s.q + 0.03 * odd);
            let c = green.lerp(WHITE, ring).lerp(CHESTNUT * (0.85 + 0.4 * smooth(0.7, 1.0, s.u)), breast);
            // Behind the breast grey flanks and a brown back, then black.
            let flank = smooth(1.10, 1.20, s.q + 0.08 * odd + 0.10 * (1.6 - s.r));
            let body = grey.lerp(BROWN * (0.7 + 0.3 * waves), 0.8 * smooth(1.05, 0.55, s.r + 0.2 * odd));
            let c = c.lerp(body, flank);
            let tail = smooth(1.90, 2.05, s.q + 0.08 * odd);
            c.lerp(BLACK, tail) * tone
        }
    }
}

const HOLE: [[f32; 2]; 2] = [[33.0, 11.0], [27.0, 11.5]];

fn naked(_: Vec3) -> f32 {
    -1.0
}

/// Olive yellow with a black nail at its end.
fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let cloud = clouds(vec2(q.z, q.y) * 0.2);
    let c = vec3(0.560, 0.430, 0.075) * (1.0 + 0.10 * cloud + 0.05 * sheets(q));
    let c = c.lerp(vec3(0.260, 0.250, 0.060), 0.45 * smooth(0.45, 1.0, h));
    let c = c.lerp(vec3(0.030, 0.028, 0.022), smooth(42.5, 44.5, q.z) * smooth(4.5, 3.0, q.x.abs()));
    if upper { c * (1.0 - 0.93 * slit(q, HOLE[0], HOLE[1], [1.4, 2.4])) } else { c * 0.85 }
}
'''+CUT+'''
fn skin(q: Vec3) -> (Vec3, f32) {
    let grain = stubs(vec2(q.z, q.y) + 0.3 * q.x, 0.6);
    (vec3(0.020, 0.026, 0.022), 0.08 * grain)
}
''')
goose=dict(const='GREYLAG',name='greylag goose',who='Goose',px=0.70,corner=(338,334),bow=0.10,
doc='''//! The greylag goose, the wild one all farm geese come from. Bill, shank and
//! wing are the means of nine measured ones (AVONET): 61 mm of bill, a shank of
//! 76, a wing of 436, 3.3 kg. The outline is read off a photograph from the side
//! (iNaturalist 151742738). Guessed are how wide it is and its eyeball.
''',
ridge=[(340,300),(330,307),(322,312),(313,318),(305,324),(299,328),(296,331)],
mouth=[(342,334),(338,334),(328,333.5),(316,333),(305,332),(296,331.5)],
below=[(344,346),(338,344),(328,341),(316,337.5),(305,334),(297,332.4)],
bare=[(334,303),(339,306),(337,316),(338,326),(341,334),(339,338),(330,341)],
gape=[(-3,0),(0,0),(5,0.2)],root=[(-3,5),(4,2),(10,1),(18,0)],
bill_wide=[(-6,17),(6,14.5),(20,12.5),(40,10.5),(52,9),(58,5),(61,2)],
eye=(356,306),jaw=14.0,ball=(9.0,5.6),iris='0.060, 0.028, 0.012',ring='0.520, 0.170, 0.045',
pairs=[((355,287),(356,349)),((368,284),(365,351)),((384,284),(374,354)),((402,289),(379,360)),((420,302),(383,370)),((432,325),(387,382)),((441,355),(391,398)),((446,390),(395,415)),((447,430),(395,438)),((443,468),(388,470)),((444,498),(373,505)),((460,511),(359,550)),((490,512),(356,605)),((530,514),(385,665)),((575,532),(440,712)),((620,556),(500,742)),((665,582),(575,750)),((705,608),(635,737)),((740,632),(690,712)),((765,648),(740,700))],
under=[3,4,5,5,6,6,7,7,7,8,8,9,10,11,12,12,11,9,7,5],
wide=[22,25,27,27,26,24,23,24,26,32,42,60,86,104,110,104,88,64,42,30],
marks=(11,17,19),tail=(140,125,9,21),tail_slope=-.25,plumes=[(0,4.5),(.15,8),(.4,14),(.8,22),(1.2,38),(2,54),(3,64),(4,70)],
arm=dict(shoulder=(74,-270,-270),elbow=170,wrist=350,tips=480,chord=205),hand=350,span=1.65,tip=(0.08,0.16),way='GREYLAG',speed=17.0,
shut=(395,420,330,265),shut_top=[(0,1.0),(.15,.66),(.5,.40),(1,.40)],shut_low=[(0,1.45),(.2,1.75),(.6,1.70),(1,1.35)],arms=18,
hip=(540,640),hock=(545,760),sole=(530,812),foot=(52,56,6.0,88,2.6),web=True,skin_leg=(.62,.26,.17),draft=0.40,fan=.4,rest=.25,sleek=.7,hackle=0.55,slim=0.46,small=1.0,
code='''
const GREY: Vec3 = Vec3::new(0.205, 0.168, 0.135);
const DARK: Vec3 = Vec3::new(0.088, 0.070, 0.056);
const PALE: Vec3 = Vec3::new(0.520, 0.470, 0.400);
const WHITE: Vec3 = Vec3::new(0.760, 0.750, 0.720);

fn paint(s: Spot) -> Vec3 {
    let tone = 0.90 + 0.20 * s.own;
    let odd = s.own - 0.5;
    let hem = smooth(0.80, 0.93, s.u + 0.10 * s.v * s.v + 0.03 * odd);
    match s.kind {
        COVERT | TERTIAL => DARK.lerp(GREY, 0.45).lerp(PALE, 0.85 * hem) * tone,
        UPPER_COVERT => vec3(0.330, 0.330, 0.330).lerp(PALE, 0.4 * hem) * tone,
        HAND_QUILL | QUILL | ARM_QUILL => {
            let shaft = smooth(0.05, 0.02, s.v.abs());
            DARK.lerp(vec3(0.30, 0.30, 0.30), 0.45 * smooth(0.6, 0.1, s.u)).lerp(WHITE, 0.8 * shaft) * tone
        }
        LINING => vec3(0.36, 0.355, 0.35) * tone,
        TAIL => DARK.lerp(GREY, 0.4).lerp(WHITE, smooth(0.70, 0.84, s.u + 0.30 * s.v.abs())) * tone,
        THIGH => WHITE * tone,
        kind => {
            let head = GREY * 0.80;
            let neck = smooth(0.35, 0.95, s.q);
            let breast = GREY.lerp(PALE, 0.28 + 0.35 * hem);
            let back = DARK.lerp(GREY, 0.4).lerp(PALE, 0.85 * hem);
            // Pale bars over the dark flanks.
            let flank = DARK.lerp(PALE, 0.80 * smooth(0.74, 0.86, s.u));
            let c = head.lerp(breast, neck);
            let c = c.lerp(flank, smooth(1.15, 1.35, s.q + 0.1 * odd) * smooth(1.25, 1.55, s.r) * smooth(2.6, 2.2, s.r + 0.3 * odd));
            let c = if kind == MANTLE { c.lerp(back, smooth(0.95, 1.1, s.q)) } else { c };
            let rear = smooth(1.62, 1.78, s.q + 0.10 * odd + 0.10 * (s.r - 2.0)) * smooth(1.0, 1.4, s.r);
            c.lerp(WHITE, rear.max(smooth(2.1, 2.3, s.q))) * tone
        }
    }
}

const HOLE: [[f32; 2]; 2] = [[34.0, 9.0], [25.0, 10.0]];

fn naked(_: Vec3) -> f32 {
    -1.0
}

/// Orange pink, with a pale nail.
fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let cloud = clouds(vec2(q.z, q.y) * 0.15);
    let c = vec3(0.640, 0.225, 0.080) * (1.0 + 0.10 * cloud + 0.05 * sheets(q));
    let c = c.lerp(vec3(0.640, 0.330, 0.250), 0.6 * smooth(30.0, 46.0, q.z) + 0.2 * h);
    let c = c.lerp(vec3(0.680, 0.600, 0.500), smooth(50.0, 53.0, q.z));
    if upper { c * (1.0 - 0.90 * slit(q, HOLE[0], HOLE[1], [1.8, 2.8])) } else { c * 0.9 }
}
'''+CUT+'''
fn skin(q: Vec3) -> (Vec3, f32) {
    let grain = stubs(vec2(q.z, q.y) + 0.3 * q.x, 0.8);
    (vec3(0.520, 0.180, 0.060), 0.10 * grain)
}
''')
turkey=dict(const='GOBBLER',name='wild turkey',who='Turkey',px=0.87,corner=(244,91),bow=0.05,
doc='''//! The wild turkey, a tom. Its outline is read off one photograph from the side
//! of a walking one (iNaturalist 38556986), scaled by a shank of 163 mm; bill,
//! wing and tail are those of five measured ones of both sexes (AVONET), made
//! larger by as much. Guessed are how wide it is and its eyeball. The snood and
//! the beard are still missing.
''',
ridge=[(243,79),(236,79.5),(230,80.5),(223,82.5),(217,86),(212,90),(209,94)],
mouth=[(248,91),(244,91),(236,90.5),(228,90),(220,90),(213,91.5),(209,94.2)],
below=[(250,101),(244,99),(236,97),(228,95.5),(220,94),(213,94)],
bare=[(233,79),(231,83),(236,87),(244,91),(247,91.5),(244,93),(238,97)],
gape=[(-4,0),(0,0),(5,0.2)],root=[(-4,4),(3,1),(8,0.5),(14,0)],
bill_wide=[(-5,13),(6,10),(16,8),(26,5.5),(34,3),(40,.8)],
eye=(265,70),jaw=12.0,ball=(8.6,5.4),iris='0.050, 0.024, 0.012',ring='0.180, 0.170, 0.260',
pairs=[((256,55),(257,103)),((268,52),(262,105)),((282,55),(264,107)),((295,63),(264,109)),((305,78),(262,113)),((308,95),(258,119)),((303,112),(250,127)),((291,127),(240,137)),((278,142),(229,149)),((268,158),(220,163)),((265,175),(214,182)),((275,192),(212,205)),((300,205),(217,232)),((340,217),(232,268)),((390,229),(255,318)),((440,242),(292,385)),((490,255),(345,440)),((540,274),(420,456)),((585,297),(505,440)),((625,319),(570,432)),((660,343),(625,440)),((690,367),(660,452))],
under=[.5,.5,.5,.5,.5,.5,1,1.5,2,3,5,7,9,11,13,14,14,14,13,12,10,8],
wide=[16,17.5,17.5,17,16,15,15,16,17,19,24,34,50,72,96,116,122,116,98,76,56,42],
marks=(12,19,21),tail=(390,330,9,36),tail_slope=-.62,plumes=[(0,3),(.3,4),(.6,14),(.8,24),(1.2,46),(2,72),(3,90),(4,95)],
arm=dict(shoulder=(82,-190,-190),elbow=95,wrist=190,tips=300,chord=235),hand=390,span=1.36,tip=(0.074,0.193),way='GOBBLER',speed=16.0,
shut=(250,430,300,290),shut_top=[(0,1.0),(.15,.70),(.5,.42),(1,.45)],shut_low=[(0,1.50),(.2,1.80),(.6,1.75),(1,1.40)],arms=18,fingers=.5,
hip=(440,380),hock=(480,515),sole=(462,656),foot=(50,58,8.0,88,3.2),web=False,skin_leg=(.44,.20,.18),draft=0.0,fan=.5,rest=.3,sleek=.5,sheen=.45,slim=0.50,small=1.15,
code='''
const BRONZE: Vec3 = Vec3::new(0.110, 0.058, 0.022);
const BLACK: Vec3 = Vec3::new(0.012, 0.011, 0.011);
const COPPER: Vec3 = Vec3::new(0.300, 0.085, 0.022);
const BUFF: Vec3 = Vec3::new(0.480, 0.300, 0.160);
const WHITE: Vec3 = Vec3::new(0.640, 0.610, 0.560);

fn paint(s: Spot) -> Vec3 {
    let tone = 0.88 + 0.24 * s.own;
    let odd = s.own - 0.5;
    let hem = smooth(0.86, 0.90, s.u + 0.10 * s.v * s.v);
    let glow = smooth(0.40, 0.80, s.u);
    match s.kind {
        COVERT | UPPER_COVERT => BLACK.lerp(BRONZE.lerp(COPPER, 0.5 * s.own), glow).lerp(BLACK, hem) * tone,
        HAND_QUILL | QUILL | ARM_QUILL => {
            // White bars right across black quills.
            let bar = smooth(-0.1, 0.2, (s.u * 62.0 + 1.2 * s.v.abs()).sin());
            BLACK.lerp(vec3(0.05, 0.04, 0.033), 0.5).lerp(WHITE, 0.88 * bar * smooth(0.98, 0.85, s.u)) * tone
        }
        TERTIAL => BRONZE.lerp(BLACK, 0.45 + 0.4 * hem) * tone,
        LINING => vec3(0.090, 0.075, 0.062) * tone,
        TAIL => {
            let fine = smooth(-0.2, 0.4, (s.u * 120.0 + 3.0 * (s.v * 6.0).sin()).sin());
            let c = vec3(0.155, 0.065, 0.028) * (0.55 + 0.6 * fine);
            c.lerp(BLACK, smooth(0.80, 0.83, s.u)).lerp(BUFF, smooth(0.92, 0.94, s.u)) * tone
        }
        THIGH => vec3(0.045, 0.034, 0.026) * tone,
        _ => {
            // Metal: green gold on the neck, copper on the flanks, and a
            // black velvet edge to every feather.
            let green = vec3(0.105, 0.115, 0.042);
            let c = green.lerp(BRONZE, smooth(0.9, 1.3, s.q)).lerp(COPPER, 0.75 * smooth(1.05, 1.35, s.q) * smooth(1.2, 1.7, s.r + 0.4 * odd));
            let c = BLACK.lerp(c, glow).lerp(BLACK, hem);
            // The long ones over the tail are chestnut.
            let rump = smooth(1.95, 2.15, s.q + 0.1 * odd);
            c.lerp(COPPER * 0.8, rump * (1.0 - hem)) * tone
        }
    }
}

const HOLE: [[f32; 2]; 2] = [[17.0, 5.0], [10.0, 5.0]];

/// Head and neck are naked down to where the breast begins.
fn naked(q: Vec3) -> f32 {
    let down = vec2(q.z, q.y);
    // Down its front the skin reaches farther than down the nape.
    smooth(-104.0, -92.0, down.y - 0.35 * (down.x + 10.0)) - 0.5
}

fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let cloud = clouds(vec2(q.z, q.y) * 0.2);
    let c = vec3(0.420, 0.330, 0.230) * (1.0 + 0.12 * cloud + 0.06 * sheets(q));
    let c = c.lerp(vec3(0.130, 0.095, 0.080), 0.7 * smooth(18.0, 4.0, q.z) + 0.2 * h);
    if upper { c * (1.0 - 0.90 * slit(q, HOLE[0], HOLE[1], [1.4, 2.0])) } else { c * 0.9 }
}
'''+CUT+'''
/// White on the crown, blue round the eye, and red warts down the neck.
fn skin(q: Vec3) -> (Vec3, f32) {
    let side = vec2(q.z, q.y);
    let low = smooth(-14.0, -40.0, q.y);
    let warts = stubs(side * 0.55 + 0.3 * q.x, 1.3 + 1.6 * low);
    let cloud = clouds(side * 0.12);
    let red = vec3(0.460, 0.028, 0.040) * (1.0 + 0.25 * cloud);
    let blue = vec3(0.200, 0.235, 0.430);
    let c = blue.lerp(vec3(0.560, 0.540, 0.540), smooth(26.0, 36.0, q.y + 4.0 * cloud));
    let c = c.lerp(red, smooth(6.0, -14.0, q.y + 6.0 * cloud));
    let c = c.lerp(vec3(0.480, 0.300, 0.330), 0.35 * low * warts);
    (c * (0.78 + 0.34 * warts), (0.25 + 1.1 * low) * warts + 0.10 * cloud)
}
''')
for f,b in(('duck',duck),('goose',goose),('turkey',turkey)): open(OUT+f+'.rs','w').write(make(b))
import json,subprocess,re
def tryit(a):
    f,rows,under,into,fold=a; p=f'target/first_pass/try-{f}-{into}-{fold}.rs'; shutil.copy(OUT+f+'.rs',p)
    o=subprocess.run(['python3','crates/foreplay-fauna/tools/bird_head_fit.py',p,f'target/first_pass/{f}.json','--rows',str(rows),'--under',str(under),'--into',str(into),'--fold',str(fold),'--write'],capture_output=True,text=True,cwd=None).stdout.replace('np.float64','')
    q=[float(x) for x in re.findall(r'-?[\d.]+',re.search(r'after (.*?)\(must',o)[1])]
    m=float(re.search(r'move `marks` by (\S+)',o)[1]); return (q[0]+q[1]+40*max(0,.3-min(q[2:4])),p,q,m,into,fold)
def fit(f,b,rows,under,pool):
    j=dict(corner=b['corner'],scale=b['px'],top=[p[0] for p in b['pairs'][:rows+1]],bottom=[p[1] for p in b['pairs'][:rows+1]])
    json.dump(j,open(f'target/first_pass/{f}.json','w'))
    best=min(pool.map(tryit,[(f,rows,under,n,w) for n in(9,10,11,12) for w in(30,)])); print(f,best)
    t=open(best[1]).read(); m=best[3]
    t=re.sub(r'(line: &\[\n(?:            \[.*\n)+        \],\n        marks: )\[([\d., ]+)\]',lambda q:q[1]+'['+', '.join(f'{float(v)+m*(1 if i else .5):.1f}' for i,v in enumerate(q[2].split(',')))+']',t,count=1)
    open(OUT+f+'.rs','w').write(t); fly(OUT+f+'.rs')
if len(sys.argv)>1:
    import shutil; from multiprocessing import Pool; from fly import fly
    with Pool(4) as pool:
        for a in(('duck',duck,15,3),('goose',goose,15,5),('turkey',turkey,13,.5)): fit(*a,pool)
