//! The wild turkey, a tom. Its outline is read off one photograph from the side
//! of a walking one (iNaturalist 38556986), scaled by a shank of 163 mm; bill,
//! wing and tail are those of five measured ones of both sexes (AVONET), made
//! larger by as much. Widths are estimates. Dewlap after a portrait
//! (iNaturalist, in the guide's list), scaled by the bill.
//!
//! Mcvoorhis, Male-Wild-Turkey-Head-Profile-20200322.jpg (Wikimedia Commons,
//! CC BY-SA 4.0): eye to bill tip 1143 px, wet opening about 206 by 182 px.
//! At the existing bill scale that gives 12.6 by 11.2 mm when wide. That side
//! view guides the skull, throat, ear, bare neck and overlapping breast
//! feathers. The species has a distensible snood (Buchholz 1995,
//! doi:10.1016/0003-3472(95)80095-6). Use a contracted profile as on a second
//! side photograph with 229 px from eye to bill tip and about 50 px of
//! projection over the bill. Its narrower resting aperture is about 41 by
//! 29 px, hence 12.5 by 8.9 mm. See also Celley / USFWS, Wild Turkey photos
//! 48407123846 and 48407273167. Thickness and sparse filaments estimated.
//! The spherical globe uses half the 19.5 mm axial length of a domestic
//! turkey as a proxy (Ritland, in doi:10.1242/jeb.243129, table 1).
//! Flight curvature, skin relief, lid depth, colours and feather lift are estimates.
//! The shorter paths move the marks by 9 mm standing and 49 mm in flight
//! so the rump, folded wing and tucked feet keep their places on the old trunk.

use crate::beak::{Bill, Lid, clouds, pebbles, seam, sheets, slit, stubs};
use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{
    COVERT, Face, Hair, Hunt, Kind, Legs, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, THIGH, Tail,
};
use crate::fowl::{BRISTLE, Cut, Fan, Flap};
use crate::webfoot::{Foot, Toe};
use crate::wing::{Arm, Clay, Held, Manner};
use crate::plumage::{Feather3, Loft};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_motion::animal::air;

const BRONZE: Vec3 = Vec3::new(0.072, 0.043, 0.022);
const BLACK: Vec3 = Vec3::new(0.012, 0.011, 0.011);
const COPPER: Vec3 = Vec3::new(0.092, 0.034, 0.014);
const BUFF: Vec3 = Vec3::new(0.480, 0.300, 0.160);
const WHITE: Vec3 = Vec3::new(0.640, 0.610, 0.560);

fn paint(s: Spot) -> Vec3 {
    let tone = 0.88 + 0.24 * s.own;
    let odd = s.own - 0.5;
    // As on the eagle, vary wear and shaft separately from the vane.
    let across = s.v.abs();
    let hem = smooth(0.86, 0.94, s.u + 0.095 * s.v * s.v + 0.045 * odd);
    let shaft = smooth(0.052, 0.009, across);
    let glow = smooth(0.40, 0.80, s.u);
    match s.kind {
        BRISTLE => vec3(0.010, 0.009, 0.009) * tone,
        COVERT | UPPER_COVERT => BLACK.lerp(BRONZE.lerp(COPPER, 0.35 * s.own), glow).lerp(BLACK, hem) * tone,
        HAND_QUILL | QUILL | ARM_QUILL => {
            // White bars right across black quills.
            let bar = smooth(-0.1, 0.2, (s.u * 62.0 + 1.2 * s.v.abs()).sin());
            BLACK.lerp(vec3(0.05, 0.04, 0.033), 0.5).lerp(WHITE, 0.88 * bar * smooth(0.98, 0.85, s.u)) * tone
        }
        TERTIAL => {
            // Barred, but only faintly on the brown half that shows.
            let bar = smooth(0.0, 0.3, (s.u * 85.0 + 1.6 * s.v.abs()).sin());
            BRONZE.lerp(BLACK, 0.45 + 0.4 * hem).lerp(WHITE * 0.42, 0.55 * bar * smooth(0.25, 0.5, s.u)) * tone
        }
        LINING => vec3(0.090, 0.075, 0.062) * tone,
        TAIL => {
            let fine = smooth(-0.2, 0.4, (s.u * 120.0 + 3.0 * (s.v * 6.0).sin()).sin());
            let c = vec3(0.155, 0.065, 0.028) * (0.55 + 0.6 * fine);
            c.lerp(BLACK, smooth(0.80, 0.83, s.u)).lerp(BUFF, smooth(0.92, 0.94, s.u)) * tone
        }
        THIGH => vec3(0.045, 0.034, 0.026) * tone,
        _ => {
            // Broad neck coverts overlap in dark-edged tiers. Bronze
            // shoulders catch warmer light than the blue-black bib.
            let chest = smooth(0.37, 0.86, s.q + 0.12 * odd);
            let side = smooth(0.44, 1.6, s.r);
            let slate = vec3(0.014, 0.017, 0.024);
            let bronze = vec3(0.110, 0.080, 0.050);
            let copper = vec3(0.153, 0.062, 0.032);
            // Colour sweeps out from the shaft along groups of barbs. Keep
            // the fine grooves in Feather3::look, where the pixel footprint
            // filters their ridges and comb, and keep these bands at game LOD.
            let along = s.u - 0.36 * across * (0.72 + 0.42 * across);
            let flush = smooth(0.38, 0.80, s.own + 0.21 * (6.0 * along + s.v).sin());
            let band = smooth(0.44, 0.75, s.u + 0.10 * across + 0.12 * odd);
            let warm = bronze.lerp(copper, flush * side);
            let shoulder = smooth(1.06, 1.44, s.q) * smooth(2.05, 0.90, s.r);
            let c = slate.lerp(warm, (1.0 - 0.75 * shoulder) * chest * (0.60 + 0.40 * side) * (0.30 + 0.70 * band));
            let edge = smooth(0.91, 0.977, s.u + 0.079 * across * across + 0.032 * odd);
            let rim = 0.48 * smooth(0.76, 1.0, across);
            let c = c.lerp(BLACK * 0.70, edge.max(rim));
            let c = c * (1.0 + 0.28 * shaft * smooth(0.98, 0.55, s.u));
            // The long ones over the tail are chestnut.
            let rump = smooth(1.95, 2.15, s.q + 0.1 * odd);
            c.lerp(vec3(0.130, 0.055, 0.026), rump * (1.0 - hem)) * tone
        }
    }
}

/// How the feathers shine: green gold on neck and breast, copper on the
/// flanks, green bronze on the wing. Barbule iridescence after Eliason
/// et al. (PMID 23902909). Hues and strengths are visual estimates.
/// Keep the vane matte between glints on the tilted ridges.
fn film(s: Spot) -> Vec2 {
    let on = (0.64 + 0.54 * s.own) * smooth(0.35, 0.60, s.u) * smooth(0.92, 0.84, s.u + 0.10 * s.v * s.v);
    match s.kind {
        COVERT | UPPER_COVERT => vec2(585.0 - 40.0 * s.own, 0.019 * on),
        BRISTLE | THIGH | HAND_QUILL | QUILL | ARM_QUILL | TERTIAL | LINING | TAIL => Vec2::ZERO,
        _ => {
            let low = smooth(1.05, 1.4, s.q) * smooth(1.2, 1.7, s.r);
            let bib = smooth(0.95, 0.60, s.q);
            vec2(627.0 + 21.0 * low - 139.0 * bib + 52.0 * (s.own - 0.5),
                (0.014 - 0.006 * bib) * on * smooth(2.1, 1.9, s.q))
        }
    }
}

// Fine sparse filaments on the crown, nape, ear and base of the snood.
fn hair(q: Vec3) -> Hair {
    let ear = smooth(6.3, 3.2, vec2(q.z + 51.0, q.y - 18.0).length());
    let root = smooth(-9.0, -1.0, q.z) * smooth(24.0, 31.0, q.y);
    let crown = smooth(27.0, 36.0, q.y);
    let nape = smooth(-63.0, -80.0, q.z);
    Hair {
        many: 0.52 * ear + 0.35 * root + 0.050 * crown + 0.064 * nape,
        long: 3.2 + 21.0 * root + 2.5 * crown,
        way: vec2(-0.8 + 1.8 * root, 0.35 - 0.52 * root).normalize(),
        stand: 0.40 - 0.21 * ear,
        colour: vec3(0.025, 0.012, 0.018).lerp(vec3(0.24, 0.18, 0.125), ear),
    }
}

fn snood(q: Vec3) -> Vec3 {
    let patch = vec2(q.z + 0.3 * q.x, q.y);
    let bend = clouds(patch * 0.28);
    let fold = 0.5 + 0.5 * (q.z * 3.0 - q.y * 0.8 + 1.45 * bend).sin();
    let grain = pebbles(patch + 0.4 * bend, 1.4);
    let blush = smooth(-5.0, 9.0, q.z + 2.7 * bend);
    let colour = vec3(0.060, 0.120, 0.265).lerp(vec3(0.52, 0.25, 0.27), blush);
    colour * (0.36 + 0.30 * fold + 0.38 * grain + 0.13 * bend)
}

fn dewlap(q: Vec3) -> Vec3 {
    let patch = vec2(q.z, q.y);
    let shade = clouds(patch * 0.19);
    let grain = pebbles(patch * vec2(0.64, 1.0) + shade, 2.1);
    let thin = smooth(-27.0, -7.0, q.y + 2.2 * shade);
    let red = vec3(0.39, 0.10, 0.13).lerp(vec3(0.19, 0.042, 0.070), thin);
    red * (0.68 + 0.27 * shade + 0.34 * grain + 0.12 * (q.y + shade).sin())
}

const FLAPS: &[Flap] = &[
    Flap {
        // A wide root buried in the forehead, narrowing towards the tip.
        rim: &[
            [-13.0, 33.0], [-4.4, 30.9], [-1.9, 31.5], [1.6, 32.6],
            [3.9, 33.2], [7.2, 32.2], [11.0, 30.5], [13.7, 28.6],
            [15.4, 26.1], [13.7, 22.7], [9.8, 21.0], [6.8, 20.5],
            [2.8, 20.0], [-1.2, 19.0], [-4.6, 17.0], [-12.0, 14.0],
        ],
        out: &[[0.0, 0.0], [32.0, 0.6]],
        pair: false,
        thick: &[[0.0, 0.75], [1.5, 2.0], [3.0, 3.0], [6.0, 5.0]],
        grain: [1.35, 0.30],
        fold: [0.54, 1.55],
        paint: snood,
    },
    Flap {
        rim: &[
            [-24.0, 3.0], [-14.0, 0.0], [-8.5, -2.0], [-9.0, -8.0], [-12.0, -17.0], [-17.0, -23.0], [-22.0, -26.0],
            [-30.0, -29.0], [-40.0, -24.0], [-42.0, -9.0],
        ],
        out: &[[-40.0, 0.0], [10.0, 0.0]],
        pair: false,
        thick: &[[0.0, 1.0], [4.0, 1.8], [10.0, 2.6]],
        grain: [1.4, 0.25],
        fold: [0.40, 3.4],
        paint: dewlap,
    },
];

/// Bristles that hang from the breast. How many there are is guessed.
const BEARD: &[Fan] = &[
    Fan {
        from: &[[-36.0, -240.0, 1.0], [-18.0, -256.0, 1.0], [-13.0, -288.0, 1.0], [-16.0, -326.0, 1.0], [-21.0, -364.0, 1.0], [-26.0, -396.0, 1.0]],
        to: &[[-44.0, -250.0, 7.0], [-26.0, -266.0, 7.5], [-20.0, -294.0, 7.0], [-20.0, -322.0, 6.5], [-24.0, -350.0, 6.0], [-28.0, -374.0, 6.0]],
        many: 16,
        half: [1.7, 1.4],
        kind: BRISTLE,
        tip: 0.3,
        lean: [0.2, 0.6],
        open: 0.0,
    },
];

const HOLE: [[f32; 2]; 2] = [[18.2, 13.0], [10.5, 17.0]];

/// Head and neck are naked down to where the breast begins.
fn naked(q: Vec3) -> f32 {
    let down = vec2(q.z, q.y);
    // Down its front the skin reaches farther than down the nape.
    // The second profile puts the nape boundary near z=-65, y=-20,
    // dipping past the throat to about z=-34, y=-49 in bill coordinates.
    let edge = down.y + 20.0 + 35.0 * smooth(-61.0, -30.0, down.x)
        + 1.3 * (0.48 * q.x.abs() + 0.15 * q.z).sin();
    smooth(-3.0, 3.0, edge) - 0.5
}

// The soft, mottled base wraps around the nostril before it gives way
// to the smooth ivory tip. The aperture itself stays recessed.
fn base_skin(q: Vec3) -> (f32, f32) {
    let side = vec2(q.z, q.y);
    let bend = clouds(side * 0.25);
    let grain = 0.58 * pebbles(side + 0.6 * bend, 1.2)
        + 0.42 * smooth(-0.6, 0.6, clouds(side * 0.74));
    let cover = smooth(29.5, 13.0, q.z + 1.4 * bend) * smooth(7.5, 12.5, q.y);
    (cover, grain)
}

fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let cloud = clouds(vec2(q.z, q.y) * 0.2);
    let striae = (q.y * 8.5 + 0.65 * q.z + 1.6 * cloud).sin();
    let ivory = smooth(23.0, 36.0, q.z + 0.6 * cloud);
    let warm = vec3(0.49, 0.24, 0.115).lerp(vec3(0.68, 0.59, 0.40), ivory);
    let c = warm * (1.0 + 0.09 * cloud + 0.06 * sheets(q) + 0.04 * striae);
    let c = c.lerp(vec3(0.117, 0.061, 0.071), 0.92 * smooth(30.0, 11.0, q.z) + 0.065 * h);
    let c = c * (1.0 - 0.79 * smooth(0.14, 0.0, h));
    if !upper {
        return c * 0.9;
    }
    let (cover, grain) = base_skin(q);
    let blush = smooth(7.0, 22.0, q.z + 4.1 * cloud);
    let cere = vec3(0.055, 0.108, 0.159).lerp(vec3(0.34, 0.15, 0.13), blush)
        * (0.77 + 0.35 * grain + 0.24 * cloud);
    let edge = slit(q, HOLE[0], HOLE[1], [2.4, 3.0]);
    let flesh = c.lerp(cere, cover).lerp(vec3(0.45, 0.245, 0.16), 0.76 * edge);
    flesh.lerp(vec3(0.045, 0.004, 0.004), slit(q, HOLE[0], HOLE[1], [1.0, 1.5]))
}

fn cut(q: Vec3, h: f32, upper: bool) -> f32 {
    let edge = 0.25 * smooth(0.10, 0.0, h) + 0.03 * sheets(q);
    if !upper {
        return edge + 0.12 * seam(q.y + 0.6, 0.6);
    }
    let (cover, grain) = base_skin(q);
    let lip = slit(q, HOLE[0], HOLE[1], [2.2, 2.9]);
    let pit = slit(q, HOLE[0], HOLE[1], [0.9, 1.45]);
    edge + 0.81 * pit - 0.24 * lip - 0.12 * cover * grain * (1.0 - lip)
}

/// Both resting shapes are fully feathered by here, including the throat.
pub(crate) const FACE_END: f32 = 0.86;

const EYE: Vec2 = vec2(22.9, -25.3);

/// The rim darkens into a crease above the eye, and the ear is tucked
/// behind it. Its bare cheek is blue down to the jaw.
fn skin(q: Vec3) -> (Vec3, f32) {
    let side = vec2(q.z, q.y);
    let cloud = clouds(side * 0.11 + q.x.abs() * 0.035);
    let bend = clouds(side * 0.20 + q.x.abs() * 0.15);
    let pores = stubs(side + 0.7 * bend, 1.9);
    let grains = pebbles(side + 0.5 * bend + 0.8 * cloud, 1.35);
    let d = vec2(q.z - EYE.y, q.y - EYE.x);
    let tilted = d.y + 0.113 * d.x;
    let margin = vec2(d.x, 1.36 * tilted).length() + 0.024 * d.x.abs() * tilted.abs();
    let rim = smooth(10.0, 6.4, margin + 0.7 * bend);
    let brow = seam(d.y - 8.8 + 0.021 * d.x * d.x + 0.2 * bend, 1.35) * smooth(17.0, 9.0, d.x.abs());
    let ear = vec2((q.z + 51.0) / 5.2, (q.y - 18.0) / 5.8).length();
    let hollow = smooth(1.0, 0.45, ear + 0.08 * bend);
    let lip = seam(ear - 1.05, 0.35);
    // Behind the brow the pale, pebbled crown dips towards the ear.
    // Include the transverse coordinate so the grains wrap over the top.
    let rear = smooth(-21.0, -48.0, q.z);
    let cap = q.y + 6.5 * rear + 2.7 * cloud + 0.55 * bend;
    let crown = smooth(29.5, 37.5, cap) * smooth(-64.0, -49.0, q.z);
    let patch = vec2(q.z, q.x + q.y * q.x * 0.018) + vec2(cloud, bend);
    let knots = 0.68 * pebbles(patch, 6.4) + 0.32 * pebbles(patch + 3.0, 2.8);
    // Cool naked skin comes through pink, irregularly vascular patches.
    let blue = vec3(0.046, 0.105, 0.18).lerp(vec3(0.15, 0.24, 0.30), smooth(-0.35, 0.5, cloud));
    let orbital = margin + 1.6 * bend;
    let halo = seam(orbital - 11.3, 4.0).max(seam(orbital - 16.3, 2.8) * rear);
    let flush = smooth(-0.24, 0.49, bend + 0.62 * cloud);
    let blue = blue.lerp(vec3(0.35, 0.092, 0.104), 0.85 * halo.max(0.53 * flush));
    let bare = blue.lerp(vec3(0.145, 0.19, 0.20).lerp(vec3(0.37, 0.086, 0.10), flush) * (0.62 + 0.53 * knots), 0.86 * crown);
    let cheek = bare * (0.90 + 0.26 * cloud - 0.60 * pores + 0.23 * grains);
    let cheek = cheek.lerp(vec3(0.095, 0.041, 0.052), 0.53 * rim.max(brow));

    // The lateral folds run diagonally towards the back. Rounded caruncles
    // enlarge towards the base of the throat, with pale tips on the front.
    let low = smooth(4.0, -9.0, q.y + 0.88 * (q.z + 42.0).min(0.0) + 3.5 * cloud);
    let base = smooth(-17.0, -47.0, q.y);
    let front = smooth(-54.0, -23.0, q.z);
    let large = base * front;
    // Fan the ridges from below the ear and split them into uneven lengths.
    let flare = (q.z + 53.0) * (q.y + 24.0) * 0.014;
    let run = vec2(q.z + 1.7 * bend, q.y + flare + 1.65 * cloud + 0.55 * bend);
    let folds = 0.52 * pebbles(run * vec2(0.43, 1.0), 4.8)
        + 0.26 * pebbles(run * vec2(0.64, 1.0) + 2.0, 3.7)
        + 0.22 * smooth(-0.35, 0.34, clouds(run * vec2(0.11, 0.34)));
    // Short fine ridges on the blue cheek. Bend them up round the eye,
    // leaving the wet margin itself clear and the ear recessed.
    let cheek_run = vec2(q.z + 0.65 * cloud, q.y + 0.16 * d.x + 0.72 * bend + 0.72 * cloud);
    let fine = 0.62 * pebbles(cheek_run * vec2(0.74, 1.0), 2.0)
        + 0.38 * pebbles(cheek_run + 0.38 * bend, 1.45);
    let area = (1.0 - low) * (1.0 - crown) * (1.0 - hollow) * smooth(6.9, 9.5, d.length());
    let cheek = cheek * (1.0 + area * (0.37 * fine - 0.13));
    let large_beads = pebbles(side + 2.0 * cloud, 11.0);
    let beads = folds + large * (large_beads - folds);
    // Pale slate folds at the nape with isolated red caruncles. They
    // coalesce on the front of the throat and at the base of the bib.
    let red = vec3(0.29, 0.022, 0.030).lerp(vec3(0.51, 0.126, 0.102), beads);
    let slate = vec3(0.055, 0.115, 0.13).lerp(vec3(0.24, 0.40, 0.39), beads);
    let hot = smooth(0.04, 0.46, cloud + 0.19 * bend + 0.36 * base);
    let blood = (hot * smooth(0.45, 0.78, beads)).max(front);
    let neck = slate.lerp(red, blood) * (0.37 + 0.74 * beads) * (0.96 + 0.17 * bend);
    let lobe = vec2((q.x.abs() - 5.0) / 7.5, (q.y + 42.0) / 11.0).length();
    let lobe = smooth(1.0, 0.1, lobe) * front;
    let neck = neck.lerp(vec3(0.58, 0.16, 0.13), 0.57 * lobe);
    let colour = cheek.lerp(neck, low).lerp(vec3(0.025, 0.012, 0.021), 0.93 * hollow);
    let socket = 0.54 * seam(margin - 8.65 + 0.38 * bend, 1.75);
    let relief = socket + 0.29 * area * fine + 0.068 * grains - 0.105 * pores + 0.12 * bend - 0.4 * brow
        + 0.49 * lip - 1.42 * hollow + low * ((1.33 + 1.8 * large) * beads + 2.1 * large);
    let fade = smooth(0.0, 0.5, naked(q));
    let crest = crown * (1.35 * knots + 0.65 * cloud) + 0.31 * seam(cap - 33.0, 3.5);
    (colour, (relief + 2.7 * lobe + crest) * fade)
}

/// Broad, overlapping neck feathers with a narrow dark terminal band.
pub(crate) const BIB_END: f32 = 1.46;

fn bib(q: f32, r: f32) -> Option<Cut> {
    // A side feather on the close profile spans roughly 50–75 px
    // at 0.306 mm/px. Its root runs well under the tier above it.
    let back = smooth(1.45, 0.55, r.abs());
    let throat = smooth(1.90, 2.75, r.abs());
    let chest = smooth(0.38, 1.11, q);
    let shoulder = smooth(0.8, 1.14, q) * back;
    let collar = smooth(0.23, 0.45, q) * smooth(0.96, 0.68, q) * smooth(2.45, 1.35, r.abs());
    let broad = 0.405 + 0.07 * back - 0.075 * throat;
    let long = 18.0 + 23.0 * chest + 8.0 * shoulder + 10.0 * collar;
    (q < BIB_END).then_some(Cut {
        long,
        half: broad * long,
        point: 0.04 + 0.12 * throat,
        loose: 0.49 + 0.14 * back + 0.12 * throat - 0.24 * collar,
        fall: (0.26 + 0.15 * chest) * smooth(0.0, 1.3, r.abs())
            * smooth(std::f32::consts::PI, 2.4, r.abs()),
        lift: 2.1 + 0.087 * long + 2.5 * back - 0.95 * throat - 0.75 * collar,
        base: 0.40 + 0.55 * chest,
        comb: 1.18 + 0.26 * throat + 0.11 * shoulder,
        lock: 0.06 * throat + 0.15 * collar,
    })
}

/// Carry the neck and breast vane across the near game mesh. Three
/// samples across would put the shaft directly beside both dark margins.
/// Keep the regular feather grid's row spacing, fold check and binding.
pub(crate) fn mantle(
    k: &Kind,
    c: &mut Clay,
    body: &Loft,
    flying: bool,
    f: &Feather3,
    held: impl Fn(bool, f32) -> Held,
) {
    let long = f.vane.long;
    let rows = (long / 6.0).clamp(2.0, 8.0) as usize;
    let mut grid = Vec::with_capacity(5 * (rows + 1));
    f.grid(body, 4, rows, |p, uv| grid.push((p, uv)));
    let far = 3.0 * long / rows as f32 + 1.0;
    if grid.iter().zip(grid.iter().skip(5)).any(|(a, b)| a.0.distance(b.0) > far) {
        return;
    }
    let mut vane: Vec<(Vec3, Vec3)> = Vec::with_capacity(grid.len());
    let skew = 0.22 * (crate::seabird::own(f.seed ^ 0x81) - 0.5);
    for (j, row) in grid.chunks_exact(5).enumerate() {
        let u = j as f32 / rows as f32;
        for (i, &(p, uv)) in row.iter().enumerate() {
            let v = 0.5 * i as f32 - 1.0;
            let side = usize::from(v > 0.0);
            let width = f.vane.width(u.min(1.0 - 0.14 * f.vane.tip), side);
            let wide = (width * v.abs() / uv.x.abs().max(0.1)).min(1.0);
            let mut at = row[2].0.lerp(p, wide);
            if j == rows {
                let back = 0.64 * v * v + skew * v;
                at = at.lerp(vane[(rows - 1) * 5 + i].0, back);
            }
            let colour = k.tint(f, flying, u, v, false) * (0.76 + 0.25 * u);
            vane.push((at, colour));
        }
    }
    let out = body.out(f.root.x, f.root.y);
    c.sheet(4, rows, &vane, |_| out, [0.75, -1.0], |i| {
        held(false, f.root.x + 0.7 * (i / 5) as f32 / rows as f32 * long)
    });
}

static ARM: Arm = Arm {
    shoulder: vec3(82.0, -190.0, -190.0),
    front: &[[-23.8, 61.1], [38.0, 23.5], [95.0, 1.0], [190.0, -7.0], [245.0, -14.1], [300.0, -9.4]],
    thick: &[[-23.8, 40.0], [38.0, 30.6], [95.0, 22.3], [190.0, 12.9], [300.0, 4.7]],
    chord: 235.0,
    elbow: 95.0,
    wrist: 190.0,
    tips: 300.0,
    size: 1.07,
};

pub static GOBBLER: Kind = Kind {
    name: "wild turkey",
    who: foreplay_eyes::AnimalEye::Turkey,
    stand: Shape {
        line: &[
            [7.14, -9.58, 26.74, 10.56, 15.05],
            [5.2, -19.82, 37.35, 13.2, 16.71],
            [2.16, -29.89, 42.5, 12.1, 17.82],
            [-3.8, -38.92, 41.5, 11.0, 18.49],
            [-13.06, -45.52, 36.52, 11.74, 18.95],
            [-22.8, -48.43, 32.43, 15.0, 19.47],
            [-33.13, -48.14, 30.13, 18.73, 19.96],
            [-43.06, -45.66, 29.1, 21.29, 20.33],
            [-52.38, -41.56, 28.88, 22.86, 20.78],
            [-61.12, -36.25, 29.02, 24.19, 21.65],
            [-69.41, -30.21, 29.22, 25.85, 23.15],
            [-77.63, -24.14, 29.58, 27.89, 25.14],
            [-86.16, -18.76, 30.28, 30.29, 27.44],
            [-95.41, -14.78, 31.51, 33.01, 29.87],
            [-105.45, -12.63, 33.29, 36.0, 32.43],
            [-115.85, -12.29, 35.46, 39.16, 35.35],
            [-126.14, -13.69, 37.82, 42.41, 38.93],
            [-135.89, -16.79, 40.22, 45.65, 43.42],
            [-144.92, -21.39, 42.61, 48.84, 48.79],
            [-153.29, -27.21, 45.15, 52.01, 54.74],
            [-161.12, -33.92, 47.96, 55.18, 60.94],
            [-168.48, -41.23, 51.19, 58.39, 67.07],
            [-175.47, -48.84, 54.97, 61.64, 72.82],
            [-182.17, -56.57, 59.29, 64.97, 78.06],
            [-188.67, -64.38, 63.98, 68.35, 82.84],
            [-195.05, -72.21, 68.86, 71.79, 87.2],
            [-201.41, -80.04, 73.75, 75.27, 91.21],
            [-207.81, -87.82, 78.5, 78.81, 94.91],
            [-214.34, -95.51, 82.93, 82.38, 98.37],
            [-221.01, -103.11, 87.01, 85.98, 101.62],
            [-227.8, -110.62, 90.81, 89.61, 104.7],
            [-234.69, -118.07, 94.38, 93.26, 107.65],
            [-241.66, -125.47, 97.78, 96.93, 110.49],
            [-248.67, -132.84, 101.07, 100.61, 113.26],
            [-255.7, -140.2, 104.3, 104.3, 116.0],
            [-263.74, -149.39, 108.12, 108.48, 118.6],
            [-272.84, -161.23, 112.52, 113.01, 120.67],
            [-282.82, -176.5, 117.09, 117.45, 121.9],
            [-293.3, -196.16, 120.77, 120.81, 122.06],
            [-303.46, -221.35, 121.32, 121.19, 121.15],
            [-311.98, -253.31, 116.35, 116.28, 118.43],
            [-316.89, -293.2, 103.4, 103.44, 112.04],
            [-318.81, -342.28, 82.74, 82.74, 99.2],
            [-325.96, -401.74, 61.49, 61.49, 77.71],
            [-345.4, -458.0, 49.3, 49.3, 56.0],
            [-366.1, -495.4, 43.8, 43.8, 42.0],
            [-387.9, -530.5, 35.0, 35.0, 43.1],
            [-419.3, -581.2, 17.5, 17.5, 44.8],
            [-462.8, -651.4, 8.8, 8.8, 47.0],
            [-516.0, -737.2, 6.6, 6.6, 49.8],
        ],
        marks: [185.2, 628.4, 726.0],
        bow: 0.05,
    },
    fly: Shape {
        line: &[
            [7.15, -9.32, 26.47, 10.56, 15.0],
            [5.2, -19.28, 37.5, 13.2, 16.64],
            [2.16, -29.13, 42.5, 12.1, 17.75],
            [-3.44, -38.09, 41.5, 11.0, 18.43],
            [-11.91, -44.88, 37.16, 11.44, 18.89],
            [-21.19, -48.13, 33.08, 14.47, 19.38],
            [-31.25, -48.3, 30.56, 18.15, 19.88],
            [-41.23, -46.77, 28.59, 20.67, 20.27],
            [-50.96, -44.71, 27.0, 22.0, 20.61],
            [-60.63, -43.2, 26.09, 23.12, 21.1],
            [-70.43, -43.31, 26.17, 24.98, 21.93],
            [-80.22, -45.5, 27.18, 28.03, 23.4],
            [-89.47, -49.6, 28.72, 32.14, 25.96],
            [-97.64, -55.38, 30.33, 37.15, 30.03],
            [-104.42, -62.59, 31.83, 42.82, 35.76],
            [-109.91, -70.9, 33.5, 48.76, 42.65],
            [-114.32, -79.97, 35.7, 54.54, 50.13],
            [-117.83, -89.48, 38.8, 59.74, 57.6],
            [-120.61, -99.12, 43.05, 64.04, 64.59],
            [-122.78, -108.82, 48.3, 67.51, 70.99],
            [-124.44, -118.57, 54.25, 70.36, 76.85],
            [-125.67, -128.37, 60.61, 72.78, 82.2],
            [-126.58, -138.2, 67.08, 74.99, 87.07],
            [-127.27, -148.05, 73.37, 77.18, 91.5],
            [-127.83, -157.92, 79.19, 79.57, 95.51],
            [-128.35, -167.79, 84.3, 82.31, 99.14],
            [-128.85, -177.66, 88.7, 85.42, 102.45],
            [-129.34, -187.52, 92.52, 88.83, 105.49],
            [-129.81, -197.39, 95.87, 92.49, 108.31],
            [-130.28, -207.26, 98.88, 96.32, 110.96],
            [-130.74, -217.13, 101.65, 100.28, 113.51],
            [-131.2, -227.0, 104.3, 104.3, 116.0],
            [-131.79, -239.19, 107.73, 108.83, 118.46],
            [-132.54, -254.05, 111.98, 113.49, 120.49],
            [-133.47, -272.19, 116.7, 117.8, 121.78],
            [-134.62, -294.31, 120.72, 120.85, 122.05],
            [-135.97, -321.3, 121.48, 121.06, 121.19],
            [-137.6, -354.24, 116.45, 116.24, 118.45],
            [-139.61, -394.41, 103.4, 103.51, 112.09],
            [-142.11, -443.43, 82.76, 82.77, 99.24],
            [-145.07, -503.23, 61.49, 61.49, 77.62],
            [-148.0, -562.7, 49.3, 49.3, 56.0],
            [-150.2, -605.4, 43.8, 43.8, 42.0],
            [-152.2, -646.7, 35.0, 35.0, 60.3],
            [-155.2, -706.3, 17.5, 17.5, 62.7],
            [-159.4, -788.7, 8.8, 8.8, 65.8],
            [-164.4, -889.6, 6.6, 6.6, 69.7],
        ],
        marks: [145.2, 588.4, 686.0],
        bow: 0.05,
    },
    bill: Bill {
        // Raised nostril and bridge registered to the same side photograph.
        // At 70/229 mm per pixel, the two ends of the nostril read off
        // at 348,138 and 374,149. The eye and distal tip stay fixed.
        ridge: &[[0.5, 28.4], [5.6, 24.7], [12.0, 21.4], [18.0, 18.4], [25.2, 15.8], [30.0, 13.3], [33.7, 10.8], [37.9, 5.6], [39.7, 1.4], [40.4, -1.4]],
        mouth: &[[-10.0, 5.6], [-5.0, 7.1], [2.8, 8.7], [12.0, 9.2], [22.7, 8.3], [30.0, 6.5], [36.1, 2.9], [40.4, -1.7]],
        // The shorter mandible closes beneath the hook.
        lip: &[[-10.0, 5.3], [-5.0, 6.8], [2.8, 8.4], [12.0, 8.9], [22.7, 8.0], [30.0, 6.2], [36.1, 2.6], [37.1, 2.0]],
        under: &[[-10.0, -2.8], [-8.3, -0.2], [2.8, 4.7], [11.8, 5.6], [22.5, 4.9], [33.0, 2.3], [37.1, 1.75]],
        gape: &[[-18.0, 4.0], [-10.0, 5.6], [-5.0, 7.1], [2.8, 8.7], [12.0, 9.2]],
        bare: &[[14.5, 22.0], [8.0, 18.0], [4.0, 13.0], [-3.0, 9.0], [-10.0, 5.6], [-2.0, 2.0], [7.0, 3.0]],
        root: &[[0.0, -5.0], [5.0, -9.0], [9.0, -4.0], [16.0, 3.5], [25.0, 6.5]],
        wide: &[[-5.0, 13.0], [6.0, 10.0], [16.0, 8.0], [26.0, 5.5], [34.0, 3.0], [40.0, 0.8]],
        eye: EYE,
        jaw: 12.0,
        horn,
        cut,
        skin,
        clear: 0.06,
        wear: 0.30,
    },
    ball: 9.75,
    open: 5.36,
    iris: vec3(0.068, 0.020, 0.006),
    pupil: 0.51,
    fleck: (vec3(0.019, 0.007, 0.006), 0.13),
    lid: Lid {
        ring: vec3(0.182, 0.052, 0.054),
        bead: vec3(0.24, 0.11, 0.095),
        beads: 68.0,
        bold: 0.11,
        fat: 0.114,
        corners: [0.24, 0.20],
        shade: 0.065,
        almond: [0.113, 0.912],
    },
    plumes: &[[0.0, 3.0], [0.3, 4.0], [0.6, 14.0], [0.8, 24.0], [1.2, 46.0], [2.0, 72.0], [3.0, 90.0], [4.0, 95.0]],
    slim: 0.5,
    bare: |_, q| naked(q),
    brow: 0.4,
    throat: 0.0,
    sleek: 0.10,
    crest: [0.72, 0.0, 0.0],
    shut: Shut {
        bend: 241.0,
        long: 430.0,
        top: &[[0.00, 1.00], [0.15, 0.70], [0.50, 0.42], [1.00, 0.45]],
        low: &[[0.00, 1.50], [0.20, 1.80], [0.60, 1.75], [1.00, 1.40]],
        hand: 300.0,
        arm: 290.0,
        lance: 0.0,
        small: 1.15,
        droop: 0.2,
    },
    arm: &ARM,
    reach: &[[-23.8, 216.2], [95.0, 197.4], [190.0, 169.2], [245.0, 126.9], [300.0, 94.0]],
    hand: &[280.8, 296.4, 315.9, 339.3, 362.7, 382.2, 390.0, 390.0, 370.5, 327.6],
    arms: (18, [286.4, 252.7]),
    fingers: 0.5,
    tail: Tail { pairs: 9, long: [390.0, 330.0], half: 36.0, fan: 0.5, rest: 0.3 },
    legs: Legs {
        hip: vec3(50.0, -332.2, -225.3),
        hock: vec3(58.0, -487.4, -271.3),
        foot: vec3(58.0, -649.4, -250.6),
        thick: 8.0,
        toe: 88.0,
        make: &Foot {
            toes: &[Toe { turn: -2.85, long: 0.34, fat: 0.8, bones: &[0.62, 0.38], web: 0.0 }, Toe { turn: -0.5, long: 0.78, fat: 0.96, bones: &[0.40, 0.33, 0.27], web: 0.0 }, Toe { turn: 0.0, long: 1.0, fat: 1.0, bones: &[0.36, 0.27, 0.20, 0.17], web: 0.0 }, Toe { turn: 0.52, long: 0.8, fat: 0.92, bones: &[0.32, 0.22, 0.20, 0.26], web: 0.0 }],
            middle: 2,
            free: 0.0,
            cut: 0.0,
            plates: true,
            deep: 1.08,
            claw: 3.2,
            comb: false,
            grip: 0.10,
            plate: vec3(0.440, 0.200, 0.180),
            grain: vec3(0.352, 0.160, 0.144),
            line: vec3(0.594, 0.270, 0.243),
            worn: vec3(0.616, 0.280, 0.252),
            web: vec3(0.374, 0.170, 0.153),
            vein: vec3(0.308, 0.140, 0.126),
            sole: vec3(0.396, 0.180, 0.162),
            joint: vec3(0.330, 0.150, 0.135),
            horn: [vec3(0.050, 0.046, 0.044), vec3(0.016, 0.015, 0.015)],
            blot: (Vec3::ZERO, 0.0),
        },
        tucked: 669.7,
        boots: 0.0,
    },
    paint,
    manner: Manner {
        speed: 16.0,
        way: &air::GOBBLER,
        span: 1.36,
        tip: [0.074, 0.193],
        busy: false,
        waves: 0.0,
        bow: 0.0,
        gaze: 0.8,
    },
    hunt: Hunt::Snatch,
    draft: 0.0,
    face: Face {
        deep: 0.765,
        closed: Some(bib),
        hackle: 0.0,
        sheen: 0.6,
        hair: Some(hair),
        flaps: FLAPS,
        train: BEARD,
        film: Some(film),
        ..Face::PLAIN
    },
    flipper: None,
    fowl: None,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seabird_life::Perch;
    use std::f32::consts::{FRAC_PI_2, PI, TAU};

    #[test]
    fn turkey_lids_fit_the_profile_and_clear_the_cornea() {
        let k = &GOBBLER;
        let wet = |a| k.lid.at(a, 0.0, k.ball, k.open);
        let span = |a| wet(a).0 + wet(a + PI).0;
        let front = -k.lid.almond[0];
        // Width from the 3856-pixel profile, height within one pixel
        // of the resting opening on the second, 229 px eye-to-tip view.
        assert!((span(front) - 206.0 * 0.06127).abs() < 0.31);
        assert!((span(front + FRAC_PI_2) - 29.0 * (70.0 / 229.0)).abs() < 0.31);
        let eye = k.sight(7).anatomy;
        for degree in 0..360 {
            let (r, h, _) = wet(degree as f32 * TAU / 360.0);
            let p = vec3(r, 0.0, h);
            let surface = eye.outer_point(p).0.length() * k.ball / eye.globe_radius;
            assert!(
                p.length() >= surface,
                "rim below cornea at {degree} degrees"
            );
        }
    }

    #[test]
    fn turkey_game_lids_clear_and_cover_both_pupils() {
        let bird = &GOBBLER;
        let body = bird.standing();
        let mut tom = Perch::new(bird, Vec3::ZERO, 0.0, 0.0);
        assert_eq!(body.eyes.len(), 2);
        let first = body.rest.len() - 6;
        for (shut, covered) in [
            ([0.0; 3], false),
            ([1.0, 0.0, 0.0], true),
            ([0.0, 1.0, 0.52], true),
        ] {
            tom.eyes.shut = shut;
            let pose = tom.pose();
            let vertices = body.posed(&pose);
            for eye in &body.eyes {
                let (rotation, joint) = pose.joints[eye.bone];
                let centre = joint + rotation * (eye.at - body.rest[eye.bone]);
                let gaze = rotation * eye.gaze;
                let near = body.vertices.iter().zip(&vertices).any(|(v, p)| {
                    let d = p.0 - centre;
                    usize::from(v.bones[0]) >= first
                        && d.dot(gaze) > 0.5 * eye.radius
                        && d.cross(gaze).length() < 0.25 * eye.radius
                });
                assert_eq!(near, covered, "shut {shut:?}, eye {centre}");
            }
        }
    }

    #[test]
    fn turkey_resting_snood_stays_above_the_bill() {
        let flaps = GOBBLER.flaps();
        for cell in [0.32, 1.0, 2.6] {
            let snood = flaps[0].grow(cell);
            let tip = snood.p.iter().max_by(|a, b| a.z.total_cmp(&b.z)).unwrap();
            // About 50 px ahead of the bill root on a 229 px eye-to-tip span.
            let scale = 70.0 / 229.0;
            assert!((tip.z - 50.0 * scale).abs() < 1.5, "{cell}: {tip:?}");
            assert!(tip.y > 23.0);
        }
    }

    #[test]
    fn turkey_game_face_ends_under_feathers() {
        let bird = &GOBBLER;
        for flying in [false, true] {
            let trunk = bird.trunk(flying);
            let join = FACE_END * bird.shape(flying).marks[0];
            // The coarse body overlaps the face by one millimetre.
            for a in [join - 1.0, join] {
                for i in 0..=96 {
                    let r = TAU * i as f32 / 96.0 - PI;
                    assert!(bird.skin(flying, trunk.at(a, r), a, r).is_none());
                }
            }
        }
    }

    #[test]
    fn turkey_throat_and_nape_turn_gradually_into_the_chest() {
        let k = &GOBBLER;
        for flying in [false, true] {
            let trunk = k.trunk(flying);
            for ray in 0..=16 {
                let r = PI * ray as f32 / 16.0;
                let p = |a| trunk.at(a, r);
                // Check both sides of the join, across successive 3 mm chords.
                for i in 32..(k.shape(flying).marks[0] + 35.0) as i32 {
                    let a = i as f32;
                    let turn = (p(a) - p(a - 3.0)).angle_between(p(a + 3.0) - p(a));
                    assert!(
                        turn.to_degrees() < 22.0,
                        "{flying} {i} {r} {}",
                        turn.to_degrees()
                    );
                }
            }
        }
    }
}
