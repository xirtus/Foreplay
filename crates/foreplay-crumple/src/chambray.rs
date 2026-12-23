// SPDX-License-Identifier: MPL-2.0
//! Chambray: Muslin after its new face of the eighties. The same shell, works and cabin; square
//! lamps with amber corners, a black grille, broad lamps at the tail and flat alloy bumpers with
//! black ends.

use crate::family::{self as fam, Body, square};
use crate::kit::{Bench, Car, Finish, Piece, Trim as Colours, boxed};
use crate::muslin::{self, BAY, BONES, ROOM, TYRE};
use crate::rig::Fix;
use crate::saloon::{self, Lines, Room, Trim, patch};
use crate::shape::Mesh;
use crate::works::{Hull, bead, rim_of};
use bevy_math::{Vec2, Vec3};

pub const CAR: Car = Car {
    name: "chambray",
    trim: Colours { paint: [0.215, 0.370, 0.460], second: [0.028, 0.028, 0.030], metal: 0.0, seats: [0.055, 0.050, 0.048], carpet: [0.022, 0.022, 0.024] },
    weighs: 995.0,
    make,
    ..muslin::CAR
};

const LINES: Lines = Lines {
    nose: &[[0.20, 0.200], [0.34, 0.124], [0.48, 0.096], [0.58, 0.086], [0.82, 0.070], [0.90, 0.074]],
    round: [0.028, 0.048, 0.020],
    sweep: [0.020, 0.024],
    ..muslin::LINES
};

fn skin(p: Vec3) -> f32 {
    LINES.skin(p)
}

const SHAPE: Body = Body {
    hull: Hull { skin, nose: 0.062 - LINES.axle, tail: 4.005 - LINES.axle, wide: 0.806, low: 0.220, high: 1.240 },
    axle: LINES.axle,
    rear: LINES.rear,
    track: [1.365, 1.321],
    tyre: TYRE,
};

const TRIM: Trim = Trim { casing: Finish::Carpet, handle: Finish::Black, mirror_: Finish::Black, strip: [0.480, 0.480, 0.480, 0.0100], strip_: Finish::Black, ..muslin::TRIM };

fn face(p: Vec3) -> f32 {
    let q = LINES.r(p);
    square(Vec2::new(q.x, q.z), [-0.2, 0.590], [0.170, 0.810], 0.010)
}

fn stern(p: Vec3) -> f32 {
    let q = LINES.r(p);
    if q.x < 3.7 { 1.0 } else { square(Vec2::new(q.y, q.z), [0.425, 0.620], [0.697, 0.800], 0.012) }
}

fn ends_of_it(b: &mut Bench, skin: &Mesh) {
    let o = &SHAPE;
    saloon::tray(b, skin, face, 0.740);
    let on = "lamp tray";
    let w = 0.392;
    b.rides("grille bars", (0..9).fold(Mesh::default(), |g, i| { let z = 0.608 + 0.0228 * i as f32; g.with(&bead(&(0..=30).map(|j| o.nose(w * (j as f32 / 15.0 - 1.0), z, -0.010)).collect::<Vec<_>>(), 0.0045, 0.0100, false)) }), Finish::Black, 0.8, on);
    let hoop: Vec<Vec3> = rim_of(&skin.keep(|p| { let q = LINES.r(p); if q.x > 0.35 { 1.0 } else { square(Vec2::new(q.y, q.z), [-0.6, 0.596], [w + 0.006, 0.804], 0.006) } }).both(), 220);
    b.rides("grille frame", bead(&hoop, 0.0040, 0.0060, true), Finish::Black, 0.4, on);
    b.rides("grille shield", boxed(o.nose(0.0, 0.690, 0.004), [0.024, 0.036, 0.005], 0.004), Finish::Chrome, 0.1, on);
    saloon::square_lamp(b, o, "headlamp", on, [0.408, 0.628], [0.606, 0.796]);
    let wrap = skin.keep(|p| (face(p) + 0.004).max(0.640 - LINES.r(p).y));
    saloon::lens(b, "corner lamp ~", &wrap, Vec3::new(-0.7, 0.0, -0.7) * 0.020, Finish::AmberLens, &[("front wing ~", 0.045), (on, 0.085)]);
    b.rides("side lamp ~", boxed(o.side(0.420, 0.700, 0.004), [0.006, 0.014, 0.026], 0.005), Finish::AmberLens, 0.05, "front wing ~");

    let lens = skin.keep(|p| stern(p) + 0.003);
    saloon::lens(b, "tail lamp ~", &lens, Vec3::Z * 0.026, Finish::RedLens, &[("tail panel", 0.055)]);
    b.rides("tail turn lamp ~", patch(o, true, [0.606, 0.692], [0.626, 0.794], 0.0045), Finish::AmberLens, 0.05, "tail lamp ~");
    b.rides("reversing lamp ~", patch(o, true, [0.432, 0.505], [0.626, 0.700], 0.0045), Finish::White, 0.05, "tail lamp ~");

    b.stage = 10;
    let cut = [[-0.056, 0.058], [-0.010, 0.062], [0.002, 0.050], [0.004, 0.0], [0.002, -0.050], [-0.010, -0.062], [-0.056, -0.058]];
    let strips = [("blade", [0.0050, 0.0], [0.0340, 0.0030], Finish::Alloy)];
    let line = |s: f32, x: f32| [[x, 0.0], [x + 0.006 * s, 0.45], [x + 0.022 * s, 0.70], [x + 0.060 * s, 0.795], [x + 0.140 * s, 0.822], [x + 0.300 * s, 0.826]];
    let x = [-0.036, 4.102];
    saloon::bar(b, o, "front", &line(1.0, x[0] + 0.006), 0.480, &cut, Finish::Black, 2.8, 4.5, &strips);
    saloon::bar(b, o, "rear", &line(-1.0, x[1]), 0.490, &cut, Finish::Black, 2.8, 4.5, &strips);
    muslin::irons(b, o, x, 0.480);
    saloon::plate(b, "rear", o.tail(0.0, 0.690, 0.006), "boot lid");
    saloon::plate(b, "front", o.c(x[0] + 0.030, 0.0, 0.395), "front bumper cover");
    saloon::sundries(b, o, &LINES, 0.800, 0.784, [0.900, 0.710]);
}

const CABIN: Room = Room { wood: None, ..ROOM };

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    fam::shell(&mut b, &SHAPE, &BONES);
    muslin::works(&mut b, &SHAPE, false);
    saloon::inside(&mut b, &SHAPE, &LINES, &BONES, &CABIN);
    let skin = saloon::panels(&mut b, &SHAPE, &LINES, &TRIM, face, stern, |_| 0.0);
    ends_of_it(&mut b, &skin);
    saloon::joints(&mut b, &SHAPE, &LINES, &BONES, &BAY);
    saloon::weigh(&mut b, CAR.weighs);
    b.done()
}
