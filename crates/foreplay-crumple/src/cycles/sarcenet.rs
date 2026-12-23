// SPDX-License-Identifier: MPL-2.0
//! Sarcenet: a big air-cooled four of 1981 with a beak. Silver from the nose along the tank to the
//! side panels in one stroke, a two-tone suede seat, and the whole finned engine out in the open.

use super::kit::{Cover, Fit, Guard, Head, Tread, Tubes, Tyre, cable, chain, casting, column, fins, hex, hexes, light_alloy, outward, pipe, pitch_r, plastic, loft, shock, sprocket, tube_steel};
use super::moto::{Fork, blinker, brake_disc, calliper, cast, clip_ons, panel, peg, rolling, seen, stripe};
use super::{Cycle, Stand, Ways};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, boxed, metal, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, polygon, rounded};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::TAU;

const HEAD: Head = Head::new(30.0, 0.118, 0.063);
const BASE: f32 = 1.520;
const FRONT: Tyre = Tyre { r: 0.330, wide: 0.098, bead: 0.2440, sag: 0.004, tread: Tread::Ribs };
const REAR: Tyre = Tyre { r: 0.323, wide: 0.128, bead: 0.2185, sag: 0.005, tread: Tread::Blocks };
const PITCH: f32 = 0.019_05;
const PIVOT: [f32; 2] = [1.030, 0.350];

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "sarcenet",
        trim: Trim { paint: [0.50, 0.505, 0.51], second: [0.26, 0.265, 0.27], metal: 0.75, seats: [0.028, 0.029, 0.032], carpet: [0.02; 3] },
        weighs: 248.0,
        drives: Drives { low: true, top_speed: 63.0, to_sixty: 3.7, grip: 0.95, front_drive: 0.0, redline_rpm: 9_000.0, drag_area: 0.40, spring: 22_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.785, -1.110),
        grip: Vec3::new(0.300, 0.905, -0.395),
        peg: Vec3::new(0.235, 0.320, -1.000),
        head: Vec3::new(0.0, 0.83, -0.361_2),
        up: Vec3::new(0.0, 0.866_025, -0.5),
        cranks: None,
        springs: [0.150, 0.109],
    },
    ways: Ways { stand: Stand::Side, dirt: false, turns: None, fixed: false },
};

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let (front, rear) = (at(0.0, 0.0, FRONT.hub()), at(BASE, 0.0, REAR.hub()));
    // a double cradle in silver
    let mut t = Tubes::new(Finish::Silver, tube_steel());
    t.put(&mut b, "head tube", &[HEAD.axis(0.765), HEAD.axis(0.895)], 0.0300, 3.4);
    t.put(&mut b, "frame spine ~", &[at(0.390, 0.026, 0.862), at(0.500, 0.070, 0.860), at(0.700, 0.092, 0.810), at(0.900, 0.110, 0.700), at(0.985, 0.120, 0.560), at(1.000, 0.124, 0.340)], 0.0175, 2.2);
    t.put(&mut b, "frame cradle ~", &[at(0.340, 0.024, 0.785), at(0.385, 0.075, 0.660), at(0.425, 0.105, 0.440), at(0.475, 0.115, 0.260), at(0.540, 0.122, 0.205), at(0.700, 0.128, 0.190), at(0.900, 0.128, 0.205), at(1.000, 0.124, 0.340)], 0.0175, 2.2);
    t.put(&mut b, "seat frame ~", &[at(0.905, 0.110, 0.700), at(1.080, 0.122, 0.655), at(1.260, 0.130, 0.660), at(1.520, 0.112, 0.690), at(1.680, 0.085, 0.710)], 0.0130, 2.0);
    t.put(&mut b, "seat frame strut ~", &[at(1.004, 0.128, 0.335), at(1.130, 0.140, 0.500), at(1.250, 0.136, 0.650)], 0.0140, 2.0);
    t.put(&mut b, "frame peg rail ~", &[at(1.110, 0.142, 0.475), at(1.250, 0.160, 0.385), at(1.330, 0.166, 0.345)], 0.0105, 2.0);
    t.put(&mut b, "frame peg stay ~", &[at(1.012, 0.130, 0.330), at(1.170, 0.158, 0.330), at(1.330, 0.166, 0.345)], 0.0105, 2.0);
    for (name, p) in [("frame cross tube", at(1.000, 0.124, 0.340)), ("frame seat cross tube", at(1.255, 0.130, 0.660)), ("frame top cross tube", at(0.700, 0.092, 0.810))] {
        t.put(&mut b, name, &[p.with_x(-p.x), p], 0.0140, 2.0);
    }
    t.braze(&mut b, 30.0);
    b.stage = 1;
    engine(&mut b);
    exhaust(&mut b);
    b.stage = 2;
    rear_end(&mut b, rear);
    b.stage = 3;
    front_end(&mut b, front);
    b.stage = 4;
    wheels(&mut b, front, rear);
    b.stage = 5;
    beak(&mut b);
    body(&mut b);
    b.done()
}

/// Which way the cylinders lean.
const LEAN: Vec3 = Vec3::new(0.0, 0.974, 0.226);

fn engine(b: &mut Bench) {
    let x = Vec3::X;
    let g = "engine";
    let c = at(0.605, 0.0, 0.360);
    b.lump("engine crankcase", casting(&[[0.500, 0.300], [0.490, 0.420], [0.530, 0.470], [0.700, 0.476], [0.800, 0.505], [0.920, 0.490], [0.945, 0.400], [0.925, 0.290], [0.800, 0.250], [0.580, 0.250]], -0.165, 0.165, 0.016, 0.0), Finish::Silver, 46.0, g);
    b.lump("engine sump", casting(&[[0.560, 0.260], [0.590, 0.185], [0.760, 0.172], [0.840, 0.190], [0.870, 0.262]], -0.100, 0.100, 0.018, 0.0), Finish::Silver, 5.0, g);
    let ring = |m: Vec3, r: f32, y: f32, n: usize| -> Vec<Vec3> { (0..n).map(|i| { let (p, q) = ((i as f32 + 0.5) / n as f32 * TAU).sin_cos(); m + Vec3::new(y, r * q, r * p) }).collect() };
    // generator on the left, points on the right, both polished
    b.lump("engine generator cover", turned(c + x * 0.160, x, &[[0.0, 0.0], [0.0, 0.088], [0.030, 0.088], [0.052, 0.082], [0.062, 0.068], [0.064, 0.050], [0.064, 0.0]], 80), Finish::Brushed, 3.0, g);
    b.lump("engine points cover", turned(c - x * 0.160, -x, &[[0.0, 0.0], [0.0, 0.066], [0.040, 0.066], [0.046, 0.060], [0.046, 0.040], [0.050, 0.036], [0.050, 0.0]], 72), Finish::Brushed, 0.8, g);
    b.lump("engine sprocket cover", casting(&[[0.690, 0.300], [0.692, 0.430], [0.740, 0.478], [0.880, 0.480], [0.915, 0.440], [0.910, 0.310], [0.860, 0.278], [0.730, 0.278]], 0.160, 0.200, 0.012, 0.004), Finish::Brushed, 1.4, g);
    b.lump("engine starter cover", turned(at(0.690, 0.0, 0.468) + x * 0.060, x, &[[0.0, 0.0], [0.0, 0.040], [0.100, 0.040], [0.112, 0.032], [0.114, 0.0]], 44), Finish::Brushed, 3.0, g);
    b.lump("engine clutch cover", casting(&[[0.680, 0.330], [0.690, 0.440], [0.760, 0.492], [0.870, 0.482], [0.915, 0.410], [0.890, 0.310], [0.800, 0.268], [0.710, 0.280]], -0.160, -0.206, 0.018, 0.006), Finish::Brushed, 3.0, g);
    b.inner("engine cover bolts", hexes(&ring(c, 0.079, 0.214, 6), x, 0.0045).with(&hexes(&ring(c, 0.056, -0.206, 3), -x, 0.0042)).with(&hexes(&[at(0.704, 0.200, 0.440), at(0.704, 0.200, 0.300), at(0.895, 0.200, 0.320), at(0.890, 0.200, 0.462)], x, 0.0050)).with(&hexes(&[at(0.700, -0.206, 0.420), at(0.775, -0.206, 0.478), at(0.895, -0.206, 0.430), at(0.870, -0.206, 0.306), at(0.735, -0.206, 0.290)], -x, 0.0045)), Finish::Steel, 0.2, g);
    b.inner("engine oil glass", turned(at(0.830, -0.205, 0.310), -x, &[[0.0, 0.0], [0.0, 0.015], [0.004, 0.014], [0.005, 0.0]], 28), Finish::AmberLens, 0.05, g);
    // the block and the head, finned all round, wide as four pistons
    let foot = at(0.592, 0.0, 0.472);
    let mut rows = vec![[0.0, 1.0], [0.012, 1.0], [0.014, 0.0]];
    rows.extend(fins(0.016, 0.120, 11, 0.0028));
    b.lump("engine cylinders", column(foot, LEAN, x, &rows, [0.180, 0.078, 7.0], [0.212, 0.108, 9.0]), Finish::Silver, 16.0, g);
    let mut rows = vec![[0.0, 0.0]];
    rows.extend(fins(0.002, 0.062, 6, 0.0030));
    b.lump("engine head", column(foot + LEAN * 0.122, LEAN, x, &rows, [0.184, 0.082, 7.0], [0.208, 0.112, 9.0]), Finish::Silver, 9.0, g);
    let q = LEAN.cross(x);
    let top = foot + LEAN * 0.186;
    let lid = |k: f32, half: f32, tall: f32| [top + q * (k - half), top + q * (k + half), top + q * (k + half * 0.86) + LEAN * tall, top + q * (k - half * 0.86) + LEAN * tall].map(|p| [-p.z, p.y]);
    b.lump("engine cam cover", casting(&lid(0.0, 0.104, 0.022), -0.198, 0.198, 0.006, 0.0).with(&casting(&lid(0.068, 0.038, 0.062), -0.196, 0.196, 0.012, 0.0)).with(&casting(&lid(-0.068, 0.038, 0.062), -0.196, 0.196, 0.012, 0.0)), Finish::Silver, 5.6, g);
    // four square lids on top, black with bright rims, and the plugs between them
    let (mut lids, mut rims, mut studs, mut leads) = (Mesh::default(), Mesh::default(), vec![], Mesh::default());
    let tilt = Quat::from_rotation_arc(Vec3::Y, LEAN);
    for y in [-0.150f32, -0.052, 0.052, 0.150] {
        for k in [0.068f32, -0.068] {
            let p = top + q * k + LEAN * 0.062 + x * y;
            rims.add(&boxed(Vec3::ZERO, [0.038, 0.005, 0.030], 0.004).turned(tilt).moved(p));
            lids.add(&boxed(Vec3::Y * 0.005, [0.032, 0.002, 0.024], 0.002).turned(tilt).moved(p));
            studs.extend([[1.0f32, 1.0f32], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]].map(|s| p + x * (0.030 * s[0]) + q * (0.021 * s[1]) + LEAN * 0.005));
        }
        let p = top + LEAN * 0.030 + x * y;
        leads.add(&rod(p, p + LEAN * 0.050, 0.0085)).add(&cable(&[p + LEAN * 0.048, p + LEAN * 0.075 - q * 0.02, at(0.560, y * 0.4, 0.800), at(0.660, 0.0, 0.800)], 0.0038));
    }
    b.inner("engine cam lids", rims, Finish::Brushed, 0.6, g);
    b.inner("engine cam lid faces", lids, Finish::Black, 0.1, g);
    b.inner("engine cam lid screws", hexes(&studs, LEAN, 0.0034), Finish::Steel, 0.1, g);
    b.inner("engine plug leads", leads, Finish::Black, 0.3, g);
    // four carburettors on their rubbers, and the box they breathe from
    let (mut pots, mut rubber) = (Mesh::default(), Mesh::default());
    let back = at(1.0, 0.0, 0.10).normalize();
    for y in [-0.150f32, -0.052, 0.052, 0.150] {
        let p = at(0.668, y, 0.640);
        rubber.add(&rod(p, p + back * 0.040, 0.023)).add(&rod(p + back * 0.115, p + back * 0.165, 0.026));
        pots.add(&turned(p + back * 0.036, back, &[[0.0, 0.0], [0.0, 0.025], [0.024, 0.025], [0.028, 0.021], [0.056, 0.021], [0.060, 0.027], [0.084, 0.027], [0.084, 0.0]], 36));
        let m = p + back * 0.078;
        pots.add(&turned(m - Vec3::Y * 0.004, Vec3::Y, &[[0.0, 0.026], [0.028, 0.030], [0.034, 0.034], [0.040, 0.034], [0.056, 0.030], [0.062, 0.018], [0.062, 0.0]], 40)).add(&boxed(m - Vec3::Y * 0.046, [0.027, 0.022, 0.030], 0.007));
        pots.add(&hexes(&[m + Vec3::new(0.026, 0.038, 0.012), m + Vec3::new(-0.026, 0.038, -0.012)], Vec3::Y, 0.0036));
    }
    b.lump("engine carburettors", pots, Finish::Silver, 4.6, g);
    b.inner("engine carburettor rubbers", rubber, Finish::Rubber, 0.5, g);
    b.lump("airbox", casting(&[[0.826, 0.590], [0.826, 0.715], [0.900, 0.700], [0.960, 0.620], [0.960, 0.545], [0.850, 0.545]], -0.096, 0.096, 0.016, 0.0).with(&casting(&[[1.005, 0.500], [1.005, 0.635], [1.150, 0.635], [1.150, 0.500]], -0.105, 0.105, 0.014, 0.0)), Finish::Black, 3.0, "airbox");
    b.lump("battery", boxed(at(1.085, 0.0, 0.560), [0.085, 0.055, 0.060], 0.006), Finish::Black, 4.6, "airbox");
    b.bolt("frame spine ~", "airbox", at(0.930, 0.105, 0.640), 8.0);
    b.bolt("frame cradle ~", "engine crankcase", at(0.480, 0.115, 0.330), 40.0);
    b.bolt("frame cradle ~", "engine crankcase", at(0.700, 0.125, 0.220), 40.0);
    b.bolt("frame spine ~", "engine crankcase", at(0.980, 0.120, 0.440), 40.0);
    b.rides("frame engine plates ~", casting(&[[0.890, 0.420], [0.900, 0.530], [0.930, 0.560], [0.985, 0.560], [1.030, 0.380], [1.010, 0.300], [0.940, 0.290]], 0.142, 0.148, 0.002, 0.0).with(&hexes(&[at(0.925, 0.148, 0.515), at(0.965, 0.148, 0.420), at(0.975, 0.148, 0.325), at(0.920, 0.148, 0.450)], x, 0.0080)), Finish::Silver, 0.6, "frame spine ~");
    b.rides("frame front plates ~", casting(&[[0.425, 0.290], [0.425, 0.390], [0.460, 0.400], [0.520, 0.370], [0.520, 0.300]], 0.126, 0.132, 0.002, 0.0).with(&hexes(&[at(0.455, 0.132, 0.375), at(0.455, 0.132, 0.310), at(0.503, 0.132, 0.335)], x, 0.0070)), Finish::Silver, 0.3, "frame cradle ~");
}

fn exhaust(b: &mut Bench) {
    let steel = tube_steel();
    let port = at(0.468, 0.0, 0.628);
    for (name, y, k) in [("outer", 0.152f32, 0.0f32), ("inner", 0.052, 0.012)] {
        let line = [port + Vec3::X * y, at(0.420, y, 0.602), at(0.384 - k, y * 1.02, 0.520), at(0.392 - k, y * 1.03, 0.360), at(0.420 - k, y * 1.03, 0.230), at(0.500, y * 1.02, 0.160 - k), at(0.640, 0.5 * (y + 0.125), 0.145 - k), at(0.840, 0.150, 0.150)];
        b.sheet(&format!("exhaust pipe {name} ~"), pipe(&line, 0.0195), Finish::Carbon, 1.4, 1.5, &steel);
        b.bolt(&format!("exhaust pipe {name} ~"), "engine head", port + Vec3::X * y, 9.0);
        b.rides(&format!("exhaust clamps {name} ~"), turned(port + Vec3::X * y - at(0.012, 0.0, 0.006), at(-1.0, 0.0, -0.45).normalize(), &[[0.0, 0.0195], [0.0, 0.030], [0.012, 0.030], [0.016, 0.024], [0.016, 0.0195]], 36).with(&hexes(&[port + Vec3::new(y + 0.027, 0.002, 0.016), port + Vec3::new(y - 0.027, 0.002, 0.016)], at(-1.0, 0.0, -0.45).normalize(), 0.0052)), Finish::Silver, 0.15, &format!("exhaust pipe {name} ~"));
    }
    let (a, z) = (at(0.820, 0.158, 0.152), at(1.790, 0.222, 0.318));
    let d = (z - a).normalize();
    let l = a.distance(z);
    b.lump("silencer ~", turned(a, d, &[[0.0, 0.0], [0.0, 0.026], [0.10, 0.029], [0.36, 0.040], [0.52, 0.047], [l - 0.10, 0.050], [l - 0.030, 0.0505], [l - 0.004, 0.047], [l, 0.041], [l - 0.012, 0.036], [l - 0.10, 0.034], [l - 0.10, 0.0]], 60), Finish::Carbon, 6.4, "silencer ~");
    b.weld("exhaust pipe outer ~", "silencer ~", 0.05, 0.02, 14.0);
    b.weld("exhaust pipe inner ~", "silencer ~", 0.05, 0.02, 14.0);
    b.bolt("frame peg stay ~", "silencer ~", at(1.300, 0.176, 0.290), 14.0);
    b.bolt("engine sump", "silencer ~", at(0.850, 0.125, 0.180), 12.0);
}

fn rear_end(b: &mut Bench, rear: Vec3) {
    let x = Vec3::X;
    let pivot = at(PIVOT[0], 0.0, PIVOT[1]);
    let mut a = Tubes::new(Finish::Brushed, light_alloy());
    a.shaped(b, "swing arm ~", &[pivot + x * 0.092, at(1.180, 0.106, 0.345), at(1.330, 0.116, 0.332), rear + at(0.045, 0.118, -0.002)], [0.0135, 0.0290], 4.5);
    a.put(b, "swing arm cross tube", &[pivot - x * 0.094, pivot + x * 0.094], 0.0270, 4.5);
    a.braze(b, 40.0);
    b.lump("swing arm axle", rod(pivot - x * 0.140, pivot + x * 0.140, 0.0100).with(&hex(pivot + x * 0.138, x, 0.013)).with(&hex(pivot - x * 0.138, -x, 0.013)), Finish::Steel, 0.8, "swing arm axle");
    b.bolt("swing arm cross tube", "swing arm axle", pivot + x * 0.080, 50.0);
    b.bolt("frame spine ~", "swing arm axle", pivot + x * 0.124, 50.0);
    b.rides("swing arm end ~", casting(&[[1.440, 0.350], [1.560, 0.352], [1.592, 0.318], [1.560, 0.288], [1.440, 0.290]], 0.106, 0.132, 0.005, 0.0).with(&hex(rear + x * 0.131, x, 0.018)).with(&rod(at(1.580, 0.119, 0.318), at(1.625, 0.119, 0.317), 0.0045)).with(&hex(at(1.592, 0.119, 0.318), at(1.0, 0.0, 0.0), 0.0085)), Finish::Alloy, 0.4, "swing arm ~");
    b.rides("swing arm shock lug ~", casting(&[[1.350, 0.345], [1.372, 0.410], [1.402, 0.412], [1.430, 0.345]], 0.116, 0.130, 0.004, 0.0), Finish::Alloy, 0.2, "swing arm ~");
    for (side, s) in [("left", 1.0f32), ("right", -1.0)] {
        let name = format!("strut {side}");
        let (low, top) = (at(1.387, s * 0.150, 0.398), at(1.268, s * 0.158, 0.655));
        shock(b, &name, low, top, 0.031, 0.0058, 9.0, Finish::Iron, 2.2);
        // the gas bottle hangs behind
        let p = top + at(0.052, 0.0, -0.020);
        b.inner(&format!("{name} bottle"), turned(p, (low - top).normalize(), &[[0.0, 0.0], [0.0, 0.020], [0.006, 0.0235], [0.118, 0.0235], [0.124, 0.020], [0.124, 0.0]], 40).with(&boxed(top.lerp(p, 0.5) + at(0.0, 0.0, 0.004), [0.013, 0.013, 0.030], 0.006)), Finish::Silver, 0.7, &name);
        b.bolt_once(&format!("seat frame {side}"), &format!("{name} damper"), at(1.260, s * 0.140, 0.658), 32.0);
        b.bolt_once(&format!("swing arm {side}"), &format!("{name} damper"), at(1.387, s * 0.134, 0.385), 32.0);
    }
    b.rides("chain guard", panel(&[[1.130, 0.395], [1.180, 0.470], [1.400, 0.492], [1.560, 0.462], [1.560, 0.440], [1.400, 0.452], [1.200, 0.430], [1.160, 0.390]], |_, _| 0.104, 0.003), Finish::Black, 0.3, "swing arm left");
}

fn front_end(b: &mut Bench, front: Vec3) {
    let x = Vec3::X;
    let fork = Fork { head: HEAD, y: 0.092, upper: [0.420, 0.940, 0.0185], lower: [0.290, 0.625, 0.0245], mm: [3.0, 4.0], finish: [Finish::Chrome, Finish::Silver], yokes: [0.770, 0.898], thick: [0.034, 0.026], yoke: Finish::Black, neck: [0.785, 0.880] };
    fork.build(b, &tube_steel(), &light_alloy());
    b.rides("fork foot ~", casting(&[[-0.036, 0.300], [-0.034, 0.352], [0.010, 0.392], [0.062, 0.440], [0.100, 0.420], [0.086, 0.356], [0.030, 0.300]], 0.076, 0.112, 0.010, 0.0).with(&hex(front + x * 0.112, x, 0.015)).with(&hexes(&[at(0.050, 0.112, 0.408), at(0.076, 0.112, 0.390)], x, 0.0055)), Finish::Silver, 0.9, "fork slider ~");
    b.bolt("fork slider ~", "front wheel casting", front + x * 0.080 + at(0.020, 0.0, 0.035), 60.0);
    clip_ons(b, HEAD, 0.092, 0.0185, 0.922, at(0.425, 0.352, 0.892), Finish::Black, [true, false]);
    let g = Guard { hub: front, from: 48.0, to: 146.0, rows: &[[48.0, 0.440, 0.030, 0.400], [55.0, 0.422, 0.056, 0.372], [75.0, 0.396, 0.066, 0.330], [95.0, 0.388, 0.068, 0.290], [120.0, 0.386, 0.068, 0.275], [138.0, 0.390, 0.066, 0.300], [146.0, 0.392, 0.062, 0.335]], crown: 0.022 };
    b.sheet("front mudguard", g.mesh().thick(0.0020), Finish::Paint, 2.0, 1.4, &plastic());
    b.bolt("front mudguard", "fork slider ~", HEAD.leg(0.600, 0.072), 5.0);
    b.bolt("front mudguard", "fork slider ~", HEAD.leg(0.560, 0.072), 5.0);
    let f = Guard { hub: front, from: 140.0, to: 182.0, rows: &[[140.0, 0.386, 0.058, 0.330], [160.0, 0.392, 0.056, 0.345], [182.0, 0.404, 0.050, 0.372]], crown: 0.020 };
    b.rides("front mudguard flap", f.mesh().thick(0.0025), Finish::Black, 0.2, "front mudguard");
    b.rides("fork hoses ~", cable(&[HEAD.leg(0.800, 0.128) - at(0.030, 0.0, 0.0), at(0.250, 0.150, 0.660), at(0.190, 0.142, 0.540), at(0.110, 0.092, 0.440)], 0.0045), Finish::Black, 0.1, "fork slider ~");
}

fn wheels(b: &mut Bench, front: Vec3, rear: Vec3) {
    let x = Vec3::X;
    rolling(b, "front", front, FRONT, 0.0300, &cast(5, [0.040, 0.050], FRONT.bead - 0.014, [0.013, 0.012], 0.0130, 0.05), Finish::Black, [4.2, 4.6], 0.110);
    rolling(b, "rear", rear, REAR, 0.0400, &cast(5, [0.050, 0.062], REAR.bead - 0.014, [0.016, 0.014], 0.0160, 0.12), Finish::Black, [5.6, 5.4], 0.130);
    for (end, c, t, half) in [("front", front, FRONT, 0.0300f32), ("rear", rear, REAR, 0.0400)] {
        // a bright line turned on the lip of the rim
        let r = t.bead;
        b.inner(&format!("{end} wheel lip"), turned(c + x * (half + 0.0002), x, &[[0.0, r + 0.0045], [0.0016, r + 0.004], [0.0016, r - 0.003], [0.0, r - 0.0035]], 110).with(&turned(c - x * (half + 0.0002), -x, &[[0.0, r + 0.0045], [0.0016, r + 0.004], [0.0016, r - 0.003], [0.0, r - 0.0035]], 110)), Finish::Brushed, 0.1, &format!("{end} wheel"));
    }
    for (side, s) in [("left", 1.0f32), ("right", -1.0)] {
        brake_disc(b, "front", side, front, s * 0.060, [0.1375, 0.092], Finish::Black, 8);
        let c = at(0.098, s * 0.060, 0.064);
        calliper(b, &format!("front brake {side}"), front + c, c.with_x(0.0), 0.044, 1, Finish::Black, &format!("fork slider {side}"));
    }
    b.bolt("swing arm ~", "rear wheel casting", rear + at(-0.055, 0.095, 0.010), 75.0);
    brake_disc(b, "rear", "right", rear, -0.078, [0.1375, 0.092], Finish::Black, 8);
    calliper(b, "rear brake", rear + at(-0.080, -0.078, 0.086), at(-0.080, 0.0, 0.086), 0.044, 1, Finish::Black, "swing arm right");
    let line = 0.082;
    b.lump("rear sprocket", sprocket(42, PITCH, 0.058, 0.008, 6).moved(rear + x * line), Finish::Steel, 1.8, "rear wheel");
    let gear = at(0.880, line, 0.385);
    b.inner("engine sprocket", sprocket(15, PITCH, 0.0, 0.008, 0).moved(gear), Finish::Steel, 0.6, "engine");
    b.inner("chain", chain(&[[BASE, rear.y, pitch_r(42, PITCH)], [-gear.z, gear.y, pitch_r(15, PITCH)]], line, PITCH, 0.0095), Finish::Steel, 2.6, "rear wheel");
}

/// The nose: a beak that starts under the tank, widest over the forks, with a lamp let in on top.
fn beak(b: &mut Bench) {
    let hide = plastic();
    let c = Cover::both(&[
        &[[0.470, 0.128, 0.792], [0.310, 0.160, 0.782], [0.140, 0.180, 0.782], [0.020, 0.158, 0.795], [-0.070, 0.100, 0.812], [-0.108, 0.0, 0.816]],
        &[[0.478, 0.136, 0.802], [0.310, 0.182, 0.822], [0.140, 0.204, 0.832], [0.000, 0.176, 0.836], [-0.102, 0.100, 0.840], [-0.150, 0.0, 0.842]],
        &[[0.420, 0.132, 0.842], [0.280, 0.150, 0.872], [0.135, 0.158, 0.900], [0.015, 0.140, 0.902], [-0.066, 0.088, 0.892], [-0.092, 0.0, 0.888]],
        &[[0.330, 0.120, 0.890], [0.225, 0.118, 0.930], [0.115, 0.122, 0.976], [0.022, 0.120, 0.992], [-0.040, 0.094, 0.994], [-0.058, 0.0, 0.996]],
    ], [0.75, 0.9], at(0.20, 0.0, 0.88));
    let skin = |lift: f32| Mesh::grid(110, 240, |a, t| { let (a, t) = (3.0 * a, 10.0 * t); c.p(a, t) + c.out(a, t) * lift });
    let lamp = |p: Vec3, more: f32| if -p.z > 0.03 { 0.02 } else { (rounded(Vec2::new(p.x, p.y - 0.942), Vec2::new(0.082, 0.042), 0.012) - more).clamp(-0.02, 0.02) };
    b.sheet("cowl", outward(skin(0.0).drop(|p| lamp(p, 0.0)).thick(0.0028)), Finish::Paint, 2.8, 3.2, &hide);
    b.rides("cowl lamp ring", outward(skin(0.0004).drop(|p| lamp(p, -0.008)).keep(|p| lamp(p, 0.004)).thick(0.004)), Finish::Black, 0.15, "cowl");
    b.rides("cowl lamp glass", outward(skin(-0.0015).keep(|p| lamp(p, 0.001)).thick(0.003)), Finish::LampGlass, 0.5, "cowl");
    let bowl = Mesh::grid(36, 48, |a, t| { let (y, h) = ((t * 2.0 - 1.0) * 0.078, (a * 2.0 - 1.0) * 0.039); at(0.040 - 7.0 * y * y - 20.0 * h * h - 0.40 * h, y, 0.942 + h) });
    b.rides("cowl lamp bowl", outward(bowl.thick(0.0015)), Finish::Chrome, 0.4, "cowl");
    b.rides("cowl lamp bulb", turned(at(0.038, 0.0, 0.942), at(-1.0, 0.0, 0.0), &[[0.0, 0.0], [0.0, 0.012], [0.024, 0.012], [0.040, 0.007], [0.042, 0.0]], 28), Finish::LampGlass, 0.05, "cowl");
    b.rides("cowl chin", loft(&[[-0.096, 0.0, 0.796, 0.050, 0.016, 0.022, 3.0], [-0.080, 0.0, 0.794, 0.086, 0.020, 0.028, 3.6], [0.010, 0.0, 0.784, 0.110, 0.022, 0.024, 3.8], [0.070, 0.0, 0.782, 0.100, 0.016, 0.018, 3.4]], 30, 60), Finish::Black, 0.4, "cowl");
    let steel = tube_steel();
    let mut stay = Tubes::new(Finish::Black, steel);
    stay.put(b, "cowl stay ~", &[at(0.330, 0.026, 0.850), at(0.220, 0.080, 0.872), at(0.130, 0.140, 0.885)], 0.0070, 1.4);
    b.bolt("cowl stay ~", "head tube", at(0.345, 0.028, 0.846), 9.0);
    b.bolt("cowl stay ~", "cowl", at(0.125, 0.150, 0.888), 5.0);
    b.bolt("cowl", "frame cradle ~", at(0.400, 0.110, 0.790), 5.0);
    // low smoked screen
    let s = Cover::both(&[
        &[[0.110, 0.118, 0.982], [0.020, 0.116, 0.996], [-0.038, 0.070, 1.000], [-0.052, 0.0, 1.001]],
        &[[0.150, 0.108, 1.062], [0.080, 0.098, 1.080], [0.035, 0.056, 1.088], [0.022, 0.0, 1.090]],
        &[[0.196, 0.082, 1.140], [0.156, 0.070, 1.168], [0.130, 0.038, 1.182], [0.122, 0.0, 1.186]],
    ], [0.9, 0.9], at(0.26, 0.0, 0.96));
    b.sheet("cowl screen", s.all([60, 80], 0.0, 0.0025), Finish::Glass, 2.5, 0.5, &hide);
    b.weld("cowl screen", "cowl", 0.03, 0.05, 0.9);
    let hem = |t: f32, a: f32| s.p(a, t);
    let line: Vec<Vec3> = (0..=10).map(|i| hem(0.0, 2.0 * i as f32 / 10.0)).chain((1..=30).map(|i| hem(6.0 * i as f32 / 30.0, 2.0))).chain((1..=10).map(|i| hem(6.0, 2.0 - 2.0 * i as f32 / 10.0))).collect();
    b.rides("cowl screen edge", cable(&line, 0.0032), Finish::Rubber, 0.05, "cowl screen");
    for (name, s) in [("left", 1.0f32), ("right", -1.0)] {
        let p = at(-0.050, s * 0.176, 0.868);
        b.rides(&format!("cowl blinker {name}"), boxed(p + at(0.026, 0.0, 0.0), [0.030, 0.026, 0.030], 0.010).with(&rod(p + at(0.030, 0.0, 0.0), at(0.000, s * 0.130, 0.862), 0.010)), Finish::Black, 0.1, "cowl");
        b.rides(&format!("cowl blinker lens {name}"), boxed(p + at(-0.008, 0.0, 0.0), [0.028, 0.024, 0.010], 0.006), Finish::AmberLens, 0.05, "cowl");
    }
    // one round-cornered clock box
    let look = at(0.86, 0.0, 0.51).normalize();
    let turn = Quat::from_rotation_arc(Vec3::Y, look);
    let k = at(0.215, 0.0, 1.022);
    b.rides("dash", boxed(-Vec3::Y * 0.030, [0.092, 0.040, 0.052], 0.024).turned(turn).moved(k), Finish::Black, 0.9, "cowl stay left");
    b.rides("dash face", turned(k + look * 0.0105, look, &[[0.0, 0.0], [0.0, 0.0470], [0.0010, 0.0460], [0.0012, 0.0]], 56).map(|p| Vec3::new(p.x * 1.72, p.y, p.z)), Finish::Dial, 0.1, "cowl stay left");
    let mut marks = Mesh::default();
    let mut hands = Mesh::default();
    for (s, way) in [(-1.0f32, 0.9f32), (1.0, -2.2)] {
        let f = k + look * 0.0122 + Vec3::X * (0.036 * s);
        let u = turn * Vec3::new(0.0, 0.0, -1.0);
        for i in 0..19 {
            let a = -2.3 + 4.6 * i as f32 / 18.0;
            let d = Vec3::X * a.sin() + u * a.cos();
            marks.add(&rod(f + d * 0.0285, f + d * if i % 3 == 0 { 0.0345 } else { 0.0325 }, 0.0006));
        }
        let d = Vec3::X * way.sin() + u * way.cos();
        hands.add(&rod(f + look * 0.002 - d * 0.006, f + look * 0.002 + d * 0.029, 0.0011));
    }
    b.rides("dash marks", marks, Finish::White, 0.01, "cowl stay left");
    b.rides("dash hands", hands, Finish::Red, 0.01, "cowl stay left");
}

fn body(b: &mut Bench) {
    let hide = plastic();
    let steel = metal(1.9e8, 3.2e8, 0.35);
    // from the head it swells, then falls to a point over the seat
    let tank = loft(&[[0.330, 0.0, 0.905, 0.040, 0.028, 0.050, 2.6], [0.345, 0.0, 0.905, 0.092, 0.052, 0.090, 3.0], [0.400, 0.0, 0.900, 0.134, 0.086, 0.100, 3.0], [0.490, 0.0, 0.896, 0.160, 0.100, 0.100, 2.9], [0.600, 0.0, 0.900, 0.168, 0.096, 0.098, 2.8], [0.720, 0.0, 0.905, 0.158, 0.080, 0.088, 2.7], [0.840, 0.0, 0.905, 0.128, 0.055, 0.060, 2.6], [0.930, 0.0, 0.900, 0.088, 0.034, 0.034, 2.5], [0.985, 0.0, 0.894, 0.040, 0.012, 0.014, 2.3]], 110, 140);
    b.sheet("tank", tank, Finish::Paint, 1.1, 8.0, &steel);
    let n = at(0.02, 0.0, 1.0).normalize();
    b.rides("tank cap", turned(at(0.610, 0.0, 0.994), n, &[[-0.004, 0.0], [-0.004, 0.046], [0.003, 0.046], [0.006, 0.042], [0.006, 0.028], [0.010, 0.026], [0.010, 0.0]], 52), Finish::Black, 0.4, "tank");
    b.bolt("tank", "frame spine ~", at(0.500, 0.090, 0.840), 12.0);
    b.bolt("tank", "frame spine ~", at(0.780, 0.098, 0.812), 12.0);
    // the cooler's shroud sweeps back under the beak
    b.sheet("cooler shroud ~", panel(&[[0.185, 0.728], [0.445, 0.786], [0.478, 0.764], [0.470, 0.738], [0.214, 0.668]], |u, h| 0.176 - 0.10 * ease(0.30, 0.48, u) * 0.35 + 0.10 * (h - 0.73), 0.0030), Finish::Paint, 2.5, 0.3, &hide);
    b.rides("cooler shroud ribs ~", (0..5).fold(Mesh::default(), |m, i| { let k = i as f32 * 0.011; m.with(&stripe(&[[0.400, 0.768 - k], [0.468, 0.783 - k]], 0.0024, |u, _| 0.180 - 0.035 * ease(0.30, 0.48, u))) }), Finish::Iron, 0.05, "cooler shroud ~");
    let core = boxed(at(0.300, 0.0, 0.722), [0.135, 0.048, 0.016], 0.004).turned(Quat::IDENTITY);
    b.lump("oil cooler", core, Finish::Black, 2.0, "oil cooler");
    b.inner("oil cooler fins", (0..9).fold(Mesh::default(), |m, i| m.with(&boxed(at(0.282, 0.0, 0.684 + 0.0095 * i as f32), [0.128, 0.0014, 0.004], 0.0008))), Finish::Silver, 0.2, "oil cooler");
    b.bolt("frame cradle ~", "oil cooler", at(0.345, 0.070, 0.735), 9.0);
    b.bolt("cooler shroud ~", "oil cooler", at(0.300, 0.150, 0.720), 4.0);
    // side panels run on from the tank down to a point
    let out = |u: f32, h: f32| 0.152 - 0.020 * ease(0.72, 0.60, h) - 0.012 * ease(0.86, 0.99, u);
    b.sheet("side panel ~", panel(&[[0.600, 0.800], [0.720, 0.822], [0.845, 0.856], [0.880, 0.800], [0.915, 0.730], [0.990, 0.650], [0.988, 0.560], [0.915, 0.572], [0.800, 0.650], [0.700, 0.752]], out, 0.0025), Finish::Paint, 2.5, 0.8, &hide);
    b.bolt("side panel ~", "frame spine ~", at(0.900, 0.125, 0.690), 4.0);
    b.weld("side panel ~", "tank", 0.05, 0.05, 0.9);
    b.rides("side panel vents ~", (0..3).fold(Mesh::default(), |m, i| { let k = i as f32 * 0.024; m.with(&stripe(&[[0.838 + k * 0.4, 0.742 - k], [0.890 + k * 0.4, 0.752 - k]], 0.0060, |u, h| out(u, h) + 0.0022)) }).with(&(0..3).fold(Mesh::default(), |m, i| { let k = i as f32 * 0.014; m.with(&stripe(&[[0.660, 0.800 - k], [0.725, 0.812 - k]], 0.0036, |u, h| out(u, h) + 0.0022)) })), Finish::Black, 0.05, "side panel ~");
    b.rides("choke dial", turned(at(0.808, 0.151, 0.792), Vec3::X, &[[0.0, 0.0], [0.0, 0.036], [0.004, 0.036], [0.007, 0.032], [0.007, 0.0]], 52).with(&boxed(at(0.808, 0.161, 0.792), [0.005, 0.005, 0.029], 0.003)), Finish::Black, 0.1, "side panel left");
    // the seat: black in front, grey suede behind a slanting seam
    let seat = loft(&[[0.880, 0.0, 0.828, 0.060, 0.026, 0.060, 2.6], [0.905, 0.0, 0.820, 0.096, 0.055, 0.110, 3.0], [0.960, 0.0, 0.790, 0.120, 0.080, 0.124, 3.2], [1.030, 0.0, 0.752, 0.134, 0.068, 0.090, 3.4], [1.110, 0.0, 0.732, 0.140, 0.056, 0.072, 3.6], [1.220, 0.0, 0.738, 0.146, 0.056, 0.070, 3.6], [1.300, 0.0, 0.754, 0.146, 0.072, 0.082, 3.6], [1.480, 0.0, 0.766, 0.140, 0.068, 0.082, 3.6], [1.610, 0.0, 0.774, 0.130, 0.068, 0.076, 3.4], [1.650, 0.0, 0.774, 0.114, 0.056, 0.060, 3.0], [1.662, 0.0, 0.772, 0.060, 0.030, 0.034, 2.6]], 170, 130);
    b.sheet("seat", seat.clone(), Finish::Leather, 4.0, 3.6, &hide);
    let seam = |p: Vec3| ((1.180 + 0.72 * (p.y - 0.680)) + p.z).clamp(-0.02, 0.02);
    b.rides("seat rear", outward(seat.clone().offset(0.0022).keep(seam).thick(0.002)), Finish::Moulded, 0.4, "seat");
    let pleats = seat.refine(0.010).offset(0.0040).keep(|p| { let u = -p.z; let k = ((u - 1.500) / 0.022).round().clamp(-2.0, 2.0); ((u - 1.500 - 0.022 * k).abs() - 0.003).max(0.805 - p.y).clamp(-0.02, 0.02) });
    b.rides("seat pleats", outward(pleats.thick(0.0015)), Finish::Moulded, 0.05, "seat");
    b.bolt("seat", "seat frame ~", at(1.150, 0.122, 0.668), 6.0);
    b.bolt("seat", "seat frame ~", at(1.480, 0.114, 0.692), 6.0);
    let tail = loft(&[[1.600, 0.0, 0.752, 0.110, 0.060, 0.068, 3.4], [1.640, 0.0, 0.756, 0.126, 0.080, 0.072, 3.6], [1.740, 0.0, 0.756, 0.114, 0.068, 0.066, 3.8], [1.800, 0.0, 0.752, 0.100, 0.050, 0.056, 3.8], [1.812, 0.0, 0.750, 0.070, 0.030, 0.034, 3.0]], 60, 110);
    b.sheet("tail", tail.clone(), Finish::Black, 2.5, 1.2, &hide);
    b.bolt("tail", "seat frame ~", at(1.660, 0.086, 0.706), 6.0);
    let lens = |p: Vec3| polygon(seen(p), &[Vec2::new(1.768, 0.712), Vec2::new(1.786, 0.792), Vec2::new(1.90, 0.792), Vec2::new(1.90, 0.712)], 0.0).clamp(-0.02, 0.02);
    b.rides("tail lamp", outward(tail.refine(0.008).offset(0.0015).keep(lens).thick(0.003)), Finish::RedLens, 0.2, "tail");
    b.rides("tail grab rail ~", pipe(&[at(1.600, 0.126, 0.700), at(1.480, 0.158, 0.686), at(1.400, 0.158, 0.684), at(1.370, 0.132, 0.688)], 0.0065), Finish::Black, 0.3, "seat frame ~");
    b.rides("number plate holder", panel(&[[0.0, 0.0], [0.115, 0.0], [0.115, 0.175], [0.0, 0.175]], |_, _| 0.0, 0.004).map(|p| Vec3::new((-p.z - 0.0575) * 1.7, p.y - 0.175, p.x)).turned(Quat::from_rotation_x(0.42)).moved(at(1.745, 0.0, 0.690)), Finish::Black, 0.4, "tail");
    blinker(b, "rear blinker", at(1.690, 0.165, 0.640), at(1.0, 0.0, 0.0), 0.026, Finish::Black, "tail");
    b.rides("rear blinker stalk", rod(at(1.672, -0.165, 0.642), at(1.672, 0.165, 0.642), 0.0060).with(&boxed(at(1.672, 0.0, 0.670), [0.030, 0.034, 0.008], 0.004)), Finish::Black, 0.1, "tail");
    // square mirrors on the bars
    for (side, s) in [("left", 1.0f32), ("right", -1.0)] {
        let on = format!("handlebar {side}");
        let c = at(0.330, s * 0.350, 1.085);
        b.rides(&format!("bar mirror stalk {side}"), cable(&[at(0.350, s * 0.245, 0.920), at(0.330, s * 0.262, 0.975), at(0.322, s * 0.310, 1.030), c], 0.0050), Finish::Black, 0.1, &on);
        b.rides(&format!("bar mirror shell {side}"), boxed(c, [0.066, 0.044, 0.012], 0.010), Finish::Black, 0.2, &on);
        b.rides(&format!("bar mirror glass {side}"), boxed(c + at(0.0118, 0.0, 0.0), [0.060, 0.038, 0.001], 0.001), Finish::Mirror, 0.05, &on);
    }
    let base = at(1.000, 0.176, 0.315);
    b.rides("foot peg ~", peg(base, 0.098, 0.0125).with(&rod(at(1.000, 0.126, 0.318), base, 0.0090)), Finish::Black, 0.5, "frame peg stay ~");
    b.rides("rear foot peg ~", peg(at(1.330, 0.170, 0.345), 0.090, 0.0115), Finish::Black, 0.3, "frame peg rail ~");
    b.rides("foot pedal ~", pipe(&[at(1.010, 0.176, 0.285), at(0.930, 0.215, 0.268), at(0.860, 0.222, 0.282)], 0.0060).with(&peg(at(0.860, 0.222, 0.282), 0.040, 0.0085)), Finish::Silver, 0.3, "frame peg stay ~");
    b.rides("side stand", rod(at(0.790, 0.135, 0.180), at(1.050, 0.190, 0.140), 0.0100).with(&boxed(at(1.056, 0.192, 0.139), [0.024, 0.004, 0.018], 0.002)), Finish::Black, 0.9, "frame cradle left");
}
