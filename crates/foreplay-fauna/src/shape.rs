//! Forms from distances: round bodies joined and cut softly, and the net that
//! makes one skin of them. Distances are to the surface, less than nothing
//! inside.

use bevy_math::{Vec2, Vec3, vec3};

/// Chance by a place, 0..1.
#[must_use]
pub fn hash(p: Vec3) -> f32 {
    let q = (p * vec3(0.1031, 0.1030, 0.0973)).fract_gl();
    let q = q + q.dot(vec3(q.y, q.z, q.x) + 33.33);
    // Never below nought, so this is the rest of a division by one, only faster.
    let r = (q.x + q.y) * q.z;
    r - r.floor()
}

/// Smooth noise in space, -1..1.
#[must_use]
pub fn noise(p: Vec3) -> f32 {
    let (i, f) = (p.floor(), p.fract_gl());
    let w = f * f * (3.0 - 2.0 * f);
    let mut sum = 0.0;
    for k in 0..8 {
        let o = vec3((k & 1) as f32, (k >> 1 & 1) as f32, (k >> 2) as f32);
        let part = o * w + (1.0 - o) * (1.0 - w);
        sum += hash(i + o) * part.x * part.y * part.z;
    }
    2.0 * sum - 1.0
}

/// Three of them.
#[must_use]
pub fn flow(p: Vec3) -> Vec3 {
    vec3(noise(p), noise(p + 37.0), noise(p - 59.0))
}

/// Soft union of two distances.
#[must_use]
pub fn join(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

/// `a` without `b`.
#[must_use]
pub fn cut(a: f32, b: f32, k: f32) -> f32 {
    -join(-a, b, k)
}

/// A round body with three radii.
#[must_use]
pub fn egg(p: Vec3, r: Vec3) -> f32 {
    let (a, b) = ((p / r).length(), (p / (r * r)).length());
    if b < 1e-6 {
        return -r.min_element();
    }
    a * (a - 1.0) / b
}

/// A round limb from `a` to `b`, `ra` and `rb` thick.
#[must_use]
pub fn limb(p: Vec3, a: Vec3, b: Vec3, ra: f32, rb: f32) -> f32 {
    let (d, q) = (b - a, p - a);
    let t = (q.dot(d) / d.length_squared()).clamp(0.0, 1.0);
    (q - d * t).length() - (ra + (rb - ra) * t)
}

/// The same on both sides.
#[must_use]
pub fn both(p: Vec3) -> Vec3 {
    vec3(p.x, p.y, p.z.abs())
}

#[derive(Clone, Debug)]
/// A surface: places, which way is out, and triangles.
pub struct Skin {
    pub p: Vec<Vec3>,
    pub n: Vec<Vec3>,
    pub tris: Vec<[usize; 3]>,
}

/// The surface where `far` is zero, by surface nets.
#[must_use]
pub fn nets(low: Vec3, high: Vec3, cell: f32, far: &(dyn Fn(Vec3) -> f32 + Sync)) -> Skin {
    let size = ((high - low) / cell).ceil();
    let (nx, ny, nz) = (
        size.x as usize + 1,
        size.y as usize + 1,
        size.z as usize + 1,
    );
    let mut field = vec![0.0f32; nx * ny * nz];
    // Coarse first: far from the skin nothing need be asked twice.
    let share = nz.div_ceil(crate::flesh::hands().min(8));
    std::thread::scope(|s| {
        for (part, slab) in field.chunks_mut(nx * ny * share).enumerate() {
            let first = part * share;
            s.spawn(move || {
                for (i, row) in slab.chunks_mut(nx).enumerate() {
                    let (y, z) = (i % ny, first + i / ny);
                    let mut x = 0;
                    while x < nx {
                        let d = far(low + vec3(x as f32, y as f32, z as f32) * cell);
                        let skip = ((d.abs() * 0.5 / cell) as usize).clamp(1, 12).min(nx - x);
                        row[x..x + skip].fill(d);
                        x += skip;
                    }
                }
            });
        }
    });
    let id = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);
    let mut skin = Skin {
        p: Vec::new(),
        n: Vec::new(),
        tris: Vec::new(),
    };
    let mut own = vec![u32::MAX; field.len()];
    for z in 0..nz - 1 {
        for y in 0..ny - 1 {
            for x in 0..nx - 1 {
                let at = |k: usize| field[id(x + (k & 1), y + (k >> 1 & 1), z + (k >> 2))];
                let inside = (0..8).filter(|&k| at(k) < 0.0).count();
                if inside == 0 || inside == 8 {
                    continue;
                }
                let (mut sum, mut many) = (Vec3::ZERO, 0.0);
                for a in 0..8usize {
                    for axis in [1, 2, 4] {
                        let b = a | axis;
                        if b == a || (at(a) < 0.0) == (at(b) < 0.0) {
                            continue;
                        }
                        let spot =
                            |k: usize| vec3((k & 1) as f32, (k >> 1 & 1) as f32, (k >> 2) as f32);
                        sum += spot(a).lerp(spot(b), at(a) / (at(a) - at(b)));
                        many += 1.0;
                    }
                }
                own[id(x, y, z)] = skin.p.len() as u32;
                skin.p
                    .push(low + (vec3(x as f32, y as f32, z as f32) + sum / many) * cell);
            }
        }
    }
    for z in 1..nz - 1 {
        for y in 1..ny - 1 {
            for x in 1..nx - 1 {
                let here = field[id(x, y, z)] < 0.0;
                let mut quad = |other: bool, ids: [usize; 4]| {
                    if here == other {
                        return;
                    }
                    let q = ids.map(|i| own[i] as usize);
                    let q = if here { q } else { [q[0], q[3], q[2], q[1]] };
                    skin.tris.push([q[0], q[1], q[2]]);
                    skin.tris.push([q[0], q[2], q[3]]);
                };
                quad(
                    field[id(x + 1, y, z)] < 0.0,
                    [
                        id(x, y - 1, z - 1),
                        id(x, y, z - 1),
                        id(x, y, z),
                        id(x, y - 1, z),
                    ],
                );
                quad(
                    field[id(x, y + 1, z)] < 0.0,
                    [
                        id(x - 1, y, z - 1),
                        id(x - 1, y, z),
                        id(x, y, z),
                        id(x, y, z - 1),
                    ],
                );
                quad(
                    field[id(x, y, z + 1)] < 0.0,
                    [
                        id(x - 1, y - 1, z),
                        id(x, y - 1, z),
                        id(x, y, z),
                        id(x - 1, y, z),
                    ],
                );
            }
        }
    }
    let e = cell * 0.6;
    skin.n = skin.p.iter().map(|&p| slope(far, p, e)).collect();
    skin
}

/// Out of the surface at `p`.
#[must_use]
pub fn slope(far: &(dyn Fn(Vec3) -> f32 + Sync), p: Vec3, e: f32) -> Vec3 {
    let d = |v: Vec3| far(p + v * e) - far(p - v * e);
    vec3(d(Vec3::X), d(Vec3::Y), d(Vec3::Z)).normalize_or(Vec3::Y)
}

/// Chance by two numbers, 0..1.
#[must_use]
pub fn luck(a: f32, b: f32) -> f32 {
    let x = (a * 127.1 + b * 311.7).sin() * 43_758.547;
    x - x.floor()
}

/// Smooth noise, -1..1.
#[must_use]
pub fn spots(p: Vec2) -> f32 {
    let (i, f) = (p.floor(), p - p.floor());
    let w = f * f * (Vec2::splat(3.0) - 2.0 * f);
    let at = |x: f32, y: f32| luck(i.x + x, i.y + y);
    let a = at(0.0, 0.0) + (at(1.0, 0.0) - at(0.0, 0.0)) * w.x;
    let b = at(0.0, 1.0) + (at(1.0, 1.0) - at(0.0, 1.0)) * w.x;
    (a + (b - a) * w.y) * 2.0 - 1.0
}
