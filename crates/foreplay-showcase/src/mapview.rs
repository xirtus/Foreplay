//! CPU top-down preview of the layout (fast iteration without the GPU).

use crate::layout::{Layout, RoadKind, EXT_X, EXT_Z};
use bevy_math::Vec3;

/// Shaded relief map, `px` pixels per metre (e.g. 0.75).
pub fn render_map(lay: &Layout, px: f32) -> image::RgbImage {
    let w = (2.0 * EXT_X * px) as u32;
    let h = (2.0 * EXT_Z * px) as u32;
    let mut img = image::RgbImage::new(w, h);
    let sun = Vec3::new(-0.5, 0.7, -0.4).normalize();
    for y in 0..h {
        for x in 0..w {
            let wx = x as f32 / px - EXT_X;
            let wz = y as f32 / px - EXT_Z;
            let hgt = lay.h(wx, wz);
            let n = lay.normal(wx, wz);
            let m = lay.masks(wx, wz);
            let shade = n.dot(sun).max(0.0) * 0.8 + 0.3;
            let mut c = if hgt < 0.0 {
                let d = (-hgt / 40.0).min(1.0);
                [0.25 - 0.2 * d, 0.75 - 0.5 * d, 0.8 - 0.3 * d]
            } else if hgt < 1.8 && lay.coast(wx, wz) < 0.05 {
                [0.9, 0.85, 0.65]
            } else if n.y < 0.6 {
                [0.35, 0.33, 0.32]
            } else {
                let f = m.forest;
                [0.35 - 0.2 * f, 0.6 - 0.25 * f, 0.25 - 0.1 * f]
            };
            if hgt < 0.0 {
                // nothing
            } else {
                for k in 0..3 {
                    c[k] *= shade;
                }
            }
            let mix = |c: &mut [f32; 3], t: [f32; 3], a: f32| {
                for k in 0..3 {
                    c[k] = c[k] * (1.0 - a) + t[k] * a;
                }
            };
            mix(&mut c, [0.15, 0.15, 0.16], m.road);
            mix(&mut c, [0.75, 0.68, 0.58], m.paved);
            mix(&mut c, [0.6, 0.48, 0.32], m.dirt);
            img.put_pixel(x, y, image::Rgb(c.map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8)));
        }
    }
    // overlay features
    let mut dot = |p: Vec3, col: [u8; 3], r: i32| {
        let cx = ((p.x + EXT_X) * px) as i32;
        let cy = ((p.z + EXT_Z) * px) as i32;
        for dy in -r..=r {
            for dx in -r..=r {
                let (xx, yy) = (cx + dx, cy + dy);
                if xx >= 0 && yy >= 0 && (xx as u32) < w && (yy as u32) < h {
                    img.put_pixel(xx as u32, yy as u32, image::Rgb(col));
                }
            }
        }
    };
    for r in &lay.roads {
        if r.kind == RoadKind::Asphalt || r.kind == RoadKind::Lane {
            for p in &r.pts {
                dot(*p, [255, 255, 255], 0);
            }
        }
    }
    for k in 0..720 {
        dot(lay.tunnel.point(k as f32 / 720.0 * std::f32::consts::TAU), [120, 220, 255], 1);
    }
    for p in &lay.tunnel.spur {
        dot(*p, [120, 220, 255], 1);
    }
    for d in &lay.tunnel.domes {
        dot(*d, [200, 255, 255], 6);
    }
    for p in &lay.river {
        dot(*p, [60, 140, 220], 2);
    }
    for f in &lay.falls {
        dot(f.lip, [255, 255, 255], 3);
    }
    for p in &lay.town.wall {
        dot(*p, [200, 190, 170], 1);
    }
    dot(lay.town.church, [200, 60, 40], 5);
    for p in &lay.harbor.boardwalk {
        dot(*p, [150, 100, 50], 1);
    }
    for (a, b) in &lay.harbor.piers {
        for k in 0..20 {
            dot(a.lerp(*b, k as f32 / 19.0), [150, 100, 50], 1);
        }
    }
    dot(lay.bunker_door, [255, 120, 0], 4);
    dot(lay.lookout, [255, 0, 255], 4);
    dot(lay.spire, [255, 255, 0], 4);
    dot(lay.surf_beach, [255, 80, 80], 4);
    for (b, _, _) in &lay.bridges {
        dot(*b, [255, 0, 0], 3);
    }
    img
}
