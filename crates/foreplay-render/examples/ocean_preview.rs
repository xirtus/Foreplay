//! Renders a still of the three-cascade FFT ocean to a JPEG on the CPU, for eyeballing sea states.
//!
//! `cargo run -p foreplay-render --release --example ocean_preview -- [calm|moderate|gale] [out.jpg]`
//!
//! The sky is a placeholder gradient: the physical sky is the next roadmap item.

use foreplay_render::agx_tonemap_srgb;
use foreplay_render::ocean::{OceanFields, OceanSpectrumParams, OceanSurface, DEFAULT_FOAM_THRESHOLD};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;

struct Sea {
    fields: Vec<OceanFields>,
}

impl Sea {
    fn sample(f: &OceanFields, x: f32, z: f32, pick: impl Fn(usize) -> [f32; 4]) -> [f32; 4] {
        let n = f.resolution;
        let fx = (x / f.patch_size).rem_euclid(1.0) * n as f32;
        let fz = (z / f.patch_size).rem_euclid(1.0) * n as f32;
        let (x0, z0) = (fx.floor() as usize % n, fz.floor() as usize % n);
        let (x1, z1) = ((x0 + 1) % n, (z0 + 1) % n);
        let (tx, tz) = (fx.fract(), fz.fract());
        let (a, b, c, d) = (pick(z0 * n + x0), pick(z0 * n + x1), pick(z1 * n + x0), pick(z1 * n + x1));
        std::array::from_fn(|i| {
            let top = a[i] + (b[i] - a[i]) * tx;
            let bot = c[i] + (d[i] - c[i]) * tx;
            top + (bot - top) * tz
        })
    }

    /// `(height, slope_x, slope_z, foam)` summed over cascades.
    fn surface(&self, x: f32, z: f32) -> [f32; 4] {
        let mut out = [0.0f32; 4];
        for f in &self.fields {
            let s = Self::sample(f, x, z, |i| {
                [f.displacement[i][1], f.slope[i][0], f.slope[i][1], f.foam(i, DEFAULT_FOAM_THRESHOLD)]
            });
            out[0] += s[0];
            out[1] += s[1];
            out[2] += s[2];
            out[3] = out[3].max(s[3]);
        }
        out
    }

    fn height(&self, x: f32, z: f32) -> f32 {
        // Only the two large cascades shape the silhouette; the 7 m one adds normal detail.
        self.fields.iter().take(2).map(|f| Self::sample(f, x, z, |i| [f.displacement[i][1], 0.0, 0.0, 0.0])[0]).sum()
    }
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
    [v[0] / l, v[1] / l, v[2] / l]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

fn sky(dir: [f32; 3], sun: [f32; 3]) -> [f32; 3] {
    let up = dir[1].max(0.0);
    let base = mix([0.42, 0.52, 0.66], [0.07, 0.18, 0.45], up.powf(0.5));
    let s = dot(dir, sun).max(0.0);
    let glow = s.powf(96.0) * 0.5 + s.powf(2048.0) * 40.0;
    [base[0] + glow * 1.0, base[1] + glow * 0.9, base[2] + glow * 0.75]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let preset = args.next().unwrap_or_else(|| "moderate".into());
    let out = args.next().unwrap_or_else(|| format!("ocean_{preset}.jpg"));
    let params = match preset.as_str() {
        "calm" => OceanSpectrumParams::calm(),
        "gale" => OceanSpectrumParams::gale(),
        _ => OceanSpectrumParams::moderate_breeze(),
    };
    let ocean = OceanSurface::three_cascades(params, 256)?;
    let sea = Sea { fields: ocean.cascades.iter().map(|c| c.evaluate(12.0)).collect() };
    eprintln!("{preset}: significant wave height {:.2} m", ocean.significant_wave_height());

    let eye = [0.0f32, 3.0 + ocean.significant_wave_height(), 0.0];
    let forward = normalize([1.0, -0.12, 0.35]);
    let right = normalize([-forward[2], 0.0, forward[0]]);
    let up = [
        right[1] * forward[2] - right[2] * forward[1],
        right[2] * forward[0] - right[0] * forward[2],
        right[0] * forward[1] - right[1] * forward[0],
    ];
    let sun = normalize([0.9, 0.22, 0.6]);
    let fov = (55.0f32.to_radians() * 0.5).tan();
    let aspect = WIDTH as f32 / HEIGHT as f32;

    let mut img = image::RgbImage::new(WIDTH, HEIGHT);
    for py in 0..HEIGHT {
        for px in 0..WIDTH {
            let u = (2.0 * (px as f32 + 0.5) / WIDTH as f32 - 1.0) * aspect * fov;
            let v = (1.0 - 2.0 * (py as f32 + 0.5) / HEIGHT as f32) * fov;
            let dir = normalize([
                forward[0] + u * right[0] + v * up[0],
                forward[1] + u * right[1] + v * up[1],
                forward[2] + u * right[2] + v * up[2],
            ]);

            // March the heightfield, then refine the hit by bisection.
            let mut hit = None;
            if dir[1] < 0.0 {
                let (mut t, mut prev_t) = (0.5f32, 0.0f32);
                while t < 4000.0 {
                    let p = [eye[0] + dir[0] * t, eye[1] + dir[1] * t, eye[2] + dir[2] * t];
                    if p[1] < sea.height(p[0], p[2]) {
                        let (mut lo, mut hi) = (prev_t, t);
                        for _ in 0..12 {
                            let mid = 0.5 * (lo + hi);
                            let q = [eye[0] + dir[0] * mid, eye[1] + dir[1] * mid, eye[2] + dir[2] * mid];
                            if q[1] < sea.height(q[0], q[2]) { hi = mid } else { lo = mid }
                        }
                        hit = Some(hi);
                        break;
                    }
                    prev_t = t;
                    t += 0.25 + t * 0.012;
                }
            }

            let color = match hit {
                None => sky(dir, sun),
                Some(t) => {
                    let p = [eye[0] + dir[0] * t, eye[2] + dir[2] * t];
                    let [h, sx, sz, foam] = sea.surface(p[0], p[1]);
                    // Fade small-scale slope with distance to hide aliasing.
                    let fade = 1.0 / (1.0 + t * 0.004);
                    let n = normalize([-sx * fade, 1.0, -sz * fade]);
                    let view = [-dir[0], -dir[1], -dir[2]];
                    let cos_v = dot(n, view).clamp(0.0, 1.0);
                    let fresnel = 0.02 + 0.98 * (1.0 - cos_v).powi(5);
                    let refl = {
                        let d = dot(dir, n);
                        let r = normalize([dir[0] - 2.0 * d * n[0], (dir[1] - 2.0 * d * n[1]).abs(), dir[2] - 2.0 * d * n[2]]);
                        sky(r, sun)
                    };
                    // Light scattered inside the water, brighter on thin wave crests.
                    let crest = (h / (0.5 * ocean.significant_wave_height().max(0.1))).clamp(0.0, 1.0);
                    let scatter = mix([0.004, 0.03, 0.05], [0.02, 0.16, 0.16], crest * dot(sun, view).max(0.0).powf(2.0) + 0.15);
                    let half = normalize([sun[0] + view[0], sun[1] + view[1], sun[2] + view[2]]);
                    let spec = dot(n, half).max(0.0).powf(700.0) * 25.0;
                    let water = mix(scatter, refl, fresnel);
                    let water = [water[0] + spec, water[1] + spec * 0.95, water[2] + spec * 0.85];
                    let surf = mix(water, [0.85, 0.88, 0.9], (foam * fade).clamp(0.0, 1.0));
                    // Aerial haze to the horizon.
                    let haze = 1.0 - (-t * 0.0007).exp();
                    mix(surf, sky([dir[0], 0.02, dir[2]], sun), haze)
                }
            };
            let c = agx_tonemap_srgb([color[0] * 0.35, color[1] * 0.35, color[2] * 0.35]);
            img.put_pixel(px, py, image::Rgb(c.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)));
        }
    }
    img.save(&out)?;
    eprintln!("wrote {out}");
    Ok(())
}
