//! Thorax of the Masai cow. Use postnatal giraffe regressions for size,
//! and the existing ruminant chart only as a coordinate system. Its axial
//! stations interpolate between wall landmarks, not literal rib numbers
//! in this species. Leave the abdominal and neural recipes unchanged.

use super::{
    Airway, Artery, By, Chest, Flesh, HEAD, In, Line, Lung, Mass, NAPE, NECK, Plan, Trunk,
    Trunkful, Vec3, Vein, vec3,
};

// Nakakuki (1983), PMID 6660545. Bilobed cranial lobes on both sides,
// joined middle and caudal lobes, and a right accessory lobe. Coordinates,
// lobe contours and the slightly larger right share are estimates.
#[rustfmt::skip]
const LEFT: Mass = ("left lung", Lung, Chest, 1.0, &["heart"], &[
    ([1.6, 0.37, 0.67], [3.0, 0.57, 0.63], 0.25, 0.34),
    ([2.8, 0.48, 0.47], [4.6, 0.72, 0.38], 0.28, 0.30),
    ([4.8, 0.69, 0.56], [6.7, 0.79, 0.29], 0.38, 0.26),
    ([4.7, 0.61, 0.76], [8.0, 0.62, 0.70], 0.42, 0.52),
    ([8.0, 0.62, 0.70], [11.5, 0.49, 0.89], 0.52, 0.19),
]);

#[rustfmt::skip]
const RIGHT: Mass = ("right lung", Lung, Chest, 1.0, &["heart"], &[
    ([1.5, -0.34, 0.66], [3.0, -0.53, 0.62], 0.25, 0.36),
    ([2.8, -0.47, 0.45], [4.5, -0.69, 0.34], 0.28, 0.33),
    ([4.7, -0.67, 0.55], [6.6, -0.77, 0.28], 0.38, 0.27),
    ([4.7, -0.60, 0.76], [8.0, -0.60, 0.70], 0.42, 0.52),
    ([8.0, -0.60, 0.70], [11.5, -0.50, 0.89], 0.52, 0.19),
    ([5.7, -0.29, 0.60], [7.1, -0.19, 0.38], 0.25, 0.21),
]);

#[derive(Clone, Copy)]
pub(super) struct Thorax {
    kg: f32,
    scale: f32,
    hip: f32,
}

impl Thorax {
    pub(super) fn new(plan: &Plan) -> Self {
        Self {
            kg: plan.mass,
            scale: plan.skin.size,
            hip: plan.hip,
        }
    }

    pub(super) fn lobes(self, mass: &Mass) -> &Mass {
        match mass.0 {
            "left lung" => &LEFT,
            "right lung" => &RIGHT,
            _ => mass,
        }
    }

    // Mitchell & Skinner (2009), table 2, and (2011), table 1, 46
    // postnatal animals. A solid myocardial equivalent at the library's
    // density, but inflated lung volume in litres, not wet lung mass.
    // Undo the final mesh scaling once, after applying the exponents.
    pub(super) fn volume(self, name: &str) -> Option<f32> {
        let m3 = match name {
            "heart" => 0.010 * self.kg.powf(0.90) / 1050.,
            "left lung" | "right lung" => {
                let left = 0.47;
                let share = if name == "left lung" { left } else { 1. - left };
                share * 0.091 * self.kg.powf(0.90) / 1000.
            }
            _ => return None,
        };
        Some(m3 / self.scale.powi(3))
    }

    // The chart presses abdominal points to the diaphragm along Z,
    // preserving their physical X,Y. Different source stations can have
    // different normalized coordinates for that same X,Y. Keep the lung
    // base cranial to their envelope, with a small interpolation margin.
    pub(super) fn lung_base(self, trunk: &Trunkful, mut p: Vec3, left: bool) -> Vec3 {
        let gap = 0.03 * trunk.unit;
        p.x = if left { p.x.max(gap) } else { p.x.min(-gap) };
        let margin = 0.002 * trunk.plan.hip;
        if p.z < trunk.z(trunk.chart.dome[0]) + margin {
            let back = trunk.z(trunk.chart.dome.into_iter().fold(0., f32::max));
            for i in 0..=32 {
                let z = back + (trunk.ends[1] - back) * i as f32 / 32.;
                let [floor, roof] = trunk.rise(z);
                let y = (p.y - floor) / (roof - floor);
                let x = p.x / trunk.wall(z, y);
                let edge = trunk.z(trunk.dome(x, y));
                p.z = p.z.max(z.min(edge) + margin);
            }
        }
        p
    }

    // The measured length is coronary band to apex, not the height
    // including the atria. The shape below is an envelope, with no
    // chambers or blood flow. The atrial widths and tilt are estimates.
    pub(super) fn heart(self, trunk: &Trunkful, grow: f32, k: f32) -> Vec<Flesh> {
        let base = trunk.at([4.1, 0.035, 0.56]);
        let axis = vec3(0.18, -0.94, -0.30).normalize();
        let s = self.kg.powf(0.29) * k / self.scale;
        let length = 0.034 * s;
        let radius = 0.027 * s * 0.5;
        let part = |a, b, ra, rb| Flesh {
            bone: 0,
            a,
            b,
            ra: radius * ra + grow,
            rb: radius * rb + grow,
            wide: 1.,
            soft: 0.14 * radius,
            flush: false,
        };
        let apex = base + axis * (length - 0.34 * radius);
        let auricle = |side| {
            let at = base + (Vec3::X * side * 0.56 - axis * 0.78) * radius;
            part(at, at - axis * radius * 0.36, 0.47, 0.31)
        };
        vec![part(base, apex, 1., 0.34), auricle(1.), auricle(-1.)]
    }

    // Tube radii are fractions of live hip height. Aortic measurements
    // across the muscularis: Maluf (2002), doi:10.1002/ar.10088, tables
    // 1 and 5, Masai bull 1980 (1172 kg). Isometric transfer to the cow,
    // taper and equal-area splitting of the pulmonary trunk are estimates.
    // The cervical diameters are head-up ultrasound from a single male
    // (doi:10.3390/ani12233348, table 1), not a postural pressure model.
    pub(super) fn line(self, line: Line) -> Line {
        // A common neck attachment keeps the paired jugulars seated
        // on the cranial cava while the head descends. Estimated offset.
        // The bovine mediastinal views in A Guided Tour of Veterinary
        // Anatomy (pp. 80-81) are topology proxies. Keep the cava ventral,
        // the arch to the animal's left of the trachea and both jugulars
        // outside the carotids. Offsets allow for flexion at the inlet.
        const INLET: super::Way = By(true, Trunk(NECK), 0., [0., -0.205, 0.051]);
        const ROOT: super::Way = In([3.6, 0., 0.64]);
        let radius = |mm: f32| mm * 0.0005 / self.hip;
        let bull = |mm| radius(mm) * (self.kg / 1172.).cbrt();
        match line.0 {
            "aorta" => (
                "aorta",
                Artery,
                false,
                // Midabdomen is the penultimate of seven equally spaced
                // spline keys. Continue the same taper to the iliacs.
                [bull(46.473), bull(19.099 - (46.473 - 19.099) / 5.)],
                &[
                    In([4.1, 0.03, 0.60]),
                    ROOT,
                    In([3.7, 0.27, 0.76]),
                    In([4.5, 0.38, 0.93]),
                    In([7., 0.29, 0.98]),
                    In([13., 0.05, 1.]),
                    In([19.6, 0.04, 1.]),
                ],
            ),
            "lung artery" => (
                "lung artery",
                Artery,
                true,
                [bull(40.744) / 2f32.sqrt(), bull(13.)],
                &[
                    In([4.1, 0.08, 0.60]),
                    In([4.6, 0.16, 0.70]),
                    In([5.8, 0.34, 0.68]),
                    In([8.4, 0.58, 0.74]),
                ],
            ),
            "carotid artery" => (
                "carotid artery",
                Artery,
                true,
                [radius(13.8), radius(13.9)],
                &[
                    ROOT,
                    In([1.0, 0.25, 0.63]),
                    By(true, Trunk(NECK), 0.4, [0.030, -0.124, 0.0]),
                    By(true, Trunk(NAPE), 0.30, [0.030, -0.088, 0.0]),
                    By(true, Trunk(HEAD), 0.10, [0.040, -0.060, 0.0]),
                ],
            ),
            "hollow vein, front" => (
                "hollow vein, front",
                Vein,
                false,
                line.3,
                &[
                    // Follow chest and neck alone. An abdominal anchor
                    // would couple the inlet to the back in flexion.
                    By(
                        true,
                        Trunk(super::bone::CHEST),
                        0.50,
                        [-0.029, -0.188, 0.002],
                    ),
                    By(true, Trunk(super::bone::CHEST), 0.73, [-0.020, -0.228, 0.0]),
                    By(true, Trunk(super::bone::CHEST), 0.84, [-0.023, -0.250, 0.0]),
                    INLET,
                ],
            ),
            "jugular vein" => (
                "jugular vein",
                Vein,
                true,
                [radius(4.6), radius(13.9)],
                &[
                    INLET,
                    By(true, Trunk(NECK), 0.16, [0.045, -0.155, 0.0]),
                    By(true, Trunk(NECK), 0.45, [0.050, -0.120, 0.0]),
                    By(true, Trunk(NAPE), 0.30, [0.056, -0.100, 0.0]),
                    By(true, Trunk(HEAD), 0.14, [0.060, -0.090, 0.0]),
                ],
            ),
            "windpipe" => {
                let r = radius(4.6 * self.kg.powf(0.33));
                ("windpipe", Airway, false, [r, r], line.4)
            }
            _ => line,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Head, Intent, Walker};

    #[test]
    fn giraffe_thorax_fits_at_live_mass() {
        for (scale, cell) in [(0.86, 0.010), (1., 0.007), (1.15, 0.010)] {
            let mut plan = Plan::giraffe(3);
            plan.scale(scale);
            let all = plan.innards(cell);
            let organ = |name| all.organs.iter().find(|o| o.name == name).unwrap();
            let heart = organ("heart").litres;
            let lungs = organ("left lung").litres + organ("right lung").litres;
            let m = plan.mass.powf(0.90);
            println!(
                "{:.1} kg, heart {heart:.3} L, lungs {lungs:.3} L",
                plan.mass
            );
            assert!((heart / (0.010 * m / 1.05) - 1.).abs() < 0.03);
            assert!((lungs / (0.091 * m) - 1.).abs() < 0.03);
            for (name, side) in [("left lung", 1.), ("right lung", -1.)] {
                for &i in &all.body.indices[organ(name).indices.clone()] {
                    assert!(all.body.vertices[i as usize].pos.x * side > 0.);
                }
            }
            let mut walker = Walker::new(&plan, Vec3::ZERO, 0.);
            for head in [Head::Easy, Head::Graze] {
                let intent = Intent {
                    head,
                    ..Intent::go(0.)
                };
                for _ in 0..600 {
                    walker.step(0.005, &intent, |_| 0.);
                }
                let posed = all.body.posed(&walker.pose());
                assert!(posed.iter().all(|(q, _, _)| q.is_finite()));
                let cava = &all.body.indices[organ("hollow vein, front").indices.clone()];
                for jugular in all.organs.iter().filter(|o| o.name == "jugular vein") {
                    let inlet = &all.body.indices[jugular.indices.clone()];
                    // Terminal rings taper to 5% of the shaft radius.
                    assert!(
                        inlet.iter().any(|&i| cava.iter().any(|&j| {
                            posed[i as usize].0.distance(posed[j as usize].0) < 0.002
                        }))
                    );
                }
            }
        }
    }
}
