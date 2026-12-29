// SPDX-License-Identifier: MPL-2.0
//! Bark at the growing site. A sampled site is a snapshot, so generating the
//! same tree again never advances weather or applies a second coat of dirt.

use super::LandLod;
use crate::rng::vnoise;
use bevy_math::Vec3;

/// Normalized terrain and weather channels used by the tree and shrub growers.
/// Use sunlight, moisture, nutrients and weathering from the local ground.
/// Wetness is a transient surface film. Leave it zero if a shader adds rain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BarkSite {
    pub exposure: f32,
    pub moisture: f32,
    pub nutrients: f32,
    pub weathering: f32,
    pub wetness: f32,
}

impl Default for BarkSite {
    fn default() -> Self {
        Self {
            exposure: 0.62,
            moisture: 0.55,
            nutrients: 0.5,
            weathering: 0.5,
            wetness: 0.0,
        }
    }
}

impl BarkSite {
    pub(super) fn bounded(self) -> Self {
        let unit = |v: f32| v.max(0.0).min(1.0);
        Self {
            exposure: unit(self.exposure),
            moisture: unit(self.moisture),
            nutrients: unit(self.nutrients),
            weathering: unit(self.weathering),
            wetness: unit(self.wetness),
        }
    }

    /// Coverage applies independently of the artist's explicit moss layer.
    pub(super) fn colour(self, base: Vec3, point: BarkPoint, seed: u32, lod: LandLod) -> Vec3 {
        let BarkPoint {
            position: p,
            normal,
            openness,
            radius_m,
        } = point;
        // Anchor all bands in stem space, without a seam around the back of
        // a ring. Coarser meshes keep the large pattern at the same locations.
        let u = 0.8 * p.x + 0.6 * p.z;
        let v = 0.8 * p.z - 0.6 * p.x;
        let broad = vnoise(u / 1.7, (p.y + 0.42 * v) / 2.4, seed ^ 0xfa31);
        let patches = if lod == LandLod::Distant {
            0.5
        } else {
            vnoise(v / 0.18, (p.y + 0.37 * u) / 0.32, seed ^ 0xa219)
        };
        let pores = if lod == LandLod::Near {
            vnoise((u + 0.28 * v) / 0.024, p.y / 0.083, seed ^ 0x1bd7)
        } else {
            0.5
        };
        // Thick trunk wood has had longer to age than the tips. A higher,
        // less occluded face receives more sky light and dries sooner.
        let age = self.weathering * (0.25 + 0.75 * (radius_m / 0.09).min(1.0));
        let sun = self.exposure * openness * (0.72 + 0.28 * normal.y);
        let fade = age * sun * (0.25 + 0.75 * broad);
        let grey = Vec3::splat(base.dot(Vec3::new(0.24, 0.68, 0.08)) * 1.20 + 0.035);
        let faded = base.lerp(grey, fade);
        // Damp recesses support mottled growth. Upward limbs collect water,
        // and splash from the forest floor reaches only the first meter.
        let root = (1.0 - p.y.max(0.0)).max(0.0);
        let damp = self.moisture * (1.0 - 0.70 * sun) * (0.55 + 0.45 * root.max(normal.y));
        let cover =
            (age * damp * (0.25 + 0.75 * self.nutrients) * (0.45 + 0.6 * broad + 0.95 * patches))
                .min(0.72);
        let lichen = Vec3::new(0.114, 0.153, 0.063) * (0.78 + 0.44 * patches);
        let grain = 1.0 + age * (pores - 0.5) * 0.36;
        let water = self.wetness * (0.21 + 0.15 * damp);
        faded.lerp(lichen, cover) * grain * (1.0 - water - 0.20 * root * damp)
    }
}

pub(super) struct BarkPoint {
    pub position: Vec3,
    pub normal: Vec3,
    pub openness: f32,
    pub radius_m: f32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::garden::{LandPlant, Style, Tissue};

    #[test]
    fn changing_site_reuses_the_same_fir_at_every_budget() {
        let mut style = Style::new(LandPlant::Fir);
        let dry = style;
        style.bark_site = BarkSite {
            wetness: 1.0,
            moisture: 0.9,
            weathering: 0.8,
            nutrients: 0.85,
            exposure: 0.3,
        };
        assert!(style.rough(Tissue::Wood) < dry.rough(Tissue::Wood));
        assert_eq!(style.rough(Tissue::Leaf), dry.rough(Tissue::Leaf));
        for lod in LandLod::ALL {
            let a = dry.grow_within(465, lod, 12000);
            let b = style.grow_within(465, lod, 12000);
            let c = style.grow_within(465, lod, 12000);
            assert_eq!(b, c);
            assert_eq!(a.indices, b.indices);
            assert_eq!(a.vertices.len(), b.vertices.len());
            let mut changed = 0;
            let mut leaves = 0;
            for (v, w) in a.vertices.iter().zip(&b.vertices) {
                assert_eq!(v.position, w.position);
                assert_eq!(v.normal, w.normal);
                if v.tissue == Tissue::Wood {
                    changed += usize::from(v.color != w.color);
                    assert!(w.color.into_iter().all(|n| n.is_finite() && n >= 0.0));
                } else {
                    assert_eq!(v, w);
                    leaves += 1;
                }
            }
            assert!(changed > 0 && leaves > 0);
            eprintln!(
                "{lod:?} changed {changed} bark vertices and preserved {leaves} canopy vertices"
            );
        }
    }

    #[test]
    fn fresh_bark_retains_species_colour_and_old_bark_tracks_its_site() {
        let base = Vec3::new(0.095, 0.065, 0.032);
        let sample = |site: BarkSite, lod| {
            site.colour(
                base,
                BarkPoint {
                    position: Vec3::new(0.34, 1.6, 0.07),
                    normal: Vec3::X,
                    openness: 0.9,
                    radius_m: 0.22,
                },
                17,
                lod,
            )
        };
        let fresh = BarkSite {
            weathering: 0.0,
            ..Default::default()
        };
        for lod in LandLod::ALL {
            assert_eq!(sample(fresh, lod), base);
        }
        let old = BarkSite {
            weathering: 1.0,
            ..fresh
        };
        let dry = sample(old, LandLod::Far);
        let rich = sample(
            BarkSite {
                nutrients: 1.0,
                ..old
            },
            LandLod::Far,
        );
        assert!(rich.y > dry.y);
        let shaded = sample(
            BarkSite {
                exposure: 0.0,
                ..old
            },
            LandLod::Far,
        );
        assert_ne!(shaded, dry);
        let wet = sample(
            BarkSite {
                wetness: 1.0,
                ..old
            },
            LandLod::Far,
        );
        assert!(wet.cmplt(dry).all());
        let [near, middle, far, distant] = LandLod::ALL.map(|lod| sample(old, lod));
        assert_ne!(near, middle);
        assert_eq!(middle, far);
        assert_ne!(far, distant);
        assert_ne!(distant, base);
    }
}
