// SPDX-License-Identifier: MPL-2.0
//! Ground colour that follows the layers under it.
//!
//! Bare rock shows the tone of its own bed, scree takes the colour of the cliff
//! above, streams leave pale gravel, and plants grow where the ground is
//! gentle, sheltered and damp.

use bevy_math::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

use super::{
    CarveOutput, RouteCarveOutput, concavity_mask, facing_mask, fill_rows, fractal, openness_mask,
    smoothstep,
};
use crate::{HeightField, MaskField, Result, noise::fold_seed_u64};

/// Palette family.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GroundLook {
    /// Red and cream sandstone with sage and juniper.
    #[default]
    RedCanyon,
    /// Grey limestone with grass, conifers and snow.
    Alpine,
    /// Banded clay with almost no plants.
    Badlands,
    /// Dark rock with green slopes.
    Highland,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GroundConfig {
    pub look: GroundLook,
    pub seed: u64,
    /// `0` is bare, `1` is the look's normal cover, up to `2`.
    pub plants: f32,
    pub snow_line_m: Option<f32>,
    /// Shaded side of the hills, `0` is +X and `90` is +Z.
    pub shade_azimuth_deg: f32,
}

impl Default for GroundConfig {
    fn default() -> Self {
        Self {
            look: GroundLook::RedCanyon,
            seed: 3,
            plants: 1.0,
            snow_line_m: None,
            shade_azimuth_deg: 90.0,
        }
    }
}

/// Layers under the surface. Any that are missing count as plain ground, so
/// land that was never carved can be painted too.
#[derive(Clone, Copy, Debug, Default)]
pub struct GroundLayers<'a> {
    pub soil_m: Option<&'a MaskField>,
    pub bed_tone: Option<&'a MaskField>,
    pub hardness: Option<&'a MaskField>,
    pub scree_m: Option<&'a MaskField>,
    pub channel: Option<&'a MaskField>,
    /// Road surface and shoulders; nothing grows there.
    pub road: Option<&'a MaskField>,
    /// Ground pressed hard by traffic.
    pub compaction: Option<&'a MaskField>,
    /// Ditches and gullies with bare, damp soil.
    pub washed: Option<&'a MaskField>,
    /// Wear of the smaller paths.
    pub trodden: Option<&'a MaskField>,
}

impl<'a> From<&'a CarveOutput> for GroundLayers<'a> {
    fn from(carved: &'a CarveOutput) -> Self {
        Self {
            soil_m: Some(&carved.soil_m),
            bed_tone: Some(&carved.bed_tone),
            hardness: Some(&carved.hardness),
            scree_m: Some(&carved.scree_m),
            channel: Some(&carved.channel),
            ..Default::default()
        }
    }
}

impl<'a> From<&'a RouteCarveOutput> for GroundLayers<'a> {
    fn from(formed: &'a RouteCarveOutput) -> Self {
        Self {
            road: Some(&formed.footprint),
            compaction: Some(&formed.compaction),
            washed: Some(&formed.washed),
            trodden: Some(&formed.trodden),
            ..Self::from(&formed.land)
        }
    }
}

/// Linear colour and cover weights, one value per cell.
#[derive(Clone, Debug, PartialEq)]
pub struct GroundOutput {
    pub albedo: Vec<Vec3>,
    pub roughness: MaskField,
    pub rock: MaskField,
    pub grass: MaskField,
    /// Ground where shrubs or trees belong; scatter reads this.
    pub trees: MaskField,
    pub snow: MaskField,
    pub openness: MaskField,
    pub moisture: MaskField,
    pub sunlight: MaskField,
    pub nutrients: MaskField,
    pub debris: MaskField,
    pub weathering: MaskField,
}

struct Palette {
    /// Rock tones from the first bed tone to the last, linear.
    rock: [Vec3; 6],
    soil: Vec3,
    dry: Vec3,
    lush: Vec3,
    gravel: Vec3,
    /// How far the steepest planted slope goes, degrees.
    steepest: f32,
    grass_cover: f32,
    tree_cover: f32,
    /// How much of the bed tone shows through on gentle ground.
    stain: f32,
}

const fn c(r: f32, g: f32, b: f32) -> Vec3 {
    Vec3::new(r, g, b)
}

const fn palette(look: GroundLook) -> Palette {
    match look {
        GroundLook::RedCanyon => Palette {
            rock: [
                c(0.36, 0.12, 0.055),
                c(0.50, 0.21, 0.105),
                c(0.62, 0.44, 0.29),
                c(0.42, 0.145, 0.07),
                c(0.55, 0.31, 0.18),
                c(0.29, 0.105, 0.065),
            ],
            soil: c(0.36, 0.185, 0.10),
            dry: c(0.27, 0.215, 0.115),
            lush: c(0.12, 0.15, 0.055),
            gravel: c(0.42, 0.31, 0.22),
            steepest: 40.0,
            grass_cover: 0.55,
            tree_cover: 0.55,
            stain: 0.65,
        },
        GroundLook::Alpine => Palette {
            rock: [
                c(0.25, 0.245, 0.235),
                c(0.34, 0.325, 0.30),
                c(0.20, 0.20, 0.205),
                c(0.39, 0.37, 0.335),
                c(0.28, 0.265, 0.245),
                c(0.225, 0.215, 0.205),
            ],
            soil: c(0.13, 0.10, 0.07),
            dry: c(0.17, 0.165, 0.065),
            lush: c(0.075, 0.115, 0.032),
            gravel: c(0.33, 0.32, 0.30),
            steepest: 46.0,
            grass_cover: 1.0,
            tree_cover: 0.95,
            stain: 0.25,
        },
        GroundLook::Badlands => Palette {
            rock: [
                c(0.50, 0.42, 0.32),
                c(0.40, 0.20, 0.13),
                c(0.58, 0.51, 0.41),
                c(0.27, 0.23, 0.22),
                c(0.47, 0.29, 0.18),
                c(0.36, 0.33, 0.30),
            ],
            soil: c(0.42, 0.34, 0.25),
            dry: c(0.33, 0.29, 0.16),
            lush: c(0.17, 0.18, 0.08),
            gravel: c(0.52, 0.46, 0.37),
            steepest: 24.0,
            grass_cover: 0.7,
            tree_cover: 0.12,
            stain: 0.85,
        },
        GroundLook::Highland => Palette {
            rock: [
                c(0.115, 0.112, 0.11),
                c(0.165, 0.155, 0.14),
                c(0.095, 0.095, 0.10),
                c(0.19, 0.175, 0.155),
                c(0.135, 0.125, 0.115),
                c(0.105, 0.10, 0.098),
            ],
            soil: c(0.085, 0.062, 0.04),
            dry: c(0.20, 0.165, 0.06),
            lush: c(0.075, 0.125, 0.028),
            gravel: c(0.17, 0.165, 0.155),
            steepest: 52.0,
            grass_cover: 1.0,
            tree_cover: 0.4,
            stain: 0.15,
        },
    }
}

fn tone(colours: &[Vec3; 6], t: f32) -> Vec3 {
    let at = t.clamp(0.0, 1.0) * 5.0;
    let i = (at as usize).min(4);
    colours[i].lerp(colours[i + 1], at - i as f32)
}

/// Colour `surface` from the layers of [`super::carve_bedrock`]. The surface may
/// have been eroded further after carving.
pub fn paint_ground(
    surface: &HeightField,
    layers: GroundLayers<'_>,
    config: &GroundConfig,
) -> Result<GroundOutput> {
    let (w, h) = (surface.width, surface.height);
    for mask in [
        layers.soil_m,
        layers.bed_tone,
        layers.hardness,
        layers.scree_m,
        layers.channel,
        layers.road,
        layers.compaction,
        layers.washed,
        layers.trodden,
    ]
    .into_iter()
    .flatten()
    {
        if mask.width != w || mask.height != h {
            return Err(crate::TerrainError::DimensionMismatch {
                expected_w: w,
                expected_h: h,
                got_w: mask.width,
                got_h: mask.height,
            });
        }
    }
    let read = |mask: Option<&MaskField>, x, z, plain| mask.map_or(plain, |m| m.get_f32(x, z));
    let colours = palette(config.look);
    let openness = openness_mask(surface, 160.0)?;
    let hollows = concavity_mask(surface, 24.0)?;
    let shade = facing_mask(surface, config.shade_azimuth_deg, 100.0)?;
    let seed = fold_seed_u64(config.seed);
    let plants = config.plants.clamp(0.0, 2.0);

    #[derive(Clone, Copy, Default)]
    struct Cell {
        albedo: Vec3,
        roughness: f32,
        rock: f32,
        grass: f32,
        trees: f32,
        snow: f32,
        moisture: f32,
        sunlight: f32,
        nutrients: f32,
        debris: f32,
        weathering: f32,
    }
    let mut cells = vec![Cell::default(); surface.data.len()];
    fill_rows(w as usize, &mut cells, |z, row| {
        let z = z as u32;
        for (x, out) in row.iter_mut().enumerate() {
            let x = x as u32;
            let at: Vec2 = surface.cell_world_pos(x, z);
            let height = surface.data[z as usize * w as usize + x as usize];
            let slope = surface.slope_degrees_at_cell(x, z);
            let patch = fractal(at.x, at.y, 70.0, 4, seed);
            let fine = fractal(at.x, at.y, 9.0, 3, seed ^ 0x99);
            let scree = smoothstep(0.15, 1.2, read(layers.scree_m, x, z, 0.0));
            let water = read(layers.channel, x, z, 0.0);
            let hollow = hollows.get_f32(x, z);
            let shaded = shade.get_f32(x, z);

            let rock = smoothstep(34.0, 47.0, slope + 6.0 * fine);
            // Strong beds weather pale and weak ones keep their stain.
            let hard = read(layers.hardness, x, z, 0.5);
            let bed = tone(&colours.rock, read(layers.bed_tone, x, z, 0.4)) * (0.72 + 0.5 * hard);
            // Runs of desert varnish and dust keep a single bed from looking flat.
            let bed = bed * (1.0 + 0.30 * patch + 0.22 * fine);
            let soil = colours.soil.lerp(bed, colours.stain);
            let mut albedo = soil.lerp(bed, rock);
            let rubble = (bed * 0.55 + colours.soil * 0.45) * (1.0 + 0.35 * fine);
            albedo = albedo.lerp(rubble, scree * 0.85);

            // Dimensionless site suitability, not a second hydrology solver.
            // Fine sediments collect in hollows. Loose blocks drain quickly.
            let light = (openness.get_f32(x, z) * (1.0 - 0.55 * shaded)).clamp(0.0, 1.0);
            let soil_depth = read(layers.soil_m, x, z, 0.18).max(0.0);
            let roots = soil_depth / (soil_depth + 0.24);
            let fines = ((1.0 - hard) * 0.30 + roots * 0.52 + hollow * 0.18).clamp(0.0, 1.0);
            let traffic = read(layers.compaction, x, z, 0.0).clamp(0.0, 1.0);
            let wash = read(layers.washed, x, z, 0.0).clamp(0.0, 1.0);
            let damp = (0.32 + 0.30 * fines - 0.15 * scree - 0.09 * light + 0.14 * wash
                - 0.16 * traffic
                + 0.35 * shaded
                + 1.3 * (hollow - 0.5)
                + 0.5 * smoothstep(0.02, 0.5, water)
                + 0.36 * patch)
                .clamp(0.0, 1.0);
            let nutrients = ((0.26 + 0.74 * fines)
                * (1.0 - 0.58 * wash)
                * (1.0 - 0.62 * traffic)
                * (1.0 - 0.58 * scree)
                * (0.65 + 0.35 * damp))
                .clamp(0.0, 1.0);
            let weathering = ((1.0 - hard) * 0.42 + damp * 0.34 + wash * 0.24).clamp(0.0, 1.0);
            let gentle = 1.0 - smoothstep(colours.steepest - 12.0, colours.steepest, slope);
            let grass = (gentle
                * (0.52 + 0.48 * nutrients)
                * (0.64 + 0.36 * light)
                * colours.grass_cover
                * plants
                * smoothstep(0.02, 0.5, damp + 0.2)
                * (1.0 - 0.75 * scree))
                .clamp(0.0, 1.0);
            let trees = (gentle
                * (0.34 + 0.66 * nutrients)
                * (0.68 + 0.32 * light)
                * colours.tree_cover
                * plants
                * smoothstep(0.36, 0.72, damp)
                * (1.0 - 0.5 * scree))
                .clamp(0.0, 1.0);
            albedo = albedo.lerp(
                colours.dry.lerp(colours.lush, damp) * (1.0 + 0.3 * fine),
                grass,
            );

            let bar = smoothstep(0.15, 0.55, water) * (1.0 - smoothstep(20.0, 34.0, slope));
            albedo = albedo.lerp(colours.gravel * (1.0 + 0.25 * fine), bar * 0.8);

            let snow = config.snow_line_m.map_or(0.0, |line| {
                let level = height + 45.0 * patch + 55.0 * (shaded - 0.4) + 90.0 * (hollow - 0.5);
                smoothstep(line - 25.0, line + 35.0, level)
                    * (1.0 - smoothstep(43.0, 56.0, slope + 6.0 * fine))
            });
            // Ditches and gullies show wet soil; the road shows pressed soil and
            // the stone it was built from, palest where wheels keep it clean.
            let washed = smoothstep(0.05, 0.6, read(layers.washed, x, z, 0.0));
            albedo = albedo.lerp(soil * (0.62 + 0.15 * fine), washed * 0.8);
            let road = read(layers.road, x, z, 0.0);
            let pressed = read(layers.compaction, x, z, 0.0);
            let snow = snow * (1.0 - 0.8 * road);
            let track =
                (colours.gravel * 0.35 + soil * 0.95) * (0.78 + 0.5 * pressed + 0.14 * fine);
            albedo = albedo.lerp(track, road);
            // Feet and tyres wear through grass to soil; on rock they only leave dust.
            let path = read(layers.trodden, x, z, 0.0);
            let worn = smoothstep(0.06, 0.75, path);
            // Packed ground is smooth and dusty, so it reads paler than its surroundings.
            let dust = (colours.gravel * 0.45 + soil * 0.75 + colours.dry * 0.15)
                * (1.05 + 0.45 * pressed + 0.14 * fine);
            // Kicked-out dirt lies darker along both edges.
            let edge = smoothstep(0.0, 0.05, path) * (1.0 - smoothstep(0.06, 0.3, path));
            albedo *= 1.0 - 0.28 * edge;
            albedo = albedo.lerp(dust, worn * (0.92 - 0.15 * rock));
            // Trees never stand in a path; grass closes in on the faint ones.
            let open_way = 1.0 - smoothstep(0.0, 0.03, path);
            let bare = (1.0 - road) * (1.0 - 0.8 * washed) * (1.0 - worn);
            albedo = albedo.lerp(Vec3::new(0.80, 0.83, 0.87), snow);
            *out = Cell {
                albedo: albedo.max(Vec3::splat(0.01)),
                moisture: damp,
                sunlight: light,
                nutrients,
                weathering,
                debris: (scree * (0.55 + 0.45 * hard) + bar * 0.35).clamp(0.0, 1.0)
                    * bare
                    * (1.0 - snow),
                roughness: 0.92 - 0.07 * weathering - 0.12 * rock - 0.25 * snow - 0.10 * pressed,
                rock: rock * (1.0 - snow) * (1.0 - road),
                grass: grass * (1.0 - snow) * (1.0 - bar) * bare,
                trees: trees * open_way * (1.0 - snow) * (1.0 - bar) * (1.0 - rock) * bare,
                snow,
            };
        }
    });
    // Resolve competition from an immutable canopy snapshot. This is
    // independent of tile traversal and never colonises a cleared cell.
    let canopy: Vec<_> = cells.iter().map(|c| c.trees).collect();
    let radius = (3.0 / surface.cell_size).round().clamp(1.0, 16.0) as usize;
    let w0 = w as usize;
    let strength = (4.0 / surface.cell_size).min(1.0);
    fill_rows(w0, &mut cells, |z, row| {
        for (x, c) in row.iter_mut().enumerate() {
            let z0 = z.saturating_sub(radius);
            let z1 = (z + radius).min(h as usize - 1);
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius).min(w0 - 1);
            let shade = (canopy[z0 * w0 + x]
                + canopy[z1 * w0 + x]
                + canopy[z * w0 + x0]
                + canopy[z * w0 + x1])
                * 0.25
                * strength;
            c.trees *= 1.0 - 0.28 * shade;
            c.grass *= 1.0 - 0.55 * shade - 0.20 * c.trees;
            c.sunlight *= 1.0 - 0.52 * shade;
            c.albedo *= 1.0 - 0.16 * shade;
        }
    });
    let layer = |name: &str, f: fn(&Cell) -> f32| {
        MaskField::from_f32(name, w, h, cells.iter().map(f).collect())
    };
    Ok(GroundOutput {
        roughness: layer("ground_roughness", |c| c.roughness)?,
        rock: layer("ground_rock", |c| c.rock)?,
        grass: layer("ground_grass", |c| c.grass)?,
        trees: layer("ground_trees", |c| c.trees)?,
        snow: layer("ground_snow", |c| c.snow)?,
        albedo: cells.iter().map(|c| c.albedo).collect(),
        openness,
        moisture: layer("ground_moisture", |c| c.moisture)?,
        sunlight: layer("ground_sunlight", |c| c.sunlight)?,
        nutrients: layer("ground_nutrients", |c| c.nutrients)?,
        debris: layer("ground_debris", |c| c.debris)?,
        weathering: layer("ground_weathering", |c| c.weathering)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plants_keep_off_cliffs_and_snow_lies_above_its_line() {
        let mut land = HeightField::new(160, 160, Vec2::ZERO, 2.0).unwrap();
        for z in 0..160 {
            for x in 0..160 {
                // Level ground, a 68 degree face, then a high plateau.
                land.set(x, z, ((x as f32 - 70.0) * 5.0).clamp(0.0, 100.0));
            }
        }
        let config = GroundConfig {
            look: GroundLook::Alpine,
            snow_line_m: Some(50.0),
            ..Default::default()
        };
        let out = paint_ground(&land, GroundLayers::default(), &config).unwrap();
        let mean = |mask: &MaskField, from: u32, to: u32| {
            let sum: f32 = (from..to)
                .flat_map(|x| (20..140).map(move |z| (x, z)))
                .map(|(x, z)| mask.get_f32(x, z))
                .sum();
            sum / ((to - from) * 120) as f32
        };
        assert!(mean(&out.grass, 10, 60) > 0.4);
        assert!(mean(&out.grass, 75, 87) < 0.01 && mean(&out.trees, 75, 87) < 0.01);
        assert!(mean(&out.rock, 75, 87) > 0.95);
        assert!(mean(&out.snow, 100, 150) > 0.7 && mean(&out.snow, 10, 60) < 0.05);
        let wrong = MaskField::new_f32("scree_m", 8, 8, 0.0).unwrap();
        let layers = GroundLayers {
            scree_m: Some(&wrong),
            ..Default::default()
        };
        assert!(paint_ground(&land, layers, &config).is_err());
    }
}
