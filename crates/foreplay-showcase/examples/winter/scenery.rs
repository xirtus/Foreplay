// SPDX-License-Identifier: GPL-3.0-only
//! Offline replay meshes in linear RGB. Keep the generators' world origins
//! for grounding, except for the sack, whose knot is the attachment point.

use bevy_math::Vec3;
use foreplay_flora::garden::{BarkSite, LandLod, LandPlant, Season, Style, Tissue};
use foreplay_quarry::{Lithology, StoneSpec, quarry};
use foreplay_terrain::landform::GameMap;
use serde_json::{Value, json};

#[path = "architecture.rs"]
mod architecture;

#[derive(Default)]
struct Mesh {
    pos: Vec<f64>,
    rgb: Vec<f64>,
    tri: Vec<u32>,
}

impl Mesh {
    // Quantize after moving into local space so JSON stays compact.
    fn push(&mut self, p: Vec3, c: Vec3) {
        self.pos.extend(
            p.to_array()
                .map(|v| f64::from((v * 10000.0).round()) / 10000.0),
        );
        self.rgb.extend(
            c.to_array()
                .map(|v| f64::from((v * 1000.0).round()) / 1000.0),
        );
    }

    fn export(self) -> Value {
        assert!(!self.pos.is_empty() && self.pos.len() == self.rgb.len());
        assert!(!self.tri.is_empty() && self.tri.len() % 3 == 0);
        assert!(self.tri.iter().all(|&i| (i as usize) < self.pos.len() / 3));
        json!({"pos":self.pos,"rgb":self.rgb,"tri":self.tri})
    }
}

// One instanced fir represents the grove. Weight its growing conditions by
// the map's tree cover so open roads and water contribute very little.
fn grove(map: &GameMap) -> BarkSite {
    let ground = &map.ground;
    let mut channels = [0.0_f64; 4];
    let mut weight = 0.0;
    for z in 0..ground.trees.height {
        for x in 0..ground.trees.width {
            let cover = f64::from(ground.trees.get_f32(x, z));
            if cover <= 0.0 {
                continue;
            }
            for (value, source) in channels.iter_mut().zip([
                &ground.sunlight,
                &ground.moisture,
                &ground.nutrients,
                &ground.weathering,
            ]) {
                *value += cover * f64::from(source.get_f32(x, z));
            }
            weight += cover;
        }
    }
    if weight == 0.0 {
        return BarkSite::default();
    }
    let [exposure, moisture, nutrients, weathering] = channels.map(|value| (value / weight) as f32);
    BarkSite {
        exposure,
        moisture,
        nutrients,
        weathering,
        ..Default::default()
    }
}

fn fir(site: BarkSite) -> Mesh {
    let mut style = Style::new(LandPlant::Fir);
    style.season = Season::Winter;
    style.bark_site = site;
    let tree = style.grow_within(465, LandLod::Distant, 12000);
    let mut mesh = Mesh::default();
    for v in tree.vertices {
        let snow = if v.tissue == Tissue::Leaf {
            ((v.normal[1] - 0.5) * 1.4).clamp(0.0, 0.7)
        } else {
            0.0
        };
        mesh.push(
            v.position.into(),
            Vec3::from(v.color).lerp(Vec3::new(0.72, 0.81, 0.9), snow),
        );
    }
    mesh.tri = tree.indices;
    mesh
}

fn branch() -> Mesh {
    let twig = tessera_scatter::undergrowth::twig_lod(10, 32, 0.0);
    let mut mesh = Mesh::default();
    for v in twig.vertices {
        let [x, y, z] = v.pos;
        mesh.push(
            Vec3::new(z, y, -x) * 10.0,
            Vec3::new(0.20, 0.135, 0.090) * (0.4 + 0.6 * v.aux),
        );
    }
    mesh.tri = twig.indices;
    mesh
}

fn rock() -> Mesh {
    let mut spec = StoneSpec::new(Lithology::Granite, Vec3::new(1.0, 0.72, 0.8), 11);
    spec.cells = 40;
    spec.wear = 0.30;
    spec.buried = 0.28;
    let stone = quarry(&spec).expect("granite recipe");
    let lod = &stone.lods[1.min(stone.lods.len() - 1)];
    let mut mesh = Mesh::default();
    for v in &lod.vertices {
        let [bed, fresh] = v.uv;
        let c =
            Vec3::new(0.19, 0.18, 0.175) * (0.65 + bed * 0.48 + fresh * 0.55) * (0.4 + 0.6 * v.aux);
        let snow = ((v.normal[1] - 0.52) * 2.0).clamp(0.0, 0.83);
        mesh.push(v.pos.into(), c.lerp(Vec3::new(0.76, 0.84, 0.93), snow));
    }
    mesh.tri = lod.indices.clone();
    mesh
}

fn sack() -> Mesh {
    // Benny Weimer, Poly Haven, CC0. See Rainline data/PROVENANCE.md.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../foreplay-player/src/bin/rainline/data/trashbag_1k.glb"
    );
    let bytes = std::fs::read(path).expect("read Rainline sack");
    sack_from_glb_bytes(&bytes).expect("Rainline sack")
}

fn sack_from_glb_bytes(bytes: &[u8]) -> Result<Mesh, String> {
    let glb = foreplay_assets::parse_gltf_from_slice_checked(bytes).map_err(|e| e.to_string())?;
    let blob = glb
        .blob
        .as_deref()
        .ok_or("Rainline sack GLB has no binary chunk")?;
    let part = glb
        .meshes()
        .next()
        .and_then(|m| m.primitives().next())
        .ok_or("Rainline sack GLB has no mesh primitive")?;
    let source = part
        .material()
        .pbr_metallic_roughness()
        .base_color_texture()
        .ok_or("Rainline sack GLB has no base color texture")?
        .texture()
        .source();
    let gltf::image::Source::View { view, .. } = source.source() else {
        return Err("Rainline sack base color texture must use a GLB buffer view".into());
    };
    let end = view
        .offset()
        .checked_add(view.length())
        .ok_or("Rainline sack image buffer view overflows")?;
    let slice = blob
        .get(view.offset()..end)
        .ok_or("Rainline sack image buffer view out of bounds")?;
    let map = image::load_from_memory(slice)
        .map_err(|e| format!("decode Rainline sack texture: {e}"))?
        .to_rgb8();
    let reader = part.reader(|_| Some(blob));
    let positions = reader
        .read_positions()
        .ok_or("Rainline sack primitive has no positions")?
        .map(Vec3::from)
        .collect::<Vec<_>>();
    let top = positions.iter().map(|p| p.y).fold(f32::MIN, f32::max);
    let bottom = positions.iter().map(|p| p.y).fold(f32::MAX, f32::min);
    let mut knot = Vec3::ZERO;
    let mut n = 0;
    for &p in positions.iter().filter(|p| p.y > top - 0.025) {
        knot += p;
        n += 1;
    }
    knot /= n as f32;
    knot.y = top;
    let mut mesh = Mesh::default();
    for (p, [u, v]) in positions.into_iter().zip(
        reader
            .read_tex_coords(0)
            .ok_or("Rainline sack primitive has no tex coords")?
            .into_f32(),
    ) {
        let x = (u.clamp(0.0, 1.0) * (map.width() - 1) as f32).round() as u32;
        let y = (v.clamp(0.0, 1.0) * (map.height() - 1) as f32).round() as u32;
        let c = map
            .get_pixel(x, y)
            .0
            .map(|v| (f32::from(v) / 255.0).powf(2.2));
        mesh.push((p - knot) * (0.45 / (top - bottom)), c.into());
    }
    mesh.tri = reader
        .read_indices()
        .ok_or("Rainline sack primitive has no indices")?
        .into_u32()
        .collect();
    Ok(mesh)
}

/// Export once per replay. The client can instance each prototype many times.
pub fn scenery(map: &GameMap) -> Value {
    let site = grove(map);
    json!({
        "tree":fir(site).export(),
        "rock":rock().export(),
        "cabin":architecture::cabin(site),
        "bag":sack().export(),
        "branch":branch().export()
    })
}

#[cfg(test)]
mod glb_guard_tests {
    use super::sack_from_glb_bytes;

    fn minimal_glb(json: &[u8]) -> Vec<u8> {
        let padded_len = (json.len() + 3) & !3;
        let total_len = 12 + 8 + padded_len;
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());
        out.extend_from_slice(&(padded_len as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(json);
        out.resize(total_len, b' ');
        out
    }

    #[test]
    fn sack_rejects_malformed_total_len_underflow_without_panic() {
        let mut bad = minimal_glb(br#"{"asset":{"version":"2.0"}}"#);
        bad[8..12].copy_from_slice(&8u32.to_le_bytes());
        let err = sack_from_glb_bytes(&bad)
            .expect_err("total_len=8 < 12 must return Err without panicking");
        assert!(err.contains("total_len"), "{err}");
    }
}
