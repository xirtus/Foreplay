// SPDX-License-Identifier: GPL-3.0-only
//! Offline replay meshes in linear RGB. Keep the generators' world origins
//! for grounding, except for the sack, whose knot is the attachment point.

use bevy_math::Vec3;
use foreplay_flora::garden::{BarkSite, LandLod, LandPlant, Season, Style, Tissue};
use foreplay_quarry::{Lithology, StoneSpec, quarry};
use foreplay_snow::{Detail, Snow, play::env::Env};
use foreplay_terrain::landform::GameMap;
use serde_json::{Value, json};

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

fn fir(map: &GameMap) -> Mesh {
    let mut style = Style::new(LandPlant::Fir);
    style.season = Season::Winter;
    style.bark_site = grove(map);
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

fn cabin() -> Mesh {
    let mut snow = Snow::new(Detail::BROWSER);
    snow.f.thaw = 1.0;
    snow.reset(-5.0);
    let env = Env::new(&mut snow);
    let mut mesh = Mesh::default();
    let [wood, stone, panes, roof, _ice] = env.cabin_meshes();
    let origin = Vec3::new(-7.0, snow.f.ground_h(-7.0, -11.9), -14.1);
    // Small icicles have a high triangle cost and are subpixel at replay distance.
    for (k, part) in [wood, stone, panes, roof].into_iter().enumerate() {
        let base = (mesh.pos.len() / 3) as u32;
        for v in part.v.chunks_exact(8) {
            let p = Vec3::new(v[0], v[1], v[2]) - origin;
            let c = match k {
                0 => Vec3::new(0.27, 0.165, 0.095) * v[7],
                1 => Vec3::new(0.20, 0.20, 0.21) * v[7],
                2 => Vec3::new(1.0, 0.59, 0.21),
                _ => Vec3::new(0.80, 0.88, 0.98) * (0.84 + 0.16 * v[6].clamp(0.0, 1.0)),
            };
            mesh.push(p, c);
        }
        mesh.tri.extend(part.i.iter().map(|&i| base + i));
    }
    mesh
}

fn sack() -> Mesh {
    // Benny Weimer, Poly Haven, CC0. See Rainline data/PROVENANCE.md.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../foreplay-player/src/bin/rainline/data/trashbag_1k.glb"
    );
    let glb = gltf::Gltf::open(path).expect("Rainline sack");
    let blob = glb.blob.as_deref().unwrap();
    let part = glb.meshes().next().unwrap().primitives().next().unwrap();
    let source = part
        .material()
        .pbr_metallic_roughness()
        .base_color_texture()
        .unwrap()
        .texture()
        .source();
    let gltf::image::Source::View { view, .. } = source.source() else {
        unreachable!()
    };
    let map = image::load_from_memory(&blob[view.offset()..view.offset() + view.length()])
        .unwrap()
        .to_rgb8();
    let reader = part.reader(|_| Some(blob));
    let positions = reader
        .read_positions()
        .unwrap()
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
    for (p, [u, v]) in positions
        .into_iter()
        .zip(reader.read_tex_coords(0).unwrap().into_f32())
    {
        let x = (u.clamp(0.0, 1.0) * (map.width() - 1) as f32).round() as u32;
        let y = (v.clamp(0.0, 1.0) * (map.height() - 1) as f32).round() as u32;
        let c = map
            .get_pixel(x, y)
            .0
            .map(|v| (f32::from(v) / 255.0).powf(2.2));
        mesh.push((p - knot) * (0.45 / (top - bottom)), c.into());
    }
    mesh.tri = reader.read_indices().unwrap().into_u32().collect();
    mesh
}

/// Export once per replay. The client can instance each prototype many times.
pub fn scenery(map: &GameMap) -> Value {
    json!({"tree":fir(map).export(),"rock":rock().export(),"cabin":cabin().export(),"bag":sack().export(),"branch":branch().export()})
}
