//! Bake the existing Genny Snow cast for portable playback. No cloth or
//! anatomy solver is required in the viewer. Matrices are column-major.
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_motion::{duo::Build, skeleton::Globals};
use foreplay_people::{
    Expression, FaceMuscles, Legs, Sleeves,
    loose::{LooseGarment, Piece},
    playing::Athlete,
};
use foreplay_showcase::play::{gloves::Gloves, people::GamePerson};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

struct Part {
    pos: Vec<Vec3>,
    color: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
    cell: f32,
}

#[derive(Default)]
struct Mesh {
    pos: Vec<Vec3>,
    color: Vec<Vec3>,
    indices: Vec<u32>,
    remap: Vec<Vec<u32>>,
    material: Vec<u8>,
}

impl Mesh {
    // Collapse vertices per garment so different dyes and overlapping
    // layers never weld. Average the original samples inside each cell.
    fn append(&mut self, p: &Part, scale: f32) {
        let mut ids = HashMap::new();
        let mut cells = Vec::new();
        let mut faces = HashSet::new();
        let mut map = vec![u32::MAX; p.pos.len()];
        let mut index = |i: u32| {
            let i = i as usize;
            if map[i] != u32::MAX {
                return map[i];
            }
            let v = p.pos[i];
            let key = (v / (p.cell * scale)).floor().as_ivec3();
            let k = *ids.entry(key).or_insert_with(|| {
                let k = cells.len();
                cells.push((Vec3::ZERO, Vec3::ZERO, 0.0f32));
                k
            });
            cells[k].0 += v;
            cells[k].1 += p.color[i];
            cells[k].2 += 1.0;
            map[i] = k as u32;
            k as u32
        };
        let start = self.pos.len() as u32;
        for face in &p.triangles {
            let t = face.map(&mut index);
            let mut key = t;
            key.sort_unstable();
            if key[0] != key[1] && key[1] != key[2] && faces.insert(key) {
                self.indices.extend(t.map(|i| start + i));
            }
        }
        self.remap.push(
            map.into_iter()
                .map(|i| if i == u32::MAX { i } else { i + start })
                .collect(),
        );
        for (v, c, n) in cells {
            self.pos.push(v / n);
            self.color.push(c / n);
        }
    }
}

// Skin by distance to the limb segments of this actor's measured bind
// pose. The parent drives the segment. Keep the four strongest influences.
fn influences(p: Vec3, build: &Build, bind: &Globals) -> ([u8; 4], [f32; 4]) {
    let mut strength = [0.0f32; 64];
    let sk = &build.sk;
    for (j, parent) in sk.parents.iter().enumerate() {
        let Some(i) = *parent else { continue };
        let a = bind.pos[i];
        // Below the seat there is no contribution from the other leg.
        // Enforce this even where inner thighs are nearly touching.
        // Blend across the connected seat so the crotch seam stretches
        // gradually instead of switching leg influence at its centre.
        let side = if a.x * p.x < 0.0 {
            let u = ((p.y - bind.pos[0].y) / build.size + 0.26) / 0.13;
            let u = u.clamp(0.0, 1.0);
            u * u * (3.0 - 2.0 * u)
        } else {
            1.0
        };
        let axis = bind.pos[j] - a;
        let foot = a + axis * ((p - a).dot(axis) / axis.length_squared().max(1e-9)).clamp(0.0, 1.0);
        let d2 = p.distance_squared(foot);
        let radius = 0.047 * build.size;
        strength[i] = strength[i].max(side * (d2 + radius * radius).recip().powi(3));
    }
    let mut weights = [0.0; 4];
    let ids = std::array::from_fn(|i| {
        let j = (0..sk.len())
            .max_by(|a, b| strength[*a].total_cmp(&strength[*b]))
            .unwrap();
        weights[i] = strength[j];
        strength[j] = 0.0;
        j as u8
    });
    let total = weights.iter().sum::<f32>();
    (ids, weights.map(|w| w / total))
}

pub fn export() -> Value {
    let name = "Mateo";
    let mut person = GamePerson::named_in(name, 700, |o| {
        o.plain = false;
        o.barefoot = false;
        o.sleeves = Sleeves::Long;
        o.legs = Legs::Long;
    })
    .expect("Genny snow cast member");
    person.pose_expression(&FaceMuscles::default());
    let mut athlete = Athlete::new(&person.person).expect("Genny biped");
    let build = athlete.build().clone();
    // Bind with the legs apart. In a narrow stance the loose trouser
    // cuffs overlap, so voxel reduction can weld one shin to the other.
    // Use this same pose for the original Genny mesh and inverse binds.
    let mut bind = Build::upright(&build.sk, build.size);
    let mut rotations = vec![Quat::IDENTITY; build.sk.len()];
    rotations[build.sk.find(&["LeftLeg"]).unwrap()] = Quat::from_rotation_z(0.24);
    rotations[build.sk.find(&["RightLeg"]).unwrap()] = Quat::from_rotation_z(-0.24);
    build.sk.fk(bind.pos[0], &rotations, &mut bind);
    let pose = athlete.pose(&bind, Default::default());
    let skin = person.person.pose(&pose).expect("upright skin");
    let mut parts = Vec::new();
    let clothes = LooseGarment::outfit(&person.person);
    assert_eq!(clothes.len(), 3, "complete outfit required");
    for mut garment in clothes {
        let color = match garment.piece {
            Piece::Shirt => Vec3::new(0.95, 0.16, 0.03),
            Piece::Trousers => Vec3::new(0.022, 0.070, 0.17),
            Piece::Shoes => Vec3::new(0.04, 0.03, 0.022),
        };
        garment.step(&skin, 1. / 60.);
        let (pos, _) = garment.mesh();
        parts.push(Part {
            color: vec![color; pos.len()],
            pos,
            triangles: garment.triangles,
            cell: if garment.piece == Piece::Shoes {
                0.014
            } else {
                0.028
            },
        });
    }
    let gloves = Gloves::new(&person.person);
    let tris = person.person.triangles();
    let (pos, _) = gloves.on(&skin, tris);
    parts.push(Part {
        color: vec![Vec3::new(0.023, 0.045, 0.073); pos.len()],
        pos,
        triangles: gloves.tris(tris).collect(),
        cell: 0.012,
    });
    let (at, turn) = athlete.skull();
    person.let_hair_fall(turn);
    let [head, face, hair] = person.draws(&skin, at, turn, Mat4::IDENTITY);
    let collar = bind.pos[build.sk.find(&["Neck1"]).unwrap()].y - 0.035 * build.size;
    let head_part = parts.len();
    for (i, d) in [head, face, hair].iter().enumerate() {
        let pos: Vec<_> = d
            .mesh
            .vertices
            .iter()
            .map(|v| d.model.transform_point3(v.pos.into()))
            .collect();
        let color = d
            .mesh
            .vertices
            .iter()
            .map(|v| {
                if i == 0 {
                    let rgb = |shift: u32| (((v.aux as u32 >> shift) & 255) as f32 / 255.).powi(2);
                    Vec3::new(rgb(0), rgb(8), rgb(16))
                } else {
                    Vec3::from_slice(&v.color[..3])
                }
            })
            .collect();
        let triangles = d
            .mesh
            .indices
            .chunks_exact(3)
            .filter(|t| {
                i != 0
                    || t.iter().all(|k| {
                        let p = pos[*k as usize];
                        p.y > collar && p.x.abs() < 0.16 * build.size
                    })
            })
            .map(|t| [t[0], t[1], t[2]])
            .collect();
        parts.push(Part {
            pos,
            color,
            triangles,
            cell: [0.009, 0.005, 0.005][i],
        });
    }
    let mut mesh = Mesh::default();
    let mut scale = 0.42;
    for _ in 0..12 {
        mesh = Mesh::default();
        for part in &parts {
            let kind = match mesh.remap.len() {
                i if i == head_part => 2,     // skin
                i if i == head_part + 1 => 1, // eyes
                i if i == head_part + 2 => 3, // hair
                _ => 0,                       // cloth
            };
            mesh.append(part, scale);
            mesh.material.resize(mesh.pos.len(), kind);
        }
        if mesh.indices.len() <= 300_000 {
            break;
        }
        scale *= 1.12;
    }
    // Reuse the neutral LOD's exact vertex clusters for every expression.
    // Re-clustering a posed face would reorder the eyelids and break morphs.
    let mut morphs = serde_json::Map::new();
    let mut delta = vec![(Vec3::ZERO, Vec3::ZERO, 0_u32); mesh.pos.len()];
    for (key, expression) in controls() {
        person.pose_expression(&expression);
        let skin = person.person.pose(&pose).expect("facial pose");
        let draws = person.draws(&skin, at, turn, Mat4::IDENTITY);
        delta.fill((Vec3::ZERO, Vec3::ZERO, 0));
        for (k, draw) in draws.iter().take(2).enumerate() {
            let part = &parts[head_part + k];
            let map = &mesh.remap[head_part + k];
            assert_eq!(draw.mesh.vertices.len(), map.len());
            for (j, (&index, vertex)) in map.iter().zip(&draw.mesh.vertices).enumerate() {
                if index == u32::MAX {
                    continue;
                }
                let item = &mut delta[index as usize];
                item.0 += draw.model.transform_point3(vertex.pos.into()) - part.pos[j];
                // Persona turns each iris by resampling the eye colour on
                // the existing globe. This is independent of lid motion.
                if k == 1 {
                    item.1 += Vec3::from_slice(&vertex.color[..3]) - part.color[j];
                }
                item.2 += 1;
            }
        }
        let mut sparse = Vec::new();
        for (j, &(d, c, n)) in delta.iter().enumerate() {
            if n == 0 {
                continue;
            }
            let (d, c) = (d / n as f32, c / n as f32);
            if d.length_squared() < 1e-9 && c.length_squared() < 1e-6 {
                continue;
            }
            sparse.push(j as f32);
            sparse.extend(d.to_array().map(|v| (v * 100_000.0).round() / 100_000.0));
            sparse.extend(c.to_array().map(|v| (v * 10_000.0).round() / 10_000.0));
        }
        assert!(sparse.iter().all(|v| v.is_finite()));
        morphs.insert(key.to_string(), json!(sparse));
    }
    let mut joints = Vec::new();
    let mut weights = Vec::new();
    for &v in &mesh.pos {
        let (js, ws) = influences(v, &build, &bind);
        joints.extend(js);
        weights.extend(ws);
    }
    let inverse: Vec<_> = bind
        .pos
        .iter()
        .zip(&bind.rot)
        .flat_map(|(&p, &r)| {
            Mat4::from_rotation_translation(r, p)
                .inverse()
                .to_cols_array()
        })
        .collect();
    let packed = |vs: Vec<Vec3>| {
        vs.into_iter()
            .flat_map(|p| p.to_array().map(|x| (x * 10000.).round() / 10000.))
            .collect::<Vec<_>>()
    };
    assert!(mesh.indices.len() <= 300_000 && !mesh.indices.is_empty());
    assert!(mesh.pos.iter().all(|p| p.is_finite()));
    assert!(
        weights
            .chunks_exact(4)
            .all(|w| (w.iter().sum::<f32>() - 1.).abs() < 1e-5)
    );
    json!({"material":mesh.material,"morphs":morphs,"name":name,"positions":packed(mesh.pos),"colors":packed(mesh.color),"indices":mesh.indices,"joints":joints,"weights":weights,"inverseBind":inverse,"names":build.sk.names})
}

/// Genny muscle controls. Each endpoint is sampled independently of time.
fn controls() -> [(&'static str, FaceMuscles); 8] {
    let look = |x, y| FaceMuscles {
        look_side: [x; 2],
        look_up: [y; 2],
        ..Default::default()
    };
    [
        (
            "blink",
            FaceMuscles {
                blink: [1.; 2],
                ..Default::default()
            },
        ),
        (
            "breath",
            FaceMuscles {
                jaw_open: 0.20,
                nostril_flare: [0.15; 2],
                ..Default::default()
            },
        ),
        ("smile", Expression::Smile.muscles()),
        (
            "strain",
            FaceMuscles {
                corrugator: [0.55; 2],
                orbicularis_oculi: [0.38; 2],
                lip_tighten: [0.36; 2],
                ..Default::default()
            },
        ),
        ("left", look(1.0, 0.0)),
        ("right", look(-1.0, 0.0)),
        ("up", look(0.0, 1.0)),
        ("down", look(0.0, -1.0)),
    ]
}

#[cfg(all(test, feature = "snowfield"))]
mod tests {
    use super::*;
    use foreplay_motion::wade::{Approach, Wader, Wading, Wish};
    use foreplay_showcase::play::{flesh::GameFlesh, snow_cast::snow_flesh};

    #[test]
    fn loaded_flex_reaches_skin_and_long_sleeve_at_the_same_pose() {
        let mut actor = GamePerson::named_in("Mateo", 64, |o| {
            o.plain = false;
            o.barefoot = false;
            o.sleeves = Sleeves::Long;
            o.legs = Legs::Long;
        })
        .unwrap();
        let mut worker = GameFlesh::new(&actor.person);
        worker.in_step = true;
        actor.flesh = Some(worker);
        let mut athlete = Athlete::new(&actor.person).unwrap();
        let snow = |_: f32, _: f32, _: f32| 0.0;
        let mut walk = Wader::new(athlete.build().clone(), Vec3::ZERO, 0.0, &snow, 77);
        walk.anticipate(Approach {
            load_kg: [0.0, 9.0],
            grip: 0.3,
            ..Default::default()
        });
        let mut w = Wading::default();
        for _ in 0..120 {
            walk.step(1.0 / 120.0, &Wish::default(), &snow, &mut w);
        }
        let pose = athlete.pose(&w.body, w.fingers);
        let (at, turn) = athlete.skull();
        let mut active = actor.lay(&pose, at, turn).unwrap();
        let mut relaxed = active.clone();
        let mut baseline = w.clone();
        baseline.flex = Default::default();
        // The bones, mass, hand position and garment are identical.
        // A one-second cut clears soft-tissue history for the second sample.
        snow_flesh(&mut actor, &mut relaxed, &baseline, 0.0);
        snow_flesh(&mut actor, &mut active, &w, 1.0);
        let mut shirt = LooseGarment::outfit(&actor.person)
            .into_iter()
            .find(|g| g.piece == Piece::Shirt)
            .unwrap();
        let mut control = shirt.clone();
        shirt.step(&active.skin, 1.0 / 60.0);
        control.step(&relaxed.skin, 1.0 / 60.0);
        let skin = active
            .skin
            .iter()
            .zip(&relaxed.skin)
            .map(|(a, b)| Vec3::from(*a).distance((*b).into()))
            .fold(0.0, f32::max);
        let cloth = shirt
            .mesh()
            .0
            .iter()
            .zip(control.mesh().0)
            .map(|(a, b)| a.distance(b))
            .fold(0.0, f32::max);
        eprintln!("activation at fixed pose: skin {skin:.6} m, shirt {cloth:.6} m");
        assert!((0.00001..0.08).contains(&skin));
        assert!((0.00001..0.08).contains(&cloth));
    }

    #[test]
    fn separate_legs_and_face_channels_share_neutral_mesh() {
        let actor = export();
        let positions: Vec<f32> = serde_json::from_value(actor["positions"].clone()).unwrap();
        let n = positions.len() / 3;
        let indices: Vec<usize> = serde_json::from_value(actor["indices"].clone()).unwrap();
        let joints: Vec<usize> = serde_json::from_value(actor["joints"].clone()).unwrap();
        let weights: Vec<f32> = serde_json::from_value(actor["weights"].clone()).unwrap();
        for tri in indices.chunks_exact(3) {
            for &v in tri {
                if positions[3 * v + 1] >= 0.70 {
                    continue;
                }
                let x = positions[3 * v];
                assert!(x * positions[3 * tri[0]] > 0., "welded trouser legs");
                for i in 4 * v..4 * v + 4 {
                    let joint = actor["names"][joints[i]].as_str().unwrap();
                    let opposite = if x > 0. { "Right" } else { "Left" };
                    assert!(!joint.starts_with(opposite) || weights[i] == 0.);
                }
            }
        }
        for (key, _) in controls() {
            let values = actor["morphs"][key].as_array().unwrap();
            assert!(!values.is_empty() && values.len() % 7 == 0, "{key}");
            for row in values.chunks_exact(7) {
                assert!(row[0].as_f64().unwrap() < n as f64);
                for x in &row[1..4] {
                    assert!(x.as_f64().unwrap().abs() < 0.08);
                }
            }
        }
    }
}
