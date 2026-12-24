// SPDX-License-Identifier: MPL-2.0
//! Mirrors AHyperLoadingExampleActor::ShowMode (HyperLoadingExampleActor.cpp)
//! and the component roles of AHyperLoadingSimulationEnvironment
//! (HyperLoadingSimulationEnvironment.cpp). The plugin constructs its meshes
//! natively. Keep the existing authored instance transforms in mounted IR.
use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Presentation {
    Cinematic,
    Interactive,
    Minimal,
    Artwork,
    Model,
}
impl Presentation {
    pub const ALL: [Self; 5] = [
        Self::Cinematic,
        Self::Interactive,
        Self::Minimal,
        Self::Artwork,
        Self::Model,
    ];
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Definition {
    pub title: String,
    pub tips: Vec<String>,
    pub accent: [f32; 4],
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Environment {
    level: u32,
    actor: u32,
    links: BTreeMap<String, u32>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Overview {
    schema: u32,
    property_sha256: String,
    native: BTreeMap<String, String>,
    maps: [Environment; 3],
    profiles: [Definition; 2],
    pub eye: Vec3,
    pub forward: Vec3,
    pub duration: f32,
    pub fov: f32,
    pub interactive_map: u32,
    pub distance: f32,
    pub interactive_fov: f32,
}
impl Overview {
    pub fn load(archive: &Path) -> Result<Self, String> {
        let v: Self = serde_json::from_slice(&bounded(&archive.join("loading.json"), 32 << 10)?)
            .map_err(|e| format!("Invalid preview contract {e}"))?;
        let hash = |s: &String| s.len() == 64 && s.bytes().all(|x| x.is_ascii_hexdigit());
        if v.schema != 1
            || !hash(&v.property_sha256)
            || v.native.len() != 5
            || !v.native.values().all(hash)
            || !v.eye.is_finite()
            || v.eye.length() > 100.
            || !v.forward.is_normalized()
            || !(1.0..=30.).contains(&v.distance)
            || v.duration != 20.
            || v.fov != 90.
            || v.interactive_fov != 55.
            || v.interactive_map != 14009
            || v.profiles.iter().any(|d| {
                d.title.is_empty()
                    || d.title.len() > 256
                    || !(1..=16).contains(&d.tips.len())
                    || d.tips.iter().any(|t| t.is_empty() || t.len() > 1024)
                    || d.accent.iter().any(|x| !(0.0..=1.).contains(x))
            })
        {
            return Err("Invalid loading presentation".into());
        }
        Ok(v)
    }
    /// AHyperLoadingPreviewCharacter's camera boom and socket offset.
    /// Return world-space eye and target for the interactive scene only.
    pub fn interactive_camera(&self, game: &super::session::Campaign) -> (Vec3, Vec3) {
        let f = game.player.forward();
        let up = f.cross(Vec3::Y).normalize_or(Vec3::X).cross(f);
        let origin = game.player.position + Vec3::Y * 0.88;
        let boom = up * 0.20 - f * self.distance;
        let steps = (boom.length() / 0.06).ceil() as usize;
        let mut eye = origin;
        for i in 1..=steps {
            let next = origin + boom * (i as f32 / steps as f32);
            if game.floor.obstructed(next) {
                break;
            }
            eye = next;
        }
        (eye, eye + f)
    }
    pub fn definition(&self, mode: Presentation) -> &Definition {
        &self.profiles[usize::from(mode == Presentation::Interactive)]
    }
}

// (component field, engine primitive, mounted material, instance count).
const ROLES: [(&str, u32, u32, usize); 8] = [
    ("Fragments", 1_000_002, 14014, 200),
    ("Motes", 1_000_002, 14014, 4000),
    ("Columns", 1_000_001, 14016, 960),
    ("GroundMist", 1_000_002, 14013, 16),
    ("Lines", 1_000_001, 14011, 2834),
    ("Boundary", 1_000_001, 0, 96),
    ("Sky", 1_000_003, 14015, 1),
    ("Floor", 1_000_001, 14012, 1),
];

pub(super) fn apply(archive: &Path, p: &mut Project) -> Result<(), String> {
    if !archive
        .join("loading.json")
        .try_exists()
        .map_err(|e| e.to_string())?
    {
        return Ok(());
    }
    let v = Overview::load(archive)?;
    if v.property_sha256 != p.data.property_sha256 {
        return Err("Stale loading profiles".into());
    }
    for (i, map) in v.maps.iter().enumerate() {
        if map.level != 14008 + i as u32 || map.links.len() != ROLES.len() {
            return Err("Preview identity mismatch".into());
        }
        let m = &mut p.data.maps[*p.lookup.get(&map.level).ok_or("Preview map")?];
        let a = m
            .actors
            .iter_mut()
            .find(|a| a.id == map.actor && a.class_id == 14004 && a.owner == map.level)
            .ok_or("Preview environment")?;
        for (name, mesh, material, count) in ROLES {
            let id = *map.links.get(name).ok_or("Missing preview component")?;
            let part = a
                .parts
                .iter_mut()
                .find(|p| p.id == id)
                .ok_or("Preview component")?;
            if a.fields[name] != id
                || part.mesh != 0
                || part.hidden
                || part.instances.as_ref().map_or(1, Vec::len) != count
            {
                return Err(format!("Unexpected preview binding {name}"));
            }
            part.mesh = mesh;
            part.hidden = name == "Boundary";
            part.collision = matches!(name, "Columns" | "Boundary" | "Floor");
            if !part.hidden {
                part.materials = vec![material];
            }
            if name == "Floor" {
                part.chain.last_mut().ok_or("Missing preview floor")?.trs[0][2] = -10.;
            }
        }
    }
    Ok(())
}

/// Use the invisible instance ring for collision alone. Clip the oversized
/// slab outside its closed perimeter so it fits the ordinary physics grid.
pub(super) fn contacts(
    p: &Project,
    map: u32,
    placements: &[Placement],
) -> Result<Option<Vec<Placement>>, String> {
    if !(14008..=14010).contains(&map) {
        return Ok(None);
    }
    let level = &p.data.maps[p.lookup[&map]];
    let Some(a) = level.actors.iter().find(|a| a.class_id == 14004) else {
        return Ok(None);
    };
    let Some(wall) = a
        .parts
        .iter()
        .find(|s| s.hidden && s.mesh == 1_000_001 && a.fields["Boundary"] == s.id)
    else {
        return Ok(None);
    };
    let mut out = placements
        .iter()
        .filter(|b| b.collision)
        .cloned()
        .collect::<Vec<_>>();
    let ground = out
        .iter_mut()
        .find(|b| b.materials == [14012])
        .ok_or("Missing preview slab")?;
    ground.matrix.x_axis = ground.matrix.x_axis.normalize() * 0.64;
    ground.matrix.y_axis = ground.matrix.y_axis.normalize() * 0.64;
    let mut segment = ground.clone();
    let base = basis() * Frame::ID.follow(&wall.chain)?.matrix();
    for inst in wall.instances.as_ref().ok_or("Missing boundary")? {
        segment.matrix = base * Mat4::from_cols_array(inst);
        out.push(segment.clone());
    }
    Ok(Some(out))
}

#[test]
#[ignore = "requires local Hyper mount"]
fn mounted_loading_levels() -> Result<(), String> {
    use super::session::{Campaign, Command};
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let mut p = Project::decode(&bounded(&dir.join("scene/world.json"), 128 << 20)?)?;
    let before = p
        .data
        .maps
        .iter()
        .map(|m| {
            m.actors
                .iter()
                .flat_map(|a| a.parts.iter())
                .filter(|p| p.mesh != 0)
                .count()
        })
        .collect::<Vec<_>>();
    apply(&dir, &mut p)?;
    for (m, n) in p.data.maps.iter().zip(before) {
        assert_eq!(
            m.actors
                .iter()
                .flat_map(|a| a.parts.iter())
                .filter(|p| p.mesh != 0)
                .count(),
            n + if (14008..=14010).contains(&m.id) {
                8
            } else {
                0
            }
        );
    }
    drop(p);
    let p = Project::mount(&dir)?;
    let overview = Overview::load(&dir)?;
    for mode in Presentation::ALL {
        assert_eq!(overview.definition(mode).tips.len(), 3);
    }
    for key in 14008..=14010 {
        let mut c = Campaign::open(&dir, &p, key, None)?;
        assert_eq!(c.placements.len(), 8012);
        assert!(
            c.placements
                .iter()
                .all(|p| p.matrix.is_finite() && p.materials.len() == 1)
        );
        assert!(c.floor.blocked(Vec3::X * 31.3, 0.32));
        assert!(c.floor.floor(0., 0., 1.).abs() < 0.001);
        let start = c.player.position;
        if key == 14008 {
            continue;
        }
        let (eye, look) = overview.interactive_camera(&c);
        assert!(
            ((eye - start - Vec3::Y * 0.88).dot(c.player.forward()) + overview.distance).abs()
                < 0.001
        );
        assert!((look - eye).dot(c.player.forward()) > 0.999);
        c.step(Command {
            buttons: super::session::JUMP,
            ..Default::default()
        })?;
        assert!((c.player.velocity.y - (4.5 - 19. / 120.)).abs() < 0.01);
        for _ in 0..240 {
            c.step(Command {
                movement: [0., 0., 1.],
                ..Default::default()
            })?;
        }
        let end = c.player.position;
        assert!((c.player.velocity.length() - 4.5).abs() < 0.01);
        println!("{key} {start:?} -> {end:?}");
        assert!(end.y.abs() < 0.05 && start.distance(end) > 2.);
    }
    Ok(())
}
