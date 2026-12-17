// SPDX-License-Identifier: MPL-2.0
//! Ground-supported placements using F_Buildable_Info and the local static
//! mesh bounds. World coordinates are metres. Mesh input is the existing cm ABI.
use super::*;
use crate::hyper::{Draw, basis, ground::Ground};
use bevy_math::{Mat4, Quat};
use serde::Serialize;
mod reclaim;
mod surfaces;

#[derive(Debug, Deserialize)]
struct Blueprint {
    name: String,
    actor: String,
    mesh: Option<u32>,
    interactive: bool,
    minimum: f32,
    maximum: f32,
    align: bool,
    spline: bool,
    snap_only: bool,
    reclaim: Option<f64>,
    durability: f32,
}
#[derive(Debug, Deserialize)]
struct Table {
    schema: String,
    records: BTreeMap<String, Blueprint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Built {
    // Original saves derive this from order. On removal, retain surviving
    // identities independently of the now compacted object array.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    slot: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    span: Option<surfaces::Span>,
    #[serde(skip)]
    pieces: Vec<(Mat4, Vec3, Vec3)>,
    blueprint: String,
    mesh: u32,
    transform: [f32; 16],
    center: [f32; 3],
    extent: [f32; 3],
    durability: f32,
}

impl Built {
    fn slot(&self, i: usize) -> u8 {
        self.slot.unwrap_or(i as u8)
    }
    fn node(&self, i: usize) -> NodeId {
        NodeId::new(u32::MAX - u32::from(self.slot(i)), 1).expect("generated construction id")
    }
    fn overlaps(&self, point: Vec3, radius: Vec3) -> bool {
        if !self.pieces.is_empty() {
            return self
                .pieces
                .iter()
                .any(|(_, p, e)| (point - *p).abs().cmplt(*e + radius).all());
        }
        let sep = (point - Vec3::from_array(self.center)).abs();
        sep.cmplt(Vec3::from_array(self.extent) + radius).all()
    }
}

#[derive(Debug)]
pub(super) struct Construction {
    records: BTreeMap<String, Blueprint>,
    bounds: BTreeMap<u32, [[f32; 3]; 2]>,
    candidates: BTreeMap<String, Built>,
    placed: Vec<Built>,
    rotation: u8,
}

impl Construction {
    pub fn load(archive: &Path, w: &Workshop) -> Result<Self, String> {
        let table: Table =
            serde_json::from_str(&read(archive, "building.json")?).map_err(|e| e.to_string())?;
        let bounds: BTreeMap<u32, [[f32; 3]; 2]> =
            serde_json::from_str(&read(archive, "scene/mesh-bounds.json")?)
                .map_err(|e| e.to_string())?;
        if table.schema != "foreplay.hyper_building/1"
            || !table.records.keys().eq(w.building.keys())
        {
            return Err("building records do not match costs".into());
        }
        let mut records = table.records;
        records.retain(|k, row| !w.building[k].is_empty() && !row.snap_only);
        for row in records.values() {
            let [lo, hi] = bounds
                .get(&row.mesh.ok_or("missing building mesh")?)
                .ok_or("missing building bounds")?;
            if lo
                .iter()
                .zip(hi)
                .any(|(a, b)| a > b || !a.is_finite() || !b.is_finite() || b - a > 10000.)
                || !(0.0..=180.).contains(&row.maximum)
                || row.minimum > row.maximum
                || row.reclaim.is_some_and(|v| !(0.0..=1.0).contains(&v))
                || row.durability <= 0.
            {
                return Err("invalid building data".into());
            }
        }
        Ok(Self {
            records,
            bounds,
            candidates: BTreeMap::new(),
            placed: vec![],
            rotation: 0,
        })
    }
    fn candidate(&self, row: &Blueprint, feet: Vec3, fwd: Vec3, floor: &Ground) -> Option<Built> {
        if row.spline || row.minimum >= 60. {
            return self.surface(row, feet, fwd, floor);
        }
        let mesh = row.mesh?;
        let [lo, hi] = self.bounds.get(&mesh)?.map(Vec3::from_array);
        let origin = ((hi + lo) * 0.5).with_z(lo.z);
        let half = (hi - lo) * 0.005;
        let distance = 2.0 + half.x.hypot(half.y);
        let center = feet + fwd * distance;
        let yaw = (-fwd.x).atan2(-fwd.z) + f32::from(self.rotation) * std::f32::consts::FRAC_PI_2;
        let turn = Quat::from_rotation_y(yaw);
        let at = |x: f32, z: f32| {
            let mut v = center + turn * Vec3::new(x, 0., z);
            v.y = floor.floor(v.x, v.z, feet.y + 0.45);
            v
        };
        let surface = at(0., 0.);
        let normal = (at(0., half.x) - at(0., -half.x))
            .cross(at(half.y, 0.) - at(-half.y, 0.))
            .try_normalize()?;
        let angle = normal.y.clamp(-1., 1.).acos().to_degrees();
        if surface.y < -50.
            || (feet.y - surface.y).abs() > 0.75
            || angle < row.minimum
            || angle > row.maximum
        {
            return None;
        }
        let align = if row.align {
            Quat::from_rotation_arc(Vec3::Y, normal)
        } else {
            Quat::IDENTITY
        };
        let orientation = align * turn;
        let transform = Mat4::from_rotation_translation(orientation, surface)
            * basis()
            * Mat4::from_translation(-origin);
        let center = surface + orientation * Vec3::Y * half.z;
        let extent = (orientation * Vec3::X).abs() * half.y
            + (orientation * Vec3::Z).abs() * half.x
            + (orientation * Vec3::Y).abs() * half.z;
        if self
            .placed
            .iter()
            .any(|b| b.overlaps(center, extent + Vec3::splat(0.1)))
        {
            return None;
        }
        // Footprint support and obstruction samples at most 70 cm apart.
        let nx = (2. * half.y / 0.7).ceil().clamp(2., 32.) as usize;
        let nz = (2. * half.x / 0.7).ceil().clamp(2., 32.) as usize;
        for x in 0..=nx {
            for z in 0..=nz {
                let v = at(
                    half.y * (2. * x as f32 / nx as f32 - 1.),
                    half.x * (2. * z as f32 / nz as f32 - 1.),
                );
                if ((v - surface).dot(normal)).abs() > 0.18 || floor.blocked(v, 0.15) {
                    return None;
                }
            }
        }
        Some(Built {
            slot: None,
            span: None,
            pieces: vec![],
            blueprint: String::new(),
            mesh,
            transform: transform.to_cols_array(),
            center: center.to_array(),
            extent: extent.to_array(),
            durability: row.durability,
        })
    }
    pub fn snapshot(&self) -> (Vec<Built>, u8) {
        (self.placed.clone(), self.rotation)
    }
    pub fn state(&self) -> impl Serialize + '_ {
        (&self.placed, self.rotation)
    }
    pub fn rotate(&mut self) {
        self.rotation = (self.rotation + 1) % 4;
        self.candidates.clear();
    }
}

impl PlayState {
    /// Mesh-to-world transform for an interaction socket on a player-built station.
    /// Use the stable node identity, including after construction slots are reclaimed.
    pub(crate) fn built_mount(&self, node: NodeId) -> Option<(&str, Mat4)> {
        let (_, b) = self
            .construction
            .placed
            .iter()
            .enumerate()
            .find(|(i, b)| b.node(*i) == node)?;
        let actor = &self.construction.records.get(&b.blueprint)?.actor;
        Some((actor, Mat4::from_cols_array(&b.transform)))
    }
    pub fn build_assets(&self) -> Vec<(u32, Vec<u32>)> {
        self.construction
            .records
            .values()
            .filter_map(|r| r.mesh)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|id| (id, Vec::new()))
            .collect()
    }
    pub fn build_draws(&self) -> Vec<Draw> {
        let mut draws = Vec::with_capacity(self.construction.placed.len());
        for b in &self.construction.placed {
            if b.pieces.is_empty() {
                draws.push((b.mesh, Mat4::from_cols_array(&b.transform), vec![]))
            } else {
                draws.extend(b.pieces.iter().map(|(m, _, _)| (b.mesh, *m, vec![])));
            }
        }
        draws
    }
    pub fn building_blocked(&self, feet: Vec3, radius: f32) -> bool {
        self.construction
            .placed
            .iter()
            .any(|b| b.overlaps(feet + Vec3::Y * 1.04, Vec3::new(radius, 0.68, radius)))
    }
    pub fn build_focus(&mut self, feet: Vec3, forward: Vec3, floor: &Ground) {
        let state = &mut self.construction;
        state.candidates.clear();
        if self.menu != Menu::Build || !feet.is_finite() || state.placed.len() >= 256 {
            return;
        }
        let Some(fwd) = forward.with_y(0.).try_normalize() else {
            return;
        };
        for (k, row) in &state.records {
            if self.book.building[k].iter().any(|line| {
                line.id
                    .as_ref()
                    .is_none_or(|id| self.hero.bag.count(id) < line.quantity)
            }) {
                continue;
            }
            let Some(b) = state.candidate(row, feet, fwd, floor) else {
                continue;
            };
            if self.objects.iter().any(|o| {
                !self.taken.contains(&o.node) && b.overlaps(o.pos, Vec3::new(0.5, 1.0, 0.5))
            }) {
                continue;
            }
            state.candidates.insert(k.clone(), b);
        }
    }
    pub(super) fn build_choices(&self) -> Vec<String> {
        let mut ids = self
            .construction
            .records
            .keys()
            .cloned()
            .collect::<Vec<_>>();
        ids.sort_by_key(|id| {
            (
                self.construction.records[id].spline
                    || self.construction.records[id].minimum >= 60.,
                self.missing_cost(id).is_some(),
                &self.construction.records[id].name,
            )
        });
        ids
    }
    fn missing_cost(&self, id: &str) -> Option<String> {
        self.book.building[id].iter().find_map(|line| {
            let item = line.id.as_ref()?;
            let need = line.quantity.saturating_sub(self.hero.bag.count(item));
            (need > 0).then(|| format!("Need {need} {}", self.label(item)))
        })
    }
    pub(super) fn can_place(&self, id: &str) -> bool {
        self.construction.candidates.contains_key(id)
    }
    pub(super) fn build_row(&self, id: &str) -> (String, String) {
        let row = &self.construction.records[id];
        let detail = self.missing_cost(id).unwrap_or_else(|| {
            if !self.construction.candidates.contains_key(id) {
                if row.minimum >= 60. {
                    "Face a clear wall".into()
                } else {
                    "Site blocked".into()
                }
            } else {
                match (row.spline, row.minimum >= 60.) {
                    (true, _) => if self.construction.rotation < 2 {
                        "2 m straight / E turn"
                    } else {
                        "2 m bowed / E turn"
                    }
                    .into(),
                    (_, true) => "Wall ready".into(),
                    _ => format!("Ready / {} deg", 90 * u32::from(self.construction.rotation)),
                }
            }
        });
        (row.name.replace('_', " "), detail)
    }
    pub(super) fn place(&mut self, id: &str) -> Result<(), String> {
        if let Some(s) = self.missing_cost(id) {
            return Err(s);
        }
        let c = &mut self.construction;
        let mut placed = c
            .candidates
            .get(id)
            .ok_or("Clear level ground needed")?
            .clone();
        placed.blueprint = id.into();
        // Preserve the legacy representation until a gap must be filled.
        if c.placed.iter().any(|b| b.slot.is_some()) {
            placed.slot = Some(
                (0..=u8::MAX)
                    .find(|&slot| !c.placed.iter().enumerate().any(|(i, b)| b.slot(i) == slot))
                    .ok_or("building limit")?,
            );
        }
        let mut bag = self.hero.bag.clone();
        for line in &self.book.building[id] {
            bag.remove_item(line.id.as_deref().ok_or("invalid cost")?, line.quantity)
                .map_err(|e| e.to_string())?;
        }
        let name = c.records[id].name.replace('_', " ");
        self.attach_building(placed)?;
        self.hero.bag = bag;
        self.construction.candidates.clear();
        self.menu(Menu::Walk);
        self.message(format!("Built {name}"));
        Ok(())
    }
    pub(super) fn generated_index(&self) -> usize {
        self.objects
            .iter()
            .position(|o| matches!(o.kind, Kind::Well(_)) || self.supplies.is_bin(o.node))
            .unwrap_or_else(|| self.cycle.tail(self.objects.len()))
    }
    fn attach_building(&mut self, placed: Built) -> Result<(), String> {
        let index = self.generated_index();
        let tail = self
            .objects
            .iter()
            .position(|o| self.supplies.is_bin(o.node))
            .unwrap_or_else(|| self.cycle.tail(self.objects.len()));
        let c = &mut self.construction;
        let row = c.records.get(&placed.blueprint).ok_or("unknown building")?;
        // Generated interactables occupy a separate ID range from mounted scene nodes.
        let node = placed.node(c.placed.len());
        if c.placed.len() >= 256 || c.placed.iter().enumerate().any(|(i, b)| b.node(i) == node) {
            return Err("invalid generated building identity".into());
        }
        if row.interactive {
            let bin = row.actor == "BP_Interact_Location_Child_preserving_bin_C";
            let mut pending = None;
            let kind = if bin {
                self.supplies.built_bins.insert(node);
                Some(Kind::Chest)
            } else if let Some(station) = self.bindings.benches.get(&row.actor) {
                Some(Kind::Bench(station.clone()))
            } else if let Some(storage) = self.survival.chest(&row.actor, node, &self.book)? {
                pending = Some(storage);
                Some(Kind::Chest)
            } else {
                water::well(&row.actor)
            };
            if let Some(kind) = kind {
                // Bench/chest indices stay identical to saves written before
                // wells existed. Wells have no persistent storage or orders.
                let at = if bin {
                    // Previously unbound generated bins follow every legacy ID.
                    // Keep generated bin IDs ahead of supplemental storage.
                    self.cycle.tail(self.objects.len()) - self.supplies.inherited_count()
                } else if matches!(kind, Kind::Well(_)) {
                    tail
                } else {
                    index
                };
                // Keep legacy generated indices stable. A supplemental bin
                // follows the original wells and shifts only on insertion.
                let shifted = self.chests.split_off(&at);
                self.chests
                    .extend(shifted.into_iter().map(|(i, bag)| (i + 1, bag)));
                if let Some(bag) = pending {
                    self.chests.insert(at, bag);
                }
                if let Some(n) = &mut self.near
                    && *n >= at
                {
                    *n += 1;
                }
                self.cycle.inserted(at);
                self.objects.insert(
                    at,
                    Object {
                        node,
                        // A tall chimney can put the bounds centre above the
                        // entire use sphere. Clamp interaction height to the
                        // lower metre while retaining the full collision volume.
                        pos: if placed.extent[1] >= 3. {
                            Vec3::from_array(placed.center) - Vec3::Y * (placed.extent[1] - 1.)
                        } else {
                            Vec3::from_array(placed.center)
                        },
                        kind,
                    },
                );
            }
        }
        c.placed.push(placed);
        Ok(())
    }
    pub(super) fn restore_buildings(
        &mut self,
        (rows, rotation): (Vec<Built>, u8),
    ) -> Result<(), String> {
        if rows.len() > 256 || rotation >= 4 || !self.construction.placed.is_empty() {
            return Err("saved building count".into());
        }
        for mut v in rows {
            let c = &self.construction;
            let row = c.records.get(&v.blueprint).ok_or("unknown blueprint")?;
            if row.mesh != Some(v.mesh)
                || v.durability != row.durability
                || row.spline != v.span.is_some()
            {
                return Err("saved building identity".into());
            }
            let m = Mat4::from_cols_array(&v.transform);
            let [lo, hi] = c.bounds[&v.mesh].map(Vec3::from_array);
            let (p, extent) = v.instances(lo, hi)?;
            let rot = m * basis().inverse();
            let unit = |v: bevy_math::Vec4| (v.length() - 1.).abs() < 1e-4;
            if !m.is_finite()
                || m.row(3) != bevy_math::Vec4::W
                || !unit(rot.x_axis)
                || !unit(rot.y_axis)
                || !unit(rot.z_axis)
                || (rot.determinant() - 1.).abs() > 1e-4
                || rot.y_axis.y < 0.0
                || ((row.spline || row.minimum >= 60.) && rot.y_axis.y < 0.999)
                || !p.is_finite()
                || p.abs().max_element() > 1e6
                || !p.abs_diff_eq(Vec3::from_array(v.center), 0.002)
                || !extent.abs_diff_eq(Vec3::from_array(v.extent), 0.002)
                || c.placed.iter().any(|b| b.overlaps(p, extent))
            {
                return Err("invalid saved building footprint".into());
            }
            self.attach_building(v)?;
        }
        self.construction.rotation = rotation;
        Ok(())
    }
}

#[test]
#[ignore = "requires mounted Hyper"]
fn grounded_designs_validate_cost_and_overlap() {
    use crate::hyper::{Project, session::Campaign};
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir).unwrap();
    let level = p.resolve("LI_GDS-C").unwrap().to_string();
    let mut c = Campaign::open(&dir, &p, p.showcase, Some(&level)).unwrap();
    let s = &mut c.play;
    let spawn = c.player.position;
    let count = s.objects.len();
    let root = dir.clone();
    let mut benches = 0;
    let mut chests = 0;
    let mut keys = s.build_choices();
    assert_eq!(keys.len(), 30);
    keys.retain(|k| s.construction.records[k].minimum < 60. && !s.construction.records[k].spline);
    assert_eq!(keys.len(), 27);
    for id in keys {
        s.menu(Menu::Build);
        assert!(s.place(&id).is_err());
        // Isolate each design on the same real terrain. Only this unit
        // test supplies the listed cost. The campaign test earns materials.
        let supply = |s: &mut PlayState| {
            for cost in &s.book.building[&id] {
                s.hero
                    .bag
                    .add_item(cost.id.as_ref().unwrap(), cost.quantity, &s.book.catalog)
                    .unwrap();
            }
        };
        supply(s);
        s.build_focus(spawn, Vec3::ZERO, &c.floor);
        let before = s.hero.bag.clone();
        assert!(s.place(&id).is_err());
        assert_eq!(before, s.hero.bag);
        let dir = (0..36)
            .map(|step| Quat::from_rotation_y(step as f32 * std::f32::consts::TAU / 36.) * Vec3::X)
            .find(|&dir| {
                s.build_focus(spawn, dir, &c.floor);
                s.construction.candidates.contains_key(&id)
            })
            .expect("supported ground");
        s.place(&id).unwrap();
        assert!(s.hero.bag.slots.is_empty());
        let draw = s.build_draws();
        assert_eq!(draw.len(), 1);
        assert!(draw[0].1.is_finite());
        let mut restored = PlayState::load(&root, &c.world.scene).unwrap();
        let bytes = serde_json::to_vec(&s.snapshot()).unwrap();
        restored
            .restore(serde_json::from_slice(&bytes).unwrap())
            .unwrap();
        assert_eq!(restored.digest(), s.digest());
        assert_eq!(restored.build_draws(), draw);
        assert_eq!(restored.objects.len(), s.objects.len());
        if benches + chests == 0 {
            let mut corrupt = serde_json::to_value(s.snapshot()).unwrap();
            corrupt["buildings"][0][0]["transform"][12] = serde_json::json!(1.0e20);
            assert!(
                PlayState::load(&root, &c.world.scene)
                    .unwrap()
                    .restore(serde_json::from_value(corrupt).unwrap())
                    .is_err()
            );
        }
        if s.objects.len() > count {
            let node = s.construction.placed[0].node(0);
            let i = s.objects.iter().position(|o| o.node == node).unwrap();
            let bin = s.supplies.built_bins.remove(&node);
            if bin || matches!(s.objects[i].kind, Kind::Bench(_)) {
                assert!(!restored.chests.contains_key(&i));
                restored.open_store(i);
                assert_eq!(restored.chests[&i].max_slots, 6);
                assert!(restored.chests[&i].slots.is_empty());
                supply(&mut restored);
                let item = restored.hero.bag.slots[0].item_id.clone();
                restored.move_stock(i, true, &item, 1).unwrap();
                assert!(restored.refund(0).is_err());
                let mut next = PlayState::load(&root, &c.world.scene).unwrap();
                next.restore(restored.snapshot()).unwrap();
                assert_eq!(next.chests[&i].count(&item), 1);
                assert_eq!(next.digest(), restored.digest());
            }
            match s.objects[i].kind {
                Kind::Bench(_) => benches += 1,
                Kind::Chest => {
                    chests += 1;
                    assert_eq!(s.chests.remove(&i).is_none(), bin);
                }
                Kind::Well(_) => {}
                _ => panic!("unexpected interaction"),
            }
            s.objects.remove(i);
        }
        supply(s);
        s.menu(Menu::Build);
        s.build_focus(spawn, dir, &c.floor);
        assert!(s.place(&id).is_err());
        assert_eq!(before, s.hero.bag);
        s.hero.bag.slots.clear();
        s.construction.placed.clear();
    }
    assert_eq!((benches, chests), (9, 4));
}
