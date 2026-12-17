// SPDX-License-Identifier: MPL-2.0
//! Mirrors BP_Spline_Base::generated spline meshes (BP_Spline_Base.uasset)
//! and the mounted scene's cubic spline deformation. No concrete region
//! triggers were resolved in Core. Districts are a local interpretation of
//! chart anchors, with optional matching against the mounted tag registry.
use super::*;
use foreplay_core::{
    city_lanes::{Lane, Network, Role},
    experience::GameplayTag,
};
use std::collections::BTreeMap;

const CELL: f32 = 16.;
const HYSTERESIS: f32 = 5.;
type Key = (i32, i32);
fn cell(a: Vec3) -> Key {
    ((a.x / CELL).floor() as i32, (a.z / CELL).floor() as i32)
}

#[derive(Debug, Clone, Copy)]
pub struct RouteView<'a> {
    pub name: &'a str,
    pub bridge: bool,
    pub length: f32,
    /// Metres travelled from whichever end lies behind the current view.
    pub distance: f32,
    /// Relative camera bearing in radians. Positive is right.
    pub bearing: f32,
    pub ahead: Vec3,
}
#[derive(Debug, Clone, Copy)]
pub struct RegionView<'a> {
    pub index: usize,
    pub name: &'a str,
    pub tag: Option<&'a str>,
    pub previous: Option<&'a str>,
    pub age: u32,
    pub route: Option<RouteView<'a>>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionChange {
    pub tick: u32,
    pub exited: Option<usize>,
    pub entered: Option<usize>,
}

#[derive(Debug)]
struct Anchor {
    at: Vec3,
    tag: Option<GameplayTag>,
}
#[derive(Debug)]
struct Road {
    name: String,
    bridge: bool,
    looped: bool,
}
#[derive(Debug, Clone, Copy)]
struct Span {
    id: u32,
    start: Vec3,
    delta: Vec3,
    at: f32,
    width: f32,
}
#[derive(Debug, Default)]
pub(super) struct Districts {
    anchors: Vec<Anchor>,
    bounds: [[f32; 2]; 2],
    change: Option<RegionChange>,
    network: Option<Network>,
    roads: BTreeMap<u32, Road>,
    grid: BTreeMap<Key, Vec<Span>>,
}

fn area(label: &str) -> String {
    let mut s = String::from("Area.GameDevelopmentSuite.");
    for c in label.chars() {
        if c.is_ascii_alphanumeric() {
            s.push(c);
        } else if c == '&' {
            s.push_str("And");
        }
    }
    s
}

impl Districts {
    pub(super) fn mount(
        proj: &Project,
        atlas: Option<&super::super::travel::Atlas>,
        arrivals: &[Arrival],
        items: &[Placement],
        dir: &Path,
    ) -> Result<Self, String> {
        let Some(chart) = atlas else {
            return Ok(Self::default());
        };
        let mut this = Self {
            bounds: chart.bounds,
            ..Default::default()
        };
        for w in &chart.items {
            let tag = proj
                .tags()
                .and_then(|t| t.registry().resolve(&area(&w.name)).ok())
                .cloned();
            this.anchors.push(Anchor {
                at: arrivals[w.arrival].position,
                tag,
            });
        }
        // The local, unmodified mesh widths set each route's envelope.
        let bounds: BTreeMap<u32, [[f32; 3]; 2]> = serde_json::from_slice(&super::super::bounded(
            &dir.join("scene/mesh-bounds.json"),
            16 << 20,
        )?)
        .map_err(|e| e.to_string())?;
        let placements: BTreeMap<_, _> = items
            .iter()
            .filter_map(|p| p.mesh.checked_sub(2_000_000).map(|id| (id, p.matrix)))
            .collect();
        let mut paths = Vec::new();
        let map = &proj.data.maps[proj.lookup[&proj.showcase]];
        for actor in &map.actors {
            let bridge = match actor.kind.as_str() {
                "BP_GDS_S_IslandBridge_C" => true,
                "BP_GDS_S_IslandRoute_C" => false,
                _ => continue,
            };
            if actor.hidden
                || actor.parts.is_empty()
                || actor.parts.iter().any(|p| p.spline.is_none())
            {
                continue;
            }
            let mut parts: BTreeMap<_, _> = actor.parts.iter().map(|p| (p.id, p)).collect();
            let order = actor.fields["generated spline meshes"]
                .as_array()
                .ok_or("Route without section order")?;
            if order.len() != actor.parts.len() || order.len() > 4096 {
                return Err("Invalid island route section count".into());
            }
            let mut points = Vec::<Vec3>::new();
            let mut width = f32::INFINITY;
            for part in order {
                let id = part
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or("Invalid route section")?;
                let p = parts
                    .remove(&id)
                    .ok_or("Repeated or unknown route section")?;
                let matrix = placements
                    .get(&p.spline_id)
                    .ok_or("Missing island spline placement")?;
                let [low, high] = bounds.get(&p.mesh).ok_or("Missing source route bounds")?;
                let radius = matrix.y_axis.length() * (high[1] - low[1]) * 0.5;
                if !(0.2..=16.).contains(&radius) {
                    return Err("Invalid route width".into());
                }
                width = width.min(radius);
                let s = p.spline.as_ref().ok_or("Missing spline")?;
                let a = matrix.transform_point3(Vec3::from_array(s.start_pos));
                let b = matrix.transform_point3(Vec3::from_array(s.end_pos));
                let ta = matrix.transform_vector3(Vec3::from_array(s.start_tangent));
                let tb = matrix.transform_vector3(Vec3::from_array(s.end_tangent));
                // Consecutive generated caps overlap by about 10 cm.
                if let Some(end) = points.last_mut() {
                    if end.distance(a) > 0.2 {
                        return Err("Island spline discontinuity".into());
                    }
                    *end = end.lerp(a, 0.5);
                } else {
                    points.push(a);
                }
                let steps = (a.distance(b) / 2.).ceil().clamp(2., 16.) as usize;
                for i in 1..=steps {
                    let t = i as f32 / steps as f32;
                    points.push(
                        a + (b - a) * (t * t * (3. - 2. * t))
                            + (ta * (1. - t) - tb * t) * (t * (1. - t)),
                    );
                }
            }
            let id = actor.owner;
            let looped = points[0].distance(*points.last().unwrap()) <= 0.2;
            this.roads.insert(
                id,
                Road {
                    name: actor.name.clone(),
                    bridge,
                    looped,
                },
            );
            let mut at = 0.;
            for pair in points.windows(2) {
                let [a, b] = [pair[0], pair[1]];
                if !a.is_finite()
                    || !b.is_finite()
                    || a.abs().max_element() > 100_000.
                    || a.distance(b) > 64.
                {
                    return Err("Invalid route segment".into());
                }
                let span = Span {
                    id,
                    start: a,
                    delta: b - a,
                    at,
                    width,
                };
                let (x, z) = cell(a.min(b) - Vec3::splat(width));
                let (u, v) = cell(a.max(b) + Vec3::splat(width));
                for i in x..=u {
                    for j in z..=v {
                        this.grid.entry((i, j)).or_default().push(span);
                    }
                }
                at += span.delta.length();
            }
            paths.push(Lane::new(
                id,
                Role::Pedestrian,
                points,
                1.4,
                if looped { vec![id] } else { vec![] },
            ));
        }
        if !paths.is_empty() {
            this.network = Some(Network::new(paths)?);
        }
        Ok(this)
    }

    fn locate(&self, p: Vec3, last: Option<usize>) -> Option<usize> {
        let [lo, hi] = self.bounds;
        if !(lo[0]..=hi[0]).contains(&p.x) || !(lo[1]..=hi[1]).contains(&p.z) {
            return None;
        }
        let d = |i: usize| (self.anchors[i].at - p).with_y(0.).length_squared();
        let i = (0..self.anchors.len()).min_by(|a, b| d(*a).total_cmp(&d(*b)))?;
        if let Some(old) = last
            && old != i
            && d(old).sqrt() <= d(i).sqrt() + HYSTERESIS
        {
            return Some(old);
        }
        Some(i)
    }
    pub(super) fn advance(&mut self, p: Vec3, tick: u32, travel: bool) {
        if self.anchors.is_empty() {
            return;
        }
        let old = self.change.and_then(|e| e.entered);
        let next = self.locate(p, if travel { None } else { old });
        if next != old || self.change.is_none() {
            self.change = Some(RegionChange {
                exited: old,
                entered: next,
                tick,
            });
        }
    }
    fn route(&self, feet: Vec3, forward: Vec3) -> Option<RouteView<'_>> {
        let network = self.network.as_ref()?;
        let mut best = f32::INFINITY;
        let mut path = None;
        for span in self.grid.get(&cell(feet))? {
            let v = span.delta.with_y(0.);
            let t = ((feet - span.start).dot(v) / v.length_squared()).clamp(0., 1.);
            let d = feet - (span.start + span.delta * t);
            let cost = d.length_squared();
            if d.y.abs() <= 1.5
                && d.with_y(0.).length_squared() <= span.width * span.width
                && cost < best
            {
                best = cost;
                path = Some((span.id, span.at + t * span.delta.length()));
            }
        }
        let (id, at) = path?;
        let road = &self.roads[&id];
        let length = network.length(id)?;
        let look = forward.with_y(0.).normalize_or(Vec3::NEG_Z);
        let fwd = network.sample(id, at)?.forward;
        let reverse = fwd.dot(look) < 0.;
        let ahead = at + if reverse { -8. } else { 8. };
        let aim = network
            .sample(
                id,
                if road.looped {
                    ahead.rem_euclid(length)
                } else {
                    ahead
                },
            )?
            .position;
        let dir = (aim - feet)
            .with_y(0.)
            .normalize_or(if reverse { -fwd } else { fwd });
        Some(RouteView {
            name: &road.name,
            bridge: road.bridge,
            length,
            distance: if reverse { length - at } else { at },
            bearing: dir.dot(look.cross(Vec3::Y)).atan2(dir.dot(look)),
            ahead: aim,
        })
    }
}
impl Campaign {
    /// Original chart interpretation only. No gameplay flags change.
    pub fn region(&self) -> Option<RegionView<'_>> {
        let c = self.districts.change?;
        let atlas = self.atlas.as_ref()?;
        let index = c.entered?;
        Some(RegionView {
            index,
            name: &atlas.items[index].name,
            tag: self.districts.anchors[index]
                .tag
                .as_ref()
                .map(|t| t.as_str()),
            previous: c.exited.map(|i| atlas.items[i].name.as_str()),
            age: self.tick.saturating_sub(c.tick),
            route: self
                .districts
                .route(self.player.position, self.player.forward()),
        })
    }
    pub fn region_transition(&self) -> Option<RegionChange> {
        self.districts.change.filter(|e| e.tick == self.tick)
    }
    pub fn island_routes(&self) -> impl Iterator<Item = (&[Vec3], bool)> {
        self.districts
            .network
            .iter()
            .flat_map(Network::lanes)
            .map(|l| (l.points.as_slice(), self.districts.roads[&l.id].bridge))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn district_hysteresis_and_bounds() {
        let mut d = Districts {
            bounds: [[-200., -100.], [200., 100.]],
            anchors: [-10., 10.]
                .map(|x| Anchor {
                    at: Vec3::X * x,
                    tag: None,
                })
                .into(),
            ..Default::default()
        };
        let mut step = |x, t| {
            d.advance(Vec3::X * x, t, false);
            d.change.unwrap()
        };
        let first = step(-1., 0);
        assert_eq!(first.entered, Some(0));
        assert_eq!(step(2.49, 7), first);
        assert_eq!(
            step(2.51, 8),
            RegionChange {
                entered: Some(1),
                exited: Some(0),
                tick: 8
            }
        );
        assert_eq!(step(-2.4, 9).entered, Some(1));
        assert_eq!(step(-2.6, 10).entered, Some(0));
        assert_eq!(step(-201., 11).entered, None);
        assert_eq!(step(200., 12).exited, None);
        assert_eq!(step(f32::NAN, 13).entered, None);
    }
    #[test]
    #[ignore = "requires local Hyper island, atlas and gameplay tag registry"]
    fn mounted_regions_and_path_projection() -> Result<(), String> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let p = Project::mount(&dir)?;
        let mut game = Campaign::open(&dir, &p, p.showcase, None)?;
        let map = game.atlas.as_ref().unwrap();
        assert_eq!(game.island_routes().count(), 61);
        assert_eq!(game.island_routes().filter(|(_, b)| *b).count(), 4);
        assert_eq!(
            game.districts.roads.values().filter(|r| r.looped).count(),
            4
        );
        let network = game.districts.network.as_ref().unwrap();
        let mut total = 0.;
        let mut samples = 0;
        for lane in network.lanes() {
            let length = network.length(lane.id).unwrap();
            let r = &game.districts.roads[&lane.id];
            total += length;
            for i in 1..10 {
                let t = length * i as f32 * 0.1;
                let point = network.sample(lane.id, t).unwrap();
                let view = game
                    .districts
                    .route(point.position, point.forward)
                    .ok_or("No route at lane sample")?;
                assert_eq!(view.name, r.name);
                assert_eq!(view.bridge, r.bridge);
                assert!((view.distance - t).abs() < 0.003);
                assert!(view.bearing.is_finite() && view.ahead.is_finite());
                let rev = game
                    .districts
                    .route(point.position, -point.forward)
                    .unwrap();
                assert!((view.distance + rev.distance - length).abs() < 0.003);
                assert!(
                    game.districts
                        .route(point.position + Vec3::Y * 80., point.forward)
                        .is_none()
                );
                samples += 1;
            }
        }
        eprintln!(
            "{} district labels, {total:.2} m, {samples} directed samples",
            map.items.len()
        );
        let entries: Vec<_> = map.items.iter().map(|w| w.arrival).collect();
        let family = GameplayTag::from("Area.GameDevelopmentSuite");
        let mut tags = std::collections::BTreeSet::new();
        let mut on_route = 0;
        for (idx, id) in entries.into_iter().enumerate() {
            let old = game.region().map(|r| r.index);
            game.step(Command {
                arrival: Some(id as u32),
                ..Default::default()
            })?;
            let area = game.region().ok_or("Missing region")?;
            on_route += usize::from(area.route.is_some());
            assert_eq!(area.index, idx);
            let t = area
                .tag
                .ok_or_else(|| format!("Missing local tag for {}", area.name))?;
            assert!(GameplayTag::from(t).matches(&family) && tags.insert(t.to_owned()));
            if old != Some(idx) {
                assert_eq!(
                    game.region_transition(),
                    Some(RegionChange {
                        tick: game.tick,
                        entered: Some(idx),
                        exited: old
                    })
                );
            }
            game.step(Command::default())?;
            assert!(game.region_transition().is_none());
        }
        assert_eq!(tags.len(), 13);
        eprintln!("{on_route} chart markers on route footprints");
        assert_eq!(on_route, 13);
        // Walk along a measured path using camera-relative input, without
        // moving the capsule by hand. Follow its changing look-ahead point.
        let first = game.atlas.as_ref().unwrap().items[0].arrival;
        game.step(Command {
            arrival: Some(first as u32),
            ..Default::default()
        })?;
        let origin = game.player.position;
        let initial = game
            .region()
            .and_then(|v| v.route)
            .ok_or("No road at first arrival")?;
        let road = initial.name.to_owned();
        let from = initial.distance;
        for _ in 0..200 {
            let view = game
                .region()
                .and_then(|v| v.route)
                .ok_or("Lost path during walk")?;
            let offset = view.bearing;
            game.step(Command {
                movement: [offset.sin(), 0., offset.cos()],
                look: [offset.clamp(-0.015, 0.015), 0.],
                ..Default::default()
            })?;
        }
        let end = game
            .region()
            .and_then(|v| v.route)
            .ok_or("Lost path at destination")?;
        let dist = game.player.position.distance(origin);
        eprintln!(
            "Walk {dist:.2} m, along route {from:.2} to {:.2}",
            end.distance
        );
        assert!(dist > 2. && road == end.name && end.distance > from);
        assert_eq!(
            game.verify_replay(&game.export_replay()?)?.digest(),
            game.digest()
        );
        // Do not connect a reordered set of component IDs by drawing a
        // shortcut across an island. Unrelated maps have no derived routes.
        assert!(
            Districts::mount(&p, None, &[], &[], &dir)?
                .network
                .is_none()
        );
        let mut malformed = p;
        let m = malformed.lookup[&malformed.showcase];
        let path = malformed.data.maps[m]
            .actors
            .iter_mut()
            .find(|actor| actor.kind == "BP_GDS_S_IslandRoute_C")
            .unwrap();
        let order = path.fields["generated spline meshes"]
            .as_array_mut()
            .unwrap();
        order[1] = order[0].clone();
        assert!(
            Districts::mount(
                &malformed,
                game.atlas.as_ref(),
                &game.arrivals,
                &game.placements,
                &dir
            )
            .is_err()
        );
        Ok(())
    }
}
