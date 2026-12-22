// SPDX-License-Identifier: MPL-2.0
//! Actor-preserving static mesh plans. Mirrors GroupSources,
//! PruneIncompleteActors, PruneNoBenefit and BuildOutputs
//! (HyperInstanceOptimizer/Private/Core/HyperInstancePlanner.cpp).
//! Callers classify referenced, tagged, mutable and unsupported sources.
//! The result is a dry run, with a partition of source ordinals, so the same
//! plan can be used without replacing any objects in an editor or game.
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub min_group: u32,
    pub component: u32,
    pub actor: u32,
    pub components: u32,
    pub cell_cm: f64,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            min_group: 2,
            component: 512,
            actor: 2048,
            components: 16,
            cell_cm: 10000.,
        }
    }
}
impl Limits {
    /// Mirrors FLimits (HyperInstanceDescriptor.cpp).
    pub fn normalized(self) -> Self {
        let min_group = self.min_group.clamp(2, 1_000_000);
        let component = self.component.clamp(min_group, 1_000_000);
        Self {
            min_group,
            component,
            actor: self.actor.clamp(component, 1_000_000),
            components: self.components.clamp(1, 1024),
            cell_cm: if self.cell_cm.is_finite() && self.cell_cm >= 1. {
                self.cell_cm.min(1e9)
            } else {
                10000.
            },
        }
    }
    pub fn cell(&self, location_cm: [f64; 3]) -> Result<[i64; 3], &'static str> {
        if !location_cm.iter().all(|x| x.is_finite() && x.abs() < 1e12)
            || !self.cell_cm.is_finite()
            || self.cell_cm < 1.
        {
            return Err("invalid instance location or cell size");
        }
        Ok(location_cm.map(|x| (x / self.cell_cm).floor() as i64))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Instance {
    pub actor: u64,
    pub component: u64,
    /// A caller-interned complete compatibility descriptor, including mesh,
    /// all material overrides, winding, render flags and collision settings.
    pub descriptor: u32,
    /// Canonical tag set identity. Distinct sets never share output actors.
    pub tags: u32,
    pub location_cm: [f64; 3],
    pub protected: bool,
}
#[derive(Debug, PartialEq, Eq)]
pub struct Batch {
    pub descriptor: u32,
    pub slots: Vec<u32>,
}
#[derive(Debug, PartialEq)]
pub struct Actor {
    pub cell: [i64; 3],
    pub tags: u32,
    pub origin_cm: [f64; 3],
    pub instances: u32,
    pub batches: Vec<Batch>,
}
#[derive(Debug, Default, PartialEq)]
pub struct Plan {
    pub outputs: Vec<Actor>,
    pub retained: Vec<u32>,
    pub input_components: usize,
    pub merged_actors: usize,
    pub saved_components: usize,
}
#[derive(Default)]
struct Source {
    groups: BTreeMap<usize, usize>,
    components: BTreeSet<u64>,
    retained: bool,
}
#[derive(Default)]
struct Group {
    slots: Vec<u32>,
    actors: BTreeSet<usize>,
    left: usize,
}
fn root(parent: &mut [usize], mut a: usize) -> usize {
    while parent[a] != a {
        parent[a] = parent[parent[a]];
        a = parent[a];
    }
    a
}

pub fn plan(inputs: &[Instance], limits: Limits) -> Result<Plan, &'static str> {
    if inputs.len() > u32::MAX as usize {
        return Err("instance count overflow");
    }
    let limits = limits.normalized();
    let mut sources = Vec::<Source>::new();
    let mut handles = BTreeMap::new();
    let mut actors = Vec::with_capacity(inputs.len());
    let mut identity = BTreeMap::new();
    for p in inputs {
        let id = *handles.entry(p.actor).or_insert_with(|| {
            sources.push(Source::default());
            sources.len() - 1
        });
        let signature = (p.actor, p.descriptor, p.tags);
        if identity
            .insert(p.component, signature)
            .is_some_and(|v| v != signature)
        {
            return Err("conflicting component identities");
        }
        sources[id].components.insert(p.component);
        sources[id].retained |= p.protected;
        actors.push(id);
    }
    let mut output = Plan {
        input_components: identity.len(),
        ..Plan::default()
    };
    let mut groups = Vec::<Group>::new();
    let mut order = BTreeMap::new();
    for (i, p) in inputs.iter().enumerate() {
        let actor = actors[i];
        if sources[actor].retained {
            continue;
        }
        let key = (limits.cell(p.location_cm)?, p.descriptor, p.tags);
        let group = *order.entry(key).or_insert_with(|| {
            groups.push(Group::default());
            groups.len() - 1
        });
        let row = &mut groups[group];
        row.slots.push(i as u32);
        row.actors.insert(actor);
        row.left += 1;
        *sources[actor].groups.entry(group).or_default() += 1;
    }
    // A small group can invalidate siblings on a different component or
    // in a different spatial cell. Each group enters this queue at most once.
    let min = limits.min_group as usize;
    let mut remove: VecDeque<_> = groups
        .iter()
        .enumerate()
        .filter_map(|(id, g)| (g.left < min).then_some(id))
        .collect();
    while let Some(weak) = remove.pop_front() {
        for a in std::mem::take(&mut groups[weak].actors) {
            let source = &mut sources[a];
            if source.retained {
                continue;
            }
            source.retained = true;
            for (&cell, &n) in &source.groups {
                let left = &mut groups[cell].left;
                if *left >= min && *left - n < min {
                    remove.push_back(cell)
                }
                *left -= n;
            }
        }
    }
    // Charge the split cost to the complete connected set of actors.
    let mut parent: Vec<_> = (0..sources.len()).collect();
    for g in &groups {
        let mut ids = g.actors.iter().copied().filter(|&a| !sources[a].retained);
        if let Some(first) = ids.next() {
            let head = root(&mut parent, first);
            for id in ids {
                let r = root(&mut parent, id);
                parent[r] = head;
            }
        }
    }
    let cap = limits.component as usize;
    let mut cost = vec![(0usize, 0usize); sources.len()];
    for (i, s) in sources.iter().enumerate() {
        if !s.retained {
            cost[root(&mut parent, i)].0 += s.components.len();
        }
    }
    for g in &groups {
        if let Some(&i) = g.actors.iter().find(|&&a| !sources[a].retained) {
            cost[root(&mut parent, i)].1 += g.left.div_ceil(cap);
        }
    }
    for (i, s) in sources.iter_mut().enumerate() {
        let (old, new) = cost[root(&mut parent, i)];
        s.retained |= old <= new;
        if !s.retained {
            output.merged_actors += 1;
        }
    }
    output.saved_components = cost
        .into_iter()
        .map(|(old, new)| old.saturating_sub(new))
        .sum();
    for (i, &a) in actors.iter().enumerate() {
        if sources[a].retained {
            output.retained.push(i as u32);
        }
    }
    for ((cell, descriptor, tags), id) in order {
        let slots = &mut groups[id].slots;
        slots.retain(|&s| !sources[actors[s as usize]].retained);
        slots.sort_by_key(|&i| {
            let p = &inputs[i as usize];
            (p.actor, p.component)
        });
        for part in slots.chunks(cap) {
            let n = part.len() as u32;
            if output.outputs.last().is_none_or(|a| {
                a.cell != cell
                    || a.tags != tags
                    || a.instances + n > limits.actor
                    || a.batches.len() >= limits.components as usize
            }) {
                output.outputs.push(Actor {
                    cell,
                    tags,
                    origin_cm: inputs[part[0] as usize].location_cm,
                    instances: 0,
                    batches: Vec::new(),
                });
            }
            let a = output.outputs.last_mut().expect("new batch has an actor");
            a.instances += n;
            a.batches.push(Batch {
                descriptor,
                slots: part.to_vec(),
            });
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(a: u64, c: u64, x: f64) -> Instance {
        Instance {
            actor: a,
            component: c,
            descriptor: 1,
            tags: 0,
            location_cm: [x, 0., 0.],
            protected: false,
        }
    }
    #[test]
    fn preserve_complete_actors_across_hyper_cells() {
        let all = [
            row(0, 0, -0.5),
            row(0, 0, 1.),
            row(1, 1, 2.),
            row(1, 2, 10000.),
            row(2, 3, 10000.),
        ];
        let p = plan(&all, Limits::default()).unwrap();
        assert_eq!(p.retained, vec![0, 1, 2, 3, 4]);
        assert_eq!(p.merged_actors, 0);
        let mut live = all.to_vec();
        live.push(row(3, 4, -850.));
        let p = plan(&live, Limits::default()).unwrap();
        assert!(p.retained.is_empty());
        assert_eq!(
            p.outputs.iter().map(|a| a.cell[0]).collect::<Vec<_>>(),
            [-1, 0, 1]
        );
        assert_eq!((p.input_components, p.saved_components), (5, 2));
        live[2].protected = true;
        assert_eq!(plan(&live, Limits::default()).unwrap().retained.len(), 6);
    }
    #[test]
    fn cost_of_existing_instances_is_charged_per_component() {
        let mut v = vec![row(1, 1, 0.); 10];
        let cfg = Limits {
            component: 4,
            ..Default::default()
        };
        v.push(row(2, 2, 0.));
        assert_eq!(plan(&v, cfg).unwrap().retained.len(), 11);
        v.extend((3..=6).map(|n| row(n, n, 0.)));
        let p = plan(&v, cfg).unwrap();
        assert_eq!((p.merged_actors, p.saved_components), (6, 2));
        assert_eq!(p.outputs[0].batches[3].slots.len(), 3);
    }
    #[test]
    fn stable_output_and_coherent_limits() {
        let mut v = (0..11).map(|i| row(i, i, i as f64)).collect::<Vec<_>>();
        let limits = Limits {
            component: 3,
            actor: 5,
            components: 1,
            ..Default::default()
        };
        let p = plan(&v, limits).unwrap();
        assert_eq!(p.outputs.len(), 4);
        v.reverse();
        let sorted = plan(&v, limits).unwrap();
        for (a, b) in p.outputs.iter().zip(&sorted.outputs) {
            assert_eq!(a.origin_cm, b.origin_cm);
            assert_eq!(a.instances, b.instances);
        }
        let bad = Limits {
            cell_cm: f64::NAN,
            component: 0,
            actor: 0,
            components: 0,
            min_group: 0,
        };
        let p = plan(&v, bad).unwrap();
        assert_eq!(p.outputs.len(), 6);
        assert_eq!(p.outputs.iter().map(|a| a.instances).sum::<u32>(), 11);
        v[0].component = 1;
        assert!(plan(&v, limits).is_err());
        v[0].component = 10;
        v[0].location_cm[1] = f64::INFINITY;
        assert!(plan(&v, limits).is_err());
    }
    #[test]
    fn no_loss_or_partial_actor_in_randomized_plans() {
        let mut seed = 75u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 12
        };
        for _ in 0..128 {
            let cfg = Limits {
                component: next() % 19,
                actor: next() % 60,
                components: next() % 8,
                min_group: next() % 6,
                ..Default::default()
            }
            .normalized();
            let mut v = Vec::new();
            for a in 0..128u64 {
                let tags = next() % 2;
                for c in 0..1 + next() % 4 {
                    let descriptor = next() % 4;
                    for _ in 0..1 + next() % 3 {
                        let mut e = row(
                            a,
                            a * 4 + u64::from(c),
                            (f64::from(next() % 5) - 2.) * 10000.,
                        );
                        e.tags = tags;
                        e.protected = next() % 26 == 0;
                        e.descriptor = descriptor;
                        v.push(e);
                    }
                }
            }
            let p = plan(&v, cfg).unwrap();
            let mut hits = vec![0; v.len()];
            let mut retained = BTreeSet::new();
            let mut left = BTreeSet::new();
            for i in p.retained {
                let n = i as usize;
                hits[n] += 1;
                retained.insert(v[n].actor);
                left.insert(v[n].component);
            }
            let mut batches = 0;
            for a in p.outputs {
                assert!(a.instances <= cfg.actor && a.batches.len() <= cfg.components as usize);
                batches += a.batches.len();
                for b in a.batches {
                    assert!(b.slots.len() <= cfg.component as usize);
                    for i in b.slots {
                        let n = i as usize;
                        hits[n] += 1;
                        let inst = v[n];
                        assert!(!inst.protected && !retained.contains(&inst.actor));
                        assert_eq!(
                            (
                                inst.descriptor,
                                inst.tags,
                                cfg.cell(inst.location_cm).unwrap()
                            ),
                            (b.descriptor, a.tags, a.cell)
                        );
                    }
                }
            }
            assert!(hits.iter().all(|&x| x == 1));
            assert_eq!(
                left.len() + batches + p.saved_components,
                p.input_components
            );
        }
    }
}
