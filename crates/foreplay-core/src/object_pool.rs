// SPDX-License-Identifier: MPL-2.0
//! Reusable actor storage for fixed-step effects.
//! Mirrors Initialize New Pool, Pop First Available Actor and Return Actor
//! To Pool (AC_GS_ObjectPool.uasset). The source pops Array_LastIndex.
//! Factory and release order are stable. Never hand out an index as a lasting
//! reference to an object because a later lease can occupy the same slot.

#[derive(Clone, Debug)]
pub struct ObjectPool<T> {
    objects: Vec<T>,
    idle: Vec<u16>,
    live: Vec<u16>,
    limit: u16,
}

impl<T: Default> ObjectPool<T> {
    /// The hard bound applies to live and idle slots together.
    pub fn new(initial: u16, limit: u16) -> Option<Self> {
        if initial > limit || limit == 0 {
            return None;
        }
        let mut pool = Self {
            objects: Vec::with_capacity(initial.into()),
            live: Vec::with_capacity(initial.into()),
            idle: Vec::with_capacity(initial.into()),
            limit,
        };
        pool.prewarm(initial);
        Some(pool)
    }

    /// Idempotent even if some actors are out on loan.
    pub fn prewarm(&mut self, requested: u16) -> u16 {
        let start = self.capacity();
        let end = requested.min(self.limit).max(start);
        self.objects.resize_with(usize::from(end), T::default);
        self.idle.extend(start..end);
        end - start
    }

    /// Allocate only on overflow. The caller resets any previous payload.
    pub fn checkout(&mut self) -> Option<&mut T> {
        if self.idle.is_empty() {
            self.prewarm(self.capacity().saturating_add(1));
        }
        let slot = self.idle.pop()?;
        self.live.push(slot);
        Some(&mut self.objects[usize::from(slot)])
    }

    /// Visit actors in checkout order. Return finished actors exactly once.
    pub fn update(&mut self, mut keep: impl FnMut(&mut T) -> bool) {
        self.live.retain(|&slot| {
            let active = keep(&mut self.objects[usize::from(slot)]);
            if !active {
                self.idle.push(slot);
            }
            active
        });
    }

    pub fn capacity(&self) -> u16 {
        self.objects.len() as u16
    }

    pub fn active(&self) -> impl ExactSizeIterator<Item = (u16, &T)> {
        self.live
            .iter()
            .map(|&slot| (slot, &self.objects[usize::from(slot)]))
    }

    pub fn idle_slots(&self) -> &[u16] {
        &self.idle
    }

    /// Rebuild only meaningful payloads. Prove the saved slot lists form an
    /// exact permutation before restoring. Idle payloads are reset.
    pub fn from_parts(idle: Vec<u16>, active: Vec<(u16, T)>, limit: u16) -> Option<Self> {
        let count = u16::try_from(idle.len().checked_add(active.len())?).ok()?;
        let mut pool = Self::new(count, limit)?;
        let mut seen = vec![false; usize::from(count)];
        for id in idle.iter().chain(active.iter().map(|(id, _)| id)) {
            if std::mem::replace(seen.get_mut(usize::from(*id))?, true) {
                return None;
            }
        }
        pool.idle = idle;
        for (id, state) in active {
            pool.live.push(id);
            pool.objects[usize::from(id)] = state;
        }
        Some(pool)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn last_free_overflow_and_reuse_without_reallocation() {
        let mut p = ObjectPool::<String>::new(2, 3).unwrap();
        p.checkout().unwrap().push_str("one");
        assert_eq!(p.prewarm(2), 0);
        p.checkout().unwrap().push_str("two");
        p.checkout().unwrap().push_str("three");
        assert!(p.checkout().is_none());
        assert_eq!(p.active().map(|v| v.0).collect::<Vec<_>>(), [1, 0, 2]);
        p.update(|v| v == "two");
        assert_eq!(p.idle_slots(), [1, 2]);
        assert_eq!(p.checkout().unwrap(), "three");
        assert_eq!(p.checkout().unwrap(), "one");
        p.update(|v| {
            v.clear();
            false
        });
        p.update(|_| false);
        assert_eq!(p.idle_slots(), [0, 2, 1]);
        assert_eq!(p.capacity(), 3);
    }
    #[test]
    fn reject_alias_hole_limit_and_overflow() {
        for (idle, live) in [
            (vec![0, 0], vec![]),
            (vec![0], vec![(0, 1)]),
            (vec![0], vec![(2, 1)]),
            (vec![], vec![(0, 0), (0, 1)]),
            (vec![0, 1, 2], vec![]),
            (vec![u16::MAX], vec![]),
        ] {
            assert!(ObjectPool::from_parts(idle, live, 2).is_none());
        }
        assert!(ObjectPool::<u8>::new(3, 2).is_none());
        let mut p = ObjectPool::<u8>::from_parts(vec![1], vec![(0, 7)], 2).unwrap();
        assert_eq!(p.checkout(), Some(&mut 0));
        assert_eq!(p.active().collect::<Vec<_>>(), [(0, &7), (1, &0)]);
    }
    #[test]
    fn stable_layout_survives_long_churn() {
        let mut p = ObjectPool::<u32>::new(100, 128).unwrap();
        for step in 0..3000 {
            p.update(|end| step < *end);
            for _ in 0..(step * 513 % 11) {
                if let Some(v) = p.checkout() {
                    *v = step + 1 + (step % 39)
                }
            }
            let mut slots = p
                .active()
                .map(|(i, _)| i)
                .chain(p.idle_slots().iter().copied())
                .collect::<Vec<_>>();
            slots.sort_unstable();
            assert!(slots.iter().copied().eq(0..p.capacity()));
            if step % 41 == 0 {
                p = ObjectPool::from_parts(
                    p.idle_slots().to_vec(),
                    p.active().map(|(i, v)| (i, *v)).collect(),
                    128,
                )
                .unwrap();
            }
        }
    }
}
