//! Minimal open-addressed `u64` hash table and set (zero deps, zero `unsafe`).

const EMPTY: u64 = u64::MAX;

#[inline(always)]
fn mix(k: u64) -> usize {
    k.wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize
}

#[derive(Clone, Debug)]
pub(crate) struct FastU64Set {
    slots: Vec<u64>,
    len: usize,
    mask: usize,
}

impl Default for FastU64Set {
    fn default() -> Self {
        Self::new()
    }
}

impl FastU64Set {
    pub(crate) fn new() -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
            mask: 0,
        }
    }

    pub(crate) fn with_capacity(cap: usize) -> Self {
        let size = (cap.max(4) * 2).next_power_of_two();
        Self {
            slots: vec![EMPTY; size],
            len: 0,
            mask: size - 1,
        }
    }

    #[inline]
    fn grow(&mut self) {
        let new_size = if self.slots.is_empty() {
            16
        } else {
            self.slots.len() * 2
        };
        let mut next = Self {
            slots: vec![EMPTY; new_size],
            len: 0,
            mask: new_size - 1,
        };
        for &k in &self.slots {
            if k != EMPTY {
                next.insert(k);
            }
        }
        *self = next;
    }

    #[inline]
    pub(crate) fn insert(&mut self, key: u64) -> bool {
        debug_assert_ne!(key, EMPTY);
        if self.len * 2 >= self.slots.len() {
            self.grow();
        }
        let mut i = mix(key) & self.mask;
        loop {
            let s = self.slots[i];
            if s == key {
                return false;
            }
            if s == EMPTY {
                self.slots[i] = key;
                self.len += 1;
                return true;
            }
            i = (i + 1) & self.mask;
        }
    }

    #[inline]
    pub(crate) fn contains(&self, key: u64) -> bool {
        if self.slots.is_empty() {
            return false;
        }
        let mut i = mix(key) & self.mask;
        loop {
            let s = self.slots[i];
            if s == key {
                return true;
            }
            if s == EMPTY {
                return false;
            }
            i = (i + 1) & self.mask;
        }
    }

    /// Backshift-delete keeping linear-probe chains intact.
    #[inline]
    pub(crate) fn remove(&mut self, key: u64) -> bool {
        if self.slots.is_empty() {
            return false;
        }
        let mask = self.mask;
        let mut i = mix(key) & mask;
        loop {
            let s = self.slots[i];
            if s == EMPTY {
                return false;
            }
            if s == key {
                self.len -= 1;
                let mut j = i;
                loop {
                    j = (j + 1) & mask;
                    let k = self.slots[j];
                    if k == EMPTY {
                        self.slots[i] = EMPTY;
                        return true;
                    }
                    let ideal = mix(k) & mask;
                    if (j > i && (ideal <= i || ideal > j))
                        || (j < i && (ideal <= i && ideal > j))
                    {
                        self.slots[i] = k;
                        i = j;
                    }
                }
            }
            i = (i + 1) & mask;
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct FastU64Map<V> {
    keys: Vec<u64>,
    vals: Vec<V>,
    len: usize,
    mask: usize,
}

impl<V: Copy + Default> FastU64Map<V> {
    pub(crate) fn with_capacity(cap: usize) -> Self {
        let size = (cap.max(4) * 2).next_power_of_two();
        Self {
            keys: vec![EMPTY; size],
            vals: vec![V::default(); size],
            len: 0,
            mask: size - 1,
        }
    }

    #[inline]
    fn grow(&mut self) {
        let new_size = if self.keys.is_empty() {
            16
        } else {
            self.keys.len() * 2
        };
        let mut next = Self {
            keys: vec![EMPTY; new_size],
            vals: vec![V::default(); new_size],
            len: 0,
            mask: new_size - 1,
        };
        for (&k, &v) in self.keys.iter().zip(&self.vals) {
            if k != EMPTY {
                next.insert(k, v);
            }
        }
        *self = next;
    }

    #[inline]
    pub(crate) fn get(&self, key: u64) -> Option<V> {
        if self.keys.is_empty() {
            return None;
        }
        let mut i = mix(key) & self.mask;
        loop {
            let k = self.keys[i];
            if k == key {
                return Some(self.vals[i]);
            }
            if k == EMPTY {
                return None;
            }
            i = (i + 1) & self.mask;
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, key: u64, val: V) -> Option<V> {
        debug_assert_ne!(key, EMPTY);
        if self.len * 2 >= self.keys.len() {
            self.grow();
        }
        let mut i = mix(key) & self.mask;
        loop {
            let k = self.keys[i];
            if k == key {
                let prev = self.vals[i];
                self.vals[i] = val;
                return Some(prev);
            }
            if k == EMPTY {
                self.keys[i] = key;
                self.vals[i] = val;
                self.len += 1;
                return None;
            }
            i = (i + 1) & self.mask;
        }
    }

    #[inline]
    pub(crate) fn get_or_insert_with(&mut self, key: u64, f: impl FnOnce() -> V) -> V {
        debug_assert_ne!(key, EMPTY);
        if self.len * 2 >= self.keys.len() {
            self.grow();
        }
        let mut i = mix(key) & self.mask;
        loop {
            let k = self.keys[i];
            if k == key {
                return self.vals[i];
            }
            if k == EMPTY {
                let v = f();
                self.keys[i] = key;
                self.vals[i] = v;
                self.len += 1;
                return v;
            }
            i = (i + 1) & self.mask;
        }
    }

    #[inline]
    pub(crate) fn iter(&self) -> impl Iterator<Item = (u64, V)> + '_ {
        self.keys
            .iter()
            .zip(&self.vals)
            .filter_map(|(&k, &v)| (k != EMPTY).then_some((k, v)))
    }
}

/// CSR adjacency list (`start.len() == n + 1`).
pub(crate) struct Csr {
    pub(crate) start: Vec<u32>,
    pub(crate) list: Vec<u32>,
}

impl Csr {
    #[inline]
    pub(crate) fn row(&self, i: usize) -> &[u32] {
        &self.list[self.start[i] as usize..self.start[i + 1] as usize]
    }
}

#[inline(always)]
pub(crate) fn edge_key(a: u32, b: u32) -> u64 {
    let (lo, hi) = (a.min(b), a.max(b));
    (u64::from(lo) << 32) | u64::from(hi)
}

/// Greedy vertex-disjoint batching so consecutive constraints rarely share an endpoint.
pub(crate) fn color_order<T: Copy>(
    n_verts: usize,
    items: &mut Vec<T>,
    endpoints: impl Fn(&T) -> (u32, u32),
) {
    if items.len() < 16 {
        return;
    }
    let mut stamp = vec![0u32; n_verts];
    let mut out = Vec::with_capacity(items.len());
    let mut rem = Vec::with_capacity(items.len());
    let mut cur = std::mem::take(items);
    let mut round = 1u32;
    while !cur.is_empty() {
        rem.clear();
        for item in cur.drain(..) {
            let (a, b) = endpoints(&item);
            if stamp[a as usize] != round && stamp[b as usize] != round {
                stamp[a as usize] = round;
                stamp[b as usize] = round;
                out.push(item);
            } else {
                rem.push(item);
            }
        }
        std::mem::swap(&mut cur, &mut rem);
        round = round.wrapping_add(1).max(1);
        if round > 16 {
            out.extend(cur.drain(..));
            break;
        }
    }
    *items = out;
}

#[cfg(test)]
mod tests {
    use super::{FastU64Map, FastU64Set};

    #[test]
    fn fast_set_remove_preserves_probe_chains() {
        let mut set = FastU64Set::with_capacity(8);
        for i in 0..200u64 {
            assert!(set.insert(i * 17));
        }
        for i in (0..200u64).step_by(2) {
            assert!(set.remove(i * 17));
        }
        for i in 0..200u64 {
            assert_eq!(set.contains(i * 17), i % 2 == 1);
        }
        let mut map = FastU64Map::with_capacity(4);
        for i in 0..100u64 {
            assert_eq!(map.get_or_insert_with(i, || i as u32 + 1), i as u32 + 1);
        }
        for i in 0..100u64 {
            assert_eq!(map.get(i), Some(i as u32 + 1));
        }
    }
}
