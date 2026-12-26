//! Things that stand near each other are looked at together: a neighbourhood that is out of sight
//! and casts no shadow into the picture is passed over at once, without a look at what stands in it.

use bevy_math::Vec3;

/// So many things at most make one neighbourhood.
const MOST: usize = 64;

/// The things `a..b` of a list, all of them within `radius` of `mid`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hood {
    pub a: usize,
    pub b: usize,
    pub mid: Vec3,
    pub radius: f32,
}

/// Neighbourhoods of things, each given by its middle and radius. The first list says which thing
/// comes to which place: the things have to be put in that order.
pub fn hoods(things: &[(Vec3, f32)]) -> (Vec<usize>, Vec<Hood>) {
    let mut order: Vec<usize> = (0..things.len()).collect();
    let mut out = Vec::with_capacity(things.len().div_ceil(MOST) * 2);
    split(things, &mut order, 0, &mut out);
    (order, out)
}

fn split(things: &[(Vec3, f32)], order: &mut [usize], a: usize, out: &mut Vec<Hood>) {
    if order.is_empty() {
        return;
    }
    let (lo, hi) = order.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), &i| (lo.min(things[i].0), hi.max(things[i].0)));
    if order.len() <= MOST {
        // in the order they came
        order.sort_unstable();
        let mid = (lo + hi) * 0.5;
        // a hair more, for rounding
        let radius = order.iter().map(|&i| things[i].0.distance(mid) + things[i].1).fold(0.0, f32::max) * 1.001 + 0.01;
        out.push(Hood { a, b: a + order.len(), mid, radius });
        return;
    }
    let axis = (hi - lo).max_position();
    let half = order.len() / 2;
    order.select_nth_unstable_by(half, |&i, &j| things[i].0[axis].total_cmp(&things[j].0[axis]).then(i.cmp(&j)));
    let (left, right) = order.split_at_mut(half);
    split(things, left, a, out);
    split(things, right, a + half, out);
}

/// `list` in the order from [`hoods`].
pub fn put<T: Clone>(list: &[T], order: &[usize]) -> Vec<T> {
    order.iter().map(|&i| list[i].clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn everything_is_in_one_neighbourhood_and_within_it() {
        let thing = |i: usize| {
            let r = |k: usize| ((i * k) as f32 * 0.618_034).fract();
            (Vec3::new(r(1) * 900.0, r(7) * 40.0, r(13) * 700.0), r(3) * 5.0)
        };
        for n in [0, 1, 64, 65, 5000] {
            let mut things: Vec<_> = (0..n).map(thing).collect();
            // many in one place
            things.extend(vec![(Vec3::ONE, 1.0); n / 4]);
            let (order, hoods) = hoods(&things);
            let mut all = order.clone();
            all.sort_unstable();
            assert_eq!(all, (0..things.len()).collect::<Vec<_>>());
            let mut at = 0;
            for h in &hoods {
                assert_eq!(h.a, at);
                assert!(h.b > h.a && h.b - h.a <= MOST);
                at = h.b;
                for &i in &order[h.a..h.b] {
                    let (p, r) = things[i];
                    assert!(p.distance(h.mid) + r <= h.radius);
                }
            }
            assert_eq!(at, things.len());
        }
    }
}
