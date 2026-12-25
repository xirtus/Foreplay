//! Threads that share the processor's work on a frame: choosing what is in view and posing people.
//! They stay alive between frames. `FP_CULL_THREADS` sets how many (1: no help, the frame's own
//! thread does it all).

use rayon::{ThreadPool, ThreadPoolBuilder};
use std::sync::OnceLock;

/// The shared threads; `None` where the frame's own thread works alone.
pub fn pool() -> Option<&'static ThreadPool> {
    static POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::env::var("FP_CULL_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()).min(8))
            .clamp(1, 16);
        if threads < 2 {
            return None;
        }
        ThreadPoolBuilder::new().num_threads(threads).thread_name(|k| format!("frame-{k}")).build().ok()
    })
    .as_ref()
}

/// Writes `make(i)` to each place `i` of `out`, on the shared threads where there are any.
pub fn fill<T: Send>(out: &mut [T], make: impl Fn(usize, &mut T) + Sync) {
    /// Enough of them to be worth handing over.
    const PART: usize = 1024;
    match pool() {
        Some(p) if out.len() > PART => p.scope(|s| {
            for (k, part) in out.chunks_mut(PART).enumerate() {
                let make = &make;
                s.spawn(move |_| part.iter_mut().enumerate().for_each(|(i, x)| make(k * PART + i, x)));
            }
        }),
        _ => out.iter_mut().enumerate().for_each(|(i, x)| make(i, x)),
    }
}

/// [`fill`] into a new list of `n`.
pub fn list<T: Send + Clone + Default>(n: usize, make: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut out = vec![T::default(); n];
    fill(&mut out, |i, x| *x = make(i));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_is_the_same_as_one_made_in_order() {
        for n in [0, 1, 1024, 1025, 10_000] {
            assert_eq!(list(n, |i| i * 3), (0..n).map(|i| i * 3).collect::<Vec<_>>());
        }
    }
}
