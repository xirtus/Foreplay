//! Parts of one person's work side by side, for a game that poses them on a thread pool (feature
//! `parallel`). A thread outside a pool does it all itself, so nothing starts threads unasked.

/// Both results.
pub(crate) fn both<A: Send, B: Send>(a: impl FnOnce() -> A + Send, b: impl FnOnce() -> B + Send) -> (A, B) {
    #[cfg(feature = "parallel")]
    if rayon::current_thread_index().is_some() {
        return rayon::join(a, b);
    }
    (a(), b())
}

/// `f` of every item, in order.
pub(crate) fn each<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    #[cfg(feature = "parallel")]
    if rayon::current_thread_index().is_some() {
        use rayon::prelude::*;
        return items.par_iter().with_max_len(1).map(&f).collect();
    }
    items.iter().map(f).collect()
}

/// `f` of every item, which it may change, in order.
pub(crate) fn each_mut<T: Send, R: Send>(items: &mut [T], f: impl Fn(&mut T) -> R + Sync) -> Vec<R> {
    #[cfg(feature = "parallel")]
    if rayon::current_thread_index().is_some() {
        use rayon::prelude::*;
        return items.par_iter_mut().with_max_len(1).map(&f).collect();
    }
    items.iter_mut().map(f).collect()
}

/// `f` of every number below `n`, in order; `part` of them are worth handing over.
pub(crate) fn list<R: Send>(n: usize, part: usize, f: impl Fn(usize) -> R + Sync) -> Vec<R> {
    #[cfg(feature = "parallel")]
    if n > part && rayon::current_thread_index().is_some() {
        use rayon::prelude::*;
        return (0..n).into_par_iter().with_min_len(part).map(&f).collect();
    }
    let _ = part;
    (0..n).map(f).collect()
}
