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
