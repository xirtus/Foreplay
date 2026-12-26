//! Threads that share the processor's work on a frame: choosing what is in view and posing people.
//! They stay alive between frames. `FP_CULL_THREADS` sets how many (1: no help, the frame's own
//! thread does it all).

use rayon::{ThreadPool, ThreadPoolBuilder};
use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

/// The shared threads; `None` where the frame's own thread works alone.
pub fn pool() -> Option<&'static ThreadPool> {
    // What is worked out aside shares among its own threads and leaves these to the frame.
    if ASIDE.get() {
        return aside();
    }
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

thread_local! {
    /// Whether this is one of the threads of [`aside`].
    static ASIDE: Cell<bool> = const { Cell::new(false) };
}

/// Threads for what no frame waits for: a quarter of the cores, four at most. The threads of [`pool`] would not do: one that
/// waits for its part of a frame takes up any other work meanwhile, however long that is.
fn aside() -> Option<&'static ThreadPool> {
    static POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get() / 4).clamp(1, 4);
        ThreadPoolBuilder::new().num_threads(threads).thread_name(|k| format!("aside-{k}")).start_handler(|_| ASIDE.set(true)).build().ok()
    })
    .as_ref()
}

/// Something that is worked on aside now and then, while frames go on without it.
pub struct Away<T> {
    here: Option<T>,
    back: Option<Receiver<T>>,
}

impl<T: Send + 'static> Away<T> {
    pub fn new(it: T) -> Self {
        Self { here: Some(it), back: None }
    }

    /// It, unless somebody works on it still.
    pub fn here(&mut self) -> Option<&mut T> {
        match self.back.as_ref().map(Receiver::try_recv) {
            Some(Ok(it)) => (self.here, self.back) = (Some(it), None),
            Some(Err(TryRecvError::Disconnected)) => panic!("lost in work aside"),
            _ => {}
        }
        self.here.as_mut()
    }

    /// It, once nobody works on it any more.
    pub fn wait(&mut self) -> &mut T {
        if let Some(back) = self.back.take() {
            self.here = Some(back.recv().expect("work aside comes to an end"));
        }
        self.here.as_mut().expect("here or away")
    }

    /// Has `work` done on it aside, after what is done on it already; where there are no threads for that, at once.
    pub fn send(&mut self, work: impl FnOnce(&mut T) + Send + 'static) {
        self.wait();
        let Some(mut it) = self.here.take() else { return };
        let Some(pool) = aside() else {
            work(&mut it);
            self.here = Some(it);
            return;
        };
        let (to, back) = channel();
        self.back = Some(back);
        pool.spawn(move || {
            work(&mut it);
            // Nobody wants it any more when the game is over.
            let _ = to.send(it);
        });
    }
}

/// `f` on the shared threads, so that what it hands out goes to them.
pub fn run<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    match pool() {
        Some(p) => p.install(f),
        None => f(),
    }
}

/// Both results, side by side where there are threads for it.
pub fn both<A: Send, B: Send>(a: impl FnOnce() -> A + Send, b: impl FnOnce() -> B + Send) -> (A, B) {
    match pool() {
        Some(p) => p.install(|| rayon::join(a, b)),
        None => (a(), b()),
    }
}

/// `f` of every item, in order; each item is worth handing over.
pub fn each<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    use rayon::prelude::*;
    match pool() {
        Some(p) if items.len() > 1 => p.install(|| items.par_iter().with_max_len(1).map(&f).collect()),
        _ => items.iter().map(f).collect(),
    }
}

/// `f` of every item, which it may change, with its place, in order; each item is worth handing over.
pub fn each_mut<T: Send, R: Send>(items: &mut [T], f: impl Fn(usize, &mut T) -> R + Sync) -> Vec<R> {
    use rayon::prelude::*;
    match pool() {
        Some(p) if items.len() > 1 => p.install(|| items.par_iter_mut().with_max_len(1).enumerate().map(|(i, x)| f(i, x)).collect()),
        _ => items.iter_mut().enumerate().map(|(i, x)| f(i, x)).collect(),
    }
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
    fn everybody_is_changed_in_their_place() {
        let mut all = [1, 2, 3, 4, 5];
        assert_eq!(each_mut(&mut all, |i, x| { *x *= 2; i as i32 + *x }), [2, 5, 8, 11, 14]);
        assert_eq!(all, [2, 4, 6, 8, 10]);
    }

    #[test]
    fn work_aside_comes_back_in_order() {
        let mut it = Away::new(vec![0]);
        assert_eq!(it.here(), Some(&mut vec![0]));
        let (go, wait) = channel::<()>();
        it.send(move |v| {
            wait.recv().expect("the test goes on");
            v.extend(list(2000, |i| i).iter().rev().take(1));
        });
        assert_eq!(it.here(), None);
        go.send(()).expect("somebody waits");
        it.send(|v| v.push(2));
        assert_eq!(it.wait(), &[0, 1999, 2]);
    }

    #[test]
    fn a_list_is_the_same_as_one_made_in_order() {
        for n in [0, 1, 1024, 1025, 10_000] {
            assert_eq!(list(n, |i| i * 3), (0..n).map(|i| i * 3).collect::<Vec<_>>());
        }
    }
}
