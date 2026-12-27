//! Threads that share the processor's work on a frame: choosing what is in view and posing people.
//! They stay alive between frames. `FP_CULL_THREADS` sets how many (1: no help, the frame's own
//! thread does it all).

use rayon::{ThreadPool, ThreadPoolBuilder};
use std::cell::Cell;
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::sync::{Mutex, OnceLock, PoisonError};

/// The shared threads; `None` where the frame's own thread works alone.
pub fn pool() -> Option<&'static ThreadPool> {
    // What is worked out aside shares among its own threads and leaves these to the frame.
    match ON.get() {
        On::Aside => return aside(),
        On::Next => return next(),
        On::Frame => {}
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

/// What a thread works for.
#[derive(Clone, Copy)]
enum On {
    Frame,
    Aside,
    Next,
}

thread_local! {
    static ON: Cell<On> = const { Cell::new(On::Frame) };
}

/// Threads for what no frame waits for: a quarter of the cores, four at most. The threads of [`pool`] would not do: one that
/// waits for its part of a frame takes up any other work meanwhile, however long that is.
fn aside() -> Option<&'static ThreadPool> {
    static POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get() / 4).clamp(1, 4);
        ThreadPoolBuilder::new().num_threads(threads).thread_name(|k| format!("aside-{k}")).start_handler(|_| ON.set(On::Aside)).build().ok()
    })
    .as_ref()
}

/// Threads for what the next frame waits for: a quarter of the cores, two to four. `None` where there are too few cores for
/// frames to go on beside it.
fn next() -> Option<&'static ThreadPool> {
    static POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        if cores < 4 {
            return None;
        }
        ThreadPoolBuilder::new().num_threads((cores / 4).clamp(2, 4)).thread_name(|k| format!("next-{k}")).start_handler(|_| ON.set(On::Next)).build().ok()
    })
    .as_ref()
}

/// Something that is worked on aside now and then, while frames go on without it. Whoever uses it as it is waits until
/// nobody works on it any more.
pub struct Away<T> {
    here: OnceLock<T>,
    back: Mutex<Option<Receiver<T>>>,
}

impl<T: Send + 'static> Away<T> {
    pub fn new(it: T) -> Self {
        Self { here: OnceLock::from(it), back: Mutex::new(None) }
    }

    /// It, unless somebody works on it still.
    pub fn here(&mut self) -> Option<&mut T> {
        let back = self.back.get_mut().unwrap_or_else(PoisonError::into_inner);
        match back.as_ref().map(Receiver::try_recv) {
            Some(Ok(it)) => (self.here, *back) = (OnceLock::from(it), None),
            Some(Err(TryRecvError::Disconnected)) => panic!("lost in work aside"),
            _ => {}
        }
        self.here.get_mut()
    }

    /// It alone again, once nobody works on it.
    pub fn into_inner(self) -> T {
        let _: &T = &self;
        self.here.into_inner().expect("here now")
    }

    /// Has `work` done on it aside, after what is done on it already; where there are no threads for that, at once.
    pub fn send(&mut self, work: impl FnOnce(&mut T) + Send + 'static) {
        self.send_to(aside(), work);
    }

    /// The same for work that the next frame waits for: it does not queue behind what nobody waits for.
    pub fn send_ahead(&mut self, work: impl FnOnce(&mut T) + Send + 'static) {
        self.send_to(next(), work);
    }

    fn send_to(&mut self, pool: Option<&'static ThreadPool>, work: impl FnOnce(&mut T) + Send + 'static) {
        let Some(pool) = pool else { return work(self) };
        let _: &T = self;
        let Some(mut it) = self.here.take() else { return };
        let (to, back) = channel();
        *self.back.get_mut().unwrap_or_else(PoisonError::into_inner) = Some(back);
        pool.spawn(move || {
            work(&mut it);
            // Nobody wants it any more when the game is over.
            let _ = to.send(it);
        });
    }
}

impl<T: Send + 'static> std::ops::Deref for Away<T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.here.get_or_init(|| {
            let back = self.back.lock().unwrap_or_else(PoisonError::into_inner).take();
            back.and_then(|b| b.recv().ok()).expect("work aside comes to an end")
        })
    }
}

impl<T: Send + 'static> std::ops::DerefMut for Away<T> {
    fn deref_mut(&mut self) -> &mut T {
        let _: &T = self;
        self.here.get_mut().expect("here now")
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

/// So many of a long list are worth handing over.
const PART: usize = 1024;

/// Writes `make(i)` to each place `i` of `out`, on the shared threads where there are any.
pub fn fill<T: Send>(out: &mut [T], make: impl Fn(usize, &mut T) + Sync) {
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

/// A new list of `make(i)` for every `i` below `n`, on the shared threads where there are any: they
/// also are the first to touch its memory, which for a long list takes longer than the rest.
pub fn list<T: Send>(n: usize, make: impl Fn(usize) -> T + Sync) -> Vec<T> {
    list_and(n, 0, make)
}

/// [`list`] with room for `more` after it.
pub fn list_and<T: Send>(n: usize, more: usize, make: impl Fn(usize) -> T + Sync) -> Vec<T> {
    use rayon::prelude::*;
    let mut out = Vec::with_capacity(n + more);
    match pool() {
        Some(p) if n > PART => p.install(|| out.par_extend((0..n).into_par_iter().with_min_len(PART).map(&make))),
        _ => out.extend((0..n).map(make)),
    }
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
        assert_eq!(*it, [0, 1999, 2]);
        it.send(|v| v.truncate(1));
        assert_eq!(it.into_inner(), [0]);
    }

    #[test]
    fn a_list_is_the_same_as_one_made_in_order() {
        for n in [0, 1, 1024, 1025, 10_000] {
            assert_eq!(list(n, |i| i * 3), (0..n).map(|i| i * 3).collect::<Vec<_>>());
        }
    }
}
