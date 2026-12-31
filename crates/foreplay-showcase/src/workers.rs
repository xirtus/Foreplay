//! Threads that share the processor's work on a frame: choosing what is in view and posing people.
//! They stay alive between frames. `FP_CULL_THREADS` sets how many (1: no help, the frame's own
//! thread does it all).

use rayon::{ThreadPool, ThreadPoolBuilder};
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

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
    let (a, b) = (Slot::new((Some(a), None)), Slot::new((Some(b), None)));
    share(2, &|k| {
        if k == 0 {
            once(&a);
        } else {
            once(&b);
        }
    });
    (made(a), made(b))
}

/// `f` of every item, in order; each item is worth handing over.
pub fn each<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let out: Vec<Slot<Option<R>>> = items.iter().map(|_| Slot::new(None)).collect();
    share(items.len(), &|k| *open(&out[k]) = Some(f(&items[k])));
    out.into_iter().map(|r| shut(r).expect("everybody had a turn")).collect()
}

/// `f` of every item, which it may change, with its place, in order; each item is worth handing over.
pub fn each_mut<T: Send, R: Send>(items: &mut [T], f: impl Fn(usize, &mut T) -> R + Sync) -> Vec<R> {
    let all: Vec<Slot<(&mut T, Option<R>)>> = items.iter_mut().map(|x| Slot::new((x, None))).collect();
    share(all.len(), &|k| {
        let (x, r) = &mut *open(&all[k]);
        *r = Some(f(k, x));
    });
    all.into_iter().map(|s| shut(s).1.expect("everybody had a turn")).collect()
}

/// So many of a long list are worth handing over.
const PART: usize = 1024;

/// Writes `make(i)` to each place `i` of `out`, on the shared threads where there are any.
pub fn fill<T: Send>(out: &mut [T], make: impl Fn(usize, &mut T) + Sync) {
    let parts: Vec<Slot<&mut [T]>> = out.chunks_mut(PART).map(Slot::new).collect();
    share(parts.len(), &|k| open(&parts[k]).iter_mut().enumerate().for_each(|(i, x)| make(k * PART + i, x)));
}

/// What one thread at a time has in hand: only ever locked by whoever got its number, so nobody waits for it.
type Slot<T> = Mutex<T>;

fn open<T>(s: &Slot<T>) -> MutexGuard<'_, T> {
    s.lock().unwrap_or_else(PoisonError::into_inner)
}

fn shut<T>(s: Slot<T>) -> T {
    s.into_inner().unwrap_or_else(PoisonError::into_inner)
}

fn once<R, F: FnOnce() -> R>(s: &Slot<(Option<F>, Option<R>)>) {
    let (f, r) = &mut *open(s);
    *r = f.take().map(|f| f());
}

fn made<R, F>(s: Slot<(Option<F>, Option<R>)>) -> R {
    shut(s).1.expect("both had a turn")
}

/// Who helps with one [`share`].
#[derive(Default)]
struct Help {
    next: AtomicUsize,
    door: Mutex<Door>,
    left: Condvar,
}

#[derive(Default)]
struct Door {
    inside: usize,
    shut: bool,
    broke: Option<Box<dyn std::any::Any + Send>>,
}

/// Shuts the door to a [`share`] and waits for the helpers inside, also when its own part broke.
struct Shutter<'a>(&'a Help);

impl Drop for Shutter<'_> {
    fn drop(&mut self) {
        let mut door = open(&self.0.door);
        door.shut = true;
        while door.inside > 0 {
            door = self.0.left.wait(door).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// `work(0)` to `work(n - 1)`, each once. The caller begins at once and does what nobody else has taken; threads of
/// [`pool`] join in as they come free. It waits only for those that have begun: with all of them busy elsewhere this
/// takes as long as doing it alone, never longer.
fn share(n: usize, work: &(dyn Fn(usize) + Sync)) {
    let crew = if n > 1 { pool() } else { None };
    let Some(crew) = crew else { return (0..n).for_each(work) };
    let help = Arc::new(Help::default());
    // What a helper is told outlives this call, `work` does not: it looks at it inside the door only.
    struct Told(*const (dyn Fn(usize) + Sync));
    // SAFETY: what it points to is `Sync`.
    unsafe impl Send for Told {}
    // SAFETY: only the lifetime changes.
    let far = unsafe { std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync + 'static)>(work) };
    let shutter = Shutter(&help);
    for _ in 0..(n - 1).min(crew.current_num_threads()) {
        let (help, told) = (help.clone(), Told(far));
        crew.spawn(move || {
            let told = told;
            {
                let mut door = open(&help.door);
                if door.shut || help.next.load(Relaxed) >= n {
                    return;
                }
                door.inside += 1;
            }
            // SAFETY: it is inside, and `share` does not return before everybody has left.
            let work = unsafe { &*told.0 };
            let broke = catch_unwind(AssertUnwindSafe(|| turns(&help.next, n, work))).err();
            let mut door = open(&help.door);
            door.inside -= 1;
            door.broke = door.broke.take().or(broke);
            help.left.notify_one();
        });
    }
    turns(&help.next, n, work);
    drop(shutter);
    let broke = open(&help.door).broke.take();
    if let Some(broke) = broke {
        resume_unwind(broke);
    }
}

/// Takes one number after the other until none is left.
fn turns(next: &AtomicUsize, n: usize, work: &(dyn Fn(usize) + Sync)) {
    loop {
        let k = next.fetch_add(1, Relaxed);
        if k >= n {
            return;
        }
        work(k);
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

    /// All shared threads are busy with something long: whoever shares out work does it alone meanwhile.
    #[test]
    fn nobody_waits_for_a_helper_that_has_not_begun() {
        let Some(p) = pool() else { return };
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let (busy, all_busy) = channel();
        for _ in 0..p.current_num_threads() {
            let (gate, busy) = (gate.clone(), busy.clone());
            p.spawn(move || {
                let _ = busy.send(());
                let _open = gate.1.wait_while(open(&gate.0), |on| !*on);
            });
        }
        // Other tests may use the threads too, so they are free sooner or later.
        (0..p.current_num_threads()).for_each(|_| all_busy.recv().expect("they begin"));
        assert_eq!(each(&[1, 2, 3], |x| x * 2), [2, 4, 6]);
        assert_eq!(both(|| 1, || 2), (1, 2));
        let mut long = vec![0; 5000];
        fill(&mut long, |i, x| *x = i);
        assert!(long.iter().enumerate().all(|(i, x)| i == *x));
        *open(&gate.0) = true;
        gate.1.notify_all();
    }

    #[test]
    fn shared_work_inside_shared_work() {
        for _ in 0..200 {
            let all: Vec<usize> = (0..20).collect();
            let sums = each(&all, |i| each(&all, |k| i * k).into_iter().sum::<usize>());
            assert_eq!(sums, all.iter().map(|i| i * 190).collect::<Vec<_>>());
        }
    }

    #[test]
    fn what_breaks_in_shared_work_breaks_the_caller() {
        for bad in 0..12 {
            let all: Vec<usize> = (0..12).collect();
            let broke = catch_unwind(AssertUnwindSafe(|| each(&all, |i| assert_ne!(*i, bad))));
            assert!(broke.is_err());
        }
        assert_eq!(each(&[1, 2], |x| x + 1), [2, 3]);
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
