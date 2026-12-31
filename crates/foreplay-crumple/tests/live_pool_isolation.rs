// SPDX-License-Identifier: MPL-2.0
//! Isolated process test verifying `foreplay_crumple::live`'s dedicated live pool does not
//! stall behind a saturated global Rayon pool (kept in its own integration binary so blocking
//! the process-wide global Rayon pool cannot interfere with concurrent `--lib` unit tests).

use foreplay_crumple::live::{has_live_pool_for_test, run_in_live_pool_for_test};
use rayon::prelude::*;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[test]
fn live_pool_isolates_from_saturated_global_rayon_pool() {
    if !has_live_pool_for_test() {
        return;
    }

    struct ReleaseGuard(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for ReleaseGuard {
        fn drop(&mut self) {
            let (lock, cvar) = &*self.0;
            let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
            *done = true;
            cvar.notify_all();
        }
    }

    let global_threads = rayon::current_num_threads();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
    let (exited_tx, exited_rx) = std::sync::mpsc::channel::<()>();
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let guard = ReleaseGuard(Arc::clone(&release));

    for _ in 0..global_threads {
        let entered = entered_tx.clone();
        let exited = exited_tx.clone();
        let rel = Arc::clone(&release);
        rayon::spawn(move || {
            let _ = entered.send(());
            let (lock, cvar) = &*rel;
            let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
            let deadline = Instant::now() + Duration::from_secs(5);
            while !*done {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    break;
                };
                let (g, res) = cvar.wait_timeout(done, left).unwrap_or_else(|e| e.into_inner());
                done = g;
                if res.timed_out() {
                    break;
                }
            }
            drop(done);
            let _ = exited.send(());
        });
    }

    let enter_deadline = Instant::now() + Duration::from_secs(3);
    let mut entered = 0usize;
    while entered < global_threads {
        let Some(left) = enter_deadline.checked_duration_since(Instant::now()) else {
            break;
        };
        if entered_rx.recv_timeout(left).is_ok() {
            entered += 1;
        } else {
            break;
        }
    }
    assert_eq!(
        entered, global_threads,
        "could not saturate all {global_threads} global Rayon threads"
    );

    let started = Instant::now();
    let names: Vec<String> = run_in_live_pool_for_test(|| {
        let nested =
            run_in_live_pool_for_test(|| std::thread::current().name().unwrap_or("").to_owned());
        let mut out: Vec<String> = (0..64)
            .into_par_iter()
            .with_max_len(1)
            .map(|_| std::thread::current().name().unwrap_or("").to_owned())
            .collect();
        out.push(nested);
        out
    });
    let elapsed = started.elapsed();

    drop(guard);
    let exit_deadline = Instant::now() + Duration::from_secs(5);
    for _ in 0..entered {
        let Some(left) = exit_deadline.checked_duration_since(Instant::now()) else {
            break;
        };
        let _ = exited_rx.recv_timeout(left);
    }

    assert!(
        elapsed < Duration::from_secs(2),
        "in_live_pool stalled behind saturated global Rayon pool: {elapsed:?}"
    );
    assert!(!names.is_empty());
    assert!(
        names.iter().all(|n| n.starts_with("crumple-live-")),
        "expected crumple-live-* threads, got {names:?}"
    );
}
