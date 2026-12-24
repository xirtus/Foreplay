// SPDX-License-Identifier: MPL-2.0
//! Phase timers for the speed tests: wall time and processor time per phase, summed over all
//! threads. Outside test builds everything here is empty and compiles to nothing.
//!
//! `POLY_PHASES=1 cargo test --release -p foreplay-polyamour --lib speed_ -- --ignored
//! --nocapture --test-threads=1`

#[cfg(test)]
mod on {
    use std::time::Instant;

    fn wanted() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("POLY_PHASES").is_some())
    }

    /// Milliseconds on a processor per thread of this process, by thread id. Zero where the
    /// system does not tell (anything but Linux).
    pub(crate) fn thread_ms() -> Vec<(u32, f64)> {
        let Ok(tasks) = std::fs::read_dir("/proc/self/task") else {
            return Vec::new();
        };
        let mut all: Vec<(u32, f64)> = tasks
            .flatten()
            .filter_map(|t| {
                let text = std::fs::read_to_string(t.path().join("schedstat")).ok()?;
                let ns: f64 = text.split_whitespace().next()?.parse().ok()?;
                Some((t.file_name().to_str()?.parse().ok()?, ns * 1e-6))
            })
            .collect();
        all.sort_unstable_by_key(|t| t.0);
        all
    }

    pub(crate) fn cpu_ms() -> f64 {
        thread_ms().iter().map(|t| t.1).sum()
    }

    pub(crate) struct Phases(Option<(&'static str, Instant, f64)>);

    impl Phases {
        pub(crate) fn start(what: &'static str) -> Self {
            Self(wanted().then(|| (what, Instant::now(), cpu_ms())))
        }
        /// Ends the phase that began at the last lap.
        pub(crate) fn lap(&mut self, name: &str) {
            if let Some((what, t, cpu)) = &mut self.0 {
                let wall = t.elapsed().as_secs_f64() * 1e3;
                let now = cpu_ms();
                println!(
                    "  PHASE {what}/{name}: wall {wall:.2} ms, cpu {:.2} ms",
                    now - *cpu
                );
                (*t, *cpu) = (Instant::now(), now);
            }
        }
    }
}

#[cfg(not(test))]
mod off {
    pub(crate) struct Phases;

    impl Phases {
        #[inline(always)]
        pub(crate) fn start(_: &'static str) -> Self {
            Self
        }
        #[inline(always)]
        pub(crate) fn lap(&mut self, _: &str) {}
    }
}

#[cfg(not(test))]
pub(crate) use off::Phases;
#[cfg(test)]
pub(crate) use on::{Phases, thread_ms};
