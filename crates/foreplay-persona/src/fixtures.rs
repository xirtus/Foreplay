// SPDX-License-Identifier: MPL-2.0

//! Test fixtures that live outside git (the Tina and MetaHuman study files in
//! the git-ignored `port_mounts/` tree on the Mac).
//!
//! A test that needs such a fixture calls [`skip_or_fail`] when it is absent.
//! Normally that prints the reason and the test returns. With
//! `FOREPLAY_REQUIRE_FIXTURES=1` (set by `scripts/persona/test_with_fixtures.sh`)
//! it panics instead, so a gate run on the Mac can never pass on a missing file.

/// Environment variable that turns fixture skips into failures.
pub const REQUIRE_FIXTURES_ENV: &str = "FOREPLAY_REQUIRE_FIXTURES";

/// True when missing fixtures must fail the test.
pub fn fixtures_required() -> bool {
    std::env::var(REQUIRE_FIXTURES_ENV).is_ok_and(|value| !value.is_empty() && value != "0")
}

/// Reports a missing fixture: panics when fixtures are required, else prints.
#[track_caller]
pub fn skip_or_fail(reason: &str) {
    if fixtures_required() {
        panic!("{REQUIRE_FIXTURES_ENV} is set and a fixture is missing: {reason}");
    }
    eprintln!("{reason}");
}

#[cfg(test)]
mod tests {
    #[test]
    fn skip_prints_without_the_env() {
        if !super::fixtures_required() {
            super::skip_or_fail("skipping nothing: self-test");
        }
    }
}
