// SPDX-License-Identifier: MPL-2.0
//! The pictures of the stained glass, one layer for each kind of light.

use foreplay_polyamour::stained_glass::{Glass, medallions, petals, prophets, roundels};

use crate::paint::halvings;
use crate::render::Pages;

const DOTS: usize = 448;

/// The Passion in sixteen pictures and six panels of three medallions each, as `foreplay-tableau`
/// painted them (`station OUT.png NUMBER --panel --per 788` and `station OUT.png field PAGE --panel
/// --per 788`, halved).
pub fn passion() -> crate::render::Res<Pages> {
    let from = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../foreplay-tableau/windows");
    let mut size = [0; 2];
    let layers = (0..22).map(|i| {
        let page = image::open(from.join(format!("{i:02}.jpg")))?.flipv().to_rgba8();
        size = [page.width(), page.height()];
        Ok(halvings(size, page.into_raw()))
    }).collect::<crate::render::Res<_>>()?;
    Ok(Pages { size, endless: false, layers })
}

/// Six layers of medallions, four of prophets, two of round pictures, two of rose petals:
/// `material.wgsl` counts on this order.
pub fn panels() -> Pages {
    let paint = |i: u64| -> Glass {
        match i {
            0..=5 => medallions(0.725, DOTS, 1 + i),
            6..=9 => prophets(1.59, DOTS, 3 + i),
            10 | 11 => roundels(DOTS, i),
            _ => petals(DOTS, i),
        }
    };
    let size = [DOTS as u32, DOTS as u32 * 6];
    let layers = std::thread::scope(|s| {
        let jobs: Vec<_> = (0..14).map(|i| s.spawn(move || halvings(size, paint(i).rgba()))).collect();
        jobs.into_iter().map(|j| j.join().expect("a painter fell off the scaffold")).collect()
    });
    Pages { size, endless: true, layers }
}
