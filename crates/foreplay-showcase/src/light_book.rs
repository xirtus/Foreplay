//! The light in the corners of houses and fountains, kept in a file between starts: following its
//! rays is most of the time it takes to build the town.

use crate::cave::file;
use foreplay_riviera::bake::{self, LightBook};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

/// How the names of these files start.
const NAME: &str = "island-light-";

/// Light under its name, and whether this start used it.
#[derive(Default)]
struct Pages {
    of: HashMap<u64, (Vec<f32>, bool)>,
    new: usize,
}

static PAGES: Mutex<Option<Pages>> = Mutex::new(None);

struct Book;

impl LightBook for Book {
    fn find(&self, name: u64) -> Option<Vec<f32>> {
        let mut pages = PAGES.lock().ok()?;
        let page = pages.get_or_insert_with(read_pages).of.get_mut(&name)?;
        page.1 = true;
        Some(page.0.clone())
    }

    fn keep(&self, name: u64, light: Vec<f32>) {
        if let Some(p) = PAGES.lock().ok().as_mut().and_then(|p| p.as_mut()) {
            p.of.insert(name, (light, true));
            p.new += 1;
        }
    }
}

fn path() -> Option<PathBuf> {
    // tests follow the rays unless a folder is named
    let named = !cfg!(test) || std::env::var_os("FP_CACHE_DIR").is_some();
    let dir = file::folder().filter(|_| named)?;
    Some(dir.join(format!("{NAME}{:016x}.bin", file::hash(bake::code_id(), include_bytes!("light_book.rs")))))
}

/// Install the book without touching its file. Whole-district hits need no per-corner data.
pub(crate) fn open() {
    if path().is_none() { return; }
    if let Ok(mut pages) = PAGES.lock() {
        *pages = None;
    }
    bake::set_book(Box::new(Book));
}

fn read_pages() -> Pages {
    let Some(path) = path() else { return Pages::default() };
    let of = file::read(&path).and_then(|b| from_bytes(&b)).unwrap_or_default();
    crate::load_log::note(&format!("[light] {} shapes known from {}", of.len(), path.display()));
    Pages { of, new: 0 }
}

/// Release the corner data after scene construction. A later standalone bake can load it again.
pub(crate) fn save() {
    let Some(pages) = PAGES.lock().ok().and_then(|mut p| p.take()) else { return };
    if pages.new == 0 { return; }
    let Some(path) = path() else { return };
    if let Err(e) = file::write(&path, NAME, &to_bytes(&pages.of)) {
        crate::load_log::note(&format!("[light] not kept: {e}"));
    }
}

/// For every shape its name, how many points it has, and their light.
fn to_bytes(of: &HashMap<u64, (Vec<f32>, bool)>) -> Vec<u8> {
    let mut used: Vec<_> = of.iter().filter(|(_, p)| p.1).collect();
    used.sort_unstable_by_key(|(name, _)| **name);
    let mut out = Vec::with_capacity(used.iter().map(|(_, p)| 16 + p.0.len() * 4).sum());
    for (name, (light, _)) in used {
        out.extend_from_slice(&name.to_le_bytes());
        out.extend_from_slice(&(light.len() as u64).to_le_bytes());
        out.extend_from_slice(bytemuck::cast_slice(light));
    }
    out
}

fn from_bytes(mut b: &[u8]) -> Option<HashMap<u64, (Vec<f32>, bool)>> {
    let mut of = HashMap::new();
    while !b.is_empty() {
        let (head, rest) = b.split_at_checked(16)?;
        let word = |at: usize| u64::from_le_bytes(head[at..at + 8].try_into().unwrap());
        let (light, rest) = rest.split_at_checked(usize::try_from(word(8)).ok()?.checked_mul(4)?)?;
        of.insert(word(0), (bytemuck::pod_collect_to_vec(light), false));
        b = rest;
    }
    Some(of)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_book_comes_back_without_unused_pages() {
        let of = HashMap::from([(7, (vec![0.25, 1.0, 0.5], true)), (9, (vec![0.1], false)), (3, (vec![], true))]);
        let bytes = to_bytes(&of);
        let back = from_bytes(&bytes).expect("whole");
        assert_eq!(back, HashMap::from([(7, (vec![0.25, 1.0, 0.5], false)), (3, (vec![], false))]));
        assert!(from_bytes(&bytes[..bytes.len() - 1]).is_none());
    }
}
