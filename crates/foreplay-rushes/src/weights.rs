// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The numbers of the point tracker: where they come from, and a reader for
//! the file they come in.
//!
//! Google DeepMind publishes them under Apache 2.0. They are fetched once, into
//! the user's cache, and never live in this repository.

use sha2::{Digest as _, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

const URL: &str = "https://storage.googleapis.com/dm-tapnet/bootstap/bootstapir_checkpoint_v2.pt";
const SUM: &str = "8493c7a69e02c85b9382fbb3c7b8b539b36bc08ede744b9e99feb739a0129f4b";

/// One table of numbers and its shape, the slowest index first.
#[derive(Clone, Debug, Default)]
pub struct Table {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// All tables of a file, by name.
pub type Tables = HashMap<String, Table>;

/// Where the file is kept: `FOREPLAY_TRACKER`, else the user's cache.
#[must_use]
pub fn place() -> PathBuf {
    if let Some(p) = std::env::var_os("FOREPLAY_TRACKER") {
        return p.into();
    }
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map_or_else(std::env::temp_dir, PathBuf::from);
    home.join(".cache/foreplay/bootstapir_checkpoint_v2.pt")
}

/// Reads the tracker's numbers, fetching them the first time (209 MB).
pub fn load() -> Result<Tables, String> {
    let at = place();
    if !at.exists() {
        fetch(&at)?;
    }
    let bytes = std::fs::read(&at).map_err(|e| format!("{}: {e}", at.display()))?;
    read(&bytes).map_err(|e| format!("{}: {e}", at.display()))
}

fn fetch(at: &Path) -> Result<(), String> {
    if let Some(dir) = at.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    eprintln!("Fetching the point tracker (209 MB, once) ...");
    let half = at.with_extension("part");
    let done = Command::new("curl")
        .args(["-fL", "--retry", "3", "-#", "-o"])
        .arg(&half)
        .arg(URL)
        .status()
        .map_err(|e| format!("curl: {e}"))?;
    if !done.success() {
        return Err(format!("could not fetch {URL}"));
    }
    let bytes = std::fs::read(&half).map_err(|e| format!("{}: {e}", half.display()))?;
    let sum: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if sum != SUM {
        return Err(format!(
            "{URL} is not the file we know; left at {}",
            half.display()
        ));
    }
    std::fs::rename(&half, at).map_err(|e| format!("{}: {e}", at.display()))
}

fn u16_at(b: &[u8], i: usize) -> Option<usize> {
    Some(u16::from_le_bytes(b.get(i..i + 2)?.try_into().ok()?).into())
}

fn u32_at(b: &[u8], i: usize) -> Option<usize> {
    usize::try_from(u32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?)).ok()
}

/// The files in a zip whose entries are stored as they are, as `PyTorch`
/// writes them.
fn stored(b: &[u8]) -> Option<HashMap<String, &[u8]>> {
    let end = (0..b.len().checked_sub(21)?)
        .rev()
        .find(|&i| b[i..].starts_with(b"PK\x05\x06"))?;
    let (count, mut at) = (u16_at(b, end + 10)?, u32_at(b, end + 16)?);
    let mut all = HashMap::new();
    for _ in 0..count {
        if !b.get(at..)?.starts_with(b"PK\x01\x02") || u16_at(b, at + 10)? != 0 {
            return None;
        }
        let (long, name) = (u32_at(b, at + 24)?, u16_at(b, at + 28)?);
        let (extra, note, head) = (
            u16_at(b, at + 30)?,
            u16_at(b, at + 32)?,
            u32_at(b, at + 42)?,
        );
        let called = String::from_utf8_lossy(b.get(at + 46..at + 46 + name)?).into_owned();
        let from = head + 30 + u16_at(b, head + 26)? + u16_at(b, head + 28)?;
        all.insert(called, b.get(from..from + long)?);
        at += 46 + name + extra + note;
    }
    Some(all)
}

/// What a pickle leaves on its stack, as far as a file of tables needs it.
#[derive(Clone, Debug)]
enum Thing {
    Mark,
    Nothing,
    Int(usize),
    Text(String),
    Row(Vec<Thing>),
    /// The file in the archive that holds the numbers.
    Store(String),
    Table {
        store: String,
        from: usize,
        shape: Vec<usize>,
        step: Vec<usize>,
    },
}

/// Runs the few pickle instructions a file of tables is made of. Anything else
/// is refused: nothing in the file is ever called.
fn unpickle(p: &[u8]) -> Result<Vec<(String, Thing)>, String> {
    let short = || "the file ends too early".to_owned();
    let byte = |i: usize| p.get(i).copied().ok_or_else(short);
    let mut stack: Vec<Thing> = Vec::new();
    let mut memo: HashMap<usize, Thing> = HashMap::new();
    let mut named = Vec::new();
    let mut i = 0;
    let since = |stack: &mut Vec<Thing>| -> Result<Vec<Thing>, String> {
        let m = stack
            .iter()
            .rposition(|t| matches!(t, Thing::Mark))
            .ok_or("no mark")?;
        let rest = stack.split_off(m + 1);
        stack.pop();
        Ok(rest)
    };
    loop {
        let op = byte(i)?;
        i += 1;
        match op {
            0x80 => i += 1,
            b'}' | b')' | b']' => stack.push(Thing::Row(Vec::new())),
            b'(' => stack.push(Thing::Mark),
            b'N' | 0x88 | 0x89 => stack.push(Thing::Nothing),
            b'K' => {
                stack.push(Thing::Int(byte(i)?.into()));
                i += 1;
            }
            b'M' => {
                stack.push(Thing::Int(u16_at(p, i).ok_or_else(short)?));
                i += 2;
            }
            b'J' => {
                stack.push(Thing::Int(u32_at(p, i).ok_or_else(short)?));
                i += 4;
            }
            b'X' => {
                let n = u32_at(p, i).ok_or_else(short)?;
                let text = p.get(i + 4..i + 4 + n).ok_or_else(short)?;
                stack.push(Thing::Text(String::from_utf8_lossy(text).into_owned()));
                i += 4 + n;
            }
            b'c' => {
                // Two lines, the names of a class. We only note that it is there.
                for _ in 0..2 {
                    i += p[i..].iter().position(|&b| b == b'\n').ok_or_else(short)? + 1;
                }
                stack.push(Thing::Nothing);
            }
            b'q' => {
                memo.insert(byte(i)?.into(), stack.last().cloned().ok_or("empty")?);
                i += 1;
            }
            b'r' => {
                memo.insert(
                    u32_at(p, i).ok_or_else(short)?,
                    stack.last().cloned().ok_or("empty")?,
                );
                i += 4;
            }
            b'h' => {
                stack.push(memo.get(&byte(i)?.into()).cloned().ok_or("unknown memo")?);
                i += 1;
            }
            b'j' => {
                let k = u32_at(p, i).ok_or_else(short)?;
                stack.push(memo.get(&k).cloned().ok_or("unknown memo")?);
                i += 4;
            }
            b't' => {
                let row = since(&mut stack)?;
                stack.push(Thing::Row(row));
            }
            0x85..=0x87 => {
                let n = usize::from(op - 0x84);
                let row = stack.split_off(stack.len().checked_sub(n).ok_or("empty")?);
                stack.push(Thing::Row(row));
            }
            b'Q' => {
                // ("storage", type, key, place, count)
                let Some(Thing::Row(row)) = stack.pop() else {
                    return Err("odd storage".into());
                };
                let Some(Thing::Text(key)) = row.into_iter().nth(2) else {
                    return Err("odd storage".into());
                };
                stack.push(Thing::Store(key));
            }
            b'R' => {
                let args = stack.pop();
                stack.pop();
                stack.push(match args {
                    Some(Thing::Row(row)) => table(&row).unwrap_or(Thing::Row(Vec::new())),
                    _ => return Err("odd call".into()),
                });
            }
            b's' | b'u' => {
                let row = if op == b'u' {
                    since(&mut stack)?
                } else {
                    stack.split_off(stack.len().checked_sub(2).ok_or("empty")?)
                };
                let mut row = row.into_iter();
                while let (Some(k), Some(v)) = (row.next(), row.next()) {
                    if let (Thing::Text(k), Thing::Table { .. }) = (k, &v) {
                        named.push((k, v));
                    }
                }
            }
            b'b' => {
                stack.pop();
            }
            b'.' => return Ok(named),
            _ => {
                return Err(format!(
                    "pickle instruction {op:#x} is not one of a file of tables"
                ));
            }
        }
    }
}

/// The arguments of `_rebuild_tensor_v2`.
fn table(row: &[Thing]) -> Option<Thing> {
    let ints = |t: &Thing| match t {
        Thing::Row(r) => r
            .iter()
            .map(|x| {
                if let Thing::Int(n) = x {
                    Some(*n)
                } else {
                    None
                }
            })
            .collect::<Option<Vec<_>>>(),
        _ => None,
    };
    let [Thing::Store(store), Thing::Int(from), shape, step, ..] = row else {
        return None;
    };
    Some(Thing::Table {
        store: store.clone(),
        from: *from,
        shape: ints(shape)?,
        step: ints(step)?,
    })
}

/// Reads a `PyTorch` file of 32-bit tables.
pub fn read(bytes: &[u8]) -> Result<Tables, String> {
    let files = stored(bytes).ok_or("not a file PyTorch wrote")?;
    let (root, list) = files
        .iter()
        .find_map(|(n, b)| Some((n.strip_suffix("data.pkl")?, *b)))
        .ok_or("it has no list of tables")?;
    let mut all = Tables::new();
    for (name, thing) in unpickle(list)? {
        let Thing::Table {
            store,
            from,
            shape,
            step,
        } = thing
        else {
            continue;
        };
        let raw = files
            .get(&format!("{root}data/{store}"))
            .ok_or_else(|| format!("{name} has no numbers"))?;
        // Some tables are stored turned over, so each number is looked up.
        let count: usize = shape.iter().product();
        let mut data = Vec::with_capacity(count);
        for i in 0..count {
            let (mut left, mut at) = (i, from);
            for (n, s) in shape.iter().zip(&step).rev() {
                at += left % n * s;
                left /= n;
            }
            let four = raw.get(at * 4..at * 4 + 4).and_then(|b| b.try_into().ok());
            data.push(f32::from_le_bytes(
                four.ok_or_else(|| format!("{name} is cut short"))?,
            ));
        }
        all.insert(name, Table { shape, data });
    }
    Ok(all)
}
