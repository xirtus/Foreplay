// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What may be done with a pack. A folder says so in a `rights.txt`: one line
//! per part of it, `<word> <start of the path>  # why`, where the word is
//! `open` (train, and the result may be given away), `private` (train, the
//! result stays with us) or `study` (measure only). The longest path that
//! fits counts; a line with only a word speaks for the whole folder.

use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Right {
    Study,
    Private,
    Open,
}

#[derive(Default)]
pub struct Rights(Vec<(String, Right)>);

impl Rights {
    pub fn read(folder: &Path) -> Result<Rights, String> {
        match std::fs::read_to_string(folder.join("rights.txt")) {
            Ok(t) => Rights::parse(&t),
            Err(_) => Ok(Rights::default()),
        }
    }

    pub fn parse(text: &str) -> Result<Rights, String> {
        let mut v = vec![];
        for (n, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() { continue }
            let (word, path) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
            let r = match word.to_lowercase().as_str() {
                "open" => Right::Open,
                "private" => Right::Private,
                "study" => Right::Study,
                w => return Err(format!("rights.txt line {}: \"{w}\" is not open, private or study", n + 1)),
            };
            v.push((path.trim().to_string(), r));
        }
        v.sort_by_key(|x| std::cmp::Reverse(x.0.len()));
        Ok(Rights(v))
    }

    /// `path` is relative to the folder. Without a word, a file made by Mixamo
    /// is only measured, because Adobe's Mixamo terms rule out training on it;
    /// anything else trains, but what comes out stays private.
    pub fn of(&self, path: &str, joints: &[String]) -> Right {
        if let Some((_, r)) = self.0.iter().find(|x| path.starts_with(&x.0)) {
            return *r;
        }
        if joints.iter().any(|j| j.contains("mixamorig")) { Right::Study } else { Right::Private }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nearest_word_counts() {
        let r = Rights::parse("private\nopen ours/  # made here\nstudy ours/old\n").unwrap();
        assert_eq!(r.of("pack/a.glb", &[]), Right::Private);
        assert_eq!(r.of("ours/a.glb", &[]), Right::Open);
        assert_eq!(r.of("ours/old/a.glb", &[]), Right::Study);
        assert!(Rights::parse("yes all").is_err());
        let mixamo = ["mixamorig:Hips".to_string()];
        assert_eq!(Rights::default().of("a.glb", &mixamo), Right::Study);
        assert_eq!(Rights::default().of("a.glb", &[]), Right::Private);
    }
}
