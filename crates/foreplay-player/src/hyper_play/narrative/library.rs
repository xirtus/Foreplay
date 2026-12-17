// SPDX-License-Identifier: MPL-2.0
//! Native field journal. Mirrors AC_PC_Databank_Manager_Abstract's known-entry
//! lookup and On Databank Entry Added. The mounted maps have no placed manager,
//! so the link from guides, signs and visual novel passages is local policy.
use super::*;

const STRIDE: usize = 8;
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub(super) struct Library {
    entries: Vec<String>,
    index: Option<usize>,
    reading: bool,
}
impl Library {
    pub(super) fn empty(&self) -> bool {
        self.entries.is_empty() && self.index.is_none()
    }
    pub(super) fn open(&self) -> bool {
        self.index.is_some()
    }
    pub(super) fn remember(&mut self, id: &str) {
        if !self.entries.iter().any(|s| s == id) {
            self.entries.push(id.to_owned());
        }
    }
    fn page(&self, index: usize) -> (usize, usize, bool) {
        let first = index / STRIDE * STRIDE;
        let count = (self.entries.len() - first).min(STRIDE);
        (first, count, self.entries.len() > STRIDE)
    }
    pub(super) fn validate(&self, story: &Story, active: bool) -> Result<(), String> {
        if self.entries.len() > story.book.pages.len()
            || self
                .index
                .is_some_and(|i| active || i >= self.entries.len().max(1))
            || self.reading && (self.index.is_none() || self.entries.is_empty())
        {
            return Err("Invalid field journal position".into());
        }
        if self.entries.is_empty() {
            return Ok(());
        }
        let mut allowed = BTreeSet::new();
        for site in &story.sites {
            for link in &story.book.bindings[&site.id] {
                if !eligible(&link.role) {
                    continue;
                }
                let mut current = Some(link.start.as_str());
                while let Some(k) = current {
                    if !allowed.insert(k) {
                        break;
                    }
                    current = story.book.pages[k].next.as_deref();
                }
            }
        }
        if self.entries.iter().any(|k| !allowed.remove(k.as_str())) {
            return Err("Unknown or duplicate field journal entry".into());
        }
        Ok(())
    }
    pub(super) fn input(&mut self, p: PlayInput) -> bool {
        if p.single && p.quests {
            self.index = if self.open() { None } else { Some(0) };
            self.reading = false;
            return true;
        }
        let Some(i) = self.index else { return false };
        if p.back || self.entries.is_empty() {
            if !self.reading && (p.back || p.confirm || p.use_object) {
                self.index = None
            }
            self.reading = false;
            return true;
        }
        let n = self.entries.len();
        let (first, count, more) = self.page(i);
        if p.next || p.previous {
            self.index = Some((i + if p.next { 1 } else { n - 1 }) % n)
        } else if !self.reading
            && let Some(slot @ 1..=9) = p.selected
        {
            let j = usize::from(slot - 1);
            if j < count {
                self.index = Some(first + j);
                self.reading = true
            } else if j == count && more {
                self.index = Some((first + count) % n)
            }
        } else if p.confirm || p.use_object {
            self.reading = !self.reading;
        }
        true
    }
    pub(super) fn panel(&self, book: &Book) -> Option<NarrativePanel> {
        let i = self.index?;
        let n = self.entries.len();
        let mut out = NarrativePanel {
            title: "Field journal".into(),
            body: "Read a sign, guide or introduction to save your first page.".into(),
            cursor: 0,
            options: vec![],
            remaining: None,
            background: None,
            montage: None,
        };
        if n == 0 {
            return Some(out);
        }
        if self.reading {
            let p = &book.pages[&self.entries[i]];
            out.title = format!("{}   ·   {} / {n}   ·   Enter for index", p.title, i + 1);
            out.body = p.lines[0].clone();
            out.background = p.background;
        } else {
            let (first, count, more) = self.page(i);
            out.cursor = i - first;
            out.body = format!(
                "{}–{} of {n} discoveries. Select to read. Shift+L closes the journal.",
                first + 1,
                first + count
            );
            for id in &self.entries[first..first + count] {
                let p = &book.pages[id];
                let preview = p.lines[0]
                    .split_whitespace()
                    .take(7)
                    .collect::<Vec<_>>()
                    .join(" ");
                out.options.push(format!(
                    "{}   ·   {}",
                    p.title,
                    preview.chars().take(54).collect::<String>()
                ));
            }
            if more {
                out.options.push(
                    if first + count == n {
                        "First page"
                    } else {
                        "Next page"
                    }
                    .into(),
                );
            }
        }
        Some(out)
    }
}
pub(super) fn eligible(role: &str) -> bool {
    matches!(role, "information" | "guide" | "novel")
}
impl PlayState {
    /// Includes the read-only journal, which has no current speaker or audio.
    pub fn narrative_open(&self) -> bool {
        self.story.active()
    }
    pub fn discovery_count(&self) -> usize {
        self.story.journal.library.entries.len()
    }
}

#[test]
#[ignore = "requires private Hyper mount"]
fn library_known_entries_and_pagination() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let project = Project::mount(&dir)?;
    let world = project.instantiate(project.showcase)?;
    let mut s = PlayState::load(&dir, &world.scene)?;
    let mut library = Library::default();
    let idle = PlayInput::default();
    let toggle = PlayInput {
        single: true,
        quests: true,
        ..idle
    };
    assert!(library.input(toggle));
    assert!(library.panel(&s.story.book).unwrap().options.is_empty());
    library.input(toggle);
    for site in &s.story.sites {
        let link = &s.story.book.bindings[&site.id][0];
        if link.role == "information" {
            library.remember(&link.start);
            library.remember(&link.start);
            if library.entries.len() == 10 {
                break;
            }
        }
    }
    assert_eq!(library.entries.len(), 10);
    library.input(toggle);
    assert_eq!(library.panel(&s.story.book).unwrap().options.len(), 9);
    library.input(PlayInput {
        selected: Some(9),
        ..idle
    });
    assert_eq!(library.index, Some(8));
    library.input(PlayInput {
        selected: Some(2),
        ..idle
    });
    assert_eq!(library.index, Some(9));
    assert!(library.reading);
    library.validate(&s.story, false)?;
    assert!(library.validate(&s.story, true).is_err());
    let mut duplicate = library.clone();
    duplicate.entries.push(library.entries[1].clone());
    assert!(duplicate.validate(&s.story, false).is_err());
    let mut blocked = library.clone();
    let link = s
        .story
        .book
        .bindings
        .values()
        .flatten()
        .find(|k| k.role == "dialogue")
        .unwrap();
    blocked.entries[0] = link.start.clone();
    assert!(blocked.validate(&s.story, false).is_err());
    s.story.journal.library = library;
    assert_eq!(s.narrative_line(), None);
    assert_eq!(s.narrative_actor(), None);
    assert!(s.narrative_open());
    Ok(())
}
