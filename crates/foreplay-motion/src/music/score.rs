// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The notes: what is heard and what the hands do both come from here.

use crate::beat::Beat;
use std::collections::HashMap;

/// One note, or one stroke on a drum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Note {
    /// Seconds from the start, and how long it is held.
    pub at: f32,
    pub long: f32,
    /// As MIDI counts: 60 is middle C. For drums the General MIDI key: 36
    /// bass drum, 38 snare, 42 closed hat and so on ([`super::kit::Drum`]).
    pub key: u8,
    /// How hard, 0..1.
    pub force: f32,
    /// 0 left, 1 right, when the music says so (piano).
    pub hand: Option<u8>,
}

impl Note {
    #[must_use]
    pub fn end(&self) -> f32 {
        self.at + self.long
    }
}

/// A piece of music, in seconds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Score {
    /// In the order they start.
    pub notes: Vec<Note>,
    /// When the sustain pedal is down: from, to.
    pub pedal: Vec<[f32; 2]>,
    /// Seconds from beat to beat, for nodding and tapping along.
    pub beat: f32,
}

/// Ticks to a beat in [`Score::to_midi`].
const TICKS: f32 = 960.0;

impl Score {
    #[must_use]
    pub fn new(mut notes: Vec<Note>, beat: f32) -> Self {
        notes.sort_by(|a, b| a.at.total_cmp(&b.at).then(a.key.cmp(&b.key)));
        Self { notes, pedal: vec![], beat }
    }

    /// The clock of this music, for whoever dances or claps to it. The first
    /// note is taken for the one; where it is not, say so with
    /// [`Beat::starting`].
    #[must_use]
    pub fn clock(&self, per_bar: u32) -> Beat {
        let first = self.notes.first().map_or(0.0, |n| n.at);
        Beat::new(60.0 / f64::from(self.beat), per_bar).starting(first.into())
    }

    /// Until the last note ends.
    #[must_use]
    pub fn seconds(&self) -> f32 {
        self.notes.iter().map(Note::end).fold(0.0, f32::max)
    }

    /// The same music `by` seconds later.
    #[must_use]
    pub fn later(mut self, by: f32) -> Self {
        self.notes.iter_mut().for_each(|n| n.at += by);
        self.pedal.iter_mut().flatten().for_each(|t| *t += by);
        self
    }

    /// Notes that start together, for hands that strike them together.
    #[must_use]
    pub fn chords(notes: &[Note], within: f32) -> Vec<Vec<Note>> {
        let mut out: Vec<Vec<Note>> = vec![];
        for n in notes {
            match out.last_mut() {
                Some(c) if n.at - c[0].at <= within => c.push(*n),
                _ => out.push(vec![*n]),
            }
        }
        out
    }

    /// Reads a MIDI file: every note of the `channels` (0..16) asked for, or
    /// of all when there are none. With two tracks or channels that play, the
    /// first is the right hand and the second the left, as piano music is
    /// written.
    ///
    /// # Errors
    /// When it is not a MIDI file, or ends too early.
    pub fn from_midi(file: &[u8], channels: &[u8]) -> Result<Self, String> {
        let mut r = Reader { bytes: file, at: 0 };
        if r.take(4)? != b"MThd" {
            return Err("not a MIDI file".into());
        }
        let long = r.big(4)?;
        let head = r.at + long;
        let (_, tracks, division) = (r.big(2)?, r.big(2)?, r.big(2)?);
        if division & 0x8000 != 0 || division == 0 {
            return Err("time in film frames is not read".into());
        }
        r.at = head;
        // Tick, order, track, message.
        let mut all: Vec<(u64, usize, usize, [u8; 3])> = vec![];
        let mut tempos: Vec<(u64, f64)> = vec![(0, 0.5)];
        for track in 0..tracks {
            if r.take(4)? != b"MTrk" {
                return Err("a track is missing".into());
            }
            let long = r.big(4)?;
            let end = r.at + long;
            let (mut tick, mut running) = (0u64, 0u8);
            while r.at < end {
                tick += r.number()?;
                let mut status = r.byte()?;
                if status < 0x80 {
                    r.at -= 1;
                    status = running;
                }
                match status {
                    0xFF => {
                        let (kind, long) = (r.byte()?, r.number()? as usize);
                        let data = r.take(long)?;
                        if kind == 0x51 && long == 3 {
                            let us = data.iter().fold(0u32, |a, b| a << 8 | u32::from(*b));
                            tempos.push((tick, f64::from(us) * 1e-6));
                        }
                    }
                    0xF0 | 0xF7 => {
                        let long = r.number()? as usize;
                        r.take(long)?;
                    }
                    0x80..=0xEF => {
                        running = status;
                        let a = r.byte()?;
                        let b = if matches!(status >> 4, 0xC | 0xD) { 0 } else { r.byte()? };
                        all.push((tick, all.len(), track, [status, a, b]));
                    }
                    _ => return Err("a message no MIDI file has".into()),
                }
            }
            r.at = end;
        }
        tempos.sort_by_key(|t| t.0);
        let seconds = |tick: u64| {
            let mut at = 0.0;
            for (i, (from, beat)) in tempos.iter().enumerate() {
                let to = tempos.get(i + 1).map_or(tick, |n| n.0.min(tick));
                at += to.saturating_sub(*from) as f64 / division as f64 * beat;
            }
            at as f32
        };
        // Notes that end come before those that start at the same moment.
        all.sort_by_key(|(tick, n, _, m)| (*tick, m[0] >> 4 == 9 && m[2] > 0, *n));
        let mut voices: Vec<(usize, u8)> = vec![];
        let mut open: HashMap<(usize, u8, u8), Vec<usize>> = HashMap::new();
        let (mut notes, mut pedal, mut down) = (vec![], vec![], None);
        for (tick, _, track, [status, a, b]) in all {
            let (kind, channel, t) = (status >> 4, status & 15, seconds(tick));
            if !channels.is_empty() && !channels.contains(&channel) {
                continue;
            }
            let id = (track, channel, a);
            match (kind, b) {
                (9, 1..) => {
                    let voice = (track, channel);
                    let k = voices.iter().position(|v| *v == voice).unwrap_or_else(|| {
                        voices.push(voice);
                        voices.len() - 1
                    });
                    open.entry(id).or_default().push(notes.len());
                    notes.push(Note { at: t, long: 0.05, key: a, force: f32::from(b) / 127.0, hand: Some(k.min(255) as u8) });
                }
                (8 | 9, _) => {
                    if let Some(n) = open.get_mut(&id).filter(|o| !o.is_empty()).map(|o| o.remove(0)) {
                        notes[n].long = (t - notes[n].at).max(0.02);
                    }
                }
                (0xB, _) if a == 64 => match (down, b >= 64) {
                    (None, true) => down = Some(t),
                    (Some(from), false) => {
                        pedal.push([from, t]);
                        down = None;
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        for n in &mut notes {
            n.hand = if voices.len() == 2 { n.hand.map(|k| 1 - k) } else { None };
        }
        let beat = tempos.iter().rev().find(|t| t.0 == 0).map_or(0.5, |t| t.1) as f32;
        let mut out = Self::new(notes, beat);
        pedal.extend(down.map(|from| [from, out.seconds()]));
        out.pedal = pedal;
        Ok(out)
    }

    /// Writes a MIDI file with these very notes, for whatever makes the
    /// sound. The right hand is the first track and the left the second.
    #[must_use]
    pub fn to_midi(&self, channel: u8) -> Vec<u8> {
        let tick = |t: f32| (t / self.beat * TICKS).round().max(0.0) as u32;
        let two = self.notes.iter().any(|n| n.hand == Some(0)) && self.notes.iter().any(|n| n.hand == Some(1));
        let mut out = b"MThd\0\0\0\x06\0\x01\0".to_vec();
        out.push(1 + u8::from(two));
        out.extend((TICKS as u16).to_be_bytes());
        for track in 0..=u8::from(two) {
            // Ends before starts.
            let mut all: Vec<(u32, u8, [u8; 3])> = vec![];
            for n in self.notes.iter().filter(|n| !two || n.hand.unwrap_or(1) == 1 - track) {
                let (from, to) = (tick(n.at), tick(n.end()).max(tick(n.at) + 1));
                all.push((from, 1, [0x90 | channel, n.key, (n.force * 127.0).round().clamp(1.0, 127.0) as u8]));
                all.push((to, 0, [0x80 | channel, n.key, 64]));
            }
            if track == 0 {
                for [from, to] in &self.pedal {
                    all.push((tick(*from), 1, [0xB0 | channel, 64, 127]));
                    all.push((tick(*to), 0, [0xB0 | channel, 64, 0]));
                }
            }
            all.sort_unstable();
            let mut body = vec![];
            if track == 0 {
                body.extend([0, 0xFF, 0x51, 3]);
                body.extend(&((self.beat * 1e6) as u32).to_be_bytes()[1..]);
            }
            let mut last = 0;
            for (t, _, m) in all {
                let gap = t - last;
                last = t;
                for k in (1..5).rev().filter(|k| gap >> (7 * k) > 0) {
                    body.push(0x80 | (gap >> (7 * k)) as u8 & 0x7F);
                }
                body.push(gap as u8 & 0x7F);
                body.extend(m);
            }
            body.extend([0, 0xFF, 0x2F, 0]);
            out.extend(b"MTrk");
            out.extend((body.len() as u32).to_be_bytes());
            out.extend(body);
        }
        out
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).filter(|e| *e <= self.bytes.len()).ok_or("the file ends too early")?;
        let out = &self.bytes[self.at..end];
        self.at = end;
        Ok(out)
    }

    fn byte(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn big(&mut self, n: usize) -> Result<usize, String> {
        Ok(self.take(n)?.iter().fold(0, |a, b| a << 8 | usize::from(*b)))
    }

    fn number(&mut self) -> Result<u64, String> {
        let mut out = 0;
        for _ in 0..4 {
            let b = self.byte()?;
            out = out << 7 | u64::from(b & 0x7F);
            if b < 0x80 {
                return Ok(out);
            }
        }
        Err("a number that is too long".into())
    }
}
