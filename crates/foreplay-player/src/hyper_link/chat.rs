// SPDX-License-Identifier: MPL-2.0
//! Local AC_PC_Chat / IM_Chat adaptation. One unacknowledged message per
//! direction travels with MOVE. Life and identity are scoped to a room peer.
#[path = "guild.rs"]
mod guild;
use super::*;
use foreplay_player::hyper::identity::{split_command, suggestions};
use std::collections::VecDeque;
const BYTES: usize = 160;
const HEAD: usize = 10;
pub(super) const CAP: usize = HEAD + BYTES;
const COOLDOWN: Duration = Duration::from_millis(350);
const SHOW: Duration = Duration::from_secs(5);
const COMMANDS: [&str; 5] = ["/guild ", "/whisper ", "/mute", "/unmute", "/clear"];

fn printable(c: char) -> bool {
    !c.is_control()
        && !matches!(c, '\u{00ad}'|'\u{061c}'|'\u{180e}'|'\u{200b}'..='\u{200f}'|'\u{2028}'..='\u{202e}'|'\u{2060}'..='\u{206f}'|'\u{feff}'|'\u{fff9}'..='\u{fffb}')
}

#[derive(Default, Debug, Clone, PartialEq)]
pub(super) struct Wire {
    ack: u32,
    seq: u32,
    private: bool,
    text: String,
}
impl Wire {
    fn valid(&self) -> bool {
        if self.seq == 0 {
            return self.text.is_empty() && !self.private;
        }
        self.text.len() <= BYTES && !self.text.trim().is_empty() && self.text.chars().all(printable)
    }
    pub(super) fn encode(&self, b: &mut [u8]) -> Option<usize> {
        let n = HEAD + self.text.len();
        if !self.valid() || b.len() < n {
            return None;
        }
        b[..4].copy_from_slice(&self.ack.to_le_bytes());
        b[4..8].copy_from_slice(&self.seq.to_le_bytes());
        b[8] = u8::from(self.private);
        b[9] = self.text.len() as u8;
        b[HEAD..n].copy_from_slice(self.text.as_bytes());
        Some(n)
    }
    pub(super) fn parse(b: &[u8]) -> Option<(Self, usize)> {
        let n = HEAD + *b.get(9)? as usize;
        if b[8] > 1 || n > CAP {
            return None;
        }
        let w = Self {
            ack: u32::from_le_bytes(b[..4].try_into().ok()?),
            seq: u32::from_le_bytes(b[4..8].try_into().ok()?),
            private: b[8] != 0,
            text: std::str::from_utf8(b.get(HEAD..n)?).ok()?.to_owned(),
        };
        w.valid().then_some((w, n))
    }
}

#[derive(Default)]
pub(super) struct Chat {
    guild: guild::Local,
    lines: VecDeque<(Duration, String)>,
    muted: bool,
    draft: Option<String>,
    sent: u32,
    accept_at: Duration,
    pub(super) wire: Wire,
}

impl Chat {
    pub(super) fn as_host(&mut self) {
        self.guild.host = true;
    }
    fn push(&mut self, now: Duration, text: String) {
        if self.lines.len() >= 12 {
            self.lines.pop_front();
        }
        self.lines.push_back((now, text));
    }
    pub(super) fn receive(&mut self, m: &Wire, now: Duration) {
        if m.ack == self.sent && self.wire.seq != 0 {
            self.wire = Wire {
                ack: self.wire.ack,
                ..Default::default()
            };
        }
        if m.seq == 0 || self.wire.ack.checked_add(1) != Some(m.seq) || now < self.accept_at {
            return;
        }
        if self.guild_defer(m) {
            return;
        }
        self.wire.ack = m.seq;
        self.accept_at = now + COOLDOWN;
        if self.guild_receive(m, now) {
            return;
        }
        if !self.muted {
            self.push(
                now,
                format!(
                    "{}   {}",
                    if m.private { "Peer · whisper" } else { "Peer" },
                    m.text
                ),
            )
        }
    }
    fn submit(&mut self, now: Duration) {
        let Some(input) = self.draft.take() else {
            return;
        };
        let s = input.trim();
        let (text, private) = match split_command(s) {
            None => (s, false),
            Some(("guild", body)) => {
                self.guild_local(now, body.unwrap_or("").trim());
                return;
            }
            Some(("clear", None)) => {
                self.lines.clear();
                return;
            }
            Some((key @ ("mute" | "unmute"), None)) => {
                self.muted = key == "mute";
                self.push(
                    now,
                    if self.muted {
                        "Peer muted"
                    } else {
                        "Peer unmuted"
                    }
                    .into(),
                );
                return;
            }
            Some(("whisper" | "w", Some(body))) => (body.trim(), true),
            Some(_) => {
                self.push(
                    now,
                    "Commands   /guild   /whisper   /mute   /unmute   /clear".into(),
                );
                self.draft = Some("/".into());
                return;
            }
        };
        if text.is_empty() {
            return;
        }
        if self.wire.seq != 0 || self.sent == u32::MAX {
            self.push(now, "Waiting for the previous message".into());
            self.draft = Some(input);
            return;
        }
        self.sent += 1;
        self.wire = Wire {
            ack: self.wire.ack,
            seq: self.sent,
            private,
            text: text.to_owned(),
        };
        self.push(
            now,
            format!("{}   {text}", if private { "You · whisper" } else { "You" }),
        );
    }
    fn key(&mut self, k: KeyCode, text: Option<&str>, can_open: bool, now: Duration) -> bool {
        use KeyCode::*;
        let Some(d) = &mut self.draft else {
            if !can_open || !matches!(k, Enter | NumpadEnter | Slash) {
                return false;
            }
            self.draft = Some(if k == Slash { "/" } else { "" }.into());
            return true;
        };
        match k {
            Escape => self.draft = None,
            Enter | NumpadEnter => self.submit(now),
            Backspace => {
                d.pop();
            }
            Tab if d.starts_with('/') => {
                let completion = suggestions(d, &COMMANDS).next().map(str::to_owned);
                if let Some(cmd) = completion {
                    *d = cmd;
                }
            }
            _ => {
                if let Some(s) = text {
                    for c in s.chars().filter(|&c| printable(c)) {
                        if d.len() + c.len_utf8() > BYTES {
                            break;
                        }
                        d.push(c)
                    }
                }
            }
        }
        true
    }
    fn paint(&self, ui: &egui::Ui, now: Duration) {
        use egui::{Color32 as C, FontId, Rect, pos2, vec2};
        let area = ui.max_rect();
        let width = (area.width() * 0.39).clamp(210., 405.);
        let p = ui.painter();
        let ink = C::from_rgb(244, 244, 226);
        let gold = C::from_rgb(255, 204, 125);
        let mut logs = Vec::new();
        if let Some(d) = &self.draft {
            logs.push(p.layout(format!("› {d}│"), FontId::proportional(15.), gold, width));
            let names = suggestions(d, &COMMANDS)
                .map(str::trim_end)
                .collect::<Vec<_>>()
                .join("     ");
            if !names.is_empty() {
                logs.push(p.layout(names, FontId::proportional(14.), gold, width));
            }
            logs.push(p.layout(
                format!(
                    "ROOM   {}/{}     Enter send    Tab complete    Esc close",
                    d.len(),
                    BYTES
                ),
                FontId::proportional(12.),
                ink,
                width,
            ));
        }
        let mut height = logs.iter().map(|l| l.size().y + 5.).sum::<f32>();
        for (when, text) in self.lines.iter().rev() {
            if self.draft.is_none() && now.saturating_sub(*when) > SHOW {
                break;
            }
            let l = p.layout(text.clone(), FontId::proportional(14.), ink, width);
            if height + l.size().y > area.height() * 0.42 && !logs.is_empty() {
                break;
            }
            logs.push(l);
            height += logs.last().unwrap().size().y + 5.;
            if self.draft.is_none() && logs.len() == 3 {
                break;
            }
        }
        if logs.is_empty() {
            return;
        }
        let at = pos2(
            area.left() + 20.,
            area.top() + area.height() * 0.69 - height,
        );
        p.rect_filled(
            Rect::from_min_size(at, vec2(width + 24., height + 15.)),
            8.,
            C::from_rgba_unmultiplied(8, 22, 30, 232),
        );
        let mut y = at.y + 10.;
        for l in logs.into_iter().rev() {
            let h = l.size().y + 5.;
            p.galley(pos2(at.x + 12., y), l, ink);
            y += h;
        }
    }
}

impl Link {
    pub(crate) fn connected(&self) -> bool {
        self.room.as_ref().is_some_and(|r| r.chat().is_some())
    }
    pub(crate) fn chat_active(&self) -> bool {
        self.room
            .as_ref()
            .and_then(Room::chat)
            .is_some_and(|chat| chat.draft.is_some())
    }
    pub(crate) fn chat_cancel(&mut self) {
        if let Some(chat) = self.room.as_mut().and_then(Room::chat_mut) {
            chat.draft = None
        }
    }
    pub(crate) fn chat_key(&mut self, k: KeyCode, text: Option<&str>, can_open: bool) -> bool {
        self.room
            .as_mut()
            .and_then(Room::chat_mut)
            .is_some_and(|chat| chat.key(k, text, can_open, self.start.elapsed()))
    }
    pub(super) fn chat_ui(&self, ui: &egui::Ui) {
        if let Some(chat) = self.room.as_ref().and_then(Room::chat) {
            chat.paint(ui, self.start.elapsed())
        }
    }
}

#[cfg(test)]
impl Chat {
    pub(super) fn send_line(&mut self, text: &str, now: Duration) {
        self.draft = Some(text.into());
        self.submit(now);
    }
    pub(super) fn delivered(&self, s: &str) -> bool {
        self.wire.seq == 0 && self.lines.iter().filter(|(_, line)| line == s).count() == 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_printable_wire() {
        let w = Wire {
            seq: 1,
            text: "π".repeat(BYTES / 2),
            private: true,
            ..Default::default()
        };
        let mut b = [0u8; CAP];
        assert_eq!(w.encode(&mut b), Some(CAP));
        assert_eq!(Wire::parse(&b), Some((w, CAP)));
        for i in 0..CAP {
            assert!(Wire::parse(&b[..i]).is_none())
        }
        for (i, x) in [(4, 0), (8, 2), (9, 161), (10, 255)] {
            let mut broken = b;
            broken[i] = x;
            assert!(Wire::parse(&broken).is_none())
        }
        for s in [
            "",
            "  ",
            "first\nsecond",
            "\u{202e}spoof",
            "\u{200B}",
            "\0",
            "\u{2067}",
        ] {
            let mut bytes = [0; CAP];
            bytes[4] = 1;
            bytes[9] = s.len() as u8;
            bytes[HEAD..HEAD + s.len()].copy_from_slice(s.as_bytes());
            assert!(Wire::parse(&bytes).is_none())
        }
    }
    #[test]
    fn commands_retransmit_throttle_and_mute() {
        let (mut a, mut b) = (Chat::default(), Chat::default());
        let t = Duration::ZERO;
        assert!(!a.key(KeyCode::Enter, None, false, t));
        assert!(a.key(KeyCode::Slash, None, true, t));
        a.key(KeyCode::KeyW, Some("w"), true, t);
        a.key(KeyCode::Tab, None, true, t);
        assert_eq!(a.draft.as_deref(), Some("/whisper "));
        a.key(KeyCode::KeyA, Some("hello"), true, t);
        a.key(KeyCode::Enter, None, true, t);
        let original = a.wire.clone();
        b.receive(&original, t);
        b.receive(&original, t);
        assert!(b.delivered("Peer · whisper   hello"));
        a.send_line("next", t);
        assert_eq!(a.wire, original);
        a.receive(&b.wire, t);
        a.submit(t);
        b.receive(&a.wire, t);
        assert_eq!(b.wire.ack, 1);
        b.receive(&a.wire, t + COOLDOWN);
        assert!(b.delivered("Peer   next"));
        a.receive(&b.wire, t + COOLDOWN);
        b.send_line("/mute", t);
        a.send_line("/w secret", t);
        b.receive(&a.wire, COOLDOWN * 2);
        assert_eq!(b.wire.ack, 3);
        assert_eq!(b.lines.len(), 3);
        b.send_line("/clear", t);
        assert!(b.lines.is_empty());
        b.send_line("/unmute", t);
        b.receive(&original, COOLDOWN * 3);
        assert_eq!(b.lines.len(), 1);
        a.key(KeyCode::Enter, None, true, t);
        a.key(KeyCode::KeyA, Some(&"π".repeat(BYTES)), true, t);
        assert_eq!(a.draft.as_ref().unwrap().len(), BYTES);
        a.key(KeyCode::Escape, None, true, t);
        assert_eq!(a.draft, None);
    }
}
