// SPDX-License-Identifier: MPL-2.0
//! Room-local guild events share the acknowledged chat sequence and byte
//! budget. Only requests from the guest are accepted by the host. Concurrent
//! commands use the host's commit order and stale responses have no effect.
use super::*;
use foreplay_player::hyper_play::guild::{Guild, Seat};
const PREFIX: &str = "/guild1 ";
#[derive(Default)]
pub(super) struct Local {
    pub(super) host: bool,
    state: Guild,
}
impl Chat {
    fn seat(&self) -> Seat {
        if self.guild.host {
            Seat::Host
        } else {
            Seat::Guest
        }
    }
    fn emit_guild(&mut self, kind: &str, revision: u32, body: &str) {
        let text = format!("{PREFIX}{kind} {revision} {body}");
        debug_assert!(text.len() <= BYTES && self.wire.seq == 0);
        self.sent += 1;
        self.wire = Wire {
            ack: self.wire.ack,
            private: false,
            seq: self.sent,
            text,
        };
    }
    pub(super) fn guild_local(&mut self, now: Duration, body: &str) {
        let who = self.seat();
        let rev = self.guild.state.revision();
        let note=match body{
            ""=>self.guild.state.status(who),
            "help"=>"/guild · create Name / invite / request / cancel / accept / decline / rank / notice Text / transfer / leave / remove".into(),
            _ if self.wire.seq!=0 || self.sent==u32::MAX=>"Waiting for previous message".into(),
            _=>{
                let mut next=self.guild.state.clone();
                match next.apply(who,rev,body){
                    Err(reason)=>reason.into(),
                    Ok(()) if who==Seat::Host=>{
                        self.guild.state=next;
                        self.emit_guild("H",rev,body);
                        self.guild.state.status(who)
                    }
                    Ok(())=>{
                        self.emit_guild("Q",rev,body);
                        "Guild · sent to host".into()
                    }
                }
            }
        };
        self.push(now, note)
    }
    pub(super) fn guild_defer(&self, w: &Wire) -> bool {
        self.guild.host && !w.private && w.text.starts_with(PREFIX) && self.wire.seq != 0
    }
    pub(super) fn guild_receive(&mut self, w: &Wire, now: Duration) -> bool {
        if w.private || !w.text.starts_with(PREFIX) {
            return false;
        }
        let Some((kind, rest)) = w.text[PREFIX.len()..].split_once(' ') else {
            return true;
        };
        let Some((raw, body)) = rest.split_once(' ') else {
            return true;
        };
        let Ok(rev) = raw.parse::<u32>() else {
            return true;
        };
        let who = match (self.guild.host, kind) {
            (true, "Q") if self.sent < u32::MAX => Seat::Guest,
            (false, "H") => Seat::Host,
            (false, "G") => Seat::Guest,
            (false, "N") => {
                self.push(now, "Guild changed · check /guild".into());
                return true;
            }
            _ => return true,
        };
        let ok = self.guild.state.apply(who, rev, body).is_ok();
        if self.guild.host {
            if ok {
                self.emit_guild("G", rev, body);
            } else {
                self.emit_guild("N", rev, "retry");
            }
        }
        if ok && !self.muted {
            self.push(now, self.guild.state.status(self.seat()));
        }
        true
    }
}

#[test]
fn guild_chat_wire_peer_authority_and_contention() {
    fn deliver(a: &Chat, b: &mut Chat, now: Duration) {
        let mut bytes = [0u8; CAP];
        let n = a.wire.encode(&mut bytes).unwrap();
        let wire = Wire::parse(&bytes[..n]).unwrap().0;
        b.receive(&wire, now);
        b.receive(&wire, now + COOLDOWN);
    }
    let (mut h, mut g) = (Chat::default(), Chat::default());
    h.guild.host = true;
    let mut t = Duration::ZERO;
    for (owner, body) in [
        (true, "create Coast"),
        (false, "request"),
        (true, "accept"),
        (true, "rank"),
        (false, "notice Low tide"),
        (true, "transfer"),
        (false, "remove"),
    ] {
        let before = h.guild.state.revision();
        if owner {
            h.send_line(&format!("/guild {body}"), t)
        } else {
            g.send_line(&format!("/guild {body}"), t);
            assert_eq!(g.guild.state.revision(), before)
        }
        deliver(&g, &mut h, t);
        deliver(&h, &mut g, t);
        deliver(&g, &mut h, t);
        assert_eq!(h.guild.state, g.guild.state);
        assert_eq!(h.guild.state.revision(), before + 1);
        t += Duration::from_secs(1);
    }
    h.send_line("/guild create North", t);
    g.send_line("/guild create South", t);
    deliver(&g, &mut h, t);
    deliver(&h, &mut g, t);
    deliver(&g, &mut h, t);
    t += Duration::from_secs(1);
    deliver(&h, &mut g, t);
    deliver(&g, &mut h, t);
    assert_eq!(h.guild.state, g.guild.state);
    assert!(g.guild.state.status(Seat::Guest).contains("North"));
    let before = h.guild.state.clone();
    for cmd in [
        "/guild1 H 8 remove",
        "/guild1 Q 8 remove",
        "/guild1 Q 8 request too many",
        "/guild1 G 8 request",
    ] {
        t += Duration::from_secs(1);
        let w = Wire {
            ack: h.sent,
            seq: h.wire.ack + 1,
            text: cmd.into(),
            private: false,
        };
        h.receive(&w, t);
        assert_eq!(h.guild.state, before);
    }
    assert_eq!(Chat::default().guild.state.revision(), 0);
}
