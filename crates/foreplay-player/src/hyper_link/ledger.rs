// SPDX-License-Identifier: MPL-2.0
//! One outstanding claim. The host resends its last decision until the guest
//! requests a different sequence. The guest never accepts an unsolicited grant.
use foreplay_ir::NodeId;

pub(crate) const LIMIT: usize = 1024;
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) enum Verdict {
    Request,
    Denied,
    Granted,
    Toggle(bool),
    Applied,
    QuestContact,
    QuestStart,
    QuestAbandon,
}
impl Verdict {
    pub fn request(self) -> bool {
        matches!(
            self,
            Self::Request
                | Self::Toggle(_)
                | Self::QuestContact
                | Self::QuestStart
                | Self::QuestAbandon
        )
    }
}
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) struct Claim {
    id: u32,
    pub node: NodeId,
    pub verdict: Verdict,
}

const CLAIM: usize = 13;
pub(crate) const CAP: usize = CLAIM + LIMIT * 8;

#[derive(Debug, Clone, Default)]
pub(crate) struct Progress {
    pub claim: Option<Claim>,
    pub taken: Vec<NodeId>,
}
fn key(bytes: &[u8]) -> Option<NodeId> {
    NodeId::new(
        u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?),
        u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?),
    )
}
fn put(bytes: &mut [u8], k: NodeId) {
    bytes[..4].copy_from_slice(&k.index.to_le_bytes());
    bytes[4..8].copy_from_slice(&k.generation.get().to_le_bytes())
}
impl Progress {
    pub fn encode(&self, out: &mut [u8]) -> Option<usize> {
        let n = CLAIM + self.taken.len() * 8;
        if n > CAP || n > out.len() {
            return None;
        }
        out[..CLAIM].fill(0);
        if let Some(c) = self.claim {
            out[0] = match c.verdict {
                Verdict::Request => 1,
                Verdict::Denied => 2,
                Verdict::Granted => 3,
                Verdict::Toggle(false) => 4,
                Verdict::Toggle(true) => 5,
                Verdict::Applied => 6,
                Verdict::QuestContact => 7,
                Verdict::QuestStart => 8,
                Verdict::QuestAbandon => 9,
            };
            out[1..5].copy_from_slice(&c.id.to_le_bytes());
            put(&mut out[5..], c.node);
        }
        for (bytes, &node) in out[CLAIM..n].chunks_exact_mut(8).zip(&self.taken) {
            put(bytes, node)
        }
        Some(n)
    }
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if !(CLAIM..=CAP).contains(&bytes.len()) || !(bytes.len() - CLAIM).is_multiple_of(8) {
            return None;
        }
        let claim = match bytes[0] {
            0 if bytes[1..CLAIM].iter().all(|&b| b == 0) => None,
            1..=9 => {
                let id = u32::from_le_bytes(bytes[1..5].try_into().ok()?);
                if id == 0 {
                    return None;
                }
                Some(Claim {
                    id,
                    node: key(&bytes[5..])?,
                    verdict: match bytes[0] {
                        1 => Verdict::Request,
                        2 => Verdict::Denied,
                        3 => Verdict::Granted,
                        4 | 5 => Verdict::Toggle(bytes[0] == 5),
                        6 => Verdict::Applied,
                        7 => Verdict::QuestContact,
                        8 => Verdict::QuestStart,
                        _ => Verdict::QuestAbandon,
                    },
                })
            }
            _ => return None,
        };
        let taken: Vec<NodeId> = bytes[CLAIM..]
            .chunks_exact(8)
            .map(key)
            .collect::<Option<_>>()?;
        if taken.windows(2).any(|p| p[0] >= p[1]) {
            return None;
        }
        if let Some(c) = claim {
            match c.verdict {
                v if v.request() && !taken.is_empty() => return None,
                Verdict::Granted if taken.binary_search(&c.node).is_err() => return None,
                _ => (),
            }
        }
        Some(Self { claim, taken })
    }
}
#[derive(Default)]
pub(crate) struct Ledger {
    sequence: u32,
    pub send: Option<Claim>,
}
impl Ledger {
    pub fn request(&mut self, node: NodeId) {
        self.enqueue(node, Verdict::Request)
    }
    pub fn toggle(&mut self, node: NodeId, state: bool) {
        self.enqueue(node, Verdict::Toggle(state))
    }
    pub fn enqueue(&mut self, node: NodeId, verdict: Verdict) {
        if self.send.is_none() && self.sequence < u32::MAX {
            self.sequence += 1;
            self.send = Some(Claim {
                id: self.sequence,
                node,
                verdict,
            });
        }
    }
    pub fn answer(
        &mut self,
        request: Option<Claim>,
        consume: impl FnOnce(NodeId, Verdict) -> bool,
    ) {
        let Some(mut c) = request else { return };
        if !c.verdict.request() || self.sequence.checked_add(1) != Some(c.id) {
            return;
        }
        self.sequence = c.id;
        c.verdict = if consume(c.node, c.verdict) {
            if c.verdict == Verdict::Request {
                Verdict::Granted
            } else {
                Verdict::Applied
            }
        } else {
            Verdict::Denied
        };
        self.send = Some(c)
    }
    pub fn settle(&mut self, reply: Option<Claim>) -> Option<Claim> {
        let pending = self.send?;
        let answer = reply?;
        if !matches!(
            (pending.verdict, answer.verdict),
            (Verdict::Request, Verdict::Granted | Verdict::Denied)
                | (
                    Verdict::Toggle(_)
                        | Verdict::QuestContact
                        | Verdict::QuestStart
                        | Verdict::QuestAbandon,
                    Verdict::Applied | Verdict::Denied
                )
        ) || pending.id != answer.id
            || pending.node != answer.node
        {
            return None;
        }
        self.send = None;
        Some(answer)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_replies_do_not_pay_twice() {
        let a = NodeId::new(11, 1).unwrap();
        let b = NodeId::new(12, 1).unwrap();
        let (mut host, mut guest) = (Ledger::default(), Ledger::default());
        guest.request(a);
        guest.request(b);
        host.answer(guest.send, |id, _| id == a);
        let old = host.send;
        host.answer(guest.send, |_, _| panic!("duplicate request"));
        assert_eq!(guest.settle(old).unwrap().verdict, Verdict::Granted);
        assert!(guest.settle(old).is_none());
        guest.request(b);
        assert!(guest.settle(old).is_none());
        host.answer(guest.send, |_, _| false);
        assert_eq!(guest.settle(host.send).unwrap().verdict, Verdict::Denied);
    }
    #[test]
    fn a_switch_never_pays_out_or_toggles_twice() {
        let node = NodeId::new(44, 2).unwrap();
        let (mut host, mut guest) = (Ledger::default(), Ledger::default());
        guest.toggle(node, false);
        let mut spoof = guest.send.unwrap();
        spoof.verdict = Verdict::Granted;
        assert!(guest.settle(Some(spoof)).is_none());
        host.answer(guest.send, |n, expected| {
            n == node && expected == Verdict::Toggle(false)
        });
        host.answer(guest.send, |_, _| panic!("duplicate toggle"));
        let mut buf = [0; CAP];
        let n = Progress {
            claim: host.send,
            taken: vec![],
        }
        .encode(&mut buf)
        .unwrap();
        let reply = Progress::parse(&buf[..n]).unwrap();
        assert_eq!(guest.settle(reply.claim).unwrap().verdict, Verdict::Applied);
        assert!(guest.settle(reply.claim).is_none());
        guest.request(node);
        assert!(
            guest
                .settle(Some(Claim {
                    id: 2,
                    node,
                    verdict: Verdict::Applied
                }))
                .is_none()
        );
    }
    #[test]
    fn shared_quest_requests_are_typed_ordered_and_acknowledged_once() {
        let node = NodeId::new(44, 2).unwrap();
        let (mut host, mut guest) = (Ledger::default(), Ledger::default());
        let mut buf = [0; CAP];
        for action in [
            Verdict::QuestContact,
            Verdict::QuestStart,
            Verdict::QuestAbandon,
        ] {
            guest.enqueue(node, action);
            let n = Progress {
                claim: guest.send,
                taken: vec![],
            }
            .encode(&mut buf)
            .unwrap();
            let decoded = Progress::parse(&buf[..n]).unwrap().claim;
            assert_eq!(decoded, guest.send);
            host.answer(decoded, |target, verdict| {
                assert_eq!((target, verdict), (node, action));
                true
            });
            host.answer(decoded, |_, _| panic!("repeated shared quest"));
            let mut pickup = host.send.unwrap();
            pickup.verdict = Verdict::Granted;
            assert!(guest.settle(Some(pickup)).is_none());
            assert_eq!(guest.settle(host.send).unwrap().verdict, Verdict::Applied);
            assert!(guest.settle(host.send).is_none());
        }
    }

    #[test]
    fn rejects_inconsistent_grants_and_duplicates() {
        let a = NodeId::new(11, 1).unwrap();
        let mut p = Progress {
            claim: Some(Claim {
                id: 1,
                node: a,
                verdict: Verdict::Granted,
            }),
            taken: vec![a],
        };
        let mut buf = [0; CAP];
        let n = p.encode(&mut buf).unwrap();
        assert!(Progress::parse(&buf[..n]).is_some());
        assert!(Progress::parse(&buf[..n - 8]).is_none());
        p.taken.push(a);
        let n = p.encode(&mut buf).unwrap();
        assert!(Progress::parse(&buf[..n]).is_none());
        p.taken = vec![a; LIMIT + 1];
        assert!(p.encode(&mut buf).is_none())
    }
}
