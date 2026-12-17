// SPDX-License-Identifier: MPL-2.0
//! Mirrors AC_PC_Guild_Abstract's eight declarations (535). Original local
//! rules for two connected humans, scoped to one loopback room.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Seat {
    Host,
    Guest,
}
impl Seat {
    pub fn other(self) -> Self {
        if self == Self::Host {
            Self::Guest
        } else {
            Self::Host
        }
    }
}
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Role {
    Owner,
    Officer,
    Member,
}
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum Other {
    Outside,
    Requested,
    Invited,
    Member,
    Officer,
}
#[derive(Debug, Clone, PartialEq, Eq)]
struct Group {
    name: String,
    bulletin: String,
    owner: Seat,
    second: Other,
}
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Guild {
    revision: u32,
    group: Option<Group>,
}
fn text(s: &str, cap: usize) -> Result<String, &'static str> {
    if s.is_empty()
        || s.len() > cap
        || s.trim() != s
        || !s
            .chars()
            .all(|c| c.is_alphanumeric() || " -.,!?':".contains(c))
    {
        return Err("Use short words and plain punctuation");
    }
    Ok(s.into())
}
impl Guild {
    pub fn revision(&self) -> u32 {
        self.revision
    }
    pub fn role(&self, who: Seat) -> Option<Role> {
        let g = self.group.as_ref()?;
        if who == g.owner {
            return Some(Role::Owner);
        }
        match g.second {
            Other::Member => Some(Role::Member),
            Other::Officer => Some(Role::Officer),
            _ => None,
        }
    }
    pub fn status(&self, who: Seat) -> String {
        let Some(g) = &self.group else {
            return "No guild · /guild create Name".into();
        };
        let mut out = format!(
            "{} · {}",
            g.name,
            match (who == g.owner, g.second) {
                (true, Other::Outside) => "Owner · invite",
                (true, Other::Invited) => "Owner · invited · cancel",
                (true, Other::Requested) => "Owner · join request · accept / decline",
                (true, Other::Member) => "Owner + member · rank / transfer",
                (true, Other::Officer) => "Owner + officer · transfer",
                (false, Other::Outside) => "Outside · request",
                (false, Other::Requested) => "Join requested · cancel",
                (false, Other::Invited) => "Invited · accept / decline",
                (false, Other::Member) => "Member · leave",
                (false, Other::Officer) => "Officer · notice / leave",
            }
        );
        if self.role(who).is_some() && !g.bulletin.is_empty() {
            out.push_str(" · ");
            out.push_str(&g.bulletin)
        }
        out
    }
    /// Caller supplies the current room seat, not a name from chat.
    pub fn apply(&mut self, who: Seat, revision: u32, command: &str) -> Result<(), &'static str> {
        if revision != self.revision {
            return Err("Guild changed · check /guild");
        }
        let next = revision.checked_add(1).ok_or("Room revision limit")?;
        let (verb, arg) = command.split_once(' ').unwrap_or((command, ""));
        if !matches!(verb, "create" | "notice") && command != verb {
            return Err("Unexpected guild argument");
        }
        if verb == "create" {
            if self.group.is_some() {
                return Err("This room already has a guild");
            }
            self.group = Some(Group {
                name: text(arg, 30)?,
                bulletin: String::new(),
                owner: who,
                second: Other::Outside,
            });
        } else {
            let g = self.group.as_mut().ok_or("Create a guild first")?;
            use Other::*;
            match (verb, who == g.owner, g.second) {
                ("invite", true, Outside) => g.second = Invited,
                ("request", false, Outside) => g.second = Requested,
                ("accept", true, Requested) | ("accept", false, Invited) => g.second = Member,
                ("decline", true, Requested)
                | ("decline", false, Invited)
                | ("cancel", true, Invited)
                | ("cancel", false, Requested)
                | ("leave", false, Member | Officer) => g.second = Outside,
                ("rank", true, Member) => g.second = Officer,
                ("notice", true, _) | ("notice", false, Officer) => g.bulletin = text(arg, 68)?,
                ("transfer", true, Member | Officer) => {
                    g.owner = who.other();
                    g.second = Officer;
                }
                ("remove", true, _) => self.group = None,
                _ => return Err("Unavailable · check /guild or /guild help"),
            }
        }
        self.revision = next;
        Ok(())
    }
}

#[test]
fn guild_authority_and_lifecycle() {
    use Seat::*;
    let mut g = Guild::default();
    fn accept(g: &mut Guild, seat: Seat, line: &str) {
        g.apply(seat, g.revision(), line).unwrap()
    }
    fn reject(g: &mut Guild, seat: Seat, line: &str) {
        let was = g.clone();
        assert!(g.apply(seat, g.revision(), line).is_err());
        assert_eq!(*g, was);
    }
    reject(&mut g, Guest, "create ");
    reject(&mut g, Host, "create name\u{202e}");
    accept(&mut g, Host, "create Coast");
    reject(&mut g, Guest, "invite");
    reject(&mut g, Host, "transfer");
    accept(&mut g, Guest, "request");
    reject(&mut g, Guest, "accept");
    let revision = g.revision();
    accept(&mut g, Host, "decline");
    accept(&mut g, Guest, "request");
    assert!(g.apply(Host, revision, "accept").is_err());
    accept(&mut g, Host, "accept");
    assert_eq!(g.role(Guest), Some(Role::Member));
    reject(&mut g, Guest, "notice forged");
    accept(&mut g, Host, "rank");
    reject(&mut g, Host, "rank");
    accept(&mut g, Guest, "notice Gather at noon");
    reject(&mut g, Guest, "remove");
    accept(&mut g, Host, "transfer");
    assert_eq!(g.role(Guest), Some(Role::Owner));
    assert_eq!(g.role(Host), Some(Role::Officer));
    reject(&mut g, Guest, "leave");
    accept(&mut g, Host, "leave");
    assert!(!g.status(Host).contains("Gather"));
    accept(&mut g, Guest, "invite");
    accept(&mut g, Guest, "cancel");
    accept(&mut g, Guest, "invite");
    accept(&mut g, Host, "accept");
    reject(&mut g, Host, "remove");
    accept(&mut g, Guest, "remove");
    assert_eq!(g.role(Host), None);
    assert_eq!(g.role(Guest), None);
}
