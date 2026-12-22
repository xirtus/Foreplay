// SPDX-License-Identifier: MPL-2.0
//! Mirrors IHyperOnlineProvider::GetCapabilities (IHyperOnlineProvider.h),
//! EHyperOnlineCapability (HyperOnlineTypes.h), CreateSession, JoinSession
//! (IHyperOnlineSessionsProvider.h) and FindServers (IHyperOnlineServerBrowserProvider.h).
//! This is a projection of the native two-person room, never an account provider.
use serde::Serialize;
use std::fmt;

pub const ROOM_COUNT: u16 = 4;
pub const SEATS: u8 = 2;
pub const SUMMARY: &str = "Two local players  ·  Text chat  ·  No accounts or voice";

#[derive(Debug, Clone, Copy, Serialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    Authentication,
    Users,
    Friends,
    Presence,
    AccountLinking,
    Lobbies,
    Sessions,
    Matchmaking,
    ServerBrowser,
    ExternalUi,
    Achievements,
    VoiceChat,
    Stats,
    Leaderboards,
    CloudStorage,
    Commerce,
}
impl Capability {
    pub const ALL: [Self; 16] = [
        Self::Authentication,
        Self::Users,
        Self::Friends,
        Self::Presence,
        Self::AccountLinking,
        Self::Lobbies,
        Self::Sessions,
        Self::Matchmaking,
        Self::ServerBrowser,
        Self::ExternalUi,
        Self::Achievements,
        Self::VoiceChat,
        Self::Stats,
        Self::Leaderboards,
        Self::CloudStorage,
        Self::Commerce,
    ];
}

/// The subset within each family is explicit. In particular, room presence
/// is peer pose data, not a social account's advertised presence.
#[derive(Debug, Clone, Copy, Serialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    Host,
    Browse,
    Join,
    Leave,
}
impl Operation {
    pub fn family(self) -> Capability {
        match self {
            Self::Browse => Capability::ServerBrowser,
            Self::Host | Self::Join | Self::Leave => Capability::Sessions,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    ThisComputer,
    External,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Denied {
    ProviderUnavailable,
    Unsupported(Capability),
    InvalidState,
    NoListing,
    Full,
    Stale,
}
impl fmt::Display for Denied {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ProviderUnavailable => "External services are unavailable",
            Self::Unsupported(_) => "This service is unavailable in local play",
            Self::InvalidState => "This room is already in use",
            Self::NoListing => "No local host found",
            Self::Full => "Room is full",
            Self::Stale => "Room listing expired",
        })
    }
}
impl std::error::Error for Denied {}

impl Scope {
    pub fn operations(self, service: Capability) -> Result<&'static [Operation], Denied> {
        if self != Self::ThisComputer {
            return Err(Denied::ProviderUnavailable);
        }
        match service {
            Capability::ServerBrowser => Ok(&[Operation::Browse]),
            Capability::Sessions => Ok(&[Operation::Host, Operation::Join, Operation::Leave]),
            _ => Err(Denied::Unsupported(service)),
        }
    }
    pub fn require(self, op: Operation) -> Result<(), Denied> {
        let capability = op.family();
        self.operations(capability)?
            .contains(&op)
            .then_some(())
            .ok_or(Denied::Unsupported(capability))
    }
}

/// Static implementation support, not a listing of live rooms or a promise
/// that a free socket is available. Querying this never binds a port.
#[derive(Debug, Serialize)]
pub struct Report {
    pub scope: &'static str,
    pub room_count: u16,
    pub players_per_room: u8,
    pub text_chat: bool,
    pub available: Vec<(Capability, &'static [Operation])>,
    pub unavailable: Vec<Capability>,
}
pub fn report() -> Report {
    let mut report = Report {
        scope: "this_computer",
        room_count: ROOM_COUNT,
        players_per_room: SEATS,
        text_chat: true,
        available: vec![],
        unavailable: vec![],
    };
    for service in Capability::ALL {
        match Scope::ThisComputer.operations(service) {
            Ok(ops) => report.available.push((service, ops)),
            Err(_) => report.unavailable.push(service),
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exhaustive_local_capabilities() {
        let r = report();
        assert_eq!(r.available.len(), 2);
        assert_eq!(r.unavailable.len(), 14);
        for (i, &c) in Capability::ALL.iter().enumerate() {
            assert!(!Capability::ALL[..i].contains(&c));
            assert_eq!(
                Scope::External.operations(c),
                Err(Denied::ProviderUnavailable)
            );
            if !matches!(c, Capability::Sessions | Capability::ServerBrowser) {
                assert_eq!(
                    Scope::ThisComputer.operations(c),
                    Err(Denied::Unsupported(c))
                );
                assert!(r.unavailable.contains(&c));
            }
        }
        for (family, ops) in r.available {
            for &op in ops {
                assert_eq!(op.family(), family);
                assert_eq!(Scope::ThisComputer.require(op), Ok(()));
                assert_eq!(
                    Scope::External.require(op),
                    Err(Denied::ProviderUnavailable)
                );
            }
        }
    }
}
