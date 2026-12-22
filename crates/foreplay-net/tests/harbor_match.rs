// SPDX-License-Identifier: MPL-2.0
use foreplay_net::harbor_match::{Action, Error, HZ, Host, Phase, Receipt, benchmark};

#[test]
fn two_client_checkpoint_race() {
    assert_eq!(
        benchmark(),
        Ok(Receipt {
            ticks: 116,
            deliveries: 231,
            winner: 1,
            host: 2,
            guild_leader: 2,
            scores: [3, 2],
            replay_hash: 0xb1c1_a8a0_1d87_290c,
        })
    );
}

#[test]
fn lagging_peer_catches_up_and_tied_timeout_has_stable_winner() -> Result<(), Error> {
    let mut host = Host::new(2, 5)?;
    let invite = host.invite().to_owned();
    let a = host.join(&invite, "Rae")?;
    let b = host.join(&invite, "Sam")?;
    b.send(Action::Ready(true))?;
    a.send(Action::Ready(true))?;
    host.tick()?;
    a.send(Action::Start)?;
    host.tick()?;
    for _ in 0..HZ * 3 {
        host.tick()?;
    }
    // Only the first player moves. Neither reaches a beacon.
    a.send(Action::Step(1))?;
    let start = host.tick()?;
    assert_eq!(start.player(a.id()).unwrap().position, 1);
    assert_eq!(start.player(b.id()).unwrap().position, 0);
    for _ in 1..60 * HZ {
        host.tick()?;
    }
    let result = a.latest()?.unwrap();
    assert_eq!(result.phase, Phase::Finished(a.id()));
    assert_eq!(b.latest()?, Some(result));
    Ok(())
}
