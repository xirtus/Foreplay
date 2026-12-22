// SPDX-License-Identifier: MPL-2.0
//! Real loopback sockets, no graphics or audio device. Fast-forward the
//! network send schedule, never the controller, admission or physics.
use super::*;
use foreplay_player::{hyper::Project, hyper_play::navigation::replication_tour};

fn poll(link: &mut Link, c: &mut Campaign, time: u64) -> Result<(), String> {
    link.start = Instant::now() - Duration::from_millis(time);
    link.poll(c);
    if link.room.is_none() {
        return Err(format!("link lost: {:?} {:?}", link.dialog, link.notice));
    }
    Ok(())
}
fn join(
    host: &mut Link,
    a: &mut Campaign,
    guest: &mut Link,
    b: &mut Campaign,
    time: &mut u64,
) -> Result<(), String> {
    let slot = host.room.as_ref().unwrap().slot;
    guest.room = Some(Room::at(false, b.map, 43860).map_err(|e| e.to_string())?);
    for _ in 0..50 {
        *time += 50;
        poll(guest, b, *time)?;
        poll(host, a, *time)?;
        let room = guest.room.as_mut().unwrap();
        if room.phase == Phase::Browse && room.listing(slot) == Some(false) {
            room.slot = slot;
            assert!(guest.key(KeyCode::Enter));
        } else if room.phase == Phase::Guest && host.peer_replica().is_some() {
            return Ok(());
        }
    }
    Err("Local admission timeout".into())
}

#[test]
#[ignore = "requires local Hyper mount"]
fn mounted_replica_loopback_and_rejoin() -> Result<(), String> {
    let root = std::env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Set FOREPLAY_HYPER_ARCHIVE")?;
    let dir = Path::new(&root);
    let p = Project::mount(dir)?;
    let open = || Campaign::open(dir, &p, p.showcase, Some("5729"));
    let link = || Link::new(TextureFormat::Rgba8Unorm, 1, dir, dir);
    let (mut a, mut b) = (open()?, open()?);
    let (mut host, mut guest) = (link(), link());
    host.room = Some(Room::at(true, a.map, 43860).map_err(|e| e.to_string())?);
    let mut time = 0;
    join(&mut host, &mut a, &mut guest, &mut b, &mut time)?;
    let token = host.partner.unwrap();
    let mut plan = open()?;
    let mut stop = None;
    let host_tape = replication_tour(&mut plan, |c, name| {
        if name == "attached" {
            stop = Some(c.tick as usize)
        }
    })?;
    let mut gplan = open()?;
    gplan.join_near(a.player.position, a.yaw)?;
    assert!(b.player.position.distance(gplan.player.position) < 0.01);
    let guest_tape = replication_tour(&mut gplan, |_, _| {})?;
    let mut seen = [false; 2];
    for i in 0..(guest_tape.len() + 30) {
        let mut cmd = if i < stop.unwrap() {
            host_tape[i]
        } else {
            Command::default()
        };
        host.filter(&a, &mut cmd);
        a.step(cmd)?;
        let mut cmd = guest_tape.get(i).copied().unwrap_or_default();
        guest.filter(&b, &mut cmd);
        b.step(cmd)?;
        if i % 3 == 0 {
            time += 26;
            poll(&mut guest, &mut b, time)?;
            poll(&mut host, &mut a, time)?;
            seen[0] |= b.peer_replica().is_some_and(|p| p.1.spawned());
            seen[1] |= a.peer_replica().is_some_and(|p| p.1.spawned());
        }
    }
    assert_eq!(seen, [true, true]);
    assert_eq!(b.replica(), gplan.replica());
    assert_eq!(a.peer_replica().unwrap().1, b.replica());
    assert_eq!(b.peer_replica().unwrap().1, a.replica());
    assert_eq!(a.replica().counters(), [1, 1, 1, 1]);
    assert_eq!(b.replica().counters(), [1, 1, 1, 2]);
    println!("Host {:?}, guest {:?}", a.replica(), b.replica());
    guest.leave();
    time += 40;
    poll(&mut host, &mut a, time)?;
    assert!(host.peer_replica().is_none());
    let mut next = open()?;
    join(&mut host, &mut a, &mut guest, &mut next, &mut time)?;
    assert_ne!(host.partner, Some(token));
    assert_eq!(next.peer_replica().unwrap().1, a.replica());
    assert_eq!(next.replica(), Replica::default());
    println!(
        "Fresh guest {:?}, existing host {:?}",
        next.replica(),
        a.replica()
    );
    Ok(())
}
