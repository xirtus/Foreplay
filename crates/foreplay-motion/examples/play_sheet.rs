//! Writes where every joint is while people play, one line of numbers a
//! frame, for looking at the movement as stick figures:
//! `play_sheet SCENE SECONDS > frames.txt`.
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_motion::ball::{Ball, Goal, Make};
use foreplay_motion::duo::Build;
use foreplay_motion::footbag::Circle;
use foreplay_motion::hockey::{Icing, Rink, Shinny, Skater, Want as Play};
use foreplay_motion::skeleton::Globals;
use foreplay_motion::soccer::{Footballer, Kickabout, Playing, Want};

const DT: f32 = 1.0 / 60.0;

fn line(bodies: &[&Globals], things: &[Vec3], note: &str) {
    let p = |v: &Vec3| format!("{:.3} {:.3} {:.3}", v.x, v.y, v.z);
    let all: Vec<String> = bodies.iter().map(|g| g.pos.iter().map(p).collect::<Vec<_>>().join(" ")).collect();
    println!("{}|{}|{note}", all.join(";"), things.iter().map(p).collect::<Vec<_>>().join(" "));
}

/// The stick and the blades as lines, after the note.
fn on_ice(all: &[&Icing], puck: Vec3, note: &str) {
    let mut lines = vec![];
    for i in all {
        lines.extend([i.stick.heel(), i.stick.butt(1.0), i.stick.heel(), i.stick.heel() + i.stick.toe * 0.3]);
        for e in i.edges.into_iter().flatten() {
            let way = Quat::from_rotation_y(e.yaw) * Vec3::Z * 0.14;
            lines.extend([e.at - way, e.at + way]);
        }
    }
    let lines: Vec<String> = lines.iter().map(|v| format!("{:.3} {:.3} {:.3}", v.x, v.y, v.z)).collect();
    line(&all.iter().map(|i| &i.body).collect::<Vec<_>>(), &[puck], &format!("{note}|{}", lines.join(" ")));
}

fn ice(scene: &str, n: usize) {
    use Play as Want;
    let goal = Goal::hockey(Vec3::Z * 14.0, std::f32::consts::PI);
    if scene == "shinny" {
        let rink = Rink { middle: Vec3::ZERO, half: Vec2::new(8.0, 14.0), corner: 4.0 };
        let goals = vec![Goal::hockey(Vec3::Z * 11.0, std::f32::consts::PI), Goal::hockey(Vec3::NEG_Z * 11.0, 0.0)];
        let players = (0..4).map(|i| Skater::new(Build::plain(1.8), Vec3::new(i as f32 * 2.0 - 3.0, 0.0, 0.0), 0.0, 0.8, i)).collect();
        let mut game = Shinny::new(players, Ball::of(Make::PUCK, Vec3::new(0.0, 0.0127, 3.0)), goals, rink, 5);
        for _ in 0..n {
            game.step(DT);
            on_ice(&game.now.iter().collect::<Vec<_>>(), game.puck.at, &format!("{} {:.7}", game.turn, format!("{:?}", game.plan())));
        }
        return;
    }
    let mut me = Skater::new(Build::plain(1.8), Vec3::ZERO, 0.0, 1.0, 1);
    let mut puck = Ball::of(Make::PUCK, Vec3::new(-0.2, 0.0127, 1.8));
    let (mut now, mut sent) = (Icing::default(), false);
    for i in 0..n {
        let t = i as f32 * DT;
        let to = goal.mouth(0.6, 0.6);
        let want = match scene {
            "lap" => match t {
                t if t < 4.0 => Want::Skate(Vec3::Z * 6.0),
                t if t < 9.0 => Want::Skate(Quat::from_rotation_y((t - 4.0) * 0.9) * Vec3::Z * 6.0),
                _ => Want::Watch,
            },
            _ if sent => Want::Watch,
            _ if !me.has() && !me.busy() => Want::Take,
            "carry" => Want::Carry(Quat::from_rotation_y((t * 0.5).sin() * 1.8) * Vec3::Z * 4.0),
            _ if t < 1.4 => Want::Carry(Vec3::Z * 3.0),
            "sweep" => Want::Pass(to.with_y(0.0)),
            "slap" => Want::Slap(to),
            _ => Want::Shoot(to),
        };
        me.step(DT, want, &mut puck, true, &[goal], &mut now);
        sent |= now.sent;
        on_ice(&[&now], puck.at, if now.sent { "SENT" } else if now.touched { "TOUCH" } else { "" });
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let scene = args.get(1).map_or("dribble", |s| s);
    let n = (args.get(2).and_then(|s| s.parse().ok()).unwrap_or(4.0f32) / DT) as usize;
    let sk = Build::plain(1.8).sk;
    let up: Vec<String> = sk.parents.iter().map(|p| p.map_or(-1, |p| p as i32).to_string()).collect();
    println!("{}", up.join(" "));
    let goal = Goal::soccer(Vec3::new(0.0, 0.0, 16.0), std::f32::consts::PI);
    match scene {
        "hacky" | "hacky3" => {
            let mut c = Circle::new((0..if scene == "hacky" { 4 } else { 3 }).map(|i| (Build::plain(1.8 - 0.05 * i as f32), if scene == "hacky" { 0.95 } else { 0.5 })).collect(), Vec3::ZERO, 2);
            for _ in 0..n {
                c.step(DT);
                line(&c.now.iter().map(|n| &n.body).collect::<Vec<_>>(), &[c.bag.at], &format!("{} {:?}", c.turn, c.players[c.turn].last));
            }
        }
        "carry" | "wrist" | "slap" | "sweep" | "lap" | "shinny" => ice(scene, n),
        "game" => {
            let homes = [Vec3::new(-3.0, 0.0, 4.0), Vec3::new(3.5, 0.0, 6.0), Vec3::new(0.0, 0.0, 11.0)];
            let players = homes.into_iter().enumerate().map(|(i, p)| Footballer::new(Build::plain(1.8), p, 0.0, 0.8, i as u32 + 1)).collect();
            let goal = Goal::small(Vec3::new(0.0, 0.0, -4.0), 0.0);
            let mut game = Kickabout::new(players, Ball::of(Make::SOCCER, Vec3::new(-2.0, 0.11, 5.0)), vec![goal], 3);
            for _ in 0..n {
                game.step(DT);
                line(&game.now.iter().map(|n| &n.body).collect::<Vec<_>>(), &[game.ball.at], &format!("{:?}", game.plan()));
            }
        }
        _ => {
            let mut me = Footballer::new(Build::plain(1.8), Vec3::ZERO, 0.0, 0.95, 1);
            let mut ball = Ball::of(Make::SOCCER, Vec3::new(0.1, 0.11, 2.0));
            if scene == "trap" {
                ball = Ball::of(Make::SOCCER, Vec3::new(0.6, 0.11, 9.0));
                ball.velocity = Vec3::new(-0.3, 0.0, -7.0);
            }
            let mut now = Playing::default();
            let mut done = false;
            for _ in 0..n {
                let want = match scene {
                    _ if done => Want::Watch,
                    "pass" => Want::Pass(Vec3::new(2.0, 0.0, 12.0)),
                    "shoot" => Want::Shoot(goal.mouth(0.6, 0.6)),
                    "trap" => Want::Take,
                    "run" => Want::Run(Vec3::Z * 4.0),
                    "walk" => Want::Run(Vec3::Z * 1.3),
                    _ => Want::Dribble(Vec3::Z * 3.0),
                };
                me.step(DT, want, &mut ball, true, &[goal], &mut now);
                done |= now.kicked;
                line(&[&now.body], &[ball.at], if now.touched.is_some() { "TOUCH" } else { "" });
            }
        }
    }
}
