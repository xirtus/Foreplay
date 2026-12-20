// SPDX-License-Identifier: MPL-2.0

use std::{collections::BTreeSet, time::Instant};

use bevy_math::Vec2;
use foreplay_player::{PlayerRuntime, rockforge_walk::RockForgeWalk};
use winit::keyboard::KeyCode;

pub struct WalkWindow {
    pub walk: RockForgeWalk,
    pub capture: bool,
    held: BTreeSet<KeyCode>,
    last_tick: Instant,
    pending_seconds: f32,
}

impl WalkWindow {
    pub fn new(walk: RockForgeWalk) -> Self {
        Self {
            walk,
            capture: false,
            held: BTreeSet::new(),
            last_tick: Instant::now(),
            pending_seconds: 0.0,
        }
    }

    pub fn key(&mut self, code: KeyCode, down: bool) {
        if down {
            self.held.insert(code);
        } else {
            self.held.remove(&code);
        }
    }

    pub fn focus_lost(&mut self) {
        self.capture = false;
        self.held.clear();
        self.pending_seconds = 0.0;
    }

    pub fn step(&mut self, player: &mut PlayerRuntime) {
        const DT: f32 = 1.0 / 60.0;
        let now = Instant::now();
        self.pending_seconds += now.duration_since(self.last_tick).as_secs_f32().min(0.12);
        self.last_tick = now;
        let held = |a, b| self.held.contains(&a) || self.held.contains(&b);
        let horizontal = i32::from(held(KeyCode::KeyD, KeyCode::ArrowRight))
            - i32::from(held(KeyCode::KeyA, KeyCode::ArrowLeft));
        let forward = i32::from(held(KeyCode::KeyW, KeyCode::ArrowUp))
            - i32::from(held(KeyCode::KeyS, KeyCode::ArrowDown));
        let movement = Vec2::new(horizontal as f32, forward as f32);
        let hurry = held(KeyCode::ShiftLeft, KeyCode::ShiftRight);
        while self.pending_seconds >= DT {
            self.walk.advance(player, movement, hurry, DT);
            self.pending_seconds -= DT;
        }
    }
}
