//! One being in a few hundred bytes, so that a million of them fit in a gigabyte.
//!
//! [`World::pack`] writes down what life has made of somebody, and
//! [`World::unpack`] brings them back. Only what is unusual takes room: somebody
//! who owes nobody anything, is not hurt and not on the road has nothing written
//! about it. Shares such as trust or hunger take one byte. They are rounded up or
//! down by chance, so that small steps still add up over many rounds.
//!
//! Every part is described once, in one function that both writes and reads. To
//! add something to a being, give it a line there, behind a flag when most people
//! do not have it.

use crate::inner::{Habit, Mark, Memory, Source, Word};
use crate::living::circles::Secret;
use crate::living::land::Leg;
use crate::living::life::*;
use crate::living::love::Date;
use crate::living::nature::YEAR;
use crate::living::story::{Chronicle, Event, EventId, Events, What};
use crate::living::stuff::{Smear, Stuff};
use crate::living::trust::{Pledge, Vow};
use crate::living::ways::{Against, Care, Injury, Wound};
use crate::living::world::{FIRST, LAST, World};
use foreplay_ai::brain::{Brain, Doing, Kept, TaskId};
use std::collections::HashSet;
use std::sync::Arc;

const fn make_dec_table(low: f32, high: f32) -> [f32; 256] {
    let mut t = [0.0; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = low + (high - low) * (i as f32) / 255.0;
        i += 1;
    }
    t
}

const SHARE_DEC: [f32; 256] = make_dec_table(0.0, 1.0);
const DRUNK_DEC: [f32; 256] = make_dec_table(0.0, 2.0);
const NEED_DEC: [f32; 256] = make_dec_table(-0.5, 3.0);
const BOTH_DEC: [f32; 256] = {
    let mut t = make_dec_table(-1.0, 1.0 + 2.0 / 254.0);
    let mut i = 0;
    while i < 256 {
        if t[i].abs() < 0.002 {
            t[i] = 0.0;
        }
        i += 1;
    }
    t
};
const HALF_DEC: [f32; 16] = {
    let mut t = [0.0; 16];
    let mut i = 0;
    while i < 16 {
        t[i] = (i as f32) / 15.0;
        i += 1;
    }
    t
};

const STAGE_CAP: usize = 1024;
const STAGE_DIRECT: usize = usize::MAX;

/// Writes, or reads the same things in the same order.
struct Press<'a> {
    out: Vec<u8>,
    /// Optional stack staging buffer used by `pack_all_into` so normal beings
    /// avoid per-byte `Vec::push` capacity checks.
    stage: Option<&'a mut [u8; STAGE_CAP]>,
    /// Valid byte count in `stage`, or `STAGE_DIRECT` when writing directly to `out`.
    stage_len: usize,
    /// What is read, and how far.
    from: Option<(&'a [u8], usize)>,
    now: Time,
    book: &'a Chronicle,
    /// Who is packed. Most of those they know are neighbours with near numbers.
    me: Id,
    dice: u32,
    /// Reusable scratch buffer for habit place deduplication.
    places: Vec<u32>,
}

impl Press<'_> {
    #[inline]
    fn begin_stage(&mut self) {
        self.stage_len = 0;
    }

    #[cold]
    #[inline(never)]
    fn flush_stage(&mut self) {
        if let Some(buf) = self.stage.as_deref()
            && self.stage_len > 0
            && self.stage_len <= STAGE_CAP
        {
            self.out.extend_from_slice(&buf[..self.stage_len]);
        }
        self.stage_len = STAGE_DIRECT;
    }

    #[inline]
    fn finish_stage(&mut self) {
        if self.stage_len != STAGE_DIRECT {
            if let Some(buf) = self.stage.as_deref()
                && self.stage_len > 0
                && self.stage_len <= STAGE_CAP
            {
                self.out.extend_from_slice(&buf[..self.stage_len]);
            }
            self.stage_len = STAGE_DIRECT;
        }
    }

    #[inline]
    fn push_byte(&mut self, b: u8) {
        if let Some(buf) = self.stage.as_deref_mut()
            && self.stage_len < STAGE_CAP
        {
            buf[self.stage_len] = b;
            self.stage_len += 1;
            return;
        }
        if self.stage_len != STAGE_DIRECT {
            self.flush_stage();
        }
        self.out.push(b);
    }

    #[inline]
    fn push_slice(&mut self, bytes: &[u8]) {
        let n = bytes.len();
        if let Some(buf) = self.stage.as_deref_mut()
            && let Some(end) = self.stage_len.checked_add(n)
            && end <= STAGE_CAP
        {
            buf[self.stage_len..end].copy_from_slice(bytes);
            self.stage_len = end;
            return;
        }
        if self.stage_len != STAGE_DIRECT {
            self.flush_stage();
        }
        self.out.extend_from_slice(bytes);
    }

    #[inline]
    fn reads(&self) -> bool {
        self.from.is_some()
    }

    #[inline]
    fn byte(&mut self, x: &mut u8) {
        match &mut self.from {
            Some((all, at)) => {
                *x = all[*at];
                *at += 1;
            }
            None => self.push_byte(*x),
        }
    }

    /// The lowest `n` bytes of a number.
    #[inline]
    fn low(&mut self, x: &mut u32, n: usize) {
        if let Some((all, at)) = &mut self.from {
            let mut b = [0u8; 4];
            b[..n].copy_from_slice(&all[*at..*at + n]);
            *at += n;
            *x = u32::from_le_bytes(b);
            return;
        }
        let b = x.to_le_bytes();
        debug_assert!(b[n..].iter().all(|&b| b == 0), "{x} is too big");
        self.push_slice(&b[..n]);
    }

    /// Small numbers take less room.
    #[inline]
    fn long(&mut self, x: &mut u64) {
        if let Some((all, at)) = &mut self.from {
            let mut got = 0u64;
            let mut shift = 0u32;
            loop {
                let b = all[*at];
                *at += 1;
                got |= u64::from(b & 127) << shift;
                if b < 128 {
                    break;
                }
                shift += 7;
            }
            *x = got;
            return;
        }
        let mut rest = *x;
        loop {
            if rest > 127 {
                self.push_byte((rest & 127) as u8 | 128);
                rest >>= 7;
            } else {
                self.push_byte(rest as u8);
                break;
            }
        }
    }

    #[inline]
    fn count(&mut self, x: &mut u32) {
        let mut l = u64::from(*x);
        self.long(&mut l);
        *x = l as u32;
    }

    /// Cents, or anything else that can be below zero.
    #[inline]
    fn sum(&mut self, x: &mut i64) {
        let mut l = ((*x << 1) ^ (*x >> 63)) as u64;
        self.long(&mut l);
        *x = (l >> 1) as i64 ^ -((l & 1) as i64);
    }

    /// Compact varint id: direct unsigned when `me == 0`, zigzag delta otherwise.
    #[inline]
    fn being(&mut self, x: &mut Id) {
        if self.me == 0 {
            self.count(x);
        } else if self.reads() {
            let mut off = 0i64;
            self.sum(&mut off);
            *x = (i64::from(self.me) + off) as Id;
        } else {
            let mut off = i64::from(*x) - i64::from(self.me);
            self.sum(&mut off);
        }
    }

    #[inline]
    fn place(&mut self, x: &mut u32) {
        self.count(x);
    }

    /// 0 stays 0; nonzero events encode distance from the chronicle tip.
    #[inline]
    fn event(&mut self, x: &mut EventId) {
        let tip = self.book.events.len() as u32;
        if self.reads() {
            let mut ago = 0u32;
            self.count(&mut ago);
            *x = if ago == 0 { 0 } else { tip - ago };
        } else {
            let mut ago = if *x == 0 {
                0
            } else {
                debug_assert!(*x < tip, "event {} >= tip {}", *x, tip);
                tip - *x
            };
            self.count(&mut ago);
        }
    }

    /// To the second. 0 stays 0.
    #[inline]
    fn time(&mut self, t: &mut Time) {
        let now = i64::from(self.now);
        if self.reads() {
            let mut ago = 0i64;
            self.sum(&mut ago);
            *t = match ago {
                0 => 0,
                1.. => (now - ago + 1) as Time,
                _ => (now - ago) as Time,
            };
        } else {
            let mut ago = if *t == 0 { 0 } else { now - i64::from(*t) };
            ago += i64::from(*t != 0 && ago >= 0);
            self.sum(&mut ago);
        }
    }

    /// To about ten minutes, for things long past. 0 stays 0.
    #[inline]
    fn past(&mut self, t: &mut Time) {
        self.steps(t, 10 * MINUTE);
    }

    #[inline]
    fn steps(&mut self, t: &mut Time, step: Time) {
        if self.reads() {
            let mut ago = 0u32;
            self.count(&mut ago);
            *t = match ago {
                0 => 0,
                _ => self.now.saturating_sub((ago - 1) * step).max(1),
            };
        } else {
            let mut ago = match *t {
                0 => 0,
                t => self.now.saturating_sub(t) / step + 1,
            };
            self.count(&mut ago);
        }
    }

    #[inline]
    fn past64(&mut self, t: &mut f64) {
        if self.reads() {
            let mut s = 0 as Time;
            self.past(&mut s);
            *t = f64::from(s);
        } else {
            let mut s = t.max(0.0) as Time;
            self.past(&mut s);
        }
    }

    #[inline]
    fn push_quant(&mut self, steps: f32) {
        const INV_LGC: f32 = 1.0 / 16_777_216.0;
        let frac = steps.fract();
        // By chance, so that a small step up is not lost each time.
        self.dice = self
            .dice
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        let up = frac > 0.001 && (self.dice >> 8) as f32 * INV_LGC < frac;
        self.push_byte(steps as u8 + u8::from(up));
    }

    #[inline]
    fn within(&mut self, x: &mut f32, low: f32, high: f32) {
        if let Some((all, at)) = &mut self.from {
            let b = all[*at];
            *at += 1;
            *x = low + (high - low) * f32::from(b) / 255.0;
            return;
        }
        let steps = ((x.clamp(low, high) - low) / (high - low)) * 255.0;
        self.push_quant(steps);
    }

    #[inline]
    fn share(&mut self, x: &mut f32) {
        if let Some((all, at)) = &mut self.from {
            let b = all[*at];
            *at += 1;
            *x = SHARE_DEC[b as usize];
            return;
        }
        self.push_quant(x.clamp(0.0, 1.0) * 255.0);
    }

    #[inline]
    fn need(&mut self, x: &mut f32) {
        if let Some((all, at)) = &mut self.from {
            let b = all[*at];
            *at += 1;
            *x = NEED_DEC[b as usize];
            return;
        }
        let steps = ((x.clamp(-0.5, 3.0) - (-0.5)) / 3.5) * 255.0;
        self.push_quant(steps);
    }

    #[inline]
    fn drunk(&mut self, x: &mut f32) {
        if let Some((all, at)) = &mut self.from {
            let b = all[*at];
            *at += 1;
            *x = DRUNK_DEC[b as usize];
            return;
        }
        // Dividing by exact power-of-2 span 2.0 equals multiplying by 127.5.
        self.push_quant(x.clamp(0.0, 2.0) * 127.5);
    }

    /// From -1 to 1, and exact at 0.
    #[inline]
    fn both(&mut self, x: &mut f32) {
        if let Some((all, at)) = &mut self.from {
            let b = all[*at];
            *at += 1;
            *x = BOTH_DEC[b as usize];
            return;
        }
        const HIGH: f32 = 1.0 + 2.0 / 254.0;
        let steps = ((x.clamp(-1.0, HIGH) - (-1.0)) / (HIGH - (-1.0))) * 255.0;
        self.push_quant(steps);
    }

    /// Two shares in one byte.
    #[inline]
    fn halves(&mut self, a: &mut f32, b: &mut f32) {
        if let Some((all, at)) = &mut self.from {
            let both = all[*at];
            *at += 1;
            *a = HALF_DEC[(both >> 4) as usize];
            *b = HALF_DEC[(both & 15) as usize];
            return;
        }
        let mut four = |x: f32| {
            self.dice = self
                .dice
                .wrapping_mul(1_664_525)
                .wrapping_add(1_013_904_223);
            let chance = (self.dice >> 8) as f32 / 16_777_300.0;
            (x.clamp(0.0, 1.0) * 15.0 + chance).min(15.0) as u8
        };
        let both = (four(*a) << 4) | four(*b);
        self.push_byte(both);
    }

    #[inline]
    fn real(&mut self, x: &mut f32) {
        if let Some((all, at)) = &mut self.from {
            let b = [all[*at], all[*at + 1], all[*at + 2], all[*at + 3]];
            *at += 4;
            *x = f32::from_le_bytes(b);
        } else {
            self.push_slice(&x.to_le_bytes());
        }
    }

    /// Eight yeses and noes. Gives back what holds.
    #[inline]
    fn flags(&mut self, f: [bool; 8]) -> [bool; 8] {
        if let Some((all, at)) = &mut self.from {
            let b = all[*at];
            *at += 1;
            return std::array::from_fn(|i| b >> i & 1 == 1);
        }
        let b = u8::from(f[0])
            | (u8::from(f[1]) << 1)
            | (u8::from(f[2]) << 2)
            | (u8::from(f[3]) << 3)
            | (u8::from(f[4]) << 4)
            | (u8::from(f[5]) << 5)
            | (u8::from(f[6]) << 6)
            | (u8::from(f[7]) << 7);
        self.push_byte(b);
        f
    }

    #[inline]
    fn list<T: Clone>(&mut self, all: &mut Vec<T>, blank: T, each: impl Fn(&mut Self, &mut T)) {
        if self.reads() {
            let mut n = 0u32;
            self.count(&mut n);
            if n == 0 {
                all.clear();
                return;
            }
            all.clear();
            all.resize(n as usize, blank);
        } else {
            let mut n = all.len() as u32;
            self.count(&mut n);
        }
        for x in all {
            each(self, x);
        }
    }

    /// Something that is there, once its flag has said so.
    #[inline]
    fn some<T>(&mut self, there: bool, x: &mut Option<T>, blank: T, f: impl Fn(&mut Self, &mut T)) {
        if self.reads() {
            *x = there.then_some(blank);
        }
        if let Some(x) = x {
            f(self, x);
        }
    }

    #[inline]
    fn act(&mut self, a: &mut Act) {
        if let Some((all, at)) = &mut self.from {
            let b = all[*at];
            *at += 1;
            *a = ACTS[b as usize];
        } else {
            self.push_byte(act_tag(a));
        }
        use Act::*;
        if let Ask(x) | Visit(x) | Circle(x) | Party(x) | Along(x) | Meet(x) | Date(x) | Mourn(x)
        | Answer(x) | Carcass(x) = a
        {
            self.count(x);
        }
    }

    fn whys(&mut self, all: &mut Vec<Why>) {
        self.list(all, Why::Hungry, |s, w| {
            let mut b = *w as u8;
            s.byte(&mut b);
            *w = Why::ALL[b as usize];
        });
    }
}

#[inline]
const fn act_tag(a: &Act) -> u8 {
    use Act::*;
    match a {
        Idle => 0,
        Sleep => 1,
        Eat => 2,
        EatOut => 3,
        Shop => 4,
        Work => 5,
        SeekWork => 6,
        Ask(_) => 7,
        Soup => 8,
        Bar => 9,
        Visit(_) => 10,
        Wash => 11,
        Toilet => 12,
        Cards => 13,
        Circle(_) => 14,
        Picket => 15,
        Party(_) => 16,
        Along(_) => 17,
        Meet(_) => 18,
        Date(_) => 19,
        Mourn(_) => 20,
        Study => 21,
        Make => 22,
        Park => 23,
        Fish => 24,
        Steal => 25,
        Mug => 26,
        Burgle => 27,
        SellCar => 28,
        BuyCar => 29,
        FindHome => 30,
        Heal => 31,
        Jail => 32,
        Answer(_) => 33,
        Patrol => 34,
        Drink => 35,
        Graze => 36,
        Forage => 37,
        Hunt => 38,
        Mouse => 39,
        Catch => 40,
        Carcass(_) => 41,
        Bins => 42,
        Hens => 43,
        Rest => 44,
        Nose => 45,
        Bowl => 46,
        Roam => 47,
    }
}

const ACTS: [Act; 48] = {
    use Act::*;
    [
        Idle,
        Sleep,
        Eat,
        EatOut,
        Shop,
        Work,
        SeekWork,
        Ask(0),
        Soup,
        Bar,
        Visit(0),
        Wash,
        Toilet,
        Cards,
        Circle(0),
        Picket,
        Party(0),
        Along(0),
        Meet(0),
        Date(0),
        Mourn(0),
        Study,
        Make,
        Park,
        Fish,
        Steal,
        Mug,
        Burgle,
        SellCar,
        BuyCar,
        FindHome,
        Heal,
        Jail,
        Answer(0),
        Patrol,
        Drink,
        Graze,
        Forage,
        Hunt,
        Mouse,
        Catch,
        Carcass(0),
        Bins,
        Hens,
        Rest,
        Nose,
        Bowl,
        Roam,
    ]
};

#[inline]
fn first_idx(s: &str) -> Option<usize> {
    let idx = match s {
        "Rosa" => 0,
        "Milo" => 1,
        "Ines" => 2,
        "Dov" => 3,
        "June" => 4,
        "Tariq" => 5,
        "Bea" => 6,
        "Otto" => 7,
        "Lena" => 8,
        "Cass" => 9,
        "Hugo" => 10,
        "Priya" => 11,
        "Sol" => 12,
        "Wanda" => 13,
        "Emil" => 14,
        "Noor" => 15,
        "Gus" => 16,
        "Thea" => 17,
        "Ravi" => 18,
        "Pearl" => 19,
        "Ivo" => 20,
        "Mara" => 21,
        "Abel" => 22,
        "Dina" => 23,
        "Felix" => 24,
        "Oona" => 25,
        "Kofi" => 26,
        "Greta" => 27,
        "Leo" => 28,
        "Suki" => 29,
        "Amos" => 30,
        "Vera" => 31,
        "Nils" => 32,
        "Zadie" => 33,
        "Enzo" => 34,
        "Faye" => 35,
        "Omar" => 36,
        "Hattie" => 37,
        "Juno" => 38,
        "Paolo" => 39,
        "Edda" => 40,
        "Rufus" => 41,
        "Mina" => 42,
        "Teo" => 43,
        "Agnes" => 44,
        "Luz" => 45,
        "Boris" => 46,
        "Celia" => 47,
        _ => return None,
    };
    debug_assert_eq!(FIRST[idx], s);
    Some(idx)
}

#[inline]
fn last_idx(s: &str) -> Option<usize> {
    let idx = match s {
        "Quill" => 0,
        "Marsh" => 1,
        "Okoro" => 2,
        "Vance" => 3,
        "Pell" => 4,
        "Ruiz" => 5,
        "Hart" => 6,
        "Lindqvist" => 7,
        "Bell" => 8,
        "Novak" => 9,
        "Shah" => 10,
        "Crane" => 11,
        "Moss" => 12,
        "Tanaka" => 13,
        "Reyes" => 14,
        "Frost" => 15,
        "Adeyemi" => 16,
        "Locke" => 17,
        "Byrne" => 18,
        "Silva" => 19,
        "Kerr" => 20,
        "Dunn" => 21,
        "Haddad" => 22,
        "Wolfe" => 23,
        "Petrov" => 24,
        "Lamb" => 25,
        "Osei" => 26,
        "Grady" => 27,
        "Voss" => 28,
        "Nakata" => 29,
        "Fenn" => 30,
        "Castillo" => 31,
        "Boone" => 32,
        "Yilmaz" => 33,
        "Archer" => 34,
        "Doyle" => 35,
        "Sato" => 36,
        "Finch" => 37,
        "Mbeki" => 38,
        "Rowe" => 39,
        _ => return None,
    };
    debug_assert_eq!(LAST[idx], s);
    Some(idx)
}

#[inline]
fn name(s: &mut Press, name: &mut String) {
    let mut n = if s.reads() {
        0
    } else {
        let known = (|| {
            let (first, last) = name.split_once(' ')?;
            let f = first_idx(first)?;
            let l = last_idx(last)?;
            Some((f * LAST.len() + l + 1) as u32)
        })();
        known.unwrap_or(0)
    };
    s.low(&mut n, 2);
    if n == 0 {
        let mut b = std::mem::take(name).into_bytes();
        s.list(&mut b, 0, Press::byte);
        *name = String::from_utf8(b).unwrap_or_default();
    } else if s.reads() {
        let n = n as usize - 1;
        let f = FIRST[n / LAST.len()];
        let l = LAST[n % LAST.len()];
        name.clear();
        name.reserve(f.len() + 1 + l.len());
        name.push_str(f);
        name.push(' ');
        name.push_str(l);
    }
}

/// Whose it is, and what is on it and in it. Most have nothing of the kind.
fn touched(s: &mut Press, b: &mut Being) {
    let mut f = [false; 8];
    (f[0], f[1]) = (b.owner.is_some(), b.dose.is_some());
    let f = s.flags(f);
    s.some(f[0], &mut b.owner, 0, |s, o| s.being(o));
    let blank = Smear {
        stuff: Stuff::Drink,
        much: 0.0,
        event: 0,
    };
    let smear = |s: &mut Press, x: &mut Smear, most: f32| {
        let mut k = x.stuff as u8;
        s.byte(&mut k);
        x.stuff = Stuff::ALL[k as usize];
        s.within(&mut x.much, 0.0, most);
        s.event(&mut x.event);
    };
    s.some(f[1], &mut b.dose, blank, |s, x| smear(s, x, 4.0));
    s.list(&mut b.on, blank, |s, x| smear(s, x, 100.0));
}

fn trip(s: &mut Press, t: &mut Trip) {
    let drives = t.mode == Mode::Drive;
    let wild = t.mode == Mode::Wild;
    let f = s.flags([
        drives, wild, t.held, t.late, t.staged, t.crash, false, false,
    ]);
    t.mode = match (f[0], f[1]) {
        (true, _) => Mode::Drive,
        (_, true) => Mode::Wild,
        _ => Mode::Walk,
    };
    [t.held, t.late, t.staged, t.crash] = [f[2], f[3], f[4], f[5]];
    s.act(&mut t.plan.act);
    s.place(&mut t.plan.place);
    s.count(&mut t.plan.lasts);
    s.whys(&mut t.plan.why);
    let leg = Leg {
        road: 0,
        s0: 0.0,
        s1: 0.0,
    };
    s.list(&mut t.legs, leg, |s, l| {
        s.place(&mut l.road);
        s.real(&mut l.s0);
        s.real(&mut l.s1);
    });
    for v in [&mut t.from, &mut t.to] {
        s.real(&mut v.x);
        s.real(&mut v.y);
    }
    s.time(&mut t.left);
    s.time(&mut t.arrive);
}

fn being(s: &mut Press, b: &mut Being, id: Id, fresh_brain: bool) {
    let wild = matches!(b.soul, Soul::Animal(_));
    let f = s.flags([
        b.alive,
        b.trip.is_some(),
        b.thirst > 0.0,
        b.health < 1.0,
        b.born != 0,
        !b.fear.is_empty(),
        !b.known.is_empty(),
        wild,
    ]);
    b.alive = f[0];
    if s.reads() {
        // What is not written down is as it is for most.
        (b.thirst, b.health, b.born) = (0.0, 1.0, 0);
        b.fear.clear();
        b.known.clear();
        b.threads = Threads::default();
    }
    match &mut b.soul {
        Soul::Animal(k) if f[7] => {
            let mut i = *k as u8;
            s.byte(&mut i);
            *k = Species::ALL[i as usize];
            if s.reads() {
                b.name = k.nature().name.to_string();
            }
            s.time(&mut b.bred);
        }
        // Whose folk it is, the world knows.
        _ => name(s, &mut b.name),
    }
    let mut town = u32::from(b.town);
    s.count(&mut town);
    b.town = town as u16;
    if f[4] {
        s.past(&mut b.born);
    }
    s.place(&mut b.at);
    s.act(&mut b.act);
    s.time(&mut b.since);
    s.time(&mut b.until);
    s.time(&mut b.felt);
    s.whys(&mut b.why);
    s.need(&mut b.hunger);
    s.need(&mut b.tired);
    if f[2] {
        s.need(&mut b.thirst);
    }
    if f[3] {
        s.share(&mut b.health);
    }
    s.share(&mut b.pressed);
    let blank = Trip {
        plan: Plan {
            act: Act::Idle,
            place: 0,
            lasts: 0,
            why: Vec::new(),
        },
        mode: Mode::Walk,
        legs: Vec::new(),
        from: Default::default(),
        to: Default::default(),
        left: 0,
        arrive: 0,
        held: false,
        late: false,
        staged: false,
        crash: false,
    };
    s.some(f[1], &mut b.trip, blank, trip);
    if f[5] {
        s.list(&mut b.fear, (0, 0.0), |s, x| {
            s.place(&mut x.0);
            s.share(&mut x.1);
        });
    }
    if f[6] {
        s.list(&mut b.known, (0, 0.0), |s, x| {
            s.being(&mut x.0);
            s.both(&mut x.1);
        });
    }
    let t = &mut b.threads;
    let all = [
        &mut t.money,
        &mut t.work,
        &mut t.body,
        &mut t.law,
        &mut t.home,
        &mut t.love,
        &mut t.dream,
    ];
    let mut set = [false; 8];
    for (i, x) in all.iter().enumerate() {
        set[i] = **x != 0;
    }
    set[7] = b.owner.is_some() || !b.on.is_empty() || b.dose.is_some();
    let set = s.flags(set);
    for (x, there) in all.into_iter().zip(set) {
        if there {
            s.event(x);
        }
    }
    if s.reads() {
        (b.owner, b.dose) = (None, None);
        b.on.clear();
    }
    if set[7] {
        touched(s, b);
    }
    brain(s, b, id, fresh_brain);
}

fn brain(s: &mut Press, b: &mut Being, id: Id, fresh_brain: bool) {
    let now = f64::from(s.now);
    let mut k = if s.reads() {
        Kept::default()
    } else {
        b.brain.kept(now)
    };
    let task = |s: &mut Press, t: &mut TaskId| {
        let mut i = t.0 as u8;
        s.byte(&mut i);
        t.0 = u16::from(i);
    };
    let f = s.flags([
        k.doing.is_some(),
        !k.worn.is_empty(),
        !k.shut.is_empty(),
        k.awake != 0 || !k.called.is_empty(),
        !b.bad_hours.is_empty(),
        false,
        false,
        false,
    ]);
    if s.reads() {
        b.bad_hours.clear();
    }
    if f[4] {
        s.list(&mut b.bad_hours, (0, [0; 8]), |s, x| {
            s.place(&mut x.0);
            x.1.iter_mut().for_each(|h| s.byte(h));
        });
    }
    let blank = Doing {
        task: TaskId(0),
        target: 0,
        score: 0.0,
        since: 0.0,
        step: 0,
        step_since: 0.0,
    };
    s.some(f[0], &mut k.doing, blank, |s, d| {
        task(s, &mut d.task);
        s.count(&mut d.target);
        s.within(&mut d.score, 0.0, 2.0);
        s.past64(&mut d.since);
        let mut step = u32::from(d.step);
        s.count(&mut step);
        d.step = step as u16;
        s.past64(&mut d.step_since);
    });
    if f[1] {
        s.list(&mut k.worn, (TaskId(0), 0, 0.0), |s, w| {
            task(s, &mut w.0);
            s.byte(&mut w.1);
            s.past64(&mut w.2);
        });
    }
    if f[2] {
        s.list(&mut k.shut, (TaskId(0), 0.0), |s, w| {
            task(s, &mut w.0);
            let mut t = w.1 as Time;
            s.time(&mut t);
            w.1 = f64::from(t);
        });
    }
    if f[3] {
        s.long(&mut k.awake);
        s.list(&mut k.called, (0, 0.0), |s, w| {
            s.byte(&mut w.0);
            s.past64(&mut w.1);
        });
    }
    if s.reads() {
        if fresh_brain {
            b.brain = Brain::new(b.brain.mind().clone(), id);
        }
        b.brain.recall(&k);
    }
}

impl Tie {
    /// Whether they still know what made it so. Of an old friend nobody can say when
    /// it began, but a quarrel, a debt or a love has a day.
    fn lasting(&self) -> bool {
        self.foes || self.owes != 0 || self.spark > 0.3 || self.like < -0.4
    }
}

fn tie(s: &mut Press, t: &mut Tie) {
    s.being(&mut t.who);
    let f = s.flags([
        t.friends,
        t.foes,
        t.spark > 0.01 || t.still > s.now,
        t.hurts > 0,
        t.owes != 0,
        t.sore != 0 || t.irked > 0.02,
        t.because != 0 && t.lasting(),
        t.fought != 0,
    ]);
    (t.friends, t.foes) = (f[0], f[1]);
    s.both(&mut t.like);
    s.halves(&mut t.known, &mut t.trust);
    s.steps(&mut t.met, HOUR);
    if f[2] {
        s.share(&mut t.spark);
        // In hours from now.
        let mut hours = t.still.saturating_sub(s.now).div_ceil(HOUR);
        s.count(&mut hours);
        if s.reads() {
            t.still = if hours == 0 { 0 } else { s.now + hours * HOUR };
        }
    }
    if f[3] {
        s.byte(&mut t.hurts);
    }
    if f[4] {
        s.sum(&mut t.owes);
    }
    if f[5] {
        s.event(&mut t.sore);
        s.share(&mut t.irked);
    }
    if f[6] {
        s.event(&mut t.because);
    }
    if f[7] {
        s.past(&mut t.fought);
    }
}

fn minded(s: &mut Press, p: &mut Person) {
    let blank = Memory {
        event: 0,
        feel: 0.0,
        strength: 0.0,
        when: 0.0,
    };
    s.list(&mut p.memories.list, blank, |s, m| {
        s.event(&mut m.event);
        s.both(&mut m.feel);
        // `strength` is derived from `feel` in `Memories::keep`.
        if s.reads() {
            m.strength = (0.3 + 0.7 * m.feel.abs()).min(1.0);
        }
        // Normally remembered from the moment its event happened; migrated
        // cross-quarter memories have `event == 0` so carry their timestamp.
        if m.event == 0 {
            s.past64(&mut m.when);
        } else if s.reads() {
            m.when = f64::from(s.book.events[m.event as usize].when);
        }
    });
    let blank = Mark {
        event: 0,
        feel: 0.0,
        when: 0.0,
        back: 0.0,
    };
    s.list(&mut p.memories.marks, blank, |s, m| {
        s.event(&mut m.event);
        s.both(&mut m.feel);
        s.past64(&mut m.when);
        s.past64(&mut m.back);
    });
    p.invalidate_mood();
    let blank = Word {
        event: 0,
        about: 0,
        worth: 0.0,
        source: Source::Saw,
        passed: 0,
        when: 0.0,
    };
    s.list(&mut p.hearsay.list, blank, |s, w| {
        s.event(&mut w.event);
        s.both(&mut w.worth);
        // Whom it is about when the story has changed, whom it is from, and how
        // often it went on.
        let who = s.book.events[w.event as usize].who;
        let other = if w.about == who { 0 } else { 64 };
        let told = match w.source {
            Source::Told(_) => 128,
            Source::Saw => 0,
        };
        let mut b = told | other | w.passed.min(63);
        s.byte(&mut b);
        w.passed = b & 63;
        if b & 64 == 0 {
            w.about = who;
        } else {
            s.being(&mut w.about);
        }
        if b >= 128 {
            let mut by = match w.source {
                Source::Told(x) => x,
                Source::Saw => 0,
            };
            s.being(&mut by);
            w.source = Source::Told(by);
        }
        s.past64(&mut w.when);
    });
    // Most routines are about the same few places.
    let mut places = std::mem::take(&mut s.places);
    places.clear();
    if !s.reads() && !p.habits.list.is_empty() {
        places.extend(p.habits.list.iter().map(|h| h.place));
        places.sort_unstable();
        places.dedup();
    }
    s.list(&mut places, 0, Press::place);
    let blank = Habit {
        part: 0,
        task: 0,
        place: 0,
        worth: 0.0,
        times: 0,
    };
    s.list(&mut p.habits.list, blank, |s, h| {
        // Beyond 31 times it is as strong as it gets.
        let mut b = h.part << 5 | h.times.min(31) as u8;
        s.byte(&mut b);
        (h.part, h.times) = (b >> 5, u16::from(b & 31));
        let mut t = h.task as u8;
        s.byte(&mut t);
        h.task = u16::from(t);
        let mut i = if s.reads() {
            0
        } else {
            places.binary_search(&h.place).unwrap_or(0) as u8
        };
        s.byte(&mut i);
        h.place = places[i as usize];
        s.both(&mut h.worth);
    });
    s.places = places;
}

fn person(s: &mut Press, p: &mut Person) {
    s.count(&mut p.age);
    let n = &mut p.nature;
    for x in [
        &mut n.diligent,
        &mut n.hot,
        &mut n.kind,
        &mut n.honest,
        &mut n.bold,
        &mut n.social,
        &mut p.wheel,
        &mut p.prone,
        &mut p.lonely,
        &mut p.bored,
        &mut p.grime,
        &mut p.urge,
        &mut p.strain.0,
    ] {
        s.share(x);
    }
    p.skill.iter_mut().for_each(|x| s.share(x));
    p.values.0.iter_mut().for_each(|x| s.both(x));
    s.sum(&mut p.money);
    s.count(&mut p.larder);
    let f = s.flags([
        p.home.is_some(),
        p.job.is_some(),
        p.car.is_some(),
        p.car_broken,
        p.pension,
        p.student.is_some(),
        p.parents.is_some(),
        p.tip.is_some(),
    ]);
    (p.car_broken, p.pension) = (f[3], f[4]);
    s.some(f[0], &mut p.home, 0, Press::place);
    s.some(f[1], &mut p.job, 0, Press::place);
    s.some(f[2], &mut p.car, 0, Press::place);
    s.some(f[5], &mut p.student, 0, Press::time);
    s.some(f[6], &mut p.parents, [0; 2], |s, x| {
        x.iter_mut().for_each(|x| s.being(x))
    });
    s.some(f[7], &mut p.tip, 0, Press::place);
    let f = s.flags([
        p.weeks_owed > 0 || p.bills != 0,
        p.worked > 0 || p.missed > 0,
        p.drunk > 0.0,
        p.record > 0 || p.jailed_until > 0,
        p.staged > 0 || p.begged > 0,
        !p.asked.is_empty(),
        !p.vows.is_empty(),
        p.broke > 0 || p.eased > 0,
    ]);
    if f[0] {
        s.count(&mut p.weeks_owed);
        s.sum(&mut p.bills);
    }
    if f[1] {
        s.count(&mut p.worked);
        s.count(&mut p.missed);
    }
    if f[2] {
        s.drunk(&mut p.drunk);
    }
    if f[3] {
        s.count(&mut p.record);
        s.time(&mut p.jailed_until);
    }
    if f[4] {
        s.past(&mut p.staged);
        s.past(&mut p.begged);
    }
    if f[5] {
        s.list(&mut p.asked, (0, 0), |s, x| {
            s.place(&mut x.0);
            s.past(&mut x.1);
        });
    }
    if f[6] {
        let blank = Vow {
            to: 0,
            what: Pledge::PayBack,
            by: 0,
            came: false,
            said: 0,
        };
        s.list(&mut p.vows, blank, |s, v| {
            s.being(&mut v.to);
            let mut at = match v.what {
                Pledge::PayBack => 0,
                Pledge::Meet(p) => p + 1,
            };
            s.place(&mut at);
            v.what = match at {
                0 => Pledge::PayBack,
                p => Pledge::Meet(p - 1),
            };
            s.time(&mut v.by);
            let mut came = u8::from(v.came);
            s.byte(&mut came);
            v.came = came == 1;
            s.event(&mut v.said);
        });
    }
    if f[7] {
        s.past(&mut p.broke);
        s.past(&mut p.eased);
    }
    let vice = |c: &crate::living::ways::Craving| c.hooked > 0.0 || c.last > 0;
    let f = s.flags([
        vice(&p.cravings[0]),
        vice(&p.cravings[1]),
        !p.injuries.is_empty(),
        !p.circles.is_empty(),
        !p.secrets.is_empty(),
        p.hosted > 0,
        p.shut_in > s.now,
        false,
    ]);
    for (c, there) in p.cravings.iter_mut().zip(f) {
        if there {
            s.share(&mut c.hooked);
            s.share(&mut c.want);
            s.past(&mut c.last);
            s.past(&mut c.quit);
            let g = s.flags([
                c.known,
                c.because != 0,
                false,
                false,
                false,
                false,
                false,
                false,
            ]);
            c.known = g[0];
            if g[1] {
                s.event(&mut c.because);
            }
        }
    }
    if f[2] {
        let blank = Injury::new(Wound::BlackEye, false, 0, 0);
        s.list(&mut p.injuries, blank, |s, i| {
            let mut b = i.what as u8;
            s.byte(&mut b);
            i.what = Wound::ALL[b as usize];
            let (refused, why) = match i.care {
                Care::Refused(w) => (true, w as u8),
                _ => (false, 0),
            };
            let f = s.flags([
                i.left,
                i.care == Care::Treated,
                refused,
                why & 1 > 0,
                why & 2 > 0,
                false,
                false,
                false,
            ]);
            i.left = f[0];
            i.care = match (f[1], f[2]) {
                (true, _) => Care::Treated,
                (_, true) => Care::Refused(Against::ALL[usize::from(f[3]) + 2 * usize::from(f[4])]),
                _ => Care::None,
            };
            s.share(&mut i.stays);
            s.share(&mut i.bad);
            i.bad = i.bad.max(i.stays);
            s.past(&mut i.since);
            s.event(&mut i.event);
        });
    }
    if f[3] {
        s.list(&mut p.circles, 0, Press::place);
    }
    if f[4] {
        s.list(&mut p.secrets, Secret { event: 0, of: 0 }, |s, x| {
            s.event(&mut x.event);
            s.being(&mut x.of);
        });
    }
    if f[5] {
        s.past(&mut p.hosted);
    }
    if f[6] {
        s.time(&mut p.shut_in);
    }
    heart(s, p);
    let blank = Tie {
        trust: STRANGER,
        ..Tie::default()
    };
    s.list(&mut p.ties, blank, tie);
    p.sync_tie_cache();
    minded(s, p);
}

/// Lets go of what no longer makes a difference to this person. Not of anybody they
/// know: whoever is forgotten starts again as a stranger, and then too many make
/// friends anew and too few fall out.
fn fade(p: &mut Person, now: Time) {
    let t = f64::from(now);
    p.memories.list.retain(|m| m.now(t) > 0.04);
    p.invalidate_mood();
    p.hearsay.list.retain(|w| w.when + f64::from(40 * DAY) > t);
    let habit = |h: &Habit| h.worth.abs() * f32::from(h.times) > 0.6;
    p.habits.list.retain(habit);
}

/// One event, after the event `last` that happened at `when`.
fn line(s: &mut Press, id: &mut EventId, e: &mut Event, last: EventId, when: Time) {
    let mut gap = *id - last;
    s.count(&mut gap);
    *id = last + gap;
    let mut later = e.when - when;
    s.count(&mut later);
    e.when = when + later;
    let mut what = e.what as u8;
    s.byte(&mut what);
    if s.reads() {
        e.what = What::ALL[what as usize];
    }
    s.me = 0;
    s.being(&mut e.who);
    s.me = e.who;
    // Bit 0 to 2: somebody else, a place, a cause. The rest: a small number, or 31.
    let small = (0..31).contains(&e.n);
    let mut f = u8::from(e.other.is_some())
        | u8::from(e.place.is_some()) << 1
        | u8::from(e.cause != 0) << 2
        | if small { e.n as u8 } else { 31 } << 3;
    s.byte(&mut f);
    s.some(f & 1 != 0, &mut e.other, 0, Press::being);
    s.some(f & 2 != 0, &mut e.place, 0, Press::count);
    if f & 4 != 0 {
        let mut back = *id - e.cause;
        s.count(&mut back);
        e.cause = *id - back;
    }
    if f >> 3 == 31 {
        s.sum(&mut e.n);
    } else {
        e.n = i64::from(f >> 3);
    }
}

fn heart(s: &mut Press, p: &mut Person) {
    let h = &mut p.heart;
    s.share(&mut h.yearns);
    s.share(&mut h.jealous);
    h.charm.iter_mut().for_each(|x| s.share(x));
    h.taste.iter_mut().for_each(|x| s.share(x));
    let f = s.flags([
        h.partner.is_some(),
        h.married,
        h.guest,
        h.kissed,
        h.cross,
        h.date.is_some(),
        h.due > 0,
        h.over > 0 || h.sulked > 0,
    ]);
    [h.married, h.guest, h.kissed, h.cross] = [f[1], f[2], f[3], f[4]];
    s.past(&mut h.since);
    if f[0] {
        s.share(&mut h.bond);
    }
    s.some(f[0], &mut h.partner, 0, Press::being);
    let blank = Date {
        with: 0,
        place: 0,
        at: 0,
        came: false,
    };
    s.some(f[5], &mut h.date, blank, |s, d| {
        s.being(&mut d.with);
        s.place(&mut d.place);
        s.time(&mut d.at);
        let mut came = u8::from(d.came);
        s.byte(&mut came);
        d.came = came == 1;
    });
    if f[6] {
        s.time(&mut h.due);
    }
    if f[7] {
        s.event(&mut h.over);
        s.past(&mut h.sulked);
    }
}

impl World {
    /// Lets go of small events older than some days. Kept are the ones that matter
    /// for good (births, deaths, love, crimes, elections...), and whatever anybody
    /// still remembers, talks about or acts on.
    pub fn forget(&mut self, days: Time) {
        let mut held: HashSet<EventId> = HashSet::new();
        for b in &self.beings {
            let t = b.threads;
            held.extend([t.money, t.work, t.body, t.law, t.home, t.love, t.dream]);
            held.extend(b.on.iter().chain(&b.dose).map(|s| s.event));
        }
        for p in &self.folk {
            held.extend(p.ties.iter().filter(|t| t.lasting()).map(|t| t.because));
            held.extend(p.ties.iter().map(|t| t.sore));
            held.extend(p.memories.list.iter().map(|m| m.event));
            held.extend(p.memories.marks.iter().map(|m| m.event));
            held.extend(p.hearsay.list.iter().map(|w| w.event));
            held.extend(p.vows.iter().map(|v| v.said));
            held.extend(p.cravings.iter().map(|c| c.because));
            held.extend(p.injuries.iter().map(|i| i.event));
            held.extend(p.secrets.iter().map(|s| s.event));
            held.insert(p.heart.over);
        }
        held.extend(self.cases.iter().map(|c| c.crime));
        held.extend(self.carcasses.iter().map(|c| c.event));
        held.extend(self.streets.values().map(|s| s.event));
        held.extend(self.lying.values().flatten().map(|p| p.event));
        held.extend(self.funerals.iter().map(|f| f.because));
        held.extend(self.parties.iter().map(|p| p.because));
        held.extend(self.circles.iter().map(|c| c.because));
        held.extend(self.mayors.iter().flatten().map(|m| m.elected));
        held.extend(self.markets.iter().map(|m| m.dear));
        // What lies about or sticks to somebody may still poison a cat, and its owner will
        // want to know who spilled it: the trail stays as far as `mourn_pet` follows it.
        let mut trail: HashSet<EventId> = HashSet::new();
        let smears = self.beings.iter().flat_map(|b| b.on.iter().chain(&b.dose));
        let lying = self.lying.values().flatten().map(|p| p.event);
        for mut at in smears.map(|s| s.event).chain(lying) {
            for _ in 0..7 {
                if at == 0 || !trail.insert(at) {
                    break;
                }
                let e = self.book.events[at as usize];
                if self.is_person(e.who) {
                    break;
                }
                at = e.cause;
            }
        }
        let from = self.now.saturating_sub(days * DAY);
        let year = self.now.saturating_sub(YEAR * DAY);
        let season = self.now.saturating_sub(YEAR / 4 * DAY);
        self.book.events.forget(|id, e| {
            let weight = e.what.weight();
            let matters = weight >= 5.0 || weight >= 4.0 && e.when >= year;
            // Small things stay for a while with those who remember them.
            let dear = held.contains(&id) && (weight >= 3.0 || e.when >= season);
            e.when >= from || matters || dear || trail.contains(&id)
        });
    }

    /// Everything about one being that it needs to go on living, in few bytes.
    pub fn pack(&self, id: Id) -> Box<[u8]> {
        let mut s = Press {
            out: Vec::with_capacity(600),
            stage: None,
            stage_len: STAGE_DIRECT,
            from: None,
            now: self.now,
            book: &self.book,
            me: id,
            dice: id.wrapping_mul(2_654_435_761) ^ self.now,
            places: Vec::new(),
        };
        let mut b = self.beings[id as usize].clone();
        being(&mut s, &mut b, id, false);
        if self.is_person(id) {
            let mut p = self.who(id).clone();
            fade(&mut p, self.now);
            person(&mut s, &mut p);
        }
        s.out.into()
    }

    /// Everybody, one after the other, directly into `out`, without cloning beings or people.
    /// Of the dead only the name is left. May fade memories/hearsay/habits in
    /// place, so call only when `self` is being consumed (e.g. `World::fold`).
    pub(crate) fn pack_all_into(&mut self, out: &mut Vec<u8>) {
        let cap = self.people.len().saturating_mul(480).saturating_add(
            self.beings
                .len()
                .saturating_sub(self.people.len())
                .saturating_mul(32),
        );
        out.reserve(cap);
        let mut stage = [0u8; STAGE_CAP];
        let mut s = Press {
            out: std::mem::take(out),
            stage: Some(&mut stage),
            stage_len: STAGE_DIRECT,
            from: None,
            now: self.now,
            book: &self.book,
            me: 0,
            dice: 0,
            places: Vec::new(),
        };
        for id in 0..self.beings.len() {
            let b = &mut self.beings[id];
            // The last days of somebody can still matter to those who mourn.
            let past = !b.alive && b.felt + 5 * DAY < s.now;
            s.begin_stage();
            s.push_byte(u8::from(past));
            if past {
                s.me = 0;
                s.dice = 0;
                if matches!(b.soul, Soul::Person(_)) {
                    name(&mut s, &mut b.name);
                }
            } else {
                let id = id as Id;
                s.me = id;
                s.dice = id.wrapping_mul(2_654_435_761) ^ s.now;
                being(&mut s, b, id, false);
                if let Soul::Person(fi) = b.soul {
                    let p = &mut self.folk[fi as usize];
                    fade(p, s.now);
                    person(&mut s, p);
                }
            }
            s.finish_stage();
        }
        *out = s.out;
    }

    /// Reads what [`World::pack_all_into`] wrote into an empty world.
    pub(crate) fn unpack_all(&mut self, souls: &[u8], packed: &[u8]) {
        let town_mind = Arc::clone(&crate::living::minds::town().mind);
        let wild_mind = Arc::clone(&crate::living::minds::wild().mind);
        let n_people = souls.iter().filter(|&&s| s == 0).count();
        self.beings.reserve(souls.len());
        self.folk.reserve(n_people);
        let mut s = Press {
            out: Vec::new(),
            stage: None,
            stage_len: STAGE_DIRECT,
            from: Some((packed, 0)),
            now: self.now,
            book: &self.book,
            me: 0,
            dice: 0,
            places: Vec::new(),
        };
        for (id, &soul_byte) in souls.iter().enumerate() {
            let id = id as Id;
            let (soul, mind) = match soul_byte {
                0 => {
                    self.folk.push(Person::blank());
                    (Soul::Person(self.folk.len() as u32 - 1), &town_mind)
                }
                k => (Soul::Animal(Species::ALL[k as usize - 1]), &wild_mind),
            };
            let mut b = Being {
                name: String::new(),
                soul,
                town: 0,
                alive: true,
                born: 0,
                at: 0,
                trip: None,
                act: Act::Idle,
                since: 0,
                until: 0,
                why: Vec::new(),
                felt: 0,
                hunger: 0.0,
                thirst: 0.0,
                tired: 0.0,
                health: 1.0,
                threads: Threads::default(),
                stamp: 0,
                fear: Vec::new(),
                bad_hours: Vec::new(),
                bred: 0,
                known: Vec::new(),
                owner: None,
                on: Vec::new(),
                dose: None,
                brain: Brain::new(Arc::clone(mind), id),
                pressed: 0.0,
            };
            let mut past = 0u8;
            s.byte(&mut past);
            if past == 1 {
                s.me = 0;
                match soul {
                    Soul::Animal(k) => b.name = k.nature().name.to_string(),
                    Soul::Person(_) => name(&mut s, &mut b.name),
                }
                (b.alive, b.health, b.felt) = (false, 0.0, 0);
            } else {
                s.me = id;
                being(&mut s, &mut b, id, false);
                if let Soul::Person(fi) = soul {
                    person(&mut s, &mut self.folk[fi as usize]);
                }
            }
            self.beings.push(b);
        }
    }

    /// The whole book in few bytes. The numbers of the events stay the same.
    pub fn pack_book(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.pack_book_into(&mut out);
        out
    }

    /// The whole book, appended directly into `out`.
    pub(crate) fn pack_book_into(&self, out: &mut Vec<u8>) {
        out.reserve(self.book.events.known().saturating_mul(12));
        let mut s = Press {
            out: std::mem::take(out),
            stage: None,
            stage_len: STAGE_DIRECT,
            from: None,
            now: 0,
            book: &self.book,
            me: 0,
            dice: 0,
            places: Vec::new(),
        };
        let (mut last, mut when) = (0, 0);
        for (mut id, e) in self.book.events.numbered() {
            let mut e = *e;
            line(&mut s, &mut id, &mut e, last, when);
            (last, when) = (id, e.when);
        }
        *out = s.out;
    }

    /// Reads a book as [`World::pack_book`] wrote it.
    pub fn unpack_book(&mut self, packed: &[u8]) {
        let mut events = Events::default();
        let blank = events[0];
        let mut s = Press {
            out: Vec::new(),
            stage: None,
            stage_len: STAGE_DIRECT,
            from: Some((packed, 0)),
            now: 0,
            book: &self.book,
            me: 0,
            dice: 0,
            places: Vec::new(),
        };
        let (mut last, mut when) = (0, 0);
        while s.from.is_some_and(|(all, at)| at < all.len()) {
            let (mut id, mut e) = (last, Event { when, ..blank });
            line(&mut s, &mut id, &mut e, last, when);
            events.put(id, e);
            (last, when) = (id, e.when);
        }
        self.book.events = events;
    }

    /// Puts a being back as [`World::pack`] wrote it down, at the same time of the
    /// same world.
    pub fn unpack(&mut self, id: Id, packed: &[u8]) {
        let mut s = Press {
            out: Vec::new(),
            stage: None,
            stage_len: STAGE_DIRECT,
            from: Some((packed, 0)),
            now: self.now,
            book: &self.book,
            me: id,
            dice: 0,
            places: Vec::new(),
        };
        let b = &mut self.beings[id as usize];
        being(&mut s, b, id, true);
        if let Soul::Person(fi) = b.soul {
            let p = &mut self.folk[fi as usize];
            *p = Person::blank();
            person(&mut s, p);
        }
    }
}
