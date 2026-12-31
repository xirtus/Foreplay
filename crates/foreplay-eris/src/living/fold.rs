//! A whole quarter in as few bytes as it takes.
//!
//! People, animals and the book go through [`World::pack`]. Everything else is
//! written field by field, so what somebody adds to a job or a circle is kept
//! without a line here. The land is not written at all: it grows again from its
//! seed, and only what changed on it is.

use crate::living::circles::{Circle, Mayor, Race};
use crate::living::danger::Street;
use crate::living::encounter::Encounters;
use crate::living::estate::Estate;
use crate::living::land::{Land, PlaceId};
use crate::living::life::*;
use crate::living::love::{Funeral, Kid};
use crate::living::market::Market;
use crate::living::rng::Rng;
use crate::living::spaces::Project;
use crate::living::stuff::{Pile, Spot};
use crate::living::ways::Party;
use crate::living::world::{Rules, Tally, World};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::time::Instant;

const MAGIC_ELZ1: &[u8; 4] = b"ELZ1";
const MAGIC_RAW: &[u8; 4] = b"ERW1";
const PLAIN_MAGIC_V2: &[u8; 4] = b"EFD2";
const PLAIN_HDR_LEN: usize = 16;

const ELZ1_HASH_BITS: usize = 12;
const ELZ1_HASH_SIZE: usize = 1 << ELZ1_HASH_BITS;
const ELZ1_MIN_MATCH: usize = 4;
const ELZ1_MAX_OFFSET: usize = u16::MAX as usize;
const ELZ1_TAIL: usize = 8;
/// Hard upper bound on a decoded `ELZ1` or legacy deflate payload (64 MiB —
/// >450× a normal quarter) to block expansion bombs.
const MAX_ELZ1_DECODED_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug, Default)]
pub(crate) struct FoldScratch {
    plain: Vec<u8>,
    enc: Vec<u8>,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FoldTimes {
    pub pack_ns: u64,
    pub postcard_ns: u64,
    pub deflate_ns: u64,
    pub plain_bytes: u64,
    pub folded_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct UnfoldTimes {
    pub inflate_ns: u64,
    pub postcard_ns: u64,
    pub unpack_ns: u64,
}

#[derive(Clone, Copy)]
enum FoldMode {
    Raw,
    Lz,
    Deflate(u8),
}

fn fold_mode() -> FoldMode {
    static MODE: OnceLock<FoldMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("FP_FOLD_LEVEL").ok().as_deref() {
        Some("0") | Some("raw") | Some("none") => FoldMode::Raw,
        Some("lz") | Some("elz1") | None => FoldMode::Lz,
        Some(v) => match v.parse::<u8>() {
            Ok(0) => FoldMode::Raw,
            Ok(n) => FoldMode::Deflate(n.min(9)),
            Err(_) => FoldMode::Lz,
        },
    })
}

#[inline]
fn read_u32_le(src: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(src[at..at + 4].try_into().unwrap())
}

#[inline]
fn elz1_hash_u32(v: u32) -> usize {
    (v.wrapping_mul(0x9E37_79B1) >> (32 - ELZ1_HASH_BITS)) as usize
}

#[inline]
fn elz1_hash(src: &[u8], ip: usize) -> usize {
    elz1_hash_u32(read_u32_le(src, ip))
}

#[inline]
fn elz1_match_len(src_c: &[u8], src_ip: &[u8]) -> usize {
    let mut mlen = ELZ1_MIN_MATCH;
    for (a, b) in src_c[ELZ1_MIN_MATCH..]
        .chunks_exact(8)
        .zip(src_ip[ELZ1_MIN_MATCH..].chunks_exact(8))
    {
        let av = u64::from_le_bytes(a.try_into().unwrap());
        let bv = u64::from_le_bytes(b.try_into().unwrap());
        if av != bv {
            return mlen + ((av ^ bv).trailing_zeros() >> 3) as usize;
        }
        mlen += 8;
    }
    let rem_c = &src_c[mlen..];
    let rem_ip = &src_ip[mlen..];
    if let (Some(a), Some(b)) = (rem_c.get(..4), rem_ip.get(..4)) {
        let av = u32::from_le_bytes(a.try_into().unwrap());
        let bv = u32::from_le_bytes(b.try_into().unwrap());
        if av != bv {
            return mlen + ((av ^ bv).trailing_zeros() >> 3) as usize;
        }
        mlen += 4;
    }
    while mlen < src_ip.len() && mlen < src_c.len() && src_c[mlen] == src_ip[mlen] {
        mlen += 1;
    }
    mlen
}

#[inline]
fn elz1_write_len(out: &mut Vec<u8>, mut n: usize) {
    while n >= 255 {
        out.push(255);
        n -= 255;
    }
    out.push(n as u8);
}

#[inline]
fn elz1_read_len(
    src: &[u8],
    at: &mut usize,
    mut total: usize,
    limit: usize,
) -> Result<usize, &'static str> {
    loop {
        let &b = src.get(*at).ok_or("truncated ELZ1 length")?;
        *at += 1;
        total = total
            .checked_add(usize::from(b))
            .ok_or("ELZ1 length overflow")?;
        if total > limit {
            return Err("ELZ1 length exceeds output");
        }
        if b < 255 {
            return Ok(total);
        }
    }
}

/// Fast pure-Rust LZ match/literal block encoder writing into reusable `out`.
/// Returns `false` if input exceeds [`MAX_ELZ1_DECODED_BYTES`], does not fit in
/// a 32-bit length header, or does not shrink vs raw framing.
fn elz1_encode_into(src: &[u8], out: &mut Vec<u8>) -> bool {
    out.clear();
    if src.len() > MAX_ELZ1_DECODED_BYTES {
        return false;
    }
    let Ok(raw_len) = u32::try_from(src.len()) else {
        return false;
    };
    let Some(max_out) = src.len().checked_add(MAGIC_RAW.len()) else {
        return false;
    };
    let need = src.len().saturating_add(8);
    out.reserve(need);
    out.extend_from_slice(MAGIC_ELZ1);
    out.extend_from_slice(&raw_len.to_le_bytes());

    let mut table = [u32::MAX; ELZ1_HASH_SIZE];
    let limit = src.len().saturating_sub(ELZ1_TAIL);
    let mut ip = 0usize;
    let mut anchor = 0usize;

    while ip < limit {
        let h_val = read_u32_le(src, ip);
        let h = elz1_hash_u32(h_val);
        let cand = table[h];
        table[h] = ip as u32;

        if cand != u32::MAX {
            let c = cand as usize;
            let offset = ip - c;
            if offset <= ELZ1_MAX_OFFSET && read_u32_le(src, c) == h_val {
                let mlen = elz1_match_len(&src[c..], &src[ip..]);

                let lit_len = ip - anchor;
                let lit_code = lit_len.min(15) as u8;
                let mat_code = (mlen - ELZ1_MIN_MATCH).min(15) as u8;
                out.push((lit_code << 4) | mat_code);
                if lit_code == 15 {
                    elz1_write_len(out, lit_len - 15);
                }
                out.extend_from_slice(&src[anchor..ip]);
                out.extend_from_slice(&(offset as u16).to_le_bytes());
                if mat_code == 15 {
                    elz1_write_len(out, mlen - ELZ1_MIN_MATCH - 15);
                }

                if out.len() >= max_out {
                    return false;
                }

                ip += mlen;
                anchor = ip;
                if ip < limit {
                    let prev = ip.saturating_sub(2);
                    table[elz1_hash(src, prev)] = prev as u32;
                }
                continue;
            }
        }

        ip += 1 + ((ip - anchor) >> 7);
    }

    let lit_len = src.len() - anchor;
    if lit_len > 0 {
        let lit_code = lit_len.min(15) as u8;
        out.push(lit_code << 4);
        if lit_code == 15 {
            elz1_write_len(out, lit_len - 15);
        }
        out.extend_from_slice(&src[anchor..]);
    }

    out.len() < max_out
}

#[cfg(test)]
fn elz1_encode(src: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    elz1_encode_into(src, &mut out).then_some(out)
}

/// Bounds-checked pure-Rust decoder for `ELZ1` blocks writing into reusable `out`.
/// Never panics on corrupt input.
fn elz1_decode_into(src: &[u8], out: &mut Vec<u8>) -> Result<(), &'static str> {
    out.clear();
    if src.len() < 8 || &src[..4] != MAGIC_ELZ1 {
        return Err("invalid ELZ1 header");
    }
    let expected = u32::from_le_bytes([src[4], src[5], src[6], src[7]]) as usize;
    if expected > MAX_ELZ1_DECODED_BYTES {
        return Err("ELZ1 output exceeds safety cap");
    }
    let cap = expected.min(src.len().saturating_mul(16).max(64));
    out.reserve(cap);
    let mut at = 8usize;

    while at < src.len() {
        let token = src[at];
        at += 1;

        let mut lit_len = usize::from(token >> 4);
        if lit_len == 15 {
            lit_len = elz1_read_len(src, &mut at, 15, expected - out.len())?;
        }
        if lit_len > src.len() - at {
            return Err("truncated ELZ1 literals");
        }
        if lit_len > expected - out.len() {
            return Err("ELZ1 literals exceed output");
        }
        out.extend_from_slice(&src[at..at + lit_len]);
        at += lit_len;

        if at == src.len() {
            break;
        }

        if src.len() - at < 2 {
            return Err("truncated ELZ1 offset");
        }
        let offset = usize::from(u16::from_le_bytes([src[at], src[at + 1]]));
        at += 2;
        if offset == 0 || offset > out.len() {
            return Err("invalid ELZ1 offset");
        }

        let mut match_len = usize::from(token & 0x0F) + ELZ1_MIN_MATCH;
        if (token & 0x0F) == 15 {
            match_len = elz1_read_len(src, &mut at, match_len, expected - out.len())?;
        }
        if match_len > expected - out.len() {
            return Err("ELZ1 match exceeds output");
        }

        let start = out.len() - offset;
        if offset >= match_len {
            out.extend_from_within(start..start + match_len);
        } else if offset == 1 {
            let b = out[start];
            out.resize(out.len() + match_len, b);
        } else {
            let mut rem = match_len;
            let mut cur = offset;
            while rem > 0 {
                let take = rem.min(cur);
                out.extend_from_within(start..start + take);
                rem -= take;
                cur += take;
            }
        }
    }

    if out.len() != expected {
        return Err("ELZ1 output length mismatch");
    }
    Ok(())
}

#[cfg(test)]
fn elz1_decode(src: &[u8]) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::new();
    elz1_decode_into(src, &mut out)?;
    Ok(out)
}

fn wrap_raw_into(plain: &[u8], out: &mut Vec<u8>) {
    out.clear();
    let need = MAGIC_RAW.len() + plain.len();
    out.reserve(need);
    out.extend_from_slice(MAGIC_RAW);
    out.extend_from_slice(plain);
}

#[cfg(test)]
fn wrap_raw(plain: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    wrap_raw_into(plain, &mut out);
    out
}

/// What changes on a place.
#[derive(Default, Serialize, Deserialize)]
struct Ground {
    grass: f32,
    scraps: f32,
    mice: f32,
    berries: f32,
    fish: f32,
    salmon: f32,
    run: f32,
    noticed: u32,
}

#[derive(Serialize, Deserialize)]
struct FoldMeta {
    now: Time,
    seed: u64,
    rules: Rules,
    /// Only for places where there is something.
    ground: Vec<(PlaceId, Ground)>,
    here: Vec<(PlaceId, Vec<Id>)>,
    firms: Vec<Firm>,
    jobs: Vec<Job>,
    cases: Vec<Case>,
    kids: Vec<Kid>,
    funerals: Vec<Funeral>,
    parties: Vec<Party>,
    circles: Vec<Circle>,
    races: Vec<Option<Race>>,
    mayors: Vec<Option<Mayor>>,
    projects: Vec<Project>,
    estates: Vec<Option<Estate>>,
    carcasses: Vec<Carcass>,
    streets: BTreeMap<u32, Street>,
    lurking: Vec<Id>,
    escorts: BTreeMap<(Id, Id), Time>,
    lying: BTreeMap<Spot, Vec<Pile>>,
    town_cash: Vec<i64>,
    outside: i64,
    tally: Tally,
    driving: Vec<Vec<Id>>,
    markets: Vec<Market>,
    hens: Vec<u32>,
    wild: Vec<Vec<u32>>,
    carries: Vec<Vec<u32>>,
    next_hour: Time,
    player: Option<Id>,
    along: Option<(Id, Time)>,
    /// Seconds from now, and who.
    alarms: Vec<(Time, Id)>,
    /// The kind of each being: 0 is a person.
    souls: Vec<u8>,
    events: u32,
    /// What the street knows of the player. Written behind the rest, and only if there is
    /// something, so that what was folded before still opens.
    #[serde(skip)]
    encounters: Encounters,
}

/// Legacy single-postcard layout for reading pre-EFD2 deflate streams.
#[derive(Deserialize)]
struct LegacyFold {
    now: Time,
    seed: u64,
    rules: Rules,
    ground: Vec<(PlaceId, Ground)>,
    here: Vec<(PlaceId, Vec<Id>)>,
    firms: Vec<Firm>,
    jobs: Vec<Job>,
    cases: Vec<Case>,
    kids: Vec<Kid>,
    funerals: Vec<Funeral>,
    parties: Vec<Party>,
    circles: Vec<Circle>,
    races: Vec<Option<Race>>,
    mayors: Vec<Option<Mayor>>,
    projects: Vec<Project>,
    estates: Vec<Option<Estate>>,
    carcasses: Vec<Carcass>,
    streets: BTreeMap<u32, Street>,
    lurking: Vec<Id>,
    escorts: BTreeMap<(Id, Id), Time>,
    lying: BTreeMap<Spot, Vec<Pile>>,
    town_cash: Vec<i64>,
    outside: i64,
    tally: Tally,
    driving: Vec<Vec<Id>>,
    markets: Vec<Market>,
    hens: Vec<u32>,
    wild: Vec<Vec<u32>>,
    carries: Vec<Vec<u32>>,
    next_hour: Time,
    player: Option<Id>,
    along: Option<(Id, Time)>,
    alarms: Vec<(Time, Id)>,
    souls: Vec<u8>,
    beings: Vec<u8>,
    events: u32,
    book: Vec<u8>,
}

fn split_legacy(f: LegacyFold) -> (FoldMeta, Vec<u8>, Vec<u8>) {
    (
        FoldMeta {
            now: f.now,
            seed: f.seed,
            rules: f.rules,
            ground: f.ground,
            here: f.here,
            firms: f.firms,
            jobs: f.jobs,
            cases: f.cases,
            kids: f.kids,
            funerals: f.funerals,
            parties: f.parties,
            circles: f.circles,
            races: f.races,
            mayors: f.mayors,
            projects: f.projects,
            estates: f.estates,
            carcasses: f.carcasses,
            streets: f.streets,
            lurking: f.lurking,
            escorts: f.escorts,
            lying: f.lying,
            town_cash: f.town_cash,
            outside: f.outside,
            tally: f.tally,
            driving: f.driving,
            markets: f.markets,
            hens: f.hens,
            wild: f.wild,
            carries: f.carries,
            next_hour: f.next_hour,
            player: f.player,
            along: f.along,
            alarms: f.alarms,
            souls: f.souls,
            events: f.events,
            encounters: Encounters::default(),
        },
        f.beings,
        f.book,
    )
}

fn parse_v2_ranges(
    plain: &[u8],
) -> Result<(FoldMeta, std::ops::Range<usize>, std::ops::Range<usize>), &'static str> {
    if plain.len() < PLAIN_HDR_LEN || &plain[..4] != PLAIN_MAGIC_V2 {
        return Err("invalid EFD2 header");
    }
    let beings_len = u32::from_le_bytes([plain[4], plain[5], plain[6], plain[7]]) as usize;
    let book_len = u32::from_le_bytes([plain[8], plain[9], plain[10], plain[11]]) as usize;
    let meta_len = u32::from_le_bytes([plain[12], plain[13], plain[14], plain[15]]) as usize;
    let beings_end = PLAIN_HDR_LEN
        .checked_add(beings_len)
        .ok_or("EFD2 beings overflow")?;
    let book_end = beings_end
        .checked_add(book_len)
        .ok_or("EFD2 book overflow")?;
    let meta_end = book_end.checked_add(meta_len).ok_or("EFD2 meta overflow")?;
    if meta_end != plain.len() {
        return Err("EFD2 length mismatch");
    }
    let (mut meta, rest): (FoldMeta, &[u8]) =
        postcard::take_from_bytes(&plain[book_end..meta_end]).map_err(|_| "invalid EFD2 meta")?;
    if !rest.is_empty() {
        meta.encounters = postcard::from_bytes(rest).map_err(|_| "invalid EFD2 encounters")?;
    }
    Ok((meta, PLAIN_HDR_LEN..beings_end, beings_end..book_end))
}

enum ParsedPlain<'a> {
    V2 {
        plain: Cow<'a, [u8]>,
        meta: FoldMeta,
        beings: std::ops::Range<usize>,
        book: std::ops::Range<usize>,
    },
    Legacy {
        meta: FoldMeta,
        beings: Vec<u8>,
        book: Vec<u8>,
    },
}

fn inflate_legacy(folded: &[u8]) -> Result<Vec<u8>, &'static str> {
    miniz_oxide::inflate::decompress_to_vec_with_limit(folded, MAX_ELZ1_DECODED_BYTES)
        .map_err(|_| "invalid legacy deflate stream")
}

fn parse_plain_bytes<'a>(plain: Cow<'a, [u8]>) -> Result<ParsedPlain<'a>, &'static str> {
    if plain.starts_with(PLAIN_MAGIC_V2) {
        let (meta, beings, book) = parse_v2_ranges(&plain)?;
        Ok(ParsedPlain::V2 {
            plain,
            meta,
            beings,
            book,
        })
    } else {
        let lf: LegacyFold = postcard::from_bytes(&plain).map_err(|_| "invalid legacy fold")?;
        let (meta, beings, book) = split_legacy(lf);
        Ok(ParsedPlain::Legacy { meta, beings, book })
    }
}

/// Decodes a folded quarter frame (`ERW1`, `ELZ1`, or legacy raw `miniz_oxide`
/// deflate) and parses its `EFD2` or `LegacyFold` envelope in a single pass on
/// the happy path. If a frame prefixed with `ERW1` or `ELZ1` fails validation,
/// it falls through cleanly to legacy raw-deflate inflation so magic collisions
/// cannot break old streams.
fn decode_folded_with<'a>(
    folded: &'a [u8],
    profile: bool,
    plain_buf: &'a mut Vec<u8>,
) -> Result<(ParsedPlain<'a>, u64, u64), &'static str> {
    if let Some(raw) = folded.strip_prefix(MAGIC_RAW) {
        let t_post = profile.then(Instant::now);
        if raw.starts_with(PLAIN_MAGIC_V2)
            && let Ok((meta, beings, book)) = parse_v2_ranges(raw)
        {
            let post_ns = t_post.map_or(0, |t| t.elapsed().as_nanos() as u64);
            return Ok((
                ParsedPlain::V2 {
                    plain: Cow::Borrowed(raw),
                    meta,
                    beings,
                    book,
                },
                0,
                post_ns,
            ));
        }
    } else if folded.starts_with(MAGIC_ELZ1) {
        let t_inf = profile.then(Instant::now);
        if elz1_decode_into(folded, plain_buf).is_ok() {
            let inf_ns = t_inf.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let t_post = profile.then(Instant::now);
            if let Ok(parsed) = parse_plain_bytes(Cow::Borrowed(plain_buf.as_slice())) {
                let post_ns = t_post.map_or(0, |t| t.elapsed().as_nanos() as u64);
                return Ok((parsed, inf_ns, post_ns));
            }
        }
    }

    let t_inf = profile.then(Instant::now);
    let plain = inflate_legacy(folded)?;
    let inf_ns = t_inf.map_or(0, |t| t.elapsed().as_nanos() as u64);
    let t_post = profile.then(Instant::now);
    let parsed = parse_plain_bytes(Cow::Owned(plain))?;
    let post_ns = t_post.map_or(0, |t| t.elapsed().as_nanos() as u64);
    Ok((parsed, inf_ns, post_ns))
}

#[cfg(test)]
fn decode_folded<'a>(
    folded: &'a [u8],
    profile: bool,
) -> Result<(ParsedPlain<'a>, u64, u64), &'static str> {
    if let Some(raw) = folded.strip_prefix(MAGIC_RAW) {
        let t_post = profile.then(Instant::now);
        if raw.starts_with(PLAIN_MAGIC_V2)
            && let Ok((meta, beings, book)) = parse_v2_ranges(raw)
        {
            let post_ns = t_post.map_or(0, |t| t.elapsed().as_nanos() as u64);
            return Ok((
                ParsedPlain::V2 {
                    plain: Cow::Borrowed(raw),
                    meta,
                    beings,
                    book,
                },
                0,
                post_ns,
            ));
        }
    } else if folded.starts_with(MAGIC_ELZ1) {
        let t_inf = profile.then(Instant::now);
        if let Ok(plain) = elz1_decode(folded) {
            let inf_ns = t_inf.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let t_post = profile.then(Instant::now);
            if let Ok(parsed) = parse_plain_bytes(Cow::Owned(plain)) {
                let post_ns = t_post.map_or(0, |t| t.elapsed().as_nanos() as u64);
                return Ok((parsed, inf_ns, post_ns));
            }
        }
    }

    let t_inf = profile.then(Instant::now);
    let plain = inflate_legacy(folded)?;
    let inf_ns = t_inf.map_or(0, |t| t.elapsed().as_nanos() as u64);
    let t_post = profile.then(Instant::now);
    let parsed = parse_plain_bytes(Cow::Owned(plain))?;
    let post_ns = t_post.map_or(0, |t| t.elapsed().as_nanos() as u64);
    Ok((parsed, inf_ns, post_ns))
}

impl World {
    /// Writes everything down. Nothing of it can be watched or played while folded.
    pub fn fold(self) -> Vec<u8> {
        self.fold_profiled(false).0
    }

    pub(crate) fn fold_profiled(self, profile: bool) -> (Vec<u8>, FoldTimes) {
        let mut scratch = FoldScratch::default();
        let (folded, _land, times) = self.fold_profiled_with(profile, &mut scratch);
        (folded.into_vec(), times)
    }

    pub(crate) fn fold_profiled_with(
        mut self,
        profile: bool,
        scratch: &mut FoldScratch,
    ) -> (Box<[u8]>, Land, FoldTimes) {
        let mut times = FoldTimes::default();
        self.watch(None);
        let mut alarms: Vec<(Time, Id)> = self
            .alarms
            .iter()
            .filter(|Reverse((_, stamp, id))| {
                self.beings
                    .get(*id as usize)
                    .is_some_and(|b| b.alive && b.stamp == *stamp)
            })
            .map(|Reverse((at, _, id))| (at.saturating_sub(self.now), *id))
            .collect();
        for Reverse((at, stamp, id)) in self.wheel_due.drain() {
            if let Some(b) = self.beings.get(id as usize)
                && b.alive
                && b.stamp == stamp
            {
                alarms.push((at.saturating_sub(self.now), id));
            }
        }
        if let Some(wheel) = self.phase_wheel.as_mut() {
            let mut due = Vec::new();
            wheel.drain_all_live(&mut due);
            for d in due {
                if let Some(b) = self.beings.get(d.agent_id as usize)
                    && b.alive
                {
                    let at = d.at_s.max(f64::from(self.now)) as Time;
                    alarms.push((at.saturating_sub(self.now), d.agent_id));
                }
            }
        }
        alarms.sort_unstable();
        alarms.dedup();
        #[cfg(debug_assertions)]
        {
            let mut ids: Vec<Id> = alarms.iter().map(|&(_, id)| id).collect();
            ids.sort_unstable();
            debug_assert!(
                ids.windows(2).all(|w| w[0] != w[1]),
                "folded alarms contain duplicate being IDs"
            );
        }
        let souls: Vec<u8> = self
            .beings
            .iter()
            .map(|b| match b.soul {
                Soul::Person(_) => 0,
                Soul::Animal(s) => s as u8 + 1,
            })
            .collect();
        let mut ground = Vec::new();
        let mut here = Vec::new();
        for (i, p) in self.land.places.iter_mut().enumerate() {
            let s = &p.small;
            let g = Ground {
                grass: p.grass,
                scraps: p.scraps,
                mice: s.mice,
                berries: s.berries,
                fish: s.fish,
                salmon: s.salmon,
                run: s.run,
                noticed: s.noticed,
            };
            if [
                g.grass, g.scraps, g.mice, g.berries, g.fish, g.salmon, g.run,
            ] != [0.0; 7]
            {
                ground.push((i as PlaceId, g));
            }
            if !p.here.is_empty() {
                here.push((i as PlaceId, std::mem::take(&mut p.here)));
            }
        }
        let events = u32::try_from(self.book.events.len()).expect("event count fits in u32");

        // Pack beings and chronicle directly into reusable contiguous buffer.
        let est = PLAIN_HDR_LEN
            + 4096
            + self.people.len().saturating_mul(500)
            + self
                .beings
                .len()
                .saturating_sub(self.people.len())
                .saturating_mul(32)
            + self.book.events.known().saturating_mul(12);
        let mut plain = std::mem::take(&mut scratch.plain);
        plain.clear();
        plain.reserve(est);
        plain.extend_from_slice(&[0u8; PLAIN_HDR_LEN]);

        let t_pack = profile.then(Instant::now);
        let beings_start = plain.len();
        self.pack_all_into(&mut plain);
        let beings_len =
            u32::try_from(plain.len() - beings_start).expect("EFD2 beings section fits in u32");
        let book_start = plain.len();
        self.pack_book_into(&mut plain);
        let book_len =
            u32::try_from(plain.len() - book_start).expect("EFD2 book section fits in u32");
        if let Some(t) = t_pack {
            times.pack_ns = t.elapsed().as_nanos() as u64;
        }

        let meta = FoldMeta {
            now: self.now,
            seed: self.seed,
            rules: self.rules,
            ground,
            here,
            alarms,
            souls,
            events,
            firms: self.firms,
            jobs: self.jobs,
            cases: self.cases,
            kids: self.kids,
            funerals: self.funerals,
            parties: self.parties,
            circles: self.circles,
            races: self.races,
            mayors: self.mayors,
            projects: self.projects,
            estates: self.estates,
            carcasses: self.carcasses,
            streets: self.streets,
            lurking: self.lurking,
            escorts: self.escorts,
            lying: self.lying,
            town_cash: self.town_cash,
            outside: self.outside,
            tally: self.tally,
            driving: self.driving,
            markets: self.markets,
            hens: self.hens,
            wild: self.wild.iter().map(|w| w.to_vec()).collect(),
            carries: self.carries.iter().map(|w| w.to_vec()).collect(),
            next_hour: self.next_hour,
            player: self.player,
            along: self.along,
            encounters: self.encounters,
        };
        let t_post = profile.then(Instant::now);
        let meta_start = plain.len();
        let mut plain = postcard::to_extend(&meta, plain).expect("plain data");
        if meta.encounters != Encounters::default() {
            plain = postcard::to_extend(&meta.encounters, plain).expect("plain data");
        }
        let meta_len =
            u32::try_from(plain.len() - meta_start).expect("EFD2 meta section fits in u32");
        plain[0..4].copy_from_slice(PLAIN_MAGIC_V2);
        plain[4..8].copy_from_slice(&beings_len.to_le_bytes());
        plain[8..12].copy_from_slice(&book_len.to_le_bytes());
        plain[12..16].copy_from_slice(&meta_len.to_le_bytes());
        if let Some(t) = t_post {
            times.postcard_ns = t.elapsed().as_nanos() as u64;
        }

        let t_def = profile.then(Instant::now);
        let folded: Box<[u8]> = match fold_mode() {
            FoldMode::Raw => {
                wrap_raw_into(&plain, &mut scratch.enc);
                Box::from(scratch.enc.as_slice())
            }
            FoldMode::Lz => {
                if !elz1_encode_into(&plain, &mut scratch.enc) {
                    wrap_raw_into(&plain, &mut scratch.enc);
                }
                Box::from(scratch.enc.as_slice())
            }
            FoldMode::Deflate(level) => miniz_oxide::deflate::compress_to_vec(&plain, level).into(),
        };
        if let Some(t) = t_def {
            times.deflate_ns = t.elapsed().as_nanos() as u64;
            times.plain_bytes = plain.len() as u64;
            times.folded_bytes = folded.len() as u64;
        }
        scratch.plain = plain;
        (folded, self.land, times)
    }

    /// Opens what [`World::fold`] wrote, on the same land.
    pub fn unfold(land: Land, folded: &[u8]) -> Self {
        Self::unfold_profiled(land, folded, false).0
    }

    pub(crate) fn unfold_profiled(land: Land, folded: &[u8], profile: bool) -> (Self, UnfoldTimes) {
        let mut scratch = FoldScratch::default();
        Self::unfold_profiled_with(land, folded, profile, &mut scratch)
    }

    pub(crate) fn unfold_profiled_with(
        land: Land,
        folded: &[u8],
        profile: bool,
        scratch: &mut FoldScratch,
    ) -> (Self, UnfoldTimes) {
        let mut times = UnfoldTimes::default();
        let (parsed, inflate_ns, postcard_ns) =
            decode_folded_with(folded, profile, &mut scratch.plain).expect("a folded world");
        times.inflate_ns = inflate_ns;
        times.postcard_ns = postcard_ns;
        let plain_hold;
        let legacy_hold;
        let (f, beings_bytes, book_bytes): (FoldMeta, &[u8], &[u8]) = match parsed {
            ParsedPlain::V2 {
                plain,
                meta,
                beings,
                book,
            } => {
                plain_hold = plain;
                (meta, &plain_hold[beings], &plain_hold[book])
            }
            ParsedPlain::Legacy { meta, beings, book } => {
                legacy_hold = (beings, book);
                (meta, &legacy_hold.0, &legacy_hold.1)
            }
        };

        let t_unp = profile.then(Instant::now);
        let mut w = Self::empty(land, f.seed);
        w.now = f.now;
        w.rules = f.rules;
        for (i, g) in f.ground {
            let p = &mut w.land.places[i as usize];
            (p.grass, p.scraps) = (g.grass, g.scraps);
            let s = &mut p.small;
            (s.mice, s.berries, s.fish) = (g.mice, g.berries, g.fish);
            (s.salmon, s.run, s.noticed) = (g.salmon, g.run, g.noticed);
        }
        w.unpack_book(book_bytes);
        w.book.events.next_is(f.events);
        w.unpack_all(&f.souls, beings_bytes);
        w.has_stuff = w.beings.iter().any(|b| !b.on.is_empty() || b.dose.is_some());
        for p in &mut w.land.places {
            p.here.clear();
        }
        for (i, h) in f.here {
            w.land.places[i as usize].here = h;
        }
        debug_assert!(w.beings.iter().all(|b| b.stamp == 0));
        w.alarms = f
            .alarms
            .into_iter()
            .map(|(at, id)| Reverse((f.now + at, 0, id)))
            .collect();
        for (to, from) in w.wild.iter_mut().zip(&f.wild) {
            to.copy_from_slice(from);
        }
        for (to, from) in w.carries.iter_mut().zip(&f.carries) {
            to.copy_from_slice(from);
        }
        w.firms = f.firms;
        w.jobs = f.jobs;
        w.cases = f.cases;
        w.kids = f.kids;
        w.funerals = f.funerals;
        w.parties = f.parties;
        w.circles = f.circles;
        w.races = f.races;
        w.mayors = f.mayors;
        w.projects = f.projects;
        w.estates = f.estates;
        w.carcasses = f.carcasses;
        w.streets = f.streets;
        w.lurking = f.lurking;
        w.escorts = f.escorts;
        w.lying = f.lying;
        w.town_cash = f.town_cash;
        w.outside = f.outside;
        w.tally = f.tally;
        w.driving = f.driving;
        w.markets = f.markets;
        w.hens = f.hens;
        w.next_hour = f.next_hour;
        w.player = f.player;
        w.along = f.along;
        w.encounters = f.encounters;
        for (id, b) in w.beings.iter().enumerate() {
            if b.alive {
                if matches!(b.soul, Soul::Person(_)) {
                    w.people.push(id as Id);
                }
                if b.trip.is_some() {
                    w.travelling.push(id as Id);
                }
            }
        }
        w.rng = Rng::new(f.seed ^ u64::from(f.now));
        if let Some(t) = t_unp {
            times.unpack_ns = t.elapsed().as_nanos() as u64;
        }
        (w, times)
    }
}

#[cfg(test)]
mod elz1_tests {
    use super::*;

    fn roundtrip(src: &[u8]) {
        match elz1_encode(src) {
            Some(enc) => {
                let dec = elz1_decode(&enc).expect("valid ELZ1 round-trip");
                assert_eq!(dec, src);
                assert!(enc.len() < src.len() + MAGIC_RAW.len());
            }
            None => {
                let raw = wrap_raw(src);
                assert_eq!(&raw[..4], MAGIC_RAW);
                assert_eq!(&raw[4..], src);
            }
        }
    }

    fn xorshift_bytes(len: usize, mut state: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            out.push((state >> 24) as u8);
        }
        out
    }

    #[test]
    fn roundtrips_edge_inputs_rle_random_and_large_window() {
        // Empty and 1-byte inputs fall back cleanly to ERW1.
        assert!(elz1_encode(&[]).is_none());
        assert!(elz1_encode(&[0x42]).is_none());
        roundtrip(&[]);
        roundtrip(&[0x42]);
        roundtrip(&[1, 2, 3, 4, 5, 6, 7]);

        // RLE offset == 1 (long single-byte run).
        let run1 = vec![0xABu8; 4096];
        let enc1 = elz1_encode(&run1).expect("offset-1 run must compress");
        assert_eq!(elz1_decode(&enc1).unwrap(), run1);
        assert!(enc1.len() < 128, "run1 compressed to {} bytes", enc1.len());

        // Overlapping repeat offset == 3.
        let run3: Vec<u8> = (0..4096).map(|i| [0x11, 0x22, 0x33][i % 3]).collect();
        let enc3 = elz1_encode(&run3).expect("offset-3 pattern must compress");
        assert_eq!(elz1_decode(&enc3).unwrap(), run3);
        assert!(enc3.len() < 256, "run3 compressed to {} bytes", enc3.len());

        // Incompressible pseudo-random input must round-trip (via ERW1 fallback).
        let rand = xorshift_bytes(16 * 1024, 0xDEAD_BEEF_CAFE_BABE);
        roundtrip(&rand);

        // 128 KiB (> 64 KiB ELZ1_MAX_OFFSET window) mixing repeats, long literals, and tail.
        let mut big = Vec::with_capacity(128 * 1024);
        let chunk_a = b"foreplay-eris-living-quarter-record-0123456789ABCDEF";
        for _ in 0..900 {
            big.extend_from_slice(chunk_a);
        }
        big.extend_from_slice(&xorshift_bytes(70 * 1024, 0x1337_C0DE_9999_1234));
        big.extend_from_slice(&vec![0x55u8; 16 * 1024]);
        big.resize(128 * 1024, 0x7E);
        let enc_big = elz1_encode(&big).expect("128 KiB mixed buffer must compress");
        assert_eq!(elz1_decode(&enc_big).unwrap(), big);
    }

    #[test]
    fn rejects_corrupt_streams_and_decompression_bombs() {
        // Bad header / too short.
        assert!(elz1_decode(&[]).is_err());
        assert!(elz1_decode(b"ELZ1\x01\x02").is_err());
        assert!(elz1_decode(b"NOPE\x00\x00\x00\x00").is_err());

        // Truncated literal payload.
        let mut trunc_lit = Vec::new();
        trunc_lit.extend_from_slice(MAGIC_ELZ1);
        trunc_lit.extend_from_slice(&10u32.to_le_bytes());
        trunc_lit.push(0x50); // lit_len = 5, but only 2 bytes follow
        trunc_lit.extend_from_slice(&[1, 2]);
        assert!(elz1_decode(&trunc_lit).is_err());

        // Truncated match offset (only 1 byte left).
        let mut trunc_off = Vec::new();
        trunc_off.extend_from_slice(MAGIC_ELZ1);
        trunc_off.extend_from_slice(&10u32.to_le_bytes());
        trunc_off.push(0x40); // lit_len = 4, match_code = 0
        trunc_off.extend_from_slice(&[1, 2, 3, 4, 0x01]);
        assert!(elz1_decode(&trunc_off).is_err());

        // offset == 0.
        let mut zero_off = Vec::new();
        zero_off.extend_from_slice(MAGIC_ELZ1);
        zero_off.extend_from_slice(&10u32.to_le_bytes());
        zero_off.push(0x40);
        zero_off.extend_from_slice(&[1, 2, 3, 4, 0x00, 0x00]);
        assert!(elz1_decode(&zero_off).is_err());

        // offset > out.len().
        let mut oob_off = Vec::new();
        oob_off.extend_from_slice(MAGIC_ELZ1);
        oob_off.extend_from_slice(&10u32.to_le_bytes());
        oob_off.push(0x40);
        oob_off.extend_from_slice(&[1, 2, 3, 4, 0x05, 0x00]);
        assert!(elz1_decode(&oob_off).is_err());

        // Output length mismatch (claims 10 bytes, emits only 4).
        let mut mismatch = Vec::new();
        mismatch.extend_from_slice(MAGIC_ELZ1);
        mismatch.extend_from_slice(&10u32.to_le_bytes());
        mismatch.push(0x40);
        mismatch.extend_from_slice(&[1, 2, 3, 4]);
        assert!(elz1_decode(&mismatch).is_err());

        // Decompression bomb: claims 128 MiB (> MAX_ELZ1_DECODED_BYTES = 64 MiB).
        let mut bomb = Vec::new();
        bomb.extend_from_slice(MAGIC_ELZ1);
        bomb.extend_from_slice(&(128u32 * 1024 * 1024).to_le_bytes());
        bomb.push(0x10);
        bomb.push(0xAA);
        assert_eq!(elz1_decode(&bomb), Err("ELZ1 output exceeds safety cap"));

        // Corrupt ERW1/ELZ1 frames fail cleanly through decode_folded too.
        assert!(decode_folded(&bomb, false).is_err());
        assert!(decode_folded(b"ERW1corrupt-not-efd2-or-deflate", false).is_err());
        assert!(decode_folded(b"ELZ1corrupt-not-elz1-or-deflate", false).is_err());

        // parse_v2_ranges rejects bad header, overflow, and length mismatch.
        assert!(parse_v2_ranges(b"short").is_err());
        let mut bad_len = [0u8; PLAIN_HDR_LEN];
        bad_len[0..4].copy_from_slice(PLAIN_MAGIC_V2);
        bad_len[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(parse_v2_ranges(&bad_len).is_err());
        bad_len[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert!(parse_v2_ranges(&bad_len).is_err());
    }

    #[test]
    fn fold_unfold_roundtrips_efd2_erw1_elz1_deflate_and_stays_under_budget() {
        let mut w = World::small(1);
        w.rules.keeps = Some(5);
        w.advance(144 * DAY);

        let land = w.land.clone();
        let expected_now = w.now;
        let expected_people = w.people.len();
        let expected_events = w.book.events.len();

        let folded_default = w.fold();
        let plain = if let Some(raw) = folded_default.strip_prefix(MAGIC_RAW) {
            raw.to_vec()
        } else if folded_default.starts_with(MAGIC_ELZ1) {
            elz1_decode(&folded_default).expect("decode ELZ1")
        } else {
            inflate_legacy(&folded_default).expect("inflate legacy")
        };
        assert!(plain.starts_with(PLAIN_MAGIC_V2));

        let erw1 = wrap_raw(&plain);
        let elz1 = elz1_encode(&plain).expect("Day-144 EFD2 must compress with ELZ1");
        let l6 = miniz_oxide::deflate::compress_to_vec(&plain, 6);

        println!(
            "day-144 fold ({expected_people} living): ERW1={} ({} B/p), ELZ1={} ({} B/p), L6={} ({} B/p)",
            erw1.len(),
            erw1.len() / expected_people,
            elz1.len(),
            elz1.len() / expected_people,
            l6.len(),
            l6.len() / expected_people,
        );

        for (label, bytes) in [("ERW1", &erw1), ("ELZ1", &elz1), ("L6", &l6)] {
            let unfolded = World::unfold(land.clone(), bytes);
            assert_eq!(unfolded.now, expected_now, "{label} now mismatch");
            assert_eq!(
                unfolded.people.len(),
                expected_people,
                "{label} people mismatch"
            );
            assert_eq!(
                unfolded.book.events.len(),
                expected_events,
                "{label} events mismatch"
            );
        }

        // Day-144 default ELZ1 wire image must stay strictly under 1,000 B/person.
        assert!(
            elz1.len() < 1000 * expected_people,
            "ELZ1 day-144 exceeded 1,000 B/person: {} B/p",
            elz1.len() / expected_people
        );
    }

    #[test]
    fn decode_folded_falls_through_on_raw_deflate_magic_prefix() {
        // Verify a raw-deflate payload wrapped via LegacyFold/EFD2 unfolds even when
        // decoded via the fallback path directly.
        let mut w = World::small(3);
        w.rules.keeps = Some(5);
        w.advance(2 * DAY);
        let land = w.land.clone();
        let expected_now = w.now;
        let expected_people = w.people.len();

        let folded_default = w.fold();
        let plain = if let Some(raw) = folded_default.strip_prefix(MAGIC_RAW) {
            raw.to_vec()
        } else if folded_default.starts_with(MAGIC_ELZ1) {
            elz1_decode(&folded_default).unwrap()
        } else {
            inflate_legacy(&folded_default).unwrap()
        };

        // Compress as raw deflate (legacy wire format).
        let deflate = miniz_oxide::deflate::compress_to_vec(&plain, 6);
        let (parsed, _, _) = decode_folded(&deflate, true).expect("legacy deflate unfolds");
        assert!(matches!(parsed, ParsedPlain::V2 { .. }));
        let unfolded = World::unfold(land, &deflate);
        assert_eq!(unfolded.now, expected_now);
        assert_eq!(unfolded.people.len(), expected_people);
    }
}
