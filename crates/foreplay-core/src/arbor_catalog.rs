// SPDX-License-Identifier: MPL-2.0
//! Zero-Copy Embedded Botanical & Geological Catalog (`FPDN` v1, `MPL-2.0`, zero `unsafe`).
//!
//! Embeds all `2,237` MIT-licensed botanical, rock, and mineral presets, `402` phenology
//! calendars (Michigan, UK, Czechia), and `986` normalized search tags inside a single
//! `234,120 B` (`228.63 KiB`) `.rodata` POD binary (`assets/species_dna.bin`).
//!
//! Provides:
//! - [`SpeciesDnaTable::embedded`] for zero-allocation catalog access (`SpeciesDnaView`).
//! - [`SpeciesQuery`] & [`SpeciesDnaTable::search`] for microsecond bitset + substring queries.
//! - [`SpeciesDnaTable::evaluate_phenology`] & [`season_weather`] for 365-day seasonal curves.
//! - [`SpeciesDnaTable::match_species_by_traits`] as a clean-room keyword/trait matcher.

#![forbid(unsafe_code)]

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

// ============================================================================
// 1. Embedded FPDN v1 Binary Asset & Static Lookup Tables
// ============================================================================

#[repr(C, align(8))]
struct AlignedDna<const N: usize>([u8; N]);

const DNA_BYTES_LEN: usize = include_bytes!("../assets/species_dna.bin").len();
static EMBEDDED_DNA_BLOB: AlignedDna<DNA_BYTES_LEN> =
    AlignedDna(*include_bytes!("../assets/species_dna.bin"));
static EMBEDDED_TABLE: OnceLock<SpeciesDnaTable<'static>> = OnceLock::new();

/// Sorted `kind` vocabulary matching `FPDN` v1 byte index `SpeciesDna::kind`.
pub const SPECIES_KINDS: [&str; 30] = [
    "aquatic",
    "bamboo",
    "berry",
    "cactus",
    "carnivorous",
    "climber",
    "crop",
    "debris",
    "epiphyte",
    "fern",
    "flower",
    "fungus",
    "grass",
    "herb",
    "landscaping",
    "lichen",
    "liverwort",
    "marine",
    "marsh",
    "moss",
    "ornamental",
    "plantation",
    "reef",
    "rock",
    "scrub",
    "shore",
    "shrub",
    "succulent",
    "tree",
    "tropical",
];

/// Sorted `bark_type` vocabulary matching `FPDN` v1 byte index `SpeciesDna::bark_type`.
pub const BARK_TYPE_NAMES: [&str; 26] = [
    "block",
    "box",
    "cork",
    "diamond",
    "fibrous",
    "fine",
    "furrowed",
    "ironbark",
    "lace",
    "lenticel",
    "mottled",
    "none",
    "paper",
    "plate",
    "rainbow",
    "reticulate",
    "ribbon",
    "ringed",
    "satin",
    "scaly",
    "scribbly",
    "scroll",
    "shaggy",
    "smooth",
    "spotted",
    "stringybark",
];

/// Top-level catalog categories spanning all `2,237` presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpeciesCategory {
    Tree,
    Shrub,
    Wildflower,
    Grass,
    Crop,
    Fern,
    Nature,
    Scenery,
    Rock,
    Mineral,
}

impl SpeciesCategory {
    /// Canonical lowercase category identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tree => "tree",
            Self::Shrub => "shrub",
            Self::Wildflower => "wildflower",
            Self::Grass => "grass",
            Self::Crop => "crop",
            Self::Fern => "fern",
            Self::Nature => "nature",
            Self::Scenery => "scenery",
            Self::Rock => "rock",
            Self::Mineral => "mineral",
        }
    }

    /// All 10 categories in canonical display order.
    pub const ALL: [Self; 10] = [
        Self::Tree,
        Self::Shrub,
        Self::Wildflower,
        Self::Grass,
        Self::Crop,
        Self::Fern,
        Self::Nature,
        Self::Scenery,
        Self::Rock,
        Self::Mineral,
    ];
}

// ============================================================================
// 2. Unpacked POD Records (`SpeciesDna`, `PhenologyDna`)
// ============================================================================

/// Unpacked botanical or geological preset record decoded from a 40-byte `FPDN` entry.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeciesDna {
    pub seed: u32,
    pub id: u16,
    pub height_m: f32,
    pub radius_m: f32,
    pub leaf_size_m: f32,
    pub shape_id: u16,
    pub leaf_rgb: [u8; 3],
    pub tips_rgb: [u8; 3],
    pub bark_rgb: [u8; 3],
    pub kind: u8,
    pub bark_type: u8,
    pub branches: u8,
    pub forks: u8,
    pub start: f32,
    pub spread: f32,
    pub lift: f32,
    pub bend: f32,
    pub twist: f32,
    pub droop: f32,
    pub flare: f32,
    pub density: f32,
    pub ridges: f32,
    pub weathering: f32,
    pub lichen: f32,
    pub tip_radius_m: f32,
    pub flags: u8,
}

impl SpeciesDna {
    /// Returns `true` if this entry is flagged as a woody tree preset.
    #[must_use]
    pub const fn is_tree(&self) -> bool {
        (self.flags & 1) != 0
    }

    /// Returns `true` if this entry uses a flat cutout card shape.
    #[must_use]
    pub const fn is_card(&self) -> bool {
        (self.flags & 2) != 0
    }

    /// Returns the canonical `kind` name (`"tree"`, `"shrub"`, `"rock"`, ...).
    #[must_use]
    pub fn kind_name(&self) -> &'static str {
        SPECIES_KINDS
            .get(self.kind as usize)
            .copied()
            .unwrap_or("nature")
    }

    /// Returns the canonical `bark_type` name (`"furrowed"`, `"paper"`, `"none"`, ...).
    #[must_use]
    pub fn bark_type_name(&self) -> &'static str {
        BARK_TYPE_NAMES
            .get(self.bark_type as usize)
            .copied()
            .unwrap_or("none")
    }
}

/// Unpacked phenology calendar record decoded from a 28-byte `FPDN` entry (`402` species).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhenologyDna {
    pub species_id: u16,
    /// `[emerge, leafout_full, bud_start, bloom_start, bloom_peak, bloom_end,
    ///   seed_start, seed_persist_until, fall_colour_start, fall_colour_peak, senesce]`
    /// (`511` indicates unset/absent).
    pub days: [u16; 11],
    pub flower_rgb: [u8; 3],
    pub fall_rgb: [u8; 3],
    pub winter_rgb: [u8; 3],
    pub h14: f32,
    pub h30: f32,
    pub hbloom: f32,
}

// ============================================================================
// 3. Zero-Copy `SpeciesDnaTable` & `SpeciesDnaView`
// ============================================================================

/// Zero-copy reader over the packed `FPDN` v1 binary table (`2,237` presets + `402` calendars).
#[derive(Clone, Copy, Debug)]
pub struct SpeciesDnaTable<'a> {
    raw: &'a [u8],
    species_count: usize,
    pheno_count: usize,
    tag_count: usize,
    off_species: usize,
    off_pheno: usize,
    off_top64: usize,
    off_rare_off: usize,
    off_rare_tags: usize,
    off_common_off: usize,
    off_common_blob: usize,
    off_latin_off: usize,
    off_latin_blob: usize,
    off_tag_off: usize,
    off_tag_blob: usize,
    mineral_tag_id: Option<u16>,
}

/// Borrowed view over a single species/rock/mineral entry in [`SpeciesDnaTable`].
#[derive(Clone, Copy, Debug)]
pub struct SpeciesDnaView<'a> {
    pub index: u16,
    pub dna: SpeciesDna,
    pub common_name: &'a str,
    pub latin_name: &'a str,
    pub category: SpeciesCategory,
    pub kind_name: &'static str,
    pub bark_type_name: &'static str,
    table: &'a SpeciesDnaTable<'a>,
}

impl<'a> SpeciesDnaView<'a> {
    /// Collects all normalized tag strings attached to this entry.
    #[must_use]
    pub fn tags(&self) -> Vec<&'a str> {
        self.table.species_tags(self.index as usize)
    }

    /// Returns `true` if this entry carries `tag` (ASCII case-insensitive).
    #[must_use]
    pub fn has_tag(&self, tag: &str) -> bool {
        if let Some(tid) = self.table.find_tag_id_icase(tag) {
            self.table.species_has_tag_id(self.index as usize, tid)
        } else {
            false
        }
    }
}

/// Multi-facet filter query for [`SpeciesDnaTable::search`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpeciesQuery<'a> {
    pub category: Option<SpeciesCategory>,
    pub required_tags: &'a [&'a str],
    pub region: Option<&'a str>,
    pub habitat: Option<&'a str>,
    pub substring: Option<&'a str>,
    pub limit: Option<usize>,
}

impl SpeciesDnaTable<'static> {
    /// Returns the embedded `FPDN` v1 catalog (`2,237` presets + `402` phenology entries).
    #[must_use]
    pub fn embedded() -> &'static SpeciesDnaTable<'static> {
        EMBEDDED_TABLE.get_or_init(|| {
            Self::open(&EMBEDDED_DNA_BLOB.0, true)
                .expect("embedded species_dna.bin must be valid FPDN v1")
        })
    }
}

impl<'a> SpeciesDnaTable<'a> {

    /// Opens an `FPDN` v1 byte buffer with optional FNV-1a integrity verification.
    pub fn open(raw: &'a [u8], verify_checksum: bool) -> Result<Self, &'static str> {
        if raw.len() < 64 || &raw[0..4] != b"FPDN" {
            return Err("invalid FPDN magic");
        }
        let version = read_u32(raw, 4);
        if version != 1 {
            return Err("unsupported FPDN version");
        }
        if verify_checksum {
            let expected = read_u32(raw, 60);
            let mut fnv = 0x811c_9dc5u32;
            for &byte in &raw[64..] {
                fnv ^= u32::from(byte);
                fnv = fnv.wrapping_mul(0x0100_0193);
            }
            if fnv != expected {
                return Err("FPDN checksum mismatch");
            }
        }
        let species_count = usize::from(read_u16(raw, 8));
        let pheno_count = usize::from(read_u16(raw, 10));
        let tag_count = usize::from(read_u16(raw, 12));
        let mut tbl = Self {
            raw,
            species_count,
            pheno_count,
            tag_count,
            off_species: read_u32(raw, 16) as usize,
            off_pheno: read_u32(raw, 20) as usize,
            off_top64: read_u32(raw, 24) as usize,
            off_rare_off: read_u32(raw, 28) as usize,
            off_rare_tags: read_u32(raw, 32) as usize,
            off_common_off: read_u32(raw, 36) as usize,
            off_common_blob: read_u32(raw, 40) as usize,
            off_latin_off: read_u32(raw, 44) as usize,
            off_latin_blob: read_u32(raw, 48) as usize,
            off_tag_off: read_u32(raw, 52) as usize,
            off_tag_blob: read_u32(raw, 56) as usize,
            mineral_tag_id: None,
        };
        let check_span = |off: usize, count: usize, elem_size: usize| -> Result<(), &'static str> {
            let bytes = count
                .checked_mul(elem_size)
                .ok_or("FPDN span multiplication overflow")?;
            let end = off.checked_add(bytes).ok_or("FPDN offset overflow")?;
            if end > raw.len() {
                return Err("truncated FPDN table");
            }
            Ok(())
        };
        let check_offset_table =
            |off_arr: usize, entries: usize, blob_off: usize, elem_bytes: usize| -> Result<(), &'static str> {
                check_span(off_arr, entries + 1, 2)?;
                let mut prev = 0usize;
                for i in 0..entries {
                    let s = usize::from(read_u16(raw, off_arr + i * 2));
                    let e = usize::from(read_u16(raw, off_arr + i * 2 + 2));
                    if s < prev || e < s {
                        return Err("corrupted non-monotonic FPDN offset");
                    }
                    let blob_bytes = e
                        .checked_mul(elem_bytes)
                        .and_then(|n| blob_off.checked_add(n))
                        .ok_or("FPDN blob offset overflow")?;
                    if blob_bytes > raw.len() {
                        return Err("truncated FPDN blob");
                    }
                    prev = s;
                }
                Ok(())
            };

        check_span(tbl.off_species, species_count, 40)?;
        check_span(tbl.off_pheno, pheno_count, 28)?;
        check_span(tbl.off_top64, species_count, 8)?;
        check_offset_table(tbl.off_rare_off, species_count, tbl.off_rare_tags, 2)?;
        check_offset_table(tbl.off_common_off, species_count, tbl.off_common_blob, 1)?;
        check_offset_table(tbl.off_latin_off, species_count, tbl.off_latin_blob, 1)?;
        check_offset_table(tbl.off_tag_off, tag_count, tbl.off_tag_blob, 1)?;

        tbl.mineral_tag_id = tbl.find_tag_id("mineral").map(|t| t as u16);
        Ok(tbl)
    }

    /// Total species/rock/mineral entries (`2,237` in embedded catalog).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.species_count
    }

    /// Returns `true` if the table has zero entries.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.species_count == 0
    }

    /// Total phenology calendar records (`402` in embedded catalog).
    #[must_use]
    pub const fn phenology_count(&self) -> usize {
        self.pheno_count
    }

    /// Total interned tag strings (`986` in embedded catalog).
    #[must_use]
    pub const fn tag_count(&self) -> usize {
        self.tag_count
    }

    /// Decodes the raw [`SpeciesDna`] struct at `index` (`0..self.len()`).
    #[must_use]
    pub fn get_dna(&self, index: usize) -> Option<SpeciesDna> {
        if index >= self.species_count {
            return None;
        }
        let o = self.off_species + index * 40;
        let b = self.raw;
        let flags = b[o + 39];
        let h_raw = f32::from(read_u16(b, o + 6));
        let height_m = if (flags & 4) != 0 {
            h_raw * 0.01
        } else {
            h_raw * 0.001
        };
        Some(SpeciesDna {
            seed: read_u32(b, o),
            id: read_u16(b, o + 4),
            height_m,
            radius_m: f32::from(read_u16(b, o + 8)) * 0.0001,
            leaf_size_m: f32::from(read_u16(b, o + 10)) * 0.0001,
            shape_id: read_u16(b, o + 12),
            leaf_rgb: [b[o + 14], b[o + 15], b[o + 16]],
            tips_rgb: [b[o + 17], b[o + 18], b[o + 19]],
            bark_rgb: [b[o + 20], b[o + 21], b[o + 22]],
            kind: b[o + 23],
            bark_type: b[o + 24],
            branches: b[o + 25],
            forks: b[o + 26],
            start: f32::from(b[o + 27]) / 255.0,
            spread: f32::from(b[o + 28]) / 255.0,
            lift: f32::from(b[o + 29]) / 255.0,
            bend: f32::from(b[o + 30]) / 255.0,
            twist: f32::from(b[o + 31]) / 255.0,
            droop: f32::from(b[o + 32]) / 255.0,
            flare: f32::from(b[o + 33]) / 255.0,
            density: f32::from(b[o + 34]) * 0.01,
            ridges: f32::from(b[o + 35]) * 0.01,
            weathering: f32::from(b[o + 36]) / 255.0,
            lichen: f32::from(b[o + 37]) / 255.0,
            tip_radius_m: f32::from(b[o + 38]) * 0.001,
            flags,
        })
    }

    /// Returns a zero-copy [`SpeciesDnaView`] for table index `index`.
    #[must_use]
    pub fn view(&'a self, index: usize) -> Option<SpeciesDnaView<'a>> {
        let dna = self.get_dna(index)?;
        Some(SpeciesDnaView {
            index: index as u16,
            dna,
            common_name: self.common_name(index)?,
            latin_name: self.latin_name(index)?,
            category: self.category_of(index, dna.kind),
            kind_name: dna.kind_name(),
            bark_type_name: dna.bark_type_name(),
            table: self,
        })
    }

    /// Looks up a species by its stable catalog `model_id` (`SpeciesDna::id`).
    #[must_use]
    pub fn view_by_model_id(&'a self, model_id: u16) -> Option<SpeciesDnaView<'a>> {
        // Fast check when id == index, then linear scan fallback.
        if let Some(dna) = self.get_dna(usize::from(model_id))
            && dna.id == model_id
        {
            return self.view(usize::from(model_id));
        }
        for i in 0..self.species_count {
            let o = self.off_species + i * 40;
            if read_u16(self.raw, o + 4) == model_id {
                return self.view(i);
            }
        }
        None
    }

    /// Returns the common name for table index `index`.
    #[must_use]
    pub fn common_name(&self, index: usize) -> Option<&'a str> {
        if index >= self.species_count {
            return None;
        }
        let s = usize::from(read_u16(self.raw, self.off_common_off + index * 2));
        let e = usize::from(read_u16(self.raw, self.off_common_off + index * 2 + 2));
        std::str::from_utf8(self.raw.get(self.off_common_blob + s..self.off_common_blob + e)?).ok()
    }

    /// Returns the botanical/scientific name for table index `index`.
    #[must_use]
    pub fn latin_name(&self, index: usize) -> Option<&'a str> {
        if index >= self.species_count {
            return None;
        }
        let s = usize::from(read_u16(self.raw, self.off_latin_off + index * 2));
        let e = usize::from(read_u16(self.raw, self.off_latin_off + index * 2 + 2));
        std::str::from_utf8(self.raw.get(self.off_latin_blob + s..self.off_latin_blob + e)?).ok()
    }

    /// Returns the tag string for tag index `tid`.
    #[must_use]
    pub fn tag_str(&self, tid: usize) -> Option<&'a str> {
        if tid >= self.tag_count {
            return None;
        }
        let s = usize::from(read_u16(self.raw, self.off_tag_off + tid * 2));
        let e = usize::from(read_u16(self.raw, self.off_tag_off + tid * 2 + 2));
        std::str::from_utf8(self.raw.get(self.off_tag_blob + s..self.off_tag_blob + e)?).ok()
    }

    /// Resolves exact tag index.
    #[must_use]
    pub fn find_tag_id(&self, tag: &str) -> Option<usize> {
        (0..self.tag_count).find(|&tid| self.tag_str(tid) == Some(tag))
    }

    /// Resolves case-insensitive tag index.
    #[must_use]
    pub fn find_tag_id_icase(&self, tag: &str) -> Option<usize> {
        (0..self.tag_count).find(|&tid| {
            self.tag_str(tid)
                .is_some_and(|s| s.eq_ignore_ascii_case(tag))
        })
    }

    /// Determines the [`SpeciesCategory`] for entry `index`.
    #[must_use]
    pub fn category_of(&self, index: usize, kind: u8) -> SpeciesCategory {
        match SPECIES_KINDS.get(kind as usize).copied().unwrap_or("") {
            "tree" => SpeciesCategory::Tree,
            "shrub" => SpeciesCategory::Shrub,
            "flower" => SpeciesCategory::Wildflower,
            "grass" => SpeciesCategory::Grass,
            "crop" => SpeciesCategory::Crop,
            "fern" => SpeciesCategory::Fern,
            "fungus" | "debris" | "landscaping" | "lichen" | "shore" | "reef" => {
                SpeciesCategory::Scenery
            }
            "rock" => {
                if let Some(mid) = self.mineral_tag_id
                    && self.species_has_tag_id(index, usize::from(mid))
                {
                    SpeciesCategory::Mineral
                } else {
                    SpeciesCategory::Rock
                }
            }
            _ => SpeciesCategory::Nature,
        }
    }

    #[inline]
    fn species_has_tag_id(&self, index: usize, tid: usize) -> bool {
        if index >= self.species_count || tid >= self.tag_count {
            return false;
        }
        if tid < 64 {
            let mask = read_u64(self.raw, self.off_top64 + index * 8);
            return (mask & (1u64 << tid)) != 0;
        }
        let rs = usize::from(read_u16(self.raw, self.off_rare_off + index * 2));
        let re = usize::from(read_u16(self.raw, self.off_rare_off + index * 2 + 2));
        let target = tid as u16;
        (rs..re).any(|rj| read_u16(self.raw, self.off_rare_tags + rj * 2) == target)
    }

    /// Collects all normalized tag strings for entry `index`.
    #[must_use]
    pub fn species_tags(&self, index: usize) -> Vec<&'a str> {
        let mut out = Vec::new();
        if index >= self.species_count {
            return out;
        }
        let mask = read_u64(self.raw, self.off_top64 + index * 8);
        for bit in 0..64usize {
            if (mask & (1u64 << bit)) != 0
                && let Some(t) = self.tag_str(bit)
            {
                out.push(t);
            }
        }
        let rs = usize::from(read_u16(self.raw, self.off_rare_off + index * 2));
        let re = usize::from(read_u16(self.raw, self.off_rare_off + index * 2 + 2));
        for rj in rs..re {
            let tid = usize::from(read_u16(self.raw, self.off_rare_tags + rj * 2));
            if let Some(t) = self.tag_str(tid) {
                out.push(t);
            }
        }
        out
    }

    /// Searches the catalog by category, tags, region, habitat, and name substring.
    #[must_use]
    pub fn search(&self, query: &SpeciesQuery<'_>) -> Vec<u16> {
        let mut out = Vec::new();
        self.search_into(query, &mut out);
        out
    }

    /// Allocation-reusing search returning matched indices in `out`.
    pub fn search_into(&self, query: &SpeciesQuery<'_>, out: &mut Vec<u16>) -> usize {
        out.clear();
        let mut req_mask = 0u64;
        let mut rare_req = [0u16; 16];
        let mut rare_n = 0usize;

        let mut push_tag = |tag: &str| -> bool {
            let Some(tid) = self.find_tag_id_icase(tag.trim()) else {
                return false;
            };
            if tid < 64 {
                req_mask |= 1u64 << tid;
            } else if rare_n < rare_req.len() {
                rare_req[rare_n] = tid as u16;
                rare_n += 1;
            }
            true
        };

        for &t in query.required_tags {
            if !t.is_empty() && !push_tag(t) {
                return 0;
            }
        }
        if let Some(reg) = query.region
            && !reg.is_empty()
            && !push_tag(reg)
        {
            return 0;
        }
        if let Some(hab) = query.habitat
            && !hab.is_empty()
            && !push_tag(hab)
        {
            return 0;
        }

        let sub_bytes = query
            .substring
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::as_bytes);
        let limit = query.limit.unwrap_or(usize::MAX);

        for i in 0..self.species_count {
            let mask = read_u64(self.raw, self.off_top64 + i * 8);
            if (mask & req_mask) != req_mask {
                continue;
            }
            if let Some(cat) = query.category {
                let kind = self.raw[self.off_species + i * 40 + 23];
                if self.category_of(i, kind) != cat {
                    continue;
                }
            }
            if rare_n > 0 {
                let rs = usize::from(read_u16(self.raw, self.off_rare_off + i * 2));
                let re = usize::from(read_u16(self.raw, self.off_rare_off + i * 2 + 2));
                let mut ok = true;
                for &rt in &rare_req[..rare_n] {
                    if !(rs..re).any(|rj| read_u16(self.raw, self.off_rare_tags + rj * 2) == rt) {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
            }
            if let Some(needle) = sub_bytes {
                let cn = self.common_name(i).unwrap_or("").as_bytes();
                let ln = self.latin_name(i).unwrap_or("").as_bytes();
                if !contains_ascii_icase(cn, needle) && !contains_ascii_icase(ln, needle) {
                    continue;
                }
            }
            out.push(i as u16);
            if out.len() >= limit {
                break;
            }
        }
        out.len()
    }

    /// Binary-searches the embedded `402`-entry phenology table by `model_id`.
    #[must_use]
    pub fn get_phenology_by_id(&self, model_id: u16) -> Option<PhenologyDna> {
        let mut lo = 0usize;
        let mut hi = self.pheno_count;
        while lo < hi {
            let mid = (lo + hi) >> 1;
            let o = self.off_pheno + mid * 28;
            let id = read_u16(self.raw, o);
            if id == model_id {
                let mut bits = 0u128;
                for k in 0..14 {
                    bits |= u128::from(self.raw[o + 2 + k]) << (k * 8);
                }
                let mut days = [0u16; 11];
                for (d, slot) in days.iter_mut().enumerate() {
                    *slot = ((bits >> (d * 9)) & 0x1ff) as u16;
                }
                return Some(PhenologyDna {
                    species_id: id,
                    days,
                    flower_rgb: [self.raw[o + 16], self.raw[o + 17], self.raw[o + 18]],
                    fall_rgb: [self.raw[o + 19], self.raw[o + 20], self.raw[o + 21]],
                    winter_rgb: [self.raw[o + 22], self.raw[o + 23], self.raw[o + 24]],
                    h14: f32::from(self.raw[o + 25]) / 255.0,
                    h30: f32::from(self.raw[o + 26]) / 255.0,
                    hbloom: f32::from(self.raw[o + 27]) / 255.0,
                });
            } else if id < model_id {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        None
    }

    // ========================================================================
    // 4. Phenology Evaluation (`evaluate_phenology`)
    // ========================================================================

    /// Evaluates the annual phenology state for `model_id` on `day_of_year_1_to_365`.
    #[must_use]
    pub fn evaluate_phenology(
        &self,
        model_id: u16,
        day_of_year_1_to_365: u16,
        seed: u64,
    ) -> Option<PhenologyEval> {
        let ph = self.get_phenology_by_id(model_id)?;
        let base_leaf = self
            .view_by_model_id(model_id)
            .map_or([76, 128, 48], |v| v.dna.leaf_rgb);
        Some(eval_phenology_record(
            &ph,
            base_leaf,
            day_of_year_1_to_365,
            seed,
        ))
    }

    /// Evaluates phenology for any species index (`0..self.len()`), using its explicit
    /// `402`-species calendar when present or a botanical evergreen/deciduous fallback.
    #[must_use]
    pub fn evaluate_phenology_or_default(
        &self,
        index: usize,
        day_of_year_1_to_365: u16,
        seed: u64,
    ) -> PhenologyEval {
        let Some(view) = self.view(index) else {
            return eval_phenology_record(
                &default_phenology_record(0, false, [76, 128, 48]),
                [76, 128, 48],
                day_of_year_1_to_365,
                seed,
            );
        };
        if let Some(ph) = self.get_phenology_by_id(view.dna.id) {
            return eval_phenology_record(&ph, view.dna.leaf_rgb, day_of_year_1_to_365, seed);
        }
        let evergreen = view.has_tag("evergreen")
            || view.has_tag("conifer")
            || matches!(
                view.category,
                SpeciesCategory::Rock | SpeciesCategory::Mineral
            );
        let fallback = default_phenology_record(view.dna.id, evergreen, view.dna.tips_rgb);
        eval_phenology_record(&fallback, view.dna.leaf_rgb, day_of_year_1_to_365, seed)
    }

    // ========================================================================
    // 5. Clean-Room Keyword / Trait Matcher (`match_species_by_traits`)
    // ========================================================================

    /// Clean-room rule/keyword fallback matching descriptive text (`"tall weeping willow wetland"`)
    /// against categories, tags, bark types, colors, and common/latin names without `english.bin`.
    /// Returns `(species_index, score)` sorted descending by score.
    #[must_use]
    pub fn match_species_by_traits(&self, text: &str) -> Vec<(u16, f32)> {
        let tokens: Vec<String> = text
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
            .filter(|t| t.len() >= 2)
            .map(str::to_ascii_lowercase)
            .collect();
        if tokens.is_empty() {
            return Vec::new();
        }

        // Resolve tokens that match known tags or categories
        let mut tag_hits: Vec<(usize, bool)> = Vec::new();
        let mut category_hint: Option<SpeciesCategory> = None;
        let mut color_hint: Option<[u8; 3]> = None;
        let mut tall_hint: Option<bool> = None;

        for tok in &tokens {
            if category_hint.is_none() {
                category_hint = match tok.as_str() {
                    "tree" | "trees" => Some(SpeciesCategory::Tree),
                    "shrub" | "shrubs" | "bush" => Some(SpeciesCategory::Shrub),
                    "flower" | "flowers" | "wildflower" | "bloom" => {
                        Some(SpeciesCategory::Wildflower)
                    }
                    "grass" | "grasses" | "meadow" | "sedge" => Some(SpeciesCategory::Grass),
                    "crop" | "crops" | "wheat" | "corn" | "grain" => Some(SpeciesCategory::Crop),
                    "fern" | "ferns" | "frond" => Some(SpeciesCategory::Fern),
                    "rock" | "rocks" | "boulder" | "stone" => Some(SpeciesCategory::Rock),
                    "mineral" | "crystal" | "gem" | "geode" | "ore" => {
                        Some(SpeciesCategory::Mineral)
                    }
                    _ => None,
                };
            }
            if color_hint.is_none() {
                color_hint = match tok.as_str() {
                    "red" | "crimson" | "scarlet" | "ruby" => Some([185, 52, 46]),
                    "pink" | "blossom" | "cherry" => Some([225, 138, 168]),
                    "gold" | "golden" | "yellow" | "autumn" => Some([212, 168, 52]),
                    "orange" | "amber" | "rust" => Some([205, 110, 42]),
                    "white" | "birch" | "silver" | "pale" => Some([216, 218, 212]),
                    "purple" | "violet" | "lavender" => Some([138, 86, 178]),
                    "blue" | "spruce" | "azure" => Some([68, 115, 168]),
                    "dark" | "black" | "ebony" => Some([42, 38, 36]),
                    _ => None,
                };
            }
            if tok == "tall" || tok == "giant" || tok == "towering" {
                tall_hint = Some(true);
            } else if tok == "dwarf" || tok == "short" || tok == "compact" || tok == "small" {
                tall_hint = Some(false);
            }
            if let Some(tid) = self.find_tag_id_icase(tok) {
                tag_hits.push((tid, false));
            } else {
                // Synonym bridge for common English descriptors
                let mapped = match tok.as_str() {
                    "pine" | "fir" | "spruce" | "cedar" => Some("conifer"),
                    "weeping" | "drooping" => Some("weeping"),
                    "swamp" | "marsh" | "bog" | "river" => Some("wetland"),
                    "arid" | "dry" | "xeriscape" => Some("desert"),
                    "mountain" | "highland" => Some("alpine"),
                    "coast" | "beach" | "sea" => Some("coastal"),
                    _ => None,
                };
                if let Some(m) = mapped
                    && let Some(tid) = self.find_tag_id_icase(m)
                {
                    tag_hits.push((tid, true));
                }
            }
        }

        let mut scored: Vec<(u16, f32)> = Vec::new();
        for i in 0..self.species_count {
            let Some(dna) = self.get_dna(i) else {
                continue;
            };
            let cn = self.common_name(i).unwrap_or("");
            let ln = self.latin_name(i).unwrap_or("");
            let cat = self.category_of(i, dna.kind);

            let mut score = 0.0f32;
            if let Some(ch) = category_hint
                && cat == ch
            {
                score += 2.0;
            }
            for tok in &tokens {
                if contains_ascii_icase(cn.as_bytes(), tok.as_bytes()) {
                    score += 4.0;
                }
                if contains_ascii_icase(ln.as_bytes(), tok.as_bytes()) {
                    score += 2.5;
                }
                if dna.bark_type_name().eq_ignore_ascii_case(tok) {
                    score += 2.2;
                }
            }
            for &(tid, is_syn) in &tag_hits {
                if self.species_has_tag_id(i, tid) {
                    score += if is_syn { 1.4 } else { 2.4 };
                }
            }
            if let Some(target_rgb) = color_hint {
                let d_leaf = rgb_dist_norm(dna.leaf_rgb, target_rgb);
                let d_bark = rgb_dist_norm(dna.bark_rgb, target_rgb);
                let d_tips = rgb_dist_norm(dna.tips_rgb, target_rgb);
                let best_d = d_leaf.min(d_bark).min(d_tips);
                score += (1.0 - best_d).max(0.0) * 1.8;
            }
            if let Some(is_tall) = tall_hint {
                if is_tall && dna.height_m >= 15.0 {
                    score += 1.0;
                } else if !is_tall && dna.height_m <= 3.0 {
                    score += 1.0;
                }
            }

            if score > 0.5 {
                scored.push((i as u16, score));
            }
        }

        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        scored.truncate(24);
        scored
    }
}

// ============================================================================
// 6. Phenology Stages, Weather & Seasonal Evaluation Math
// ============================================================================

/// Phenological lifecycle stage returned by [`SpeciesDnaTable::evaluate_phenology`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PhenologyStage {
    Dormant,
    Bud,
    Emerge,
    Vegetative,
    Bloom,
    Fading,
    Seed,
    Fall,
    Winter,
}

/// Annual environmental weather curves (`snow`, `frost`, `litter` in `0.0..=1.0`) by day-of-year.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SeasonWeather {
    pub snow: f32,
    pub frost: f32,
    pub litter: f32,
}

/// Seasonal palette tints evaluated from [`PhenologyDna`] and day-of-year.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeasonalTints {
    pub foliage_rgb: [u8; 3],
    pub flower_rgb: [u8; 3],
    pub fruit_rgb: [u8; 3],
    pub fall_rgb: [u8; 3],
    pub winter_rgb: [u8; 3],
}

/// Complete seasonal phenology evaluation for a species on a given day (`1..=365`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhenologyEval {
    pub model_id: u16,
    pub day_of_year: u16,
    pub stage: PhenologyStage,
    pub height_frac: f32,
    pub leaf_frac: f32,
    pub flower_open: f32,
    pub seed_frac: f32,
    pub weather: SeasonWeather,
    pub seasonal_tints: SeasonalTints,
}

/// Evaluates temperate northern-hemisphere seasonal weather curves for `day_of_year_1_to_365`.
#[must_use]
pub fn season_weather(day_of_year_1_to_365: u16) -> SeasonWeather {
    let day = f32::from(day_of_year_1_to_365.clamp(1, 365));
    // Cold trough centered around day 20 (mid-January), warm peak around day 202 (mid-July)
    let winter_wave = ((day - 20.0) / 365.0 * std::f32::consts::TAU).cos();
    let snow = ((winter_wave - 0.35) / 0.65).clamp(0.0, 1.0).powf(1.4);
    let frost = ((winter_wave - 0.15) / 0.85).clamp(0.0, 1.0);
    // Autumn leaf litter peaks late October (~day 300) and decays through winter
    let litter_dist = ((day - 300.0).abs()).min(365.0 - (day - 300.0).abs());
    let litter = (1.0 - (litter_dist / 55.0)).clamp(0.0, 1.0).powf(1.3);
    SeasonWeather {
        snow,
        frost,
        litter,
    }
}

fn default_phenology_record(model_id: u16, evergreen: bool, tips_rgb: [u8; 3]) -> PhenologyDna {
    if evergreen {
        PhenologyDna {
            species_id: model_id,
            days: [1, 1, 110, 130, 145, 165, 220, 355, 511, 511, 511],
            flower_rgb: tips_rgb,
            fall_rgb: tips_rgb,
            winter_rgb: tips_rgb,
            h14: 1.0,
            h30: 1.0,
            hbloom: 1.0,
        }
    } else {
        PhenologyDna {
            species_id: model_id,
            days: [85, 120, 105, 125, 140, 158, 220, 305, 268, 295, 322],
            flower_rgb: tips_rgb,
            fall_rgb: [204, 122, 38],
            winter_rgb: [96, 82, 68],
            h14: 0.42,
            h30: 0.78,
            hbloom: 0.94,
        }
    }
}

fn eval_phenology_record(
    ph: &PhenologyDna,
    base_leaf_rgb: [u8; 3],
    day_of_year_1_to_365: u16,
    seed: u64,
) -> PhenologyEval {
    let day_clamped = day_of_year_1_to_365.clamp(1, 365);
    let weather = season_weather(day_clamped);

    // Seed-deterministic +/- 6 day microclimate jitter
    let h = mix64(seed ^ u64::from(ph.species_id).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let jitter = ((h % 13) as i32) - 6;
    let shift = |raw_day: u16, fallback: i32| -> i32 {
        if raw_day >= 511 {
            fallback
        } else {
            (i32::from(raw_day) + jitter).clamp(1, 365)
        }
    };

    let d = f32::from(day_clamped);
    let emerge = shift(ph.days[0], 85) as f32;
    let leaf_full = shift(ph.days[1], emerge as i32 + 30) as f32;
    let bud_start = shift(ph.days[2], emerge as i32 + 18) as f32;
    let bloom_start = shift(ph.days[3], bud_start as i32 + 12) as f32;
    let bloom_peak = shift(ph.days[4], bloom_start as i32 + 10) as f32;
    let bloom_end = shift(ph.days[5], bloom_peak as i32 + 14) as f32;
    let seed_start = shift(ph.days[6], bloom_end as i32 + 28) as f32;
    let seed_end_raw = ph.days[7];
    let has_fall = ph.days[8] < 511;
    let fall_start = shift(ph.days[8], 275) as f32;
    let fall_peak = shift(ph.days[9], 295) as f32;
    let has_senesce = ph.days[10] < 511;
    let senesce = shift(ph.days[10], 325) as f32;

    // Height progression (3-segment piecewise curve)
    let height_frac = if !has_senesce && ph.h14 >= 0.99 {
        1.0
    } else if d < emerge {
        0.04
    } else if d < emerge + 14.0 {
        lerp_f32(
            0.04,
            ph.h14.max(0.1),
            (d - emerge) / 14.0,
        )
    } else if d < emerge + 30.0 {
        lerp_f32(ph.h14.max(0.1), ph.h30.max(0.25), (d - (emerge + 14.0)) / 16.0)
    } else if d < bloom_start {
        lerp_f32(
            ph.h30.max(0.25),
            ph.hbloom.max(0.45),
            ((d - (emerge + 30.0)) / (bloom_start - (emerge + 30.0)).max(1.0)).clamp(0.0, 1.0),
        )
    } else {
        lerp_f32(
            ph.hbloom.max(0.45),
            1.0,
            ((d - bloom_start) / 20.0).clamp(0.0, 1.0),
        )
    };

    // Leaf flush & autumn drop^3
    let spring_flush = if !has_senesce && emerge <= 2.0 {
        1.0
    } else if d < emerge {
        0.0
    } else {
        ((d - emerge) / (leaf_full - emerge).max(4.0)).clamp(0.0, 1.0)
    };
    let autumn_drop = if !has_senesce {
        1.0
    } else if d <= fall_peak {
        1.0
    } else if d >= senesce {
        0.0
    } else {
        let rem = ((senesce - d) / (senesce - fall_peak).max(4.0)).clamp(0.0, 1.0);
        rem * rem * rem
    };
    let leaf_frac = (spring_flush * autumn_drop).clamp(0.0, 1.0);

    // Flower tent curve
    let flower_open = if ph.days[3] >= 511 || d < bloom_start || d > bloom_end {
        0.0
    } else if d <= bloom_peak {
        ((d - bloom_start) / (bloom_peak - bloom_start).max(1.0)).clamp(0.0, 1.0)
    } else {
        ((bloom_end - d) / (bloom_end - bloom_peak).max(1.0)).clamp(0.0, 1.0)
    };

    // Seed / fruit persistence (supports year-wrap for winter berries)
    let seed_frac = if ph.days[6] >= 511 || seed_end_raw >= 511 {
        0.0
    } else {
        let seed_end = (i32::from(seed_end_raw) + jitter).clamp(1, 365) as f32;
        if seed_end >= seed_start {
            if d >= seed_start && d <= seed_end {
                ((d - seed_start) / 14.0).clamp(0.0, 1.0)
                    * ((seed_end - d) / 10.0).clamp(0.25, 1.0)
            } else {
                0.0
            }
        } else if d >= seed_start {
            ((d - seed_start) / 14.0).clamp(0.0, 1.0)
        } else if d <= seed_end {
            ((seed_end - d) / 10.0).clamp(0.25, 1.0)
        } else {
            0.0
        }
    };

    // Fall & winter color blending
    let fall_blend = if !has_fall || d < fall_start {
        0.0
    } else {
        ((d - fall_start) / (fall_peak - fall_start).max(4.0)).clamp(0.0, 1.0)
    };
    let winter_blend = if !has_senesce {
        0.0
    } else if d >= senesce {
        1.0
    } else if d < emerge {
        1.0 - (d / emerge.max(1.0)).clamp(0.0, 1.0) * 0.15
    } else {
        0.0
    };

    let foliage_rgb = lerp_rgb(
        lerp_rgb(base_leaf_rgb, ph.fall_rgb, fall_blend),
        ph.winter_rgb,
        winter_blend * 0.85,
    );
    let fruit_rgb = lerp_rgb(ph.flower_rgb, ph.fall_rgb, 0.35);

    // Stage classification
    let stage = if has_senesce && (d >= senesce || d < emerge - 14.0) {
        if weather.snow > 0.25 || d >= senesce + 15.0 || d < 45.0 {
            PhenologyStage::Winter
        } else {
            PhenologyStage::Dormant
        }
    } else if has_senesce && d < emerge {
        if d >= emerge - 14.0 {
            PhenologyStage::Bud
        } else {
            PhenologyStage::Dormant
        }
    } else if d < leaf_full && has_senesce {
        if flower_open > 0.25 {
            PhenologyStage::Bloom
        } else {
            PhenologyStage::Emerge
        }
    } else if flower_open > 0.35 {
        PhenologyStage::Bloom
    } else if ph.days[5] < 511 && d > bloom_end && d <= bloom_end + 10.0 {
        PhenologyStage::Fading
    } else if has_fall && d >= fall_start {
        PhenologyStage::Fall
    } else if seed_frac > 0.25 {
        PhenologyStage::Seed
    } else if ph.days[2] < 511 && d >= bud_start && d < bloom_start {
        PhenologyStage::Bud
    } else {
        PhenologyStage::Vegetative
    };

    PhenologyEval {
        model_id: ph.species_id,
        day_of_year: day_clamped,
        stage,
        height_frac,
        leaf_frac,
        flower_open,
        seed_frac,
        weather,
        seasonal_tints: SeasonalTints {
            foliage_rgb,
            flower_rgb: ph.flower_rgb,
            fruit_rgb,
            fall_rgb: ph.fall_rgb,
            winter_rgb: ph.winter_rgb,
        },
    }
}

// ============================================================================
// 7. Byte & Math Helpers
// ============================================================================

#[inline]
fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn read_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

#[inline]
fn contains_ascii_icase(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > haystack.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    a + (b - a) * u
}

#[inline]
fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let u = t.clamp(0.0, 1.0);
    [
        (f32::from(a[0]) + (f32::from(b[0]) - f32::from(a[0])) * u).round() as u8,
        (f32::from(a[1]) + (f32::from(b[1]) - f32::from(a[1])) * u).round() as u8,
        (f32::from(a[2]) + (f32::from(b[2]) - f32::from(a[2])) * u).round() as u8,
    ]
}

#[inline]
fn rgb_dist_norm(a: [u8; 3], b: [u8; 3]) -> f32 {
    let dr = f32::from(a[0]) - f32::from(b[0]);
    let dg = f32::from(a[1]) - f32::from(b[1]);
    let db = f32::from(a[2]) - f32::from(b[2]);
    ((dr * dr + dg * dg + db * db).sqrt() / 441.673).clamp(0.0, 1.0)
}

#[inline]
const fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

// ============================================================================
// 8. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_fpdn_catalog_loads_all_2237_species_and_402_phenology() {
        let tbl = SpeciesDnaTable::embedded();
        assert_eq!(tbl.len(), 2237);
        assert_eq!(tbl.phenology_count(), 402);
        assert_eq!(tbl.tag_count(), 986);

        let mut cat_counts = [0usize; 10];
        for i in 0..tbl.len() {
            let v = tbl.view(i).expect("valid species view");
            assert!(!v.common_name.is_empty());
            assert!(!v.latin_name.is_empty());
            assert!(v.dna.height_m > 0.0);
            let idx = SpeciesCategory::ALL
                .iter()
                .position(|&c| c == v.category)
                .unwrap();
            cat_counts[idx] += 1;
        }
        assert_eq!(cat_counts[0], 958, "Tree count");
        assert_eq!(cat_counts[1], 229, "Shrub count");
        assert_eq!(cat_counts[2], 376, "Wildflower count");
        assert_eq!(cat_counts[3], 134, "Grass count");
        assert_eq!(cat_counts[4], 42, "Crop count");
        assert_eq!(cat_counts[5], 19, "Fern count");
        assert_eq!(cat_counts[6], 300, "Nature count");
        assert_eq!(cat_counts[7], 54, "Scenery count");
        assert_eq!(cat_counts[8], 25, "Rock count");
        assert_eq!(cat_counts[9], 100, "Mineral count");
    }

    #[test]
    fn query_search_and_trait_matcher_work_accurately() {
        let tbl = SpeciesDnaTable::embedded();
        let oaks = tbl.search(&SpeciesQuery {
            category: Some(SpeciesCategory::Tree),
            required_tags: &["broadleaf"],
            region: Some("europe"),
            habitat: None,
            substring: Some("oak"),
            limit: None,
        });
        assert!(!oaks.is_empty());
        for &idx in &oaks {
            let v = tbl.view(usize::from(idx)).unwrap();
            assert_eq!(v.category, SpeciesCategory::Tree);
            assert!(v.common_name.to_ascii_lowercase().contains("oak") || v.latin_name.to_ascii_lowercase().contains("oak"));
            assert!(v.has_tag("europe"));
        }

        let minerals = tbl.search(&SpeciesQuery {
            category: Some(SpeciesCategory::Mineral),
            substring: Some("quartz"),
            ..Default::default()
        });
        assert!(!minerals.is_empty());

        let matched = tbl.match_species_by_traits("tall weeping willow wetland");
        assert!(!matched.is_empty());
        let top_view = tbl.view(usize::from(matched[0].0)).unwrap();
        assert!(
            top_view.common_name.to_ascii_lowercase().contains("willow")
                || top_view.has_tag("weeping")
        );
    }

    #[test]
    fn phenology_evaluates_seasons_and_weather_across_year() {
        let tbl = SpeciesDnaTable::embedded();
        let winter = tbl.evaluate_phenology(1455, 15, 42).expect("phenology 1455");
        let spring = tbl.evaluate_phenology(1455, 135, 42).expect("phenology 1455");
        let summer = tbl.evaluate_phenology(1455, 200, 42).expect("phenology 1455");
        let autumn = tbl.evaluate_phenology(1455, 295, 42).expect("phenology 1455");

        assert!(winter.weather.snow > summer.weather.snow);
        assert!(autumn.weather.litter > summer.weather.litter);
        assert!(summer.leaf_frac >= winter.leaf_frac);
        assert!(spring.height_frac <= summer.height_frac + 1e-4);
        assert!(matches!(
            winter.stage,
            PhenologyStage::Winter | PhenologyStage::Dormant
        ));
    }

    #[test]
    fn malformed_fpdn_buffers_return_err_never_panic() {
        let valid = include_bytes!("../assets/species_dna.bin");
        assert!(SpeciesDnaTable::open(&valid[..32], false).is_err());

        // Craft valid header pointing off_tag_off near u32::MAX / past buffer end
        let mut bad_tag_off = valid.to_vec();
        bad_tag_off[52..56].copy_from_slice(&(valid.len() as u32 + 16).to_le_bytes());
        assert!(SpeciesDnaTable::open(&bad_tag_off, false).is_err());

        // Overflowing off_top64
        let mut bad_top64 = valid.to_vec();
        bad_top64[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(SpeciesDnaTable::open(&bad_top64, false).is_err());

        // Non-monotonic common string offsets (start > end)
        let mut bad_mono = valid.to_vec();
        let common_off = u32::from_le_bytes(bad_mono[36..40].try_into().unwrap()) as usize;
        bad_mono[common_off..common_off + 2].copy_from_slice(&100u16.to_le_bytes());
        bad_mono[common_off + 2..common_off + 4].copy_from_slice(&10u16.to_le_bytes());
        assert!(SpeciesDnaTable::open(&bad_mono, false).is_err());

        // Truncated rare_tags target
        let mut bad_rare = valid.to_vec();
        bad_rare[32..36].copy_from_slice(&(valid.len() as u32).to_le_bytes());
        assert!(SpeciesDnaTable::open(&bad_rare, false).is_err());
    }
}
