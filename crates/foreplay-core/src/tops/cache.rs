// SPDX-License-Identifier: MPL-2.0
//! Content-addressed result files for custom task handlers.
//!
//! One file per result, named by its key. The body carries a checksum, so a cut or damaged file
//! is a miss, and files are written under a temporary name and renamed into place.

use super::{MerkleHash, MerkleHasher, TopAttrValue, TopWorkOutput, TopWorkPayload};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const MAGIC: &[u8; 8] = b"FPTOPRS1";

/// Directory of cooked results shared by any number of cooks and processes.
#[derive(Clone, Debug)]
pub struct TopDiskCache {
    dir: PathBuf,
}

impl TopDiskCache {
    /// Uses `dir`, creating it when needed.
    pub fn open(dir: impl AsRef<Path>) -> std::io::Result<Self> {
        std::fs::create_dir_all(dir.as_ref())?;
        Ok(Self {
            dir: dir.as_ref().to_path_buf(),
        })
    }

    fn path(&self, key: MerkleHash) -> PathBuf {
        self.dir.join(format!("{}.top", key.to_hex()))
    }

    pub(super) fn load(&self, key: MerkleHash) -> Option<(TopWorkPayload, Vec<TopWorkOutput>)> {
        let bytes = std::fs::read(self.path(key)).ok()?;
        let body = bytes.strip_prefix(MAGIC)?;
        let (sum, body) = body.split_at_checked(32)?;
        if sum != checksum(body) {
            return None;
        }
        let mut r = Reader(body);
        let payload = r.payload()?;
        let n = r.len()?;
        let mut outputs = Vec::new();
        for _ in 0..n {
            outputs.push(TopWorkOutput {
                attributes: r.map()?,
                payload: r.payload()?,
            });
        }
        r.0.is_empty().then_some((payload, outputs))
    }

    pub(super) fn store(
        &self,
        key: MerkleHash,
        payload: &TopWorkPayload,
        outputs: &[TopWorkOutput],
    ) -> std::io::Result<()> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let mut body = Vec::new();
        put_payload(&mut body, payload);
        put_len(&mut body, outputs.len());
        for o in outputs {
            put_map(&mut body, &o.attributes);
            put_payload(&mut body, &o.payload);
        }
        let mut file = MAGIC.to_vec();
        file.extend(checksum(&body));
        file.extend(body);
        let temp = self.dir.join(format!(
            "{}.{}.{}.tmp",
            key.to_hex(),
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let written =
            std::fs::write(&temp, file).and_then(|()| std::fs::rename(&temp, self.path(key)));
        if written.is_err() {
            let _ = std::fs::remove_file(&temp);
        }
        written
    }
}

fn checksum(body: &[u8]) -> [u8; 32] {
    let mut h = MerkleHasher::new(b"top-disk-body-v1");
    h.write_bytes(body);
    super::hash_bytes_le(h.finish())
}

fn put_len(out: &mut Vec<u8>, n: usize) {
    out.extend((n as u64).to_le_bytes());
}

fn put_bytes(out: &mut Vec<u8>, b: &[u8]) {
    put_len(out, b.len());
    out.extend_from_slice(b);
}

fn put_map(out: &mut Vec<u8>, map: &BTreeMap<String, TopAttrValue>) {
    put_len(out, map.len());
    for (k, v) in map {
        put_bytes(out, k.as_bytes());
        match v {
            TopAttrValue::Int(x) => {
                out.push(1);
                out.extend(x.to_le_bytes());
            }
            TopAttrValue::Float(x) => {
                out.push(2);
                out.extend(x.to_le_bytes());
            }
            TopAttrValue::Bool(x) => out.extend([3, u8::from(*x)]),
            TopAttrValue::Str(s) => {
                out.push(4);
                put_bytes(out, s.as_bytes());
            }
            TopAttrValue::Vec3(x) => {
                out.push(5);
                x.iter().for_each(|c| out.extend(c.to_le_bytes()));
            }
            TopAttrValue::Bytes(b) => {
                out.push(6);
                put_bytes(out, b);
            }
        }
    }
}

fn put_payload(out: &mut Vec<u8>, p: &TopWorkPayload) {
    out.extend(super::hash_bytes_le(p.digest));
    put_bytes(out, &p.bytes);
    put_map(out, &p.tags);
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }

    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.take(N)?.try_into().ok()
    }

    fn len(&mut self) -> Option<usize> {
        usize::try_from(u64::from_le_bytes(self.array()?)).ok()
    }

    fn bytes(&mut self) -> Option<Vec<u8>> {
        let n = self.len()?;
        Some(self.take(n)?.to_vec())
    }

    fn text(&mut self) -> Option<String> {
        String::from_utf8(self.bytes()?).ok()
    }

    fn map(&mut self) -> Option<BTreeMap<String, TopAttrValue>> {
        let mut map = BTreeMap::new();
        for _ in 0..self.len()? {
            let key = self.text()?;
            let value = match self.array::<1>()?[0] {
                1 => TopAttrValue::Int(i64::from_le_bytes(self.array()?)),
                2 => TopAttrValue::Float(f32::from_le_bytes(self.array()?)),
                3 => TopAttrValue::Bool(self.array::<1>()?[0] != 0),
                4 => TopAttrValue::Str(self.text()?),
                5 => {
                    let mut v = [0.0; 3];
                    for c in &mut v {
                        *c = f32::from_le_bytes(self.array()?);
                    }
                    TopAttrValue::Vec3(v)
                }
                6 => TopAttrValue::Bytes(self.bytes()?),
                _ => return None,
            };
            map.insert(key, value);
        }
        Some(map)
    }

    fn payload(&mut self) -> Option<TopWorkPayload> {
        Some(TopWorkPayload {
            digest: super::checkpoint_read_hash(self.take(32)?),
            bytes: self.bytes()?,
            tags: self.map()?,
        })
    }
}
