// SPDX-License-Identifier: MPL-2.0
//! Transactional scene checkpoints. Mirrors the contracts in
//! FHyperSaveStoreTransactions and FHyperSavePreparedCommit (HyperSaveStoreTests.cpp)
//! and streamed membership tests (HyperSaveBackendTests.cpp). The wire format and
//! implementation are original. A checkpoint references stable IR identities,
//! never an ECS entity index, host handle, pointer or serialized scene asset.
//!
//! A host captures selected participants over a bounded number of ticks. Each
//! participant must submit, explicitly retain a previous record or be removed.
//! Preflight builds a parent-first layout before the host writes anything.
//! Objects can refer to each other because bindings happen after allocation.

use foreplay_ir::NodeId;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use thiserror::Error;

pub const FORMAT: u16 = 1;
const MAX_ENTRIES: usize = 131_072;
const MAX_RELATIONS: usize = 1_048_576;

/// One stable scene instance namespace per cell. Reusing an authored node index
/// with a new generation does not resurrect an actor from an earlier placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectKey {
    pub cell: u64,
    pub node: NodeId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Participant<T> {
    /// Ownership is a tree within the same cell. Other links may cross cells.
    pub parent: Option<ObjectKey>,
    /// Sorted and unique. Cyclic references are valid, cyclic ownership is not.
    pub links: Vec<ObjectKey>,
    pub value: T,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record<T> {
    pub key: ObjectKey,
    pub changed: u64,
    /// A tombstone stops the authored default from respawning after a reload.
    pub participant: Option<Participant<T>>,
}

/// Sorted rows work in both JSON and binary codecs. All externally decoded
/// images must go through Book::open before being used to restore anything.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Image<T> {
    pub version: u16,
    pub schema: u64,
    pub revision: u64,
    pub records: Vec<Record<T>>,
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CheckpointError {
    #[error("incompatible save version or scene schema")]
    Incompatible,
    #[error("checkpoint capacity exceeded")]
    Capacity,
    #[error("invalid save revision")]
    Revision,
    #[error("object identities are duplicated or out of order")]
    Ordering,
    #[error("invalid parent for {0:?}")]
    Parent(ObjectKey),
    #[error("cycle in checkpoint ownership")]
    OwnershipCycle,
    #[error("missing, deleted or duplicate link from {0:?}")]
    Link(ObjectKey),
    #[error("participant rejected its checkpoint at {0:?}")]
    Rejected(ObjectKey),
    #[error("participant outside the capture or already captured at {0:?}")]
    Membership(ObjectKey),
    #[error("missing previous state for {0:?}")]
    NoPriorState(ObjectKey),
    #[error("capture still needs {0} participants")]
    Incomplete(usize),
    #[error("a different generation is active")]
    Superseded,
}

type Result<T> = std::result::Result<T, CheckpointError>;

/// A preflighted, immutable generation. Two loads of identical bytes are
/// different heads. A pending writer cannot overwrite a restored generation.
#[derive(Debug)]
pub struct Book<T> {
    image: Image<T>,
    order: Vec<usize>,
    head: Arc<()>,
}

#[derive(Debug)]
pub struct Capture<T> {
    head: Arc<()>,
    outstanding: BTreeSet<ObjectKey>,
    updates: BTreeMap<ObjectKey, Option<Participant<T>>>,
}

#[derive(Debug)]
pub struct Prepared<T> {
    head: Arc<()>,
    next: Book<T>,
}

/// Allocate every active row in order, then attach references. Unloaded cells
/// have a separate list of deferred links, not dangling live object handles.
#[derive(Debug)]
pub struct Restore<'a, T> {
    pub removed: Vec<ObjectKey>,
    pub allocate: Vec<(ObjectKey, &'a Participant<T>)>,
    pub bind: Vec<(ObjectKey, ObjectKey)>,
    pub deferred: Vec<(ObjectKey, ObjectKey)>,
}

impl<T> Book<T> {
    pub fn new(schema: u64) -> Self {
        Self {
            image: Image {
                version: FORMAT,
                schema,
                revision: 0,
                records: Vec::new(),
            },
            order: Vec::new(),
            head: Arc::new(()),
        }
    }

    pub fn open(
        schema: u64,
        image: Image<T>,
        mut accepts: impl FnMut(ObjectKey, &T) -> bool,
    ) -> Result<Self> {
        use CheckpointError as E;
        if image.version != FORMAT || image.schema != schema {
            return Err(E::Incompatible);
        }
        let rows = &image.records;
        if rows.len() > MAX_ENTRIES {
            return Err(E::Capacity);
        }
        if rows.windows(2).any(|v| v[0].key >= v[1].key) {
            return Err(E::Ordering);
        }
        let lookup = |key| {
            rows.binary_search_by_key(&key, |r| r.key)
                .ok()
                .filter(|&i| rows[i].participant.is_some())
        };
        let mut roots = VecDeque::new();
        let mut children = BTreeMap::<usize, Vec<usize>>::new();
        let mut total = 0;
        let mut relations = 0usize;
        for (i, row) in rows.iter().enumerate() {
            if row.changed == 0 || row.changed > image.revision {
                return Err(E::Revision);
            }
            let Some(p) = &row.participant else {
                continue;
            };
            total += 1;
            relations = relations.saturating_add(p.links.len());
            if relations > MAX_RELATIONS {
                return Err(E::Capacity);
            }
            if let Some(parent) = p.parent {
                let parent_index = lookup(parent)
                    .filter(|_| parent.cell == row.key.cell)
                    .ok_or(E::Parent(row.key))?;
                children.entry(parent_index).or_default().push(i);
            } else {
                roots.push_back(i);
            }
            if p.links.windows(2).any(|p| p[0] >= p[1])
                || p.links.iter().any(|&key| lookup(key).is_none())
            {
                return Err(E::Link(row.key));
            }
        }
        // Iterative traversal also handles a very deep hierarchy from disk.
        let mut order = Vec::with_capacity(total);
        while let Some(i) = roots.pop_front() {
            order.push(i);
            if let Some(kids) = children.remove(&i) {
                roots.extend(kids);
            }
        }
        if order.len() != total {
            return Err(E::OwnershipCycle);
        }
        for &i in &order {
            let row = &rows[i];
            if let Some(p) = &row.participant
                && !accepts(row.key, &p.value)
            {
                return Err(E::Rejected(row.key));
            }
        }
        Ok(Self {
            image,
            order,
            head: Arc::new(()),
        })
    }

    pub fn image(&self) -> &Image<T> {
        &self.image
    }

    pub fn get(&self, key: ObjectKey) -> Option<&Record<T>> {
        let rows = &self.image.records;
        rows.binary_search_by_key(&key, |r| r.key)
            .ok()
            .map(|i| &rows[i])
    }

    pub fn plan(&self, cells: &BTreeSet<u64>) -> Restore<'_, T> {
        let mut plan = Restore {
            removed: Vec::new(),
            allocate: Vec::new(),
            bind: Vec::new(),
            deferred: Vec::new(),
        };
        for row in &self.image.records {
            if row.participant.is_none() && cells.contains(&row.key.cell) {
                plan.removed.push(row.key);
            }
        }
        for &i in &self.order {
            let row = &self.image.records[i];
            if !cells.contains(&row.key.cell) {
                continue;
            }
            let Some(p) = &row.participant else {
                continue;
            };
            plan.allocate.push((row.key, p));
            for &link in &p.links {
                if cells.contains(&link.cell) {
                    plan.bind.push((row.key, link));
                } else {
                    plan.deferred.push((row.key, link));
                }
            }
        }
        plan
    }

    pub fn capture(&self, keys: impl IntoIterator<Item = ObjectKey>) -> Result<Capture<T>> {
        let mut outstanding = BTreeSet::new();
        for key in keys {
            if !outstanding.insert(key) {
                return Err(CheckpointError::Membership(key));
            }
            if outstanding.len() > MAX_ENTRIES {
                return Err(CheckpointError::Capacity);
            }
        }
        Ok(Capture {
            head: self.head.clone(),
            outstanding,
            updates: BTreeMap::new(),
        })
    }

    /// Publish only after host persistence succeeds. Discarding a Prepared
    /// leaves the current generation and all staged siblings unchanged.
    pub fn publish(&mut self, prepared: Prepared<T>) -> Result<()> {
        if !Arc::ptr_eq(&self.head, &prepared.head) {
            return Err(CheckpointError::Superseded);
        }
        *self = prepared.next;
        Ok(())
    }
}

impl<T> Capture<T> {
    pub fn pending(&self) -> usize {
        self.outstanding.len()
    }

    fn take(&mut self, key: ObjectKey) -> Result<()> {
        self.outstanding
            .remove(&key)
            .then_some(())
            .ok_or(CheckpointError::Membership(key))
    }

    pub fn put(&mut self, key: ObjectKey, participant: Participant<T>) -> Result<()> {
        self.take(key)?;
        self.updates.insert(key, Some(participant));
        Ok(())
    }

    pub fn delete(&mut self, key: ObjectKey) -> Result<()> {
        self.take(key)?;
        self.updates.insert(key, None);
        Ok(())
    }

    /// A participant that failed to capture can decline this sample only if
    /// the previous generation has a live value for the exact same identity.
    pub fn retain(&mut self, book: &Book<T>, key: ObjectKey) -> Result<()> {
        if !Arc::ptr_eq(&book.head, &self.head) {
            return Err(CheckpointError::Superseded);
        }
        if book.get(key).and_then(|v| v.participant.as_ref()).is_none() {
            return Err(CheckpointError::NoPriorState(key));
        }
        self.take(key)
    }
}

impl<T: Clone> Capture<T> {
    pub fn prepare(
        self,
        book: &Book<T>,
        accepts: impl FnMut(ObjectKey, &T) -> bool,
    ) -> Result<Prepared<T>> {
        if !Arc::ptr_eq(&book.head, &self.head) {
            return Err(CheckpointError::Superseded);
        }
        if self.pending() != 0 {
            return Err(CheckpointError::Incomplete(self.pending()));
        }
        let revision = book
            .image
            .revision
            .checked_add(1)
            .ok_or(CheckpointError::Revision)?;
        let mut records = BTreeMap::new();
        for row in &book.image.records {
            if !self.updates.contains_key(&row.key) {
                records.insert(row.key, row.clone());
            }
        }
        for (key, participant) in self.updates {
            records.insert(
                key,
                Record {
                    key,
                    changed: revision,
                    participant,
                },
            );
        }
        let schema = book.image.schema;
        let image = Image {
            version: FORMAT,
            schema,
            revision,
            records: records.into_values().collect(),
        };
        Ok(Prepared {
            head: self.head,
            next: Book::open(schema, image, accepts)?,
        })
    }
}

impl<T> Prepared<T> {
    pub fn image(&self) -> &Image<T> {
        self.next.image()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use CheckpointError as E;

    fn key(cell: u64, id: u32) -> ObjectKey {
        ObjectKey {
            cell,
            node: NodeId::new(id, 1).unwrap(),
        }
    }

    fn row(value: u16, parent: Option<ObjectKey>, links: &[ObjectKey]) -> Participant<u16> {
        Participant {
            value,
            parent,
            links: links.to_vec(),
        }
    }

    fn open() -> Book<u16> {
        let mut book = Book::new(98);
        let (a, b, c) = (key(1, 4), key(1, 6), key(2, 4));
        let mut txn = book.capture([c, b, a]).unwrap();
        txn.put(c, row(11, None, &[b])).unwrap();
        txn.put(a, row(31, Some(b), &[c])).unwrap();
        txn.put(b, row(14, None, &[a])).unwrap();
        let next = txn.prepare(&book, |_, _| true).unwrap();
        book.publish(next).unwrap();
        book
    }

    #[test]
    fn parent_first_then_resolve_cycles_and_streamed_targets() {
        let first = open();
        let book = Book::open(98, first.image().clone(), |_, _| true).unwrap();
        let (a, b, c) = (key(1, 4), key(1, 6), key(2, 4));
        let plan = book.plan(&[1].into());
        assert_eq!(
            plan.allocate.iter().map(|e| e.0).collect::<Vec<_>>(),
            [b, a]
        );
        assert_eq!(plan.bind, [(b, a)]);
        assert_eq!(plan.deferred, [(a, c)]);
        let loaded = book.plan(&[2, 1].into());
        assert!(loaded.deferred.is_empty());
        assert_eq!(loaded.bind, [(b, a), (c, b), (a, c)]);
        let mut different = a;
        different.node.generation = 2.try_into().unwrap();
        assert!(book.get(different).is_none());
    }

    #[test]
    fn no_dangling_deletes_or_partial_publication() {
        let mut book = open();
        let prior = book.image.clone();
        let (a, b, c) = (key(1, 4), key(1, 6), key(2, 4));
        let mut invalid = book.capture([c]).unwrap();
        invalid.delete(c).unwrap();
        assert_eq!(invalid.prepare(&book, |_, _| true).unwrap_err(), E::Link(a));
        let mut wrong = book.capture([a]).unwrap();
        wrong.put(a, row(40, Some(c), &[])).unwrap();
        assert_eq!(wrong.prepare(&book, |_, _| true).unwrap_err(), E::Parent(a));
        let mut cycle = book.capture([b]).unwrap();
        cycle.put(b, row(4, Some(a), &[])).unwrap();
        assert_eq!(
            cycle.prepare(&book, |_, _| true).unwrap_err(),
            E::OwnershipCycle
        );
        assert_eq!(book.image, prior);
        let mut txn = book.capture([a, b, c]).unwrap();
        txn.retain(&book, b).unwrap();
        txn.delete(c).unwrap();
        txn.put(a, row(25, Some(b), &[])).unwrap();
        let next = txn.prepare(&book, |_, _| true).unwrap();
        assert_eq!(book.image, prior);
        book.publish(next).unwrap();
        assert_eq!(book.plan(&[2].into()).removed, [c]);
        assert_eq!(book.get(a).unwrap().changed, 2);
        assert_eq!(book.get(b).unwrap().changed, 1);
        assert_eq!(
            book.capture([c]).unwrap().retain(&book, c),
            Err(E::NoPriorState(c))
        );
    }

    #[test]
    fn reject_late_writers_even_after_reopening_same_revision() {
        let mut book = open();
        let old = Book::open(98, book.image.clone(), |_, _| true).unwrap();
        let a = key(1, 4);
        let make = |b: &Book<u16>| {
            let mut t = b.capture([a]).unwrap();
            t.put(a, row(14, None, &[])).unwrap();
            t.prepare(b, |_, _| true).unwrap()
        };
        let slow = make(&book);
        let foreign = make(&old);
        assert_eq!(book.publish(foreign), Err(E::Superseded));
        let pending = book.capture([a]).unwrap();
        let fast = make(&book);
        book.publish(fast).unwrap();
        assert_eq!(book.publish(slow), Err(E::Superseded));
        assert_eq!(
            pending.prepare(&book, |_, _| true).unwrap_err(),
            E::Superseded
        );
    }

    #[test]
    fn corrupt_header_repeated_rows_rejected_participants_and_missing_responses() {
        let book = open();
        let (a, b) = (key(1, 4), key(1, 6));
        let load = |x| Book::open(98, x, |_, _| true).unwrap_err();
        let mut img = book.image.clone();
        img.records.swap(0, 1);
        assert_eq!(load(img), E::Ordering);
        let mut img = book.image.clone();
        img.version += 1;
        assert_eq!(load(img), E::Incompatible);
        let mut img = book.image.clone();
        img.records[1].changed += 1;
        assert_eq!(load(img), E::Revision);
        let mut img = book.image.clone();
        img.records[1] = img.records[0].clone();
        assert_eq!(load(img), E::Ordering);
        assert_eq!(
            Book::open(98, book.image.clone(), |_, v| *v != 31).unwrap_err(),
            E::Rejected(a)
        );
        assert_eq!(book.capture([b, b]).unwrap_err(), E::Membership(b));
        let mut txn = book.capture([a, b]).unwrap();
        txn.retain(&book, a).unwrap();
        assert_eq!(txn.put(a, row(0, None, &[])), Err(E::Membership(a)));
        assert_eq!(
            txn.prepare(&book, |_, _| true).unwrap_err(),
            E::Incomplete(1)
        );
    }
}
