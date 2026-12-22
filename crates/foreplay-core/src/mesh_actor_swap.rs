// SPDX-License-Identifier: MPL-2.0
//! Native static-instance promotion. The scene owner consumes the returned
//! visibility and actor changes together.
//! Mirrors Try Swap Mesh To Actor and Update ISM Index Transform
//! (AC_CH_MeshToActorSwapper_Abstract and BP_ISM_Proxy_Manager_Abstract).

use bevy_math::Mat4;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_BANK: AtomicU64 = AtomicU64::new(0);

/// Stable slot identity within one instance bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lease {
    bank: u64,
    slot: u32,
    revision: u64,
}

impl Lease {
    pub fn slot(self) -> u32 {
        self.slot
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwapError {
    InvalidTransform,
    InvalidSlot,
    AlreadyPromoted,
    Capacity,
    ExpiredLease,
    RevisionLimit,
}

#[derive(Debug)]
struct Slot<A> {
    matrix: Mat4,
    actor: Option<(u64, A)>,
}

/// Owns one representation per slot. Dropping a lease handle by itself does
/// not return the actor. The caller may use 'release' when range or occupancy
/// rules call for restoring the static part.
#[derive(Debug)]
pub struct MeshActorSwap<A> {
    bank: u64,
    slots: Vec<Slot<A>>,
    active: usize,
    limit: usize,
    revision: u64,
}

fn valid(matrix: Mat4) -> bool {
    matrix.is_finite()
        && matrix.x_axis.w == 0.
        && matrix.y_axis.w == 0.
        && matrix.z_axis.w == 0.
        && matrix.w_axis.w == 1.
        && matrix.inverse().is_finite()
}

impl<A> MeshActorSwap<A> {
    pub fn new(matrices: impl IntoIterator<Item = Mat4>, limit: usize) -> Result<Self, SwapError> {
        let slots = matrices
            .into_iter()
            .map(|matrix| {
                if !valid(matrix) {
                    return Err(SwapError::InvalidTransform);
                }
                Ok(Slot {
                    matrix,
                    actor: None,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if slots.len() > u32::MAX as usize {
            return Err(SwapError::Capacity);
        }
        let bank = NEXT_BANK
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| SwapError::RevisionLimit)?;
        Ok(Self {
            bank,
            slots,
            active: 0,
            limit,
            revision: 0,
        })
    }

    /// Construct the replacement at the static pose. Failure leaves the
    /// original slot visible and consumes no capacity or revision.
    pub fn promote<E>(
        &mut self,
        index: u32,
        create: impl FnOnce(Mat4) -> Result<A, E>,
    ) -> Result<Result<Lease, E>, SwapError> {
        let slot = self
            .slots
            .get_mut(index as usize)
            .ok_or(SwapError::InvalidSlot)?;
        if slot.actor.is_some() {
            return Err(SwapError::AlreadyPromoted);
        }
        if self.active >= self.limit {
            return Err(SwapError::Capacity);
        }
        let revision = self
            .revision
            .checked_add(1)
            .ok_or(SwapError::RevisionLimit)?;
        let actor = match create(slot.matrix) {
            Ok(actor) => actor,
            Err(err) => return Ok(Err(err)),
        };
        slot.actor = Some((revision, actor));
        self.revision = revision;
        self.active += 1;
        Ok(Ok(Lease {
            bank: self.bank,
            slot: index,
            revision,
        }))
    }

    /// Restore a static part at the actor's final pose. A previous lease can
    /// never demote a replacement that reused its slot.
    pub fn release(&mut self, lease: Lease, matrix: Mat4) -> Result<A, SwapError> {
        if lease.bank != self.bank {
            return Err(SwapError::ExpiredLease);
        }
        if !valid(matrix) {
            return Err(SwapError::InvalidTransform);
        }
        let slot = self
            .slots
            .get_mut(lease.slot as usize)
            .ok_or(SwapError::InvalidSlot)?;
        if slot.actor.as_ref().map(|(id, _)| *id) != Some(lease.revision) {
            return Err(SwapError::ExpiredLease);
        }
        let (_, actor) = slot.actor.take().expect("revision matched");
        slot.matrix = matrix;
        self.active -= 1;
        Ok(actor)
    }

    pub fn visible_transform(&self, index: u32) -> Option<Mat4> {
        let slot = self.slots.get(index as usize)?;
        slot.actor.is_none().then_some(slot.matrix)
    }

    pub fn actor(&self, lease: Lease) -> Option<&A> {
        if lease.bank != self.bank {
            return None;
        }
        let (revision, actor) = self.slots.get(lease.slot as usize)?.actor.as_ref()?;
        (*revision == lease.revision).then_some(actor)
    }

    pub fn actor_mut(&mut self, lease: Lease) -> Option<&mut A> {
        if lease.bank != self.bank {
            return None;
        }
        let (revision, actor) = self.slots.get_mut(lease.slot as usize)?.actor.as_mut()?;
        (*revision == lease.revision).then_some(actor)
    }

    pub fn active_count(&self) -> usize {
        self.active
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec3;

    #[test]
    fn promote_and_demote_preserve_pose_and_reject_stale_lease() {
        let start = Mat4::from_translation(Vec3::X * 2.);
        let end = Mat4::from_translation(Vec3::Z * 3.);
        let mut world = MeshActorSwap::new([start, start], 1).unwrap();
        let lease = world.promote(0, Ok::<_, ()>).unwrap().unwrap();
        assert_eq!(world.actor(lease), Some(&start));
        assert_eq!(world.visible_transform(0), None);
        assert_eq!(
            world.promote(0, Ok::<_, ()>),
            Err(SwapError::AlreadyPromoted)
        );
        assert_eq!(world.promote(1, Ok::<_, ()>), Err(SwapError::Capacity));
        assert_eq!(
            world.release(lease, Mat4::ZERO),
            Err(SwapError::InvalidTransform)
        );
        assert_eq!(world.release(lease, end), Ok(start));
        assert_eq!(world.visible_transform(0), Some(end));
        let new = world.promote(0, Ok::<_, ()>).unwrap().unwrap();
        assert_eq!(world.actor(new), Some(&end));
        let mut separate = MeshActorSwap::new([start], 1).unwrap();
        let other = separate.promote(0, Ok::<_, ()>).unwrap().unwrap();
        assert_eq!(separate.release(lease, start), Err(SwapError::ExpiredLease));
        assert_eq!(separate.actor(other), Some(&start));
        assert_eq!(world.release(lease, start), Err(SwapError::ExpiredLease));
        assert_eq!(world.active_count(), 1);
    }

    #[test]
    fn failed_spawn_leaves_static_and_same_capacity_available() {
        let mut world = MeshActorSwap::<u8>::new([Mat4::IDENTITY], 1).unwrap();
        assert_eq!(world.promote(0, |_| Err("blocked")), Ok(Err("blocked")));
        assert_eq!(world.visible_transform(0), Some(Mat4::IDENTITY));
        assert_eq!(world.active_count(), 0);
        assert!(world.promote(0, |_| Ok::<_, ()>(9)).unwrap().is_ok());
        assert!(matches!(
            MeshActorSwap::<u8>::new([Mat4::ZERO], 1),
            Err(SwapError::InvalidTransform)
        ));
    }
}
