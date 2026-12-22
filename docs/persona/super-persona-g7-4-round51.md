# G7-4 round 51 — provider capability grant/revoke + fresh-process restart reconciliation

Status: **round-51 implementation + tests (no G7 re-audit/signature)**. Adds a persisted
job-scoped provider capability grant/revoke ledger in the `super_persona::provider_http` path and
proves revocation blocks future provider work before transport. Adds a fresh-child-process
mid-provider-job restart reconciliation test. All network tests use loopback only; no real network
is used.

## Capability model

New `crates/super-persona/src/provider_http/capability.rs`, re-exported as
`super_persona::provider_http::{ProviderCapability, ProviderCapabilityLedger,
ProviderCapabilityState, PROVIDER_CAPABILITY_LEDGER_SCHEMA}`.

- `ProviderCapability` (one record per job):
  - `job`, `project`, `provider`, `operation`, `review_digest`, `state`
  - `state: ProviderCapabilityState::{Granted, Revoked}`.
- `ProviderCapabilityLedger` (`schema = "foreplay.super-persona.provider-capability-ledger/1"`):
  `schema`, `project`, `capabilities: BTreeMap<String, ProviderCapability>` keyed by job id.
- The ledger is persisted in the wizard folder as `<wizard-stem>.capabilities.json` (e.g.
  `Cast.wizard.capabilities.json`), protected by the same `Cast.wizard.jobs.json.lock` lock as the
  provider job ledger. It contains IDs/digests/scope only — no credentials, prompts or tokens.
  A foreign/malformed schema/project is rejected on read.

Both `ProviderJobs` (Meshy/Tripo) and `NanoBananaJobs` expose:

```rust
pub fn capability(&self, job: &str) -> Result<Option<ProviderCapability>, ProviderHttpError>;
pub fn grant_capability(&self, job: &str, review_digest: &str)
    -> Result<ProviderCapability, ProviderHttpError>;
pub fn revoke_capability(&self, job: &str)
    -> Result<ProviderCapability, ProviderHttpError>;
```

Semantics:

- `approve(job, review_digest)` still validates the per-job approval digest/state and also
  grants the capability for an absent or Granted record. This keeps existing callers of
  `approve` → `submit` working — no existing provider caller was changed.
- Repeating `approve` on a **Revoked** capability does **not** silently re-grant it; only an
  explicit `grant_capability(job, review_digest)` (with the exact current review digest) restores
  Granted. Wrong digest → `Ledger(ApprovalMismatch)`.
- `grant_capability` does **not** approve a Draft job. A Draft job with a granted capability
  still fails submission with `Ledger(InvalidTransition)` before any network. Explicit approval
  (`approve`) remains required for network.
- `revoke_capability` persists `Revoked` (missing record → `CapabilityNotGranted`) and does not
  discard the provider job ledger/digest or mark work done.
- New errors: `ProviderHttpError::CapabilityNotGranted` and
  `ProviderHttpError::CapabilityRevoked`.

### Enforcement before transport

A persisted capability check (`LockedLedger::require_capability`) validates state and scope
(project/provider/operation/review digest) immediately before provider work:

- `ProviderJobs::submit_request`: after `begin_submission`'s state/approval/duplicate checks but
  **before saving the Submitting intent or calling the client** (including Tripo reference
  uploads). A failed capability check returns without `store.save()`, so the on-disk job stays
  `Approved` and can be retried after an explicit grant.
- `ProviderJobs::recover_request`, `poll`, `download` (the `OutputAvailable` network-read path):
  checked before `client.read`/download transport.
- `NanoBananaJobs::submit_request`: checked before saving Submitting or calling Gemini.
- `NanoBananaJobs::recover`: checked before reading cached response / finishing a Submitting job.
- Read-only `status`, `capability` and local `attach`/export of already-completed local artifacts
  are not transport and remain available. Already-`Ready` local download verification returns
  before the network check.

So after revocation, the job's next submit/recover/poll/network download is rejected locally with
`CapabilityRevoked` and no socket connection is attempted. Re-grant with the exact review digest
allows work again.

## Tests

`crates/super-persona/src/provider_http/tests.rs`:

1. `capability_grant_revoke_blocks_future_work_and_requires_approval`
   - Grants a capability on a Draft job; submission still returns
     `Ledger(InvalidTransition)` and a nonblocking loopback listener shows zero connections.
   - `approve` grants the capability and a loopback submission succeeds (server receives POST
     only after approval).
   - Revokes the capability; a **reopened** `ProviderJobs` sees `Revoked`; `poll` returns
     `CapabilityRevoked` with zero listener connections while `status` remains InProgress.
   - Explicit `grant_capability` restores Granted; next loopback poll proceeds.
   - An approved job whose capability sidecar is removed returns `CapabilityNotGranted` before
     saving Submitting (status stays Approved, zero connections).
   - Repeat `approve` after revocation does not undo revocation; submit returns
     `CapabilityRevoked`/status stays Approved; wrong-digest grant is `ApprovalMismatch`.
2. `fresh_process_restart_reconciliation_blocks_duplicate_pending_cost`
   - Parent creates two jobs with the same request, `approve`s both, then submits `photo-fit` to a
     loopback server that receives the POST but drops the connection. Parent exits with ledger
     `photo-fit=Submitting`, `duplicate=Approved`.
   - Spawns the current test binary as a fresh child process (`--exact` + marker file proves the
     child actually ran). Child reopens `ProviderJobs` from the wizard folder:
     - `duplicate` submit → `Ledger(UnresolvedDuplicate)` with a no-server listener showing zero
       connections (blocked locally before a second paid request);
     - re-submitting `photo-fit` itself → `Ledger(InvalidTransition)`, zero connections;
     - `recover(&client, "photo-fit", ..., "task-a")` with a loopback `IN_PROGRESS` response
       records task-a and returns retry-after 6 s;
     - with task-a still pending, `duplicate` submit is still `UnresolvedDuplicate` and zero
       connections; duplicate remains Approved and only one pending/Submitting/InProgress intent
       exists.
     - Ledger and capability files contain neither `fixture-key` nor the prompt text.
   - Parent reopens/finalizes: `photo-fit=InProgress {task-a}`, `duplicate=Approved`, exactly one
     pending job. This proves a fresh process reconciles before resubmit and does not duplicate
     pending cost.
3. `revoked_capability_blocks_nano_banana_network_and_cached_recovery`
   (`provider_http/nano_banana/tests.rs`): approves, revokes, submit returns
   `CapabilityRevoked` with zero loopback connections and status stays Approved; then seeds a
   `Submitting` job ledger and confirms cached `recover` also returns `CapabilityRevoked`.

Run:

```
CARGO_TARGET_DIR=/tmp/character-body-state-target cargo test --locked -q -p super-persona \
  --features provider-http --lib provider_http
```

→ **14 passed** (all provider_http library tests including the three new tests; 7 unrelated lib
tests filtered). The existing 11 provider_http tests still pass unchanged (approve auto-grants).

## Exact limits / not claimed

- Capability is a job-scoped provider-transport permission persisted in the wizard folder; it is
  not an OS/ACL sandbox, delegation system, expiry policy or credential store. Credentials remain
  `ProviderClient`-only and are never written to the capability ledger or job ledger.
- Revocation stops provider transport/job progress (`submit`, `recover`, `poll`, network
  `download`, Nano Banana cached recovery). Local read-only status/inspection and already-local
  artifacts remain accessible. Re-grant requires explicit `grant_capability` with the same review
  digest.
- Tests use loopback/local temp fixtures only; no real provider network, no real cost spent.
- This addresses the G7-4 provider capability/revocation and restart-reconciliation gaps only.
  No G7 candidate/signature, no OSC/selected-revision surface, no publisher surface, no G7-1/G7-2
  claims. The round-50 G7 receipt remains the gate authority until re-audited.
