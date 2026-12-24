# 2026-12-20T20-05-15Z_persona_tripo_transport

- **Timestamp:** `2026-12-20T20:05:15Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `rust-persona`
- **Verifier:** `PASS` via `cargo test --offline -j 2 --manifest-path /tmp/persona-provider-http.RclWYk/Cargo.toml --features provider-http` (repaired=False)

## Task
Add and verify Tripo v3 provider transport for the Persona wizard.

## Context
super-persona native wizard CLI uses the foreplay-persona job ledger; the same workspace was building the Editor.

## Trajectory
### Turn 1
**Action:**
```
Read Tripo v3 Quick Start, H Series Text to 3D, Task Query, Error Handling and custom task IDs docs.
```
**Observation:**
```
The current API creates a task over POST /v3/generation/text-to-model, exposes results in a wrapped task response and returns the supplied external_task_id for reconciliation.
```

### Turn 2
**Action:**
```
Generalize the Meshy transport store and HTTP request boundary, add provider_http/tripo.rs, and expose tripo commands in persona-wizard.
```
**Observation:**
```
Both providers share a wizard-local ledger. Tripo has a deterministic request tag bound to approved bytes, checks the returned task tag during recovery and handles expired remote assets. GLB download and portable receipt handling are shared.
```

### Turn 3
**Action:**
```
cargo test --offline -j 2 --manifest-path /tmp/persona-provider-http.RclWYk/Cargo.toml --features provider-http
```
**Observation:**
```
Six real loopback HTTP tests and three offline wizard tests passed. Test coverage includes Tripo creation, poll, asset download, attach, ambiguous transport loss, duplicate prevention, invalid tag refusal, and expired output.
```

### Turn 4
**Action:**
```
Run isolated native persona-wizard init, meshy-plan, tripo-plan, meshy-approve, tripo-approve and provider status commands on a temporary wizard.
```
**Observation:**
```
Both provider drafts and exact approvals reopened successfully using the same local job ledger.
```

## Verifier Notes
Nine passing tests in an exact-source isolated harness. Only loopback traffic was used; provider credentials and paid jobs were not accessed.
