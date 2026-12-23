# 2026-12-20T23-17-39Z_persona_provider_approved_reference_inputs

- **Timestamp:** `2026-12-20T23:17:39Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona`
- **Verifier:** `PASS` via `CARGO_TARGET_DIR=/tmp/persona-offline-wizard.xJd8U2/build-target cargo test --offline --locked -j2 -p super-persona --features provider-http --lib provider_http; /tmp/persona-provider-reference-qa.yZmEPa/exact-provider-tests provider_http --nocapture; python3 /tmp/persona-provider-reference-qa.yZmEPa/build-ledger-gate.py /tmp/persona-provider-reference-qa.yZmEPa/exact-ledger-tests; /tmp/persona-photo-calibrated.m23zZT/venv/bin/python /tmp/persona-provider-reference-qa.yZmEPa/verify-cli-plans.py /tmp/persona-provider-reference-qa.yZmEPa/cli-verification /tmp/persona-provider-reference-qa.yZmEPa/persona-wizard; /tmp/persona-provider-reference-qa.yZmEPa/exact-offline-wizard-tests` (repaired=True)

## Task
Use approved Wizard front/profile references in native Meshy, Tripo and Nano Banana submissions with exact review, recovery, and privacy receipts.

## Context
Super Persona native persona-wizard CLI, foreplay-persona job ledger, loopback HTTP, original 40×40 generated solid-color fixtures. No private inputs, credentials, or provider calls.

## Trajectory
### Turn 1
**Action:**
```
Read the current official Meshy v2 Multi-Image, Tripo v3 H Multiview and File Upload, Tripo task tags, and Gemini GenerateContent image input documentation.
```
**Observation:**
```
Meshy accepts ordered inline data URIs; Tripo requires front plus another angle and accepts reviewed references via uploaded file tokens; Gemini GenerateContent supports inline image parts within a total 20 MB request.
```

### Turn 2
**Action:**
```
Connect optional reference_views to the reviewed Front or Profile Wizard stage and verify the exact buffered image size and SHA-256 digest against its reviewed receipt.
```
**Observation:**
```
Plans expose ordered reference views, digests and byte counts. Planning does not open a network connection. Submission rechecks the chosen stage's approval and exact local contents before the existing ledger permits network use.
```

### Turn 3
**Action:**
```
Route the approved image payload to Meshy's Multi-Image endpoint, Tripo's multipart upload followed by Multiview, or Gemini's inline file parts.
```
**Observation:**
```
Review digests retain the destination, model, ordered views, content identity and estimate. The Tripo task carries its stable external tag; polling and recovery verify the expected provider task kind. Ledgers avoid storing paths, image payloads, credentials and file tokens.
```

### Turn 4
**Action:**
```
Run cargo test --offline --locked -j2 -p super-persona --features provider-http --lib provider_http against generated swatches and the local TCP listener.
```
**Observation:**
```
All 11 provider tests passed. Fixtures asserted rejected unapproved or changed assets, exact image payloads, known rejection/retry, blocked duplicate, and Tripo reconciling an interrupted task only when its stable tag matched. Google recovered/exported its response locally. No authenticated network traffic was sent.
```

### Turn 5
**Action:**
```
Recompile the final source and native CLI against the exact Cargo dependency fingerprints, then run the final provider tests and credential-free persona-wizard plan, approve and status commands for all three providers.
```
**Observation:**
```
The final provider gate passed 11/11 again. The scratch verifier initially expected revision at the top level; reading the existing wizard.revision field allowed all three CLI plan, approve and reopen checks to pass with exact file hashes and no credentials.
```

### Turn 6
**Action:**
```
Compile the shared ledger tests against the same foreplay-persona crate and run the exact native test binary.
```
**Observation:**
```
The direct verifier initially omitted the sha2 dependency, then passed both the ambiguous submission and pinned downloaded reference cases once the existing dependency was supplied.
```

### Turn 7
**Action:**
```
Run the existing offline Wizard integration tests against the rebuilt exact native library.
```
**Observation:**
```
Three integration tests passed, covering report-bound provider results, artifact-change handling, and restarts and publication. A redundant broad Cargo test was queued behind the active Editor build lock and was stopped after the exact focused gates passed.
```

## Verifier Notes
Final exact-source provider tests 11/11, shared ledger cases 2/2, offline Wizard integration 3/3, native offline CLI plan/approve/status for three providers. Authenticated endpoints and account requirements remain unverified. Provider calls are through persona-wizard; the graphics editor reviews local references.
