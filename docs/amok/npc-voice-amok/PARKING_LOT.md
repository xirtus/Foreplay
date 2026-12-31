# Parking Lot & Deferred Long Poles — `#954`

| Item | Reason Deferred | Unblock Condition |
|---|---|---|
| **`G10`: Quest townsfolk older rigs & `"oh"` lower-lip notch** | Model/shape sculpting frozen until Claude returns Dec 31 (`#957` standing rule). | Claude model pass (Dec 31) |
| **`VOXSPK01`/`URSSPK01` trained conversational English weights** | Off-git private/pending Andreas ear-check before merging `ursula/talking-voice-cinema-v1` to `ursula` `main`. | Andreas listening review |
| **Live OS IPC transport daemon (`ursula speak` Unix socket / shm wrapper)** | `VoiceStreamRing` (`G11`) delivers the exact lock-free in-process SPSC contract (`20 ms` / `960 smp` + `StreamViseme` + `barge_in`); wiring a concrete external daemon process waits for approved runtime speech weights. | Approved English TTS weights + daemon license choice |
| **`xirtus/Foreplay#1116` (`handover.py` self-claim `updated_at` CAS fix)** | Seen live during `#954` claim (body CAS stayed `free`, `updated_at` tripped false contention); open PR `#1116` already has 4/4 CI green/skipped. | Separate maintainer/PR merge |
| **GPL `ursula-engine` direct link** | **Permanently rejected** (`MPL-2.0` vs `GPL-3.0-only` firewall). Sidecar WAV/CSV or zero-GPL `Apache-2.0` `EVXC2` only. | Never |
