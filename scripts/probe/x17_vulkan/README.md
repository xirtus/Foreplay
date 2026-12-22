# x17 Vulkan run: Tessera second backend (T-01 clause T01-13)

Runs Foreplay's Tessera second-backend probe (1,006,560-triangle GPU-driven DAG view,
1024x576) on the x17 under live Linux, with no one at the keyboard, then reboots to SexOS.
Same idea and same injection hook as `bench-x17/unattended` (the Linux baseline run).
Nothing on the NVMe is written. Results go to the Ventoy stick.

Payload (built by `build_payload.sh` on Ubuntu 24.04; a copy is in the project files as `x17-vulkan/x17vk-payload.tar.gz`) (155 MB, sha256 in
`x17vk-payload.sha256`). It holds `x17vk/` (probe binary, Mesa 25.2.8 Vulkan drivers NVK +
ANV + lavapipe with their libraries, the Vulkan loader, RTX 3070 (GA104) GSP firmware from
linux-firmware, `autorun.sh`, `x17vk-inject.tar.gz`) and `ventoy.json.x17vk`.

## What the run does (about 3 minutes, hard limit 12)
1. Waits 30 s after the live system starts, copies the payload to /tmp.
2. NVK minimal check on the RTX. If it fails, copies the GA104 firmware into
   /lib/firmware, stops any display server and reloads nouveau with `config=NvGspRm=1`,
   then checks again.
3. Full 1M run on NVK three times (repeatability), once on ANV (Intel iGPU), once on
   lavapipe (CPU control; it passed in the cloud, same binary).
4. Writes `x17vk/results/<UTC stamp>/` (summary.txt, system.txt, dmesg.txt, one folder
   per run with receipt.json + PNG), puts `ventoy/ventoy.json` back, reboots.

## Steps for the x17 session (from SexOS, over the tether)
1. Unpack the payload and copy `x17vk/` to the stick as `/media/Ventoy/x17vk/`.
2. Pick the live ISO on the stick. A dracut + runit live image is needed (Void live, as
   for the baseline run). If only Artix is there, stop and tell the Continuum/Tessera thread.
3. Back up `ventoy/ventoy.json` to `ventoy/ventoy.json.x17-backup` (if none exists, create an
   empty `ventoy/ventoy.json.x17-none`), then write `ventoy.json.x17vk` as
   `ventoy/ventoy.json` with both `/ISO_NAME` replaced by the ISO's path on the stick.
4. One-shot boot into the Ventoy stick and Reboot. The x17 is back in SexOS in about
   5 minutes (12 at most).
5. Copy `/media/Ventoy/x17vk/results/` to project files `x17-vulkan/results/`, check that
   `ventoy/ventoy.json` is back as it was, then delete `/media/Ventoy/x17vk/` (330 MB).
If the x17 is not back after 20 minutes it needs a power-button press.

## Guesses, named
- The live kernel's nouveau can drive GA104 with GSP (kernel 6.7 or newer). If it is older,
  NVK reports no adapter and the summary says so; ANV and lavapipe still run.
- Ubuntu 24.04 builds of the libraries run on the live system's glibc (needs 2.39 or newer;
  Void is newer). The probe binary itself needs only libc/libm/libgcc_s.

## Artix variant (the stick has no plain Void live)
Artix live uses mkinitcpio, so the dracut hook never runs. `inject-artix/` (packed as
`x17vk-inject-artix.tar.gz`) adds a udev rule to the initramfs: when the Ventoy partition
appears it starts `x17vk-plant`, which waits for the live root at `/new_root` and writes
`/etc/local.d/x17vk.start` into the live RAM overlay (the same local.d route Codex's oracle
ISOs use on this x17). That hook removes SDDM from the run, mounts the stick (by label, or
via Ventoy's device-mapper node) and runs `x17vk/autorun.sh`. Use `ventoy.json.x17vk-artix`
(preset for `artix-plasma-runit-20250407-x86_64.iso`) in place of `ventoy.json.x17vk`.
Guess, named: the Artix initramfs runs udev (it needs it to find the live label) and
`/new_root` is its mount point, as in mkinitcpio.

## v7: on top of Codex's hardware-proven v6 oracle ISO (use this one)
The plain Artix live run (12-22) went black after boot and never rebooted. v7 instead boots
`x17-nouveau-r535-v6-AUTO-copy-6.13.8.iso`, which already passed on this x17 (kernel
6.13.8 R535 with GSP firmware, NVK, Ventoy mapper export, automatic reboot). The ISO file is
not changed; Ventoy plugins do the rest (`ventoy.json.x17vk-v7`):
- `control`: that ISO is the default with a 3 s timeout, so after F12 nothing needs a click.
- `conf_replace`: `/boot/grub/kernels.cfg` in the ISO is replaced by `x17vk/v7/kernels.cfg`,
  whose default entry (3 s) is `x17 v7 VK AUTO` with `x17.vk.auto=1 panic=10
  softlockup_panic=1` and the same nouveau GSP options as v6. The v6 entry and the text
  fallback stay in the menu. If conf_replace does not apply, the ISO's own default (v6 AUTO
  copy test) runs and reboots: harmless.
- `injection`: `x17vk/x17vk-inject-v7.tar.gz` adds a udev rule and `x17vk-plant` to the
  initramfs. Only with `x17.vk.auto=1` it (1) starts an initramfs reboot guard (sysrq
  sync+reboot 20 minutes after boot, survives switch_root, shell builtins only) and (2)
  writes `/etc/local.d/x17vk.start` into the live overlay, which mounts the stick (by
  PARTUUID, label or Ventoy mapper, like v6's worker) and runs `x17vk/autorun.sh`.
- `autorun.sh` keeps its 12-minute guard, skips the firmware swap under v7 (the kernel
  already runs GSP with R535 firmware), and adds one run with the ISO's own NVK
  (`nvk-sys-1m`, Mesa 25.0.3) next to our Mesa 25.2.8 NVK.
Reboot guards, in order: autorun 12 min, initramfs 20 min, kernel panic on soft lockups.
Steps: add `x17vk/v7/kernels.cfg`, `x17vk/x17vk-inject-v7.tar.gz` and the new `autorun.sh`
to the stick's `x17vk/`, back up `ventoy/ventoy.json` as before, write
`ventoy.json.x17vk-v7` as `ventoy/ventoy.json`, then F12 to the stick.
Guesses, named: the kernels.cfg path inside the ISO is `/boot/grub/kernels.cfg` (Artix
artools layout, as Codex's receipts call it), and Ventoy on the stick is new enough for
`conf_replace` (1.0.66+).
