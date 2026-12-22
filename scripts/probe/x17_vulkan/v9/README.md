# x17 Vulkan run v9 (12-22): standalone GRUB, no Ventoy plugins

v7/v8 (Ventoy injection + conf_replace + remount) froze twice on the x17 before Linux printed
anything. v9 uses none of those. Ventoy's "control" block starts `/x17vk.efi` (a standalone GRUB,
`grub.cfg` here) after 3 s. GRUB loop-mounts the oracle ISO on the stick
(x17-nouveau-r535-hdmi-v4-AUTO-6.13.8.iso: kernel 6.13.8-artix1-1-x17-r535-v5,
vmlinuz sha256 e20c89fc…5a28, initramfs e98e77b7…17d7) and boots its own kernel, ucode and
initramfs, plus `/x17vk/extra.img` (`build_extra.sh`), with `rdinit=/x17init`.

`extra/x17init` (busybox from the oracle initramfs): 20-min sysrq guard; modules (exfat, loop,
squashfs, overlay, isofs, usb-storage, uas are all in the oracle initramfs); finds the exFAT
partition holding `x17vk/marker` (never the NVMe); writes `x17vk/results/v9-boot-N/started`;
loads i915 + nouveau (NvGspRm=1, firmware from the initramfs) with a synced log line before
each; loop-mounts the ISO's LiveOS/livefs.img over rootfs.img (squashfs, zstd) in a RAM
overlay; switch_root into it and runs `x17vk/autorun.sh` with its bash. reboot/poweroff in the
live root are sysrq wrappers (PID 1 is a shell, not runit).

Oracle facts (read from the ISO 12-22): kernels.cfg default entry "x17 HDMI AUTO" passes
`label=ARTIX_202504 overlay=livefs copytoram=y nouveau.modeset=1 nouveau.config=NvGspRm=1`;
initramfs = uncompressed cpio (modules + 48 MB firmware incl. nvidia/ga104) + zstd cpio
(busybox, kmod, udevd, losetup, switch_root; hooks udev artix artix_loop_mnt).

Arm: `x17vk/ARM-v9.txt` on the stick. Rehearsal: REHEARSAL.md (x17 thread's QEMU kit).
