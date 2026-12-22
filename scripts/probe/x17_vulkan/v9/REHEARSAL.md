# Rehearse the x17 Linux boot in a VM (2026-12-22)
Real Ventoy 1.1.19 (sourceforge) on a disk image made like the x17's stick (MBR id a1f12885, exFAT "Ventoy", 4E21-0000), OVMF UEFI, USB storage, no KVM.
- mkventoy.sh IMG SIZE DIR builds the stick from DIR. Needs in /tmp/reh: ventoy-1.1.19/, core.img and vtoyefi.img (unxz of boot/core.img.xz and ventoy/ventoy.disk.img.xz). apt: exfatprogs exfat-fuse fdisk qemu-system-x86 ovmf grub-efi-amd64-bin socat.
- run.sh IMG SECS NAME [SHOT_SECS] boots it; serial in NAME.ser, screens NAME-N.ppm.
- grub.cfg: the standalone GRUB proven here. Build: grub-mkstandalone -O x86_64-efi -o x17vk.efi --modules="part_msdos part_gpt exfat loopback iso9660 linux echo sleep reboot search serial" boot/grub/grub.cfg=grub.cfg
PASSED with a STAND-IN oracle ISO (Ubuntu 6.8 kernel, not the x17's oracle): ventoy.json picks /x17vk.efi after 3 s, GRUB loop-mounts the ISO on the stick, loads its kernel and initramfs plus /x17vk/extra.img, rdinit=/x17init runs, machine reboots. No clicks, no injection/conf_replace/remount plugins.
NOT yet proven: the real oracle kernel/initramfs, the payload, the x17's firmware and GPU.
