//! Same replay kernel on native Apple Silicon and a freestanding x86-64 ELF.
#![cfg_attr(target_arch = "x86_64", no_std, no_main)]

mod walk;

#[cfg(target_arch = "aarch64")]
fn main() -> std::io::Result<()> {
    use std::io::{Read, Write};

    let mut bytes = [0; 8192];
    std::io::stdin().read_exact(&mut bytes)?;
    let input =
        std::array::from_fn(|i| i32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()));
    let mut output = [0; 8000];
    walk::replay(&input, &mut output);
    let mut out = std::io::stdout().lock();
    for field in output {
        out.write_all(&field.to_le_bytes())?;
    }
    out.flush()
}

// Unicorn invokes this function using the System V AMD64 calling convention.
// The harness provides aligned, disjoint input and output buffers.
#[cfg(target_arch = "x86_64")]
#[unsafe(no_mangle)]
pub extern "C" fn replay_entry(input: &[i32; 2048], output: &mut [i32; 8000]) {
    walk::replay(input, output);
}

#[cfg(target_arch = "x86_64")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // The host rejects any execution that does not return before the deadline.
    loop {
        core::hint::spin_loop();
    }
}
