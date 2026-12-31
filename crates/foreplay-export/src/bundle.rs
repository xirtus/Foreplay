//! Multi-platform export bundle generation.
//!
//! Produces ready-to-run release bundles for:
//! - Linux / SteamDeck x86_64
//! - Windows x86_64
//! - macOS `.app` bundle (with `LSSupportsGameMode`)
//! - WebGPU browser distribution
//! - SexOS package

use crate::archive::{FpckArchive, FpckError};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Target deployment platform for exported games.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum ExportTarget {
    LinuxSteamDeckX64,
    WindowsX64,
    MacOsAppBundle,
    WebGpuBrowserUrl,
    SexOsPackage,
    ThreeJsWebProject,
}

impl ExportTarget {
    /// Alias for WebGPU / WebAssembly target (`WebGpuBrowserUrl`).
    #[allow(non_upper_case_globals)]
    pub const WebGpuWasm: ExportTarget = ExportTarget::WebGpuBrowserUrl;

    pub fn all() -> &'static [ExportTarget] {
        &[
            Self::LinuxSteamDeckX64,
            Self::WindowsX64,
            Self::MacOsAppBundle,
            Self::WebGpuBrowserUrl,
            Self::SexOsPackage,
            Self::ThreeJsWebProject,
        ]
    }

    pub fn display_name(&self) -> &'static str {
        match self {
            Self::LinuxSteamDeckX64 => "Linux / Steam Deck (x86_64)",
            Self::WindowsX64 => "Windows (x86_64)",
            Self::MacOsAppBundle => "macOS App Bundle (.app)",
            Self::WebGpuBrowserUrl => "WebGPU HTML5 / WebApp",
            Self::SexOsPackage => "SexOS Native Package (.sexpkg)",
            Self::ThreeJsWebProject => "3JSE / Three.js TypeScript Project",
        }
    }
}

/// Source of the native player runner executable embedded into native release bundles.
#[derive(Clone, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum RunnerSource {
    /// No runner binary supplied. Native targets fail with [`ExportError::MissingRunnerBinary`];
    /// web targets (`WebGpuBrowserUrl`, `ThreeJsWebProject`) do not require a native runner.
    #[default]
    None,
    /// Load a compiled native runner executable from disk and validate its binary header.
    BinaryPath(PathBuf),
    /// Use caller-supplied native runner executable bytes and validate their binary header.
    InlineBytes(Vec<u8>),
    /// Embed `std::env::current_exe()` after validating its binary header matches the target.
    CurrentExe,
    /// Explicit opt-in synthetic test stub for unit tests and headless verification gates.
    AllowTestStub,
}

/// Project export configuration.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct ExportConfig {
    pub game_title: String,
    pub package_name: String,
    pub version: String,
    pub main_scene: String,
    pub files: BTreeMap<String, Vec<u8>>,
    pub icon_png: Option<Vec<u8>>,
    #[serde(default)]
    pub runner_source: RunnerSource,
}

impl ExportConfig {
    pub fn new(
        game_title: impl Into<String>,
        package_name: impl Into<String>,
        main_scene: impl Into<String>,
    ) -> Self {
        Self {
            game_title: game_title.into(),
            package_name: package_name.into(),
            version: "1.0.0".into(),
            main_scene: main_scene.into(),
            files: BTreeMap::new(),
            icon_png: None,
            runner_source: RunnerSource::None,
        }
    }

    pub fn with_file(mut self, path: impl Into<String>, data: impl Into<Vec<u8>>) -> Self {
        self.files.insert(path.into(), data.into());
        self
    }

    pub fn with_runner_binary(mut self, path: impl Into<PathBuf>) -> Self {
        self.runner_source = RunnerSource::BinaryPath(path.into());
        self
    }

    pub fn with_runner_bytes(mut self, bytes: impl Into<Vec<u8>>) -> Self {
        self.runner_source = RunnerSource::InlineBytes(bytes.into());
        self
    }

    pub fn with_runner_source(mut self, source: RunnerSource) -> Self {
        self.runner_source = source;
        self
    }
}

/// Produced export bundle containing generated files and the packed `.fpck` archive.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct ExportOutput {
    pub target: ExportTarget,
    pub primary_artifact: String,
    pub archive_bytes: Vec<u8>,
    pub bundle_files: BTreeMap<String, Vec<u8>>,
}

/// Errors produced during export bundle generation.
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error, Serialize, Deserialize)]
pub enum ExportError {
    #[error("archive packaging error: {0}")]
    ArchiveError(#[from] FpckError),
    #[error("invalid export configuration: {0}")]
    InvalidConfig(String),
    #[error("embedded pack error: {0}")]
    EmbeddedPack(String),
    #[error("missing native runner binary for {target:?}: {hint}")]
    MissingRunnerBinary { target: ExportTarget, hint: String },
    #[error("invalid native runner binary for {target:?}: {reason}")]
    InvalidRunnerBinary { target: ExportTarget, reason: String },
}

impl From<foreplay_player::EmbeddedPackError> for ExportError {
    fn from(err: foreplay_player::EmbeddedPackError) -> Self {
        Self::EmbeddedPack(err.to_string())
    }
}

/// Multi-platform game project exporter.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ProjectExporter;

impl ProjectExporter {
    /// Builds a release export bundle for the specified target.
    pub fn export_project(
        config: &ExportConfig,
        target: ExportTarget,
    ) -> Result<ExportOutput, ExportError> {
        if config.game_title.trim().is_empty() {
            return Err(ExportError::InvalidConfig(
                "game title cannot be empty".into(),
            ));
        }
        if config.main_scene.trim().is_empty() {
            return Err(ExportError::InvalidConfig(
                "main scene cannot be empty".into(),
            ));
        }

        // Prepare archive files: ensure project manifest is present
        let mut archive_files = config.files.clone();
        if !archive_files.contains_key("project.foreplay") {
            let manifest = format!(
                "[project]\nname=\"{}\"\nversion=\"{}\"\nmain_scene=\"{}\"\n",
                config.game_title, config.version, config.main_scene
            );
            archive_files.insert("project.foreplay".into(), manifest.into_bytes());
        }

        let archive_bytes = FpckArchive::pack_bytes(&archive_files)?;
        let mut bundle_files = BTreeMap::new();
        let primary_artifact: String;

        match target {
            ExportTarget::LinuxSteamDeckX64 => {
                primary_artifact = "game.x86_64".into();
                bundle_files.insert("game.fpck".into(), archive_bytes.clone());

                let launcher_script = format!(
                    "#!/usr/bin/env bash\n\
                    # Foreplay SteamDeck & Linux launcher for {}\n\
                    export ENABLE_VKB=1\n\
                    export MANGOHUD=1\n\
                    SCRIPT_DIR=\"$(cd \"$(dirname \"${{BASH_SOURCE[0]}}\")\" && pwd)\"\n\
                    exec \"$SCRIPT_DIR/foreplay_runner\" --archive \"$SCRIPT_DIR/game.fpck\" \"$@\"\n",
                    config.game_title
                );
                bundle_files.insert("game.x86_64".into(), launcher_script.clone().into_bytes());
                bundle_files.insert("launch.sh".into(), launcher_script.into_bytes());

                let runner_base = resolve_runner_binary(config, target)?;
                let runner_binary =
                    foreplay_player::embed_pack_trailer(&runner_base, &archive_bytes);
                bundle_files.insert("foreplay_runner".into(), runner_binary);
            }

            ExportTarget::WindowsX64 => {
                primary_artifact = "game.exe".into();
                bundle_files.insert("game.fpck".into(), archive_bytes.clone());

                let batch_launcher = format!(
                    "@echo off\r\n\
                    title {}\r\n\
                    foreplay_runner.exe --archive game.fpck %*\r\n",
                    config.game_title
                );
                bundle_files.insert("game.bat".into(), batch_launcher.into_bytes());
                // Self-contained portable PE executable stamped with FPCKEXEC trailer
                let exe_base = resolve_runner_binary(config, target)?;
                let exe_binary = foreplay_player::embed_pack_trailer(&exe_base, &archive_bytes);
                bundle_files.insert("game.exe".into(), exe_binary);
            }

            ExportTarget::MacOsAppBundle => {
                let app_name = format!("{}.app", sanitize_filename(&config.game_title));
                primary_artifact = app_name.clone();

                let info_plist = format!(
                    "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
                    <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
                    <plist version=\"1.0\">\n\
                    <dict>\n\
                        <key>CFBundlePackageType</key>\n\
                        <string>APPL</string>\n\
                        <key>CFBundleName</key>\n\
                        <string>{}</string>\n\
                        <key>CFBundleDisplayName</key>\n\
                        <string>{}</string>\n\
                        <key>CFBundleIdentifier</key>\n\
                        <string>{}</string>\n\
                        <key>CFBundleVersion</key>\n\
                        <string>{}</string>\n\
                        <key>CFBundleShortVersionString</key>\n\
                        <string>{}</string>\n\
                        <key>CFBundleExecutable</key>\n\
                        <string>launcher</string>\n\
                        <key>NSHighResolutionCapable</key>\n\
                        <true/>\n\
                        <key>LSSupportsGameMode</key>\n\
                        <true/>\n\
                    </dict>\n\
                    </plist>\n",
                    config.game_title,
                    config.game_title,
                    config.package_name,
                    config.version,
                    config.version
                );

                bundle_files.insert(
                    format!("{app_name}/Contents/Info.plist"),
                    info_plist.into_bytes(),
                );

                let launcher_sh = "#!/usr/bin/env bash\n\
                    DIR=\"$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && pwd)\"\n\
                    exec \"$DIR/foreplay_mac\" --archive \"$DIR/../Resources/game.fpck\" \"$@\"\n";
                bundle_files.insert(
                    format!("{app_name}/Contents/MacOS/launcher"),
                    launcher_sh.as_bytes().to_vec(),
                );

                let mac_base = resolve_runner_binary(config, target)?;
                let mac_binary = foreplay_player::embed_pack_trailer(&mac_base, &archive_bytes);
                bundle_files.insert(
                    format!("{app_name}/Contents/MacOS/foreplay_mac"),
                    mac_binary,
                );

                bundle_files.insert(
                    format!("{app_name}/Contents/Resources/game.fpck"),
                    archive_bytes.clone(),
                );

                if let Some(icon) = &config.icon_png {
                    bundle_files.insert(
                        format!("{app_name}/Contents/Resources/icon.png"),
                        icon.clone(),
                    );
                }
            }

            ExportTarget::WebGpuBrowserUrl => {
                primary_artifact = "index.html".into();
                let wasm_bundle =
                    crate::wasm_webgpu::WasmWebGpuPackager::generate_bundle(config, &archive_bytes);
                bundle_files.extend(wasm_bundle);
            }

            ExportTarget::SexOsPackage => {
                let pkg_name = format!("{}.sexpkg", sanitize_filename(&config.game_title));
                primary_artifact = pkg_name.clone();

                let manifest = format!(
                    "[package]\n\
                    name = \"{}\"\n\
                    title = \"{}\"\n\
                    version = \"{}\"\n\
                    entry = \"game.fpck\"\n\
                    runtime = \"foreplay-v1\"\n\
                    capabilities = [\"webgpu\", \"feel-haptics\", \"audio\"]\n",
                    config.package_name, config.game_title, config.version
                );
                bundle_files.insert("sexpkg.toml".into(), manifest.into_bytes());
                bundle_files.insert("game.fpck".into(), archive_bytes.clone());

                let sexos_base = resolve_runner_binary(config, target)?;
                let sexos_binary =
                    foreplay_player::embed_pack_trailer(&sexos_base, &archive_bytes);
                bundle_files.insert("game.bin".into(), sexos_binary.clone());
                bundle_files.insert(format!("{pkg_name}.bin"), sexos_binary);
            }

            ExportTarget::ThreeJsWebProject => {
                primary_artifact = "package.json".into();
                bundle_files.insert("game.fpck".into(), archive_bytes.clone());

                // Attempt to load scene from main_scene in config.files
                let clean_path = config.main_scene.trim_start_matches("res://");
                let scene = if let Some(data) = config
                    .files
                    .get(clean_path)
                    .or_else(|| config.files.get(&config.main_scene))
                {
                    if let Ok(s) = String::from_utf8(data.clone()) {
                        foreplay_ir::IrScene::from_fscn_str(&s)
                            .unwrap_or_else(|_| foreplay_ir::IrScene::new(&config.game_title))
                    } else {
                        foreplay_ir::IrScene::new(&config.game_title)
                    }
                } else {
                    let mut found = None;
                    for (path, data) in &config.files {
                        if path.ends_with(".fscn")
                            && let Ok(s) = String::from_utf8(data.clone())
                            && let Ok(sc) = foreplay_ir::IrScene::from_fscn_str(&s)
                        {
                            found = Some(sc);
                            break;
                        }
                    }
                    found.unwrap_or_else(|| foreplay_ir::IrScene::new(&config.game_title))
                };

                let mut gd_scripts = std::collections::BTreeMap::new();
                let mut ts_scripts = std::collections::BTreeMap::new();

                for (&node_id, node) in &scene.nodes {
                    if let Some(foreplay_ir::IrValue::String(script_path)) = node
                        .properties
                        .get("script")
                        .or_else(|| node.properties.get("gdscript"))
                    {
                        let clean_script = script_path.trim_start_matches("res://");
                        if let Some(bytes) = config
                            .files
                            .get(clean_script)
                            .or_else(|| config.files.get(script_path))
                            && let Ok(src) = String::from_utf8(bytes.clone())
                        {
                            if clean_script.ends_with(".ts") || clean_script.ends_with(".js") {
                                ts_scripts.insert(node_id, src);
                            } else {
                                gd_scripts.insert(node_id, src);
                            }
                        }
                    }
                }

                if gd_scripts.is_empty() && ts_scripts.is_empty() {
                    for (path, bytes) in &config.files {
                        if path.ends_with(".gd")
                            && let Ok(src) = String::from_utf8(bytes.clone())
                        {
                            let target_node = scene
                                .nodes
                                .keys()
                                .next()
                                .copied()
                                .unwrap_or_else(|| foreplay_ir::NodeId::new(1, 1).unwrap());
                            gd_scripts.insert(target_node, src);
                            break;
                        }
                    }
                }

                let opts = foreplay_threejs::ThreeJsExportOptions {
                    project_name: config.game_title.clone(),
                    use_webgpu_renderer: true,
                    include_feel_dev_hud: true,
                    include_atlas_json: true,
                    tone_mapping: foreplay_threejs::ThreeToneMapping::AgX,
                    ..Default::default()
                };

                let bundle = foreplay_threejs::compile_ir_to_threejs_project(
                    &scene,
                    &gd_scripts,
                    &ts_scripts,
                    &opts,
                )
                .map_err(|e| {
                    ExportError::InvalidConfig(format!("Three.js compilation failed: {e}"))
                })?;

                for (filename, content) in bundle.files {
                    bundle_files.insert(filename, content.into_bytes());
                }
            }
        }

        Ok(ExportOutput {
            target,
            primary_artifact,
            archive_bytes,
            bundle_files,
        })
    }
}

/// Validates that a native runner executable has a valid minimum size and platform binary magic.
pub fn validate_runner_binary(target: ExportTarget, bytes: &[u8]) -> Result<(), ExportError> {
    const MIN_RUNNER_BINARY_BYTES: usize = 64;
    if bytes.len() < MIN_RUNNER_BINARY_BYTES {
        return Err(ExportError::InvalidRunnerBinary {
            target,
            reason: format!(
                "runner binary too small ({} bytes; minimum {MIN_RUNNER_BINARY_BYTES} bytes)",
                bytes.len()
            ),
        });
    }

    match target {
        ExportTarget::LinuxSteamDeckX64 | ExportTarget::SexOsPackage => {
            if &bytes[..4] != b"\x7fELF" || bytes[4] != 2 {
                return Err(ExportError::InvalidRunnerBinary {
                    target,
                    reason: "expected ELF64 binary header (magic '\\x7fELF' and EI_CLASS=2)".into(),
                });
            }
            Ok(())
        }
        ExportTarget::WindowsX64 => {
            if &bytes[..2] != b"MZ" {
                return Err(ExportError::InvalidRunnerBinary {
                    target,
                    reason: "expected Windows DOS/PE header starting with 'MZ'".into(),
                });
            }
            let pe_offset =
                u32::from_le_bytes([bytes[0x3c], bytes[0x3d], bytes[0x3e], bytes[0x3f]]) as usize;
            if pe_offset < 0x40 {
                return Err(ExportError::InvalidRunnerBinary {
                    target,
                    reason: format!(
                        "invalid Windows PE e_lfanew offset {pe_offset:#x}: must be >= 0x40"
                    ),
                });
            }
            let pe_end = pe_offset
                .checked_add(4)
                .filter(|&end| end <= bytes.len())
                .ok_or_else(|| ExportError::InvalidRunnerBinary {
                    target,
                    reason: format!(
                        "Windows PE e_lfanew offset {pe_offset:#x} points outside runner buffer ({} bytes)",
                        bytes.len()
                    ),
                })?;
            if &bytes[pe_offset..pe_end] != b"PE\0\0" {
                return Err(ExportError::InvalidRunnerBinary {
                    target,
                    reason: format!(
                        "invalid Windows PE signature at e_lfanew offset {pe_offset:#x}: expected 'PE\\0\\0'"
                    ),
                });
            }
            Ok(())
        }
        ExportTarget::MacOsAppBundle => match &bytes[..4] {
            b"\xcf\xfa\xed\xfe"
            | b"\xfe\xed\xfa\xcf"
            | b"\xca\xfe\xba\xbe"
            | b"\xbe\xba\xfe\xca"
            | b"\xca\xfe\xba\xbf"
            | b"\xbf\xba\xfe\xca" => Ok(()),
            _ => Err(ExportError::InvalidRunnerBinary {
                target,
                reason: "expected 64-bit Mach-O or Fat Universal binary header".into(),
            }),
        },
        ExportTarget::WebGpuBrowserUrl | ExportTarget::ThreeJsWebProject => Ok(()),
    }
}

fn resolve_runner_binary(
    config: &ExportConfig,
    target: ExportTarget,
) -> Result<Vec<u8>, ExportError> {
    match &config.runner_source {
        RunnerSource::None => Err(ExportError::MissingRunnerBinary {
            target,
            hint: format!(
                "supply a compiled native runner for {} via ExportConfig::with_runner_binary, with_runner_bytes, or RunnerSource::CurrentExe (or RunnerSource::AllowTestStub in tests)",
                target.display_name()
            ),
        }),
        RunnerSource::BinaryPath(path) => {
            let bytes = std::fs::read(path).map_err(|e| ExportError::InvalidRunnerBinary {
                target,
                reason: format!("failed to read runner binary at '{}': {e}", path.display()),
            })?;
            validate_runner_binary(target, &bytes)?;
            Ok(bytes)
        }
        RunnerSource::InlineBytes(bytes) => {
            validate_runner_binary(target, bytes)?;
            Ok(bytes.clone())
        }
        RunnerSource::CurrentExe => {
            let exe_path =
                std::env::current_exe().map_err(|e| ExportError::InvalidRunnerBinary {
                    target,
                    reason: format!("failed to resolve current executable path: {e}"),
                })?;
            let bytes = std::fs::read(&exe_path).map_err(|e| ExportError::InvalidRunnerBinary {
                target,
                reason: format!(
                    "failed to read current executable at '{}': {e}",
                    exe_path.display()
                ),
            })?;
            validate_runner_binary(target, &bytes)?;
            Ok(bytes)
        }
        RunnerSource::AllowTestStub => Ok(test_stub_runner_bytes(target)),
    }
}

fn test_stub_runner_bytes(target: ExportTarget) -> Vec<u8> {
    match target {
        ExportTarget::LinuxSteamDeckX64 => b"\x7fELF\x02_FOREPLAY_RUNNER_STUB".to_vec(),
        ExportTarget::WindowsX64 => b"MZ_FOREPLAY_STUB_EXE".to_vec(),
        ExportTarget::MacOsAppBundle => b"\xfe\xed\xfa\xcf_MACH_O_STUB".to_vec(),
        ExportTarget::SexOsPackage => b"\x7fELF\x02_SEXOS_ELF_STUB".to_vec(),
        ExportTarget::WebGpuBrowserUrl | ExportTarget::ThreeJsWebProject => Vec::new(),
    }
}

/// Reads a binary from disk and verifies its embedded `.fpck` package and table of contents.
pub fn verify_self_contained_export_binary(
    exe_path: &std::path::Path,
) -> Result<BTreeMap<String, Vec<u8>>, ExportError> {
    let bytes = std::fs::read(exe_path).map_err(|e| {
        ExportError::EmbeddedPack(format!(
            "failed to read executable at {}: {e}",
            exe_path.display()
        ))
    })?;
    verify_self_contained_export_bytes(&bytes)
}

/// Verifies an in-memory binary containing an embedded `FPCKEXEC` package and table of contents.
pub fn verify_self_contained_export_bytes(
    exe_bytes: &[u8],
) -> Result<BTreeMap<String, Vec<u8>>, ExportError> {
    let pack_bytes =
        foreplay_player::extract_embedded_pack_from_bytes(exe_bytes)?.ok_or_else(|| {
            ExportError::EmbeddedPack("missing FPCKEXEC embedded pack trailer".into())
        })?;
    let files = FpckArchive::unpack_bytes(&pack_bytes)?;
    Ok(files)
}

fn sanitize_filename(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config_without_runner() -> ExportConfig {
        let mut cfg = ExportConfig::new(
            "Cyber Skater",
            "com.foreplay.cyberskater",
            "res://scenes/main.tscn",
        );
        cfg.version = "1.2.0".into();
        cfg.files
            .insert("scenes/main.tscn".into(), b"[node name=\"Main\"]".to_vec());
        cfg.files.insert(
            "scripts/skater.gd".into(),
            b"extends CharacterBody3D".to_vec(),
        );
        cfg.icon_png = Some(vec![137, 80, 78, 71, 13, 10, 26, 10]);
        cfg
    }

    fn test_config() -> ExportConfig {
        test_config_without_runner().with_runner_source(RunnerSource::AllowTestStub)
    }

    fn synthetic_elf64_runner(len: usize) -> Vec<u8> {
        let mut bytes = vec![0u8; len.max(64)];
        bytes[..4].copy_from_slice(b"\x7fELF");
        bytes[4] = 2; // EI_CLASS = ELFCLASS64
        bytes
    }

    fn synthetic_pe_runner(len: usize) -> Vec<u8> {
        let mut bytes = vec![0u8; len.max(128)];
        bytes[..2].copy_from_slice(b"MZ");
        let pe_offset: u32 = 0x40;
        bytes[0x3c..0x40].copy_from_slice(&pe_offset.to_le_bytes());
        bytes[0x40..0x44].copy_from_slice(b"PE\0\0");
        bytes
    }

    fn synthetic_macho_runner(magic: &[u8; 4], len: usize) -> Vec<u8> {
        let mut bytes = vec![0u8; len.max(64)];
        bytes[..4].copy_from_slice(magic);
        bytes
    }

    #[test]
    fn export_all_six_targets() {
        let cfg = test_config();

        for &target in ExportTarget::all() {
            let out = ProjectExporter::export_project(&cfg, target).unwrap();
            assert_eq!(out.target, target);
            assert!(!out.archive_bytes.is_empty());

            // Unpack archive_bytes to verify archive integrity
            let unpacked = FpckArchive::unpack_bytes(&out.archive_bytes).unwrap();
            assert!(unpacked.contains_key("scenes/main.tscn"));
            assert!(unpacked.contains_key("scripts/skater.gd"));
            assert!(unpacked.contains_key("project.foreplay"));

            match target {
                ExportTarget::LinuxSteamDeckX64 => {
                    assert_eq!(out.primary_artifact, "game.x86_64");
                    assert!(out.bundle_files.contains_key("game.x86_64"));
                    assert!(out.bundle_files.contains_key("game.fpck"));
                    let sh = String::from_utf8(out.bundle_files["game.x86_64"].clone()).unwrap();
                    assert!(sh.contains("ENABLE_VKB=1"));
                    assert!(sh.contains("MANGOHUD=1"));
                }
                ExportTarget::WindowsX64 => {
                    assert_eq!(out.primary_artifact, "game.exe");
                    assert!(out.bundle_files.contains_key("game.exe"));
                    assert!(out.bundle_files.contains_key("game.fpck"));
                }
                ExportTarget::MacOsAppBundle => {
                    assert!(out.primary_artifact.ends_with(".app"));
                    let plist_key = format!("{}/Contents/Info.plist", out.primary_artifact);
                    let plist = String::from_utf8(out.bundle_files[&plist_key].clone()).unwrap();
                    assert!(plist.contains("<key>LSSupportsGameMode</key>"));
                    assert!(plist.contains("<true/>"));
                    assert!(plist.contains("<key>CFBundleIdentifier</key>"));
                    assert!(plist.contains("<string>com.foreplay.cyberskater</string>"));
                }
                ExportTarget::WebGpuBrowserUrl => {
                    assert_eq!(out.primary_artifact, "index.html");
                    assert!(out.bundle_files.contains_key("index.html"));
                    assert!(out.bundle_files.contains_key("manifest.json"));
                    assert!(out.bundle_files.contains_key("foreplay_runtime.js"));
                    assert!(out.bundle_files.contains_key("foreplay_player_bg.wasm"));
                    assert!(out.bundle_files.contains_key("foreplay_wasm_loader.js"));
                    assert!(out.bundle_files.contains_key("sw.js"));
                    assert!(out.bundle_files.contains_key("manifest.webmanifest"));
                }
                ExportTarget::SexOsPackage => {
                    assert!(out.primary_artifact.ends_with(".sexpkg"));
                    assert!(out.bundle_files.contains_key("sexpkg.toml"));
                    let manifest =
                        String::from_utf8(out.bundle_files["sexpkg.toml"].clone()).unwrap();
                    assert!(manifest.contains("runtime = \"foreplay-v1\""));
                    assert!(
                        manifest
                            .contains("capabilities = [\"webgpu\", \"feel-haptics\", \"audio\"]")
                    );
                }
                ExportTarget::ThreeJsWebProject => {
                    assert_eq!(out.primary_artifact, "package.json");
                    assert!(out.bundle_files.contains_key("package.json"));
                    assert!(out.bundle_files.contains_key("src/main.ts"));
                    assert!(out.bundle_files.contains_key("src/scene.ts"));
                    assert!(out.bundle_files.contains_key("src/feel.ts"));
                    assert!(out.bundle_files.contains_key("src/scripts/behaviors.ts"));
                    assert!(out.bundle_files.contains_key("src/atlas.json"));
                    assert!(out.bundle_files.contains_key("vite.config.ts"));
                    assert!(out.bundle_files.contains_key("tsconfig.json"));
                    assert!(out.bundle_files.contains_key("index.html"));
                    assert!(out.bundle_files.contains_key("game.fpck"));
                }
            }
        }
    }

    #[test]
    fn windows_export_is_valid_fpckexec_binary() {
        let cfg = test_config();
        let out = ProjectExporter::export_project(&cfg, ExportTarget::WindowsX64).unwrap();
        let exe_bytes = out.bundle_files.get("game.exe").expect("game.exe present");
        let unpacked =
            verify_self_contained_export_bytes(exe_bytes).expect("verification succeeds");
        assert!(unpacked.contains_key("scenes/main.tscn"));
        assert!(unpacked.contains_key("scripts/skater.gd"));
        assert!(unpacked.contains_key("project.foreplay"));
    }

    #[test]
    fn linux_export_contains_valid_fpckexec_runner() {
        let cfg = test_config();
        let out = ProjectExporter::export_project(&cfg, ExportTarget::LinuxSteamDeckX64).unwrap();
        let runner_bytes = out
            .bundle_files
            .get("foreplay_runner")
            .expect("foreplay_runner present");
        let unpacked =
            verify_self_contained_export_bytes(runner_bytes).expect("verification succeeds");
        assert!(unpacked.contains_key("scenes/main.tscn"));
        assert!(unpacked.contains_key("scripts/skater.gd"));
        assert!(unpacked.contains_key("project.foreplay"));
    }

    #[test]
    fn macos_app_contains_valid_fpckexec_binary() {
        let cfg = test_config();
        let out = ProjectExporter::export_project(&cfg, ExportTarget::MacOsAppBundle).unwrap();
        let mac_binary_key = format!("{}/Contents/MacOS/foreplay_mac", out.primary_artifact);
        let mac_bytes = out
            .bundle_files
            .get(&mac_binary_key)
            .expect("foreplay_mac present");
        let unpacked =
            verify_self_contained_export_bytes(mac_bytes).expect("verification succeeds");
        assert!(unpacked.contains_key("scenes/main.tscn"));
        assert!(unpacked.contains_key("scripts/skater.gd"));
        assert!(unpacked.contains_key("project.foreplay"));
    }

    #[test]
    fn sexos_export_contains_valid_fpckexec_binary() {
        let cfg = test_config();
        let out = ProjectExporter::export_project(&cfg, ExportTarget::SexOsPackage).unwrap();
        let bin_bytes = out.bundle_files.get("game.bin").expect("game.bin present");
        let unpacked =
            verify_self_contained_export_bytes(bin_bytes).expect("verification succeeds");
        assert!(unpacked.contains_key("scenes/main.tscn"));
        assert!(unpacked.contains_key("scripts/skater.gd"));
        assert!(unpacked.contains_key("project.foreplay"));
    }

    #[test]
    fn tampered_fpckexec_export_binary_fails_verification() {
        let cfg = test_config();
        let out = ProjectExporter::export_project(&cfg, ExportTarget::WindowsX64).unwrap();
        let mut exe_bytes = out.bundle_files["game.exe"].clone();
        // Tamper with the last byte inside the embedded package section (just before trailer)
        let tamper_offset = exe_bytes.len() - foreplay_player::EMBEDDED_TRAILER_SIZE - 1;
        exe_bytes[tamper_offset] ^= 0xAA;
        let err = verify_self_contained_export_bytes(&exe_bytes).expect_err("tampering detected");
        assert!(matches!(err, ExportError::EmbeddedPack(_)));
    }

    #[test]
    fn verify_self_contained_export_binary_disk_roundtrip() {
        let cfg = test_config();
        let out = ProjectExporter::export_project(&cfg, ExportTarget::LinuxSteamDeckX64).unwrap();
        let runner_bytes = &out.bundle_files["foreplay_runner"];

        let temp_dir = std::env::temp_dir();
        let temp_exe = temp_dir.join(format!(
            "foreplay_test_runner_{}.bin",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&temp_exe, runner_bytes).expect("write temp runner");

        let unpacked =
            verify_self_contained_export_binary(&temp_exe).expect("disk verification succeeds");
        assert!(unpacked.contains_key("scenes/main.tscn"));
        assert!(unpacked.contains_key("scripts/skater.gd"));

        let _ = std::fs::remove_file(&temp_exe);
    }

    #[test]
    fn webgpu_wasm_export_contains_valid_wasm_custom_section() {
        let cfg = test_config();
        let out = ProjectExporter::export_project(&cfg, ExportTarget::WebGpuWasm).unwrap();
        let wasm_bytes = out
            .bundle_files
            .get("foreplay_player_bg.wasm")
            .expect("wasm binary present");
        let unpacked = crate::wasm_webgpu::extract_and_verify_wasm_fpck_section(wasm_bytes)
            .expect("wasm custom section verification succeeds");
        assert!(unpacked.contains_key("scenes/main.tscn"));
        assert!(unpacked.contains_key("scripts/skater.gd"));
        assert!(unpacked.contains_key("project.foreplay"));
    }

    #[test]
    fn webgpu_wasm_target_alias_identity() {
        assert_eq!(ExportTarget::WebGpuWasm, ExportTarget::WebGpuBrowserUrl);
    }

    #[test]
    fn default_none_runner_rejects_native_targets_and_allows_web_targets() {
        let cfg = test_config_without_runner();
        assert_eq!(cfg.runner_source, RunnerSource::None);

        for target in [
            ExportTarget::LinuxSteamDeckX64,
            ExportTarget::WindowsX64,
            ExportTarget::MacOsAppBundle,
            ExportTarget::SexOsPackage,
        ] {
            let err = ProjectExporter::export_project(&cfg, target)
                .expect_err("native target must fail without runner binary");
            assert!(
                matches!(err, ExportError::MissingRunnerBinary { target: t, ref hint } if t == target && !hint.is_empty()),
                "unexpected error for {target:?}: {err:?}"
            );
        }

        for web_target in [
            ExportTarget::WebGpuBrowserUrl,
            ExportTarget::ThreeJsWebProject,
        ] {
            let out = ProjectExporter::export_project(&cfg, web_target)
                .expect("web target should succeed with RunnerSource::None");
            assert_eq!(out.target, web_target);
        }
    }

    #[test]
    fn invalid_config_checked_before_missing_runner_binary() {
        let empty_title = ExportConfig::new("", "com.foreplay.test", "res://main.fscn");
        assert!(matches!(
            ProjectExporter::export_project(&empty_title, ExportTarget::LinuxSteamDeckX64),
            Err(ExportError::InvalidConfig(_))
        ));

        let empty_scene = ExportConfig::new("ValidTitle", "com.foreplay.test", "   ");
        assert!(matches!(
            ProjectExporter::export_project(&empty_scene, ExportTarget::WindowsX64),
            Err(ExportError::InvalidConfig(_))
        ));
    }

    #[test]
    fn invalid_runner_binary_rejects_short_and_wrong_magic() {
        // Too short (< 64 bytes) even with valid prefix
        let short_elf = b"\x7fELF\x02short".to_vec();
        for target in [
            ExportTarget::LinuxSteamDeckX64,
            ExportTarget::WindowsX64,
            ExportTarget::MacOsAppBundle,
            ExportTarget::SexOsPackage,
        ] {
            let cfg = test_config_without_runner().with_runner_bytes(short_elf.clone());
            let err = ProjectExporter::export_project(&cfg, target)
                .expect_err("short runner must be rejected");
            assert!(matches!(
                err,
                ExportError::InvalidRunnerBinary { target: t, .. } if t == target
            ));
        }

        // ELF32 (EI_CLASS = 1) rejected on Linux and SexOS
        let mut elf32 = vec![0u8; 64];
        elf32[..4].copy_from_slice(b"\x7fELF");
        elf32[4] = 1;
        for target in [ExportTarget::LinuxSteamDeckX64, ExportTarget::SexOsPackage] {
            let cfg = test_config_without_runner().with_runner_bytes(elf32.clone());
            assert!(matches!(
                ProjectExporter::export_project(&cfg, target),
                Err(ExportError::InvalidRunnerBinary { target: t, .. }) if t == target
            ));
        }

        // ELF64 rejected on Windows and macOS
        let elf64 = synthetic_elf64_runner(64);
        for target in [ExportTarget::WindowsX64, ExportTarget::MacOsAppBundle] {
            let cfg = test_config_without_runner().with_runner_bytes(elf64.clone());
            assert!(matches!(
                ProjectExporter::export_project(&cfg, target),
                Err(ExportError::InvalidRunnerBinary { target: t, .. }) if t == target
            ));
        }

        // Windows MZ with corrupt PE signature at e_lfanew rejected
        let mut bad_pe = synthetic_pe_runner(128);
        bad_pe[0x40..0x44].copy_from_slice(b"BAD!");
        let bad_pe_cfg = test_config_without_runner().with_runner_bytes(bad_pe);
        assert!(matches!(
            ProjectExporter::export_project(&bad_pe_cfg, ExportTarget::WindowsX64),
            Err(ExportError::InvalidRunnerBinary {
                target: ExportTarget::WindowsX64,
                ..
            })
        ));

        // Windows MZ with e_lfanew == 0, < 0x40, out-of-bounds, or u32::MAX rejected
        for bad_off in [0u32, 0x20u32, 0x1000u32, u32::MAX] {
            let mut bad_off_pe = vec![0u8; 64];
            bad_off_pe[..2].copy_from_slice(b"MZ");
            bad_off_pe[0x3c..0x40].copy_from_slice(&bad_off.to_le_bytes());
            let cfg = test_config_without_runner().with_runner_bytes(bad_off_pe);
            assert!(
                matches!(
                    ProjectExporter::export_project(&cfg, ExportTarget::WindowsX64),
                    Err(ExportError::InvalidRunnerBinary {
                        target: ExportTarget::WindowsX64,
                        ..
                    })
                ),
                "Windows PE e_lfanew={bad_off:#x} must be rejected"
            );
        }

        // 32-bit Mach-O rejected on macOS
        let macho32 = synthetic_macho_runner(b"\xce\xfa\xed\xfe", 64);
        let macho32_cfg = test_config_without_runner().with_runner_bytes(macho32);
        assert!(matches!(
            ProjectExporter::export_project(&macho32_cfg, ExportTarget::MacOsAppBundle),
            Err(ExportError::InvalidRunnerBinary {
                target: ExportTarget::MacOsAppBundle,
                ..
            })
        ));

        // Nonexistent runner BinaryPath rejected
        let missing_path_cfg = test_config_without_runner()
            .with_runner_binary(std::env::temp_dir().join("foreplay_nonexistent_runner_bin"));
        assert!(matches!(
            ProjectExporter::export_project(&missing_path_cfg, ExportTarget::LinuxSteamDeckX64),
            Err(ExportError::InvalidRunnerBinary {
                target: ExportTarget::LinuxSteamDeckX64,
                ..
            })
        ));
    }

    #[test]
    fn valid_inline_runners_embed_and_verify_across_native_targets() {
        // Linux & SexOS ELF64
        let elf64 = synthetic_elf64_runner(96);
        let linux_cfg = test_config_without_runner().with_runner_bytes(elf64.clone());
        let linux_out =
            ProjectExporter::export_project(&linux_cfg, ExportTarget::LinuxSteamDeckX64).unwrap();
        let linux_runner = &linux_out.bundle_files["foreplay_runner"];
        assert!(linux_runner.starts_with(&elf64));
        assert!(verify_self_contained_export_bytes(linux_runner).is_ok());

        let sexos_out =
            ProjectExporter::export_project(&linux_cfg, ExportTarget::SexOsPackage).unwrap();
        assert!(sexos_out.bundle_files["game.bin"].starts_with(&elf64));
        assert!(verify_self_contained_export_bytes(&sexos_out.bundle_files["game.bin"]).is_ok());

        // Windows PE
        let pe = synthetic_pe_runner(128);
        let win_cfg = test_config_without_runner().with_runner_bytes(pe.clone());
        let win_out = ProjectExporter::export_project(&win_cfg, ExportTarget::WindowsX64).unwrap();
        assert!(win_out.bundle_files["game.exe"].starts_with(&pe));
        assert!(verify_self_contained_export_bytes(&win_out.bundle_files["game.exe"]).is_ok());

        // macOS Mach-O 64-bit & Fat Universal magics
        for magic in [
            b"\xcf\xfa\xed\xfe",
            b"\xfe\xed\xfa\xcf",
            b"\xca\xfe\xba\xbe",
            b"\xbe\xba\xfe\xca",
            b"\xca\xfe\xba\xbf",
            b"\xbf\xba\xfe\xca",
        ] {
            let macho = synthetic_macho_runner(magic, 80);
            let mac_cfg = test_config_without_runner().with_runner_bytes(macho.clone());
            let mac_out =
                ProjectExporter::export_project(&mac_cfg, ExportTarget::MacOsAppBundle).unwrap();
            let bin_key = format!("{}/Contents/MacOS/foreplay_mac", mac_out.primary_artifact);
            assert!(mac_out.bundle_files[&bin_key].starts_with(&macho));
            assert!(verify_self_contained_export_bytes(&mac_out.bundle_files[&bin_key]).is_ok());
        }
    }

    #[test]
    fn binary_path_runner_embeds_real_file_and_verifies() {
        let runner_bytes = synthetic_elf64_runner(128);
        let temp_runner = std::env::temp_dir().join(format!(
            "foreplay_runner_input_{}_{}.elf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&temp_runner, &runner_bytes).expect("write runner fixture");

        let cfg = test_config_without_runner().with_runner_binary(&temp_runner);
        let out = ProjectExporter::export_project(&cfg, ExportTarget::LinuxSteamDeckX64).unwrap();
        let embedded = &out.bundle_files["foreplay_runner"];
        assert!(embedded.starts_with(&runner_bytes));

        let unpacked = verify_self_contained_export_bytes(embedded).expect("embedded pack valid");
        assert!(unpacked.contains_key("scenes/main.tscn"));
        assert!(unpacked.contains_key("scripts/skater.gd"));
        assert!(unpacked.contains_key("project.foreplay"));

        let _ = std::fs::remove_file(&temp_runner);
    }

    #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
    #[test]
    fn current_exe_runner_roundtrip_on_host_os() {
        #[cfg(target_os = "macos")]
        let (host_target, mismatched_target) =
            (ExportTarget::MacOsAppBundle, ExportTarget::WindowsX64);
        #[cfg(target_os = "linux")]
        let (host_target, mismatched_target) =
            (ExportTarget::LinuxSteamDeckX64, ExportTarget::WindowsX64);
        #[cfg(target_os = "windows")]
        let (host_target, mismatched_target) =
            (ExportTarget::WindowsX64, ExportTarget::MacOsAppBundle);

        let cfg = test_config_without_runner().with_runner_source(RunnerSource::CurrentExe);
        let out = ProjectExporter::export_project(&cfg, host_target)
            .expect("CurrentExe must succeed for host OS target");

        let embedded_bytes = match host_target {
            ExportTarget::MacOsAppBundle => {
                let key = format!("{}/Contents/MacOS/foreplay_mac", out.primary_artifact);
                &out.bundle_files[&key]
            }
            ExportTarget::LinuxSteamDeckX64 => &out.bundle_files["foreplay_runner"],
            ExportTarget::WindowsX64 => &out.bundle_files["game.exe"],
            _ => unreachable!(),
        };

        let unpacked =
            verify_self_contained_export_bytes(embedded_bytes).expect("host exe pack valid");
        assert!(unpacked.contains_key("scenes/main.tscn"));
        assert!(unpacked.contains_key("scripts/skater.gd"));
        assert!(unpacked.contains_key("project.foreplay"));

        // Mismatched target must fail magic validation
        assert!(matches!(
            ProjectExporter::export_project(&cfg, mismatched_target),
            Err(ExportError::InvalidRunnerBinary { target, .. }) if target == mismatched_target
        ));
    }

    #[test]
    fn sexos_test_stub_uses_elf64_magic() {
        let cfg = test_config();
        let out = ProjectExporter::export_project(&cfg, ExportTarget::SexOsPackage).unwrap();
        assert!(out.bundle_files["game.bin"].starts_with(b"\x7fELF\x02"));
    }

    #[test]
    fn export_config_serde_defaults_runner_source_to_none() {
        let legacy_json = r#"{
            "game_title": "LegacyGame",
            "package_name": "com.foreplay.legacy",
            "version": "1.0.0",
            "main_scene": "res://main.fscn",
            "files": {},
            "icon_png": null
        }"#;
        let cfg: ExportConfig = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(cfg.runner_source, RunnerSource::None);
    }
}
