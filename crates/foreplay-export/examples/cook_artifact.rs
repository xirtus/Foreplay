// SPDX-License-Identifier: GPL-3.0-only
//! CLI for the Wave I P-03 cook-artifact seed.
//!
//! ```text
//! cargo run -p foreplay-export --example cook_artifact -- canonical <continuum|tessera>
//! cargo run -p foreplay-export --example cook_artifact -- cook <continuum|tessera> \
//!     --recipe <recipe.json> --cache <cache-dir> [--detail full|summary] \
//!     [--compiler-version <version>]
//! cargo run -p foreplay-export --example cook_artifact -- show <cache-dir> <content-address>
//! cargo run -p foreplay-export --example cook_artifact -- last-good <cache-dir> \
//!     <continuum|tessera> <asset-id>
//! ```
//!
//! All commands print one JSON document to stdout. Errors go to stderr with exit
//! code 2. `cook` parses+validates the IR recipe, cooks the seed payload, stores
//! it in the content-addressed cache and advances the last-good pointer.

use std::process::ExitCode;

use foreplay_export::cook_artifact::{
    ContentAddress, CookArtifactCache, CookArtifactError, CookConfig, CookDetail, CookKind,
    CookSettings, cook_continuum_recipe, cook_tessera_recipe,
};
use foreplay_ir::{ContinuumRecipe, TesseraGeometryRecipe};
use serde_json::{Value, json};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<(), CookArtifactError> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(command) = args.first().map(String::as_str) else {
        print_usage();
        return Ok(());
    };
    match command {
        "canonical" => canonical(&args[1..]),
        "cook" => cook(&args[1..]),
        "show" => show(&args[1..]),
        "last-good" => last_good(&args[1..]),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => Err(CookArtifactError::InvalidConfig(format!(
            "unknown command {other:?}; run with --help"
        ))),
    }
}

fn print_usage() {
    println!(
        "cook_artifact canonical <continuum|tessera>\n\
         cook_artifact cook <continuum|tessera> --recipe <json> --cache <dir> [--detail full|summary] [--compiler-version <v>]\n\
         cook_artifact show <cache-dir> <content-address>\n\
         cook_artifact last-good <cache-dir> <continuum|tessera> <asset-id>"
    );
}

fn option(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
        .cloned()
}

fn required<'a>(args: &'a [String], name: &str) -> Result<&'a str, CookArtifactError> {
    args.iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
        .map(String::as_str)
        .ok_or_else(|| CookArtifactError::InvalidConfig(format!("missing required option {name}")))
}

fn kind_arg(args: &[String]) -> Result<CookKind, CookArtifactError> {
    let Some(name) = args.first() else {
        return Err(CookArtifactError::InvalidConfig(
            "missing recipe kind (continuum|tessera)".to_owned(),
        ));
    };
    CookKind::from_short_name(name)
}

fn canonical(args: &[String]) -> Result<(), CookArtifactError> {
    let kind = kind_arg(args)?;
    let json =
        match kind {
            CookKind::ContinuumRecipe => ContinuumRecipe::rain().to_json().map_err(|error| {
                CookArtifactError::InvalidRecipe {
                    kind,
                    message: error.to_string(),
                }
            })?,
            CookKind::TesseraGeometryRecipe => TesseraGeometryRecipe::beech_budget()
                .to_json()
                .map_err(|error| CookArtifactError::InvalidRecipe {
                    kind,
                    message: error.to_string(),
                })?,
        };
    println!("{json}");
    Ok(())
}

fn cook(args: &[String]) -> Result<(), CookArtifactError> {
    let kind = kind_arg(args)?;
    let recipe_path = required(args, "--recipe")?;
    let cache_dir = required(args, "--cache")?;
    let source = std::fs::read_to_string(recipe_path).map_err(|error| CookArtifactError::Io {
        path: std::path::PathBuf::from(recipe_path),
        source: error,
    })?;
    let detail = match option(args, "--detail").as_deref() {
        None | Some("full") => CookDetail::Full,
        Some("summary") => CookDetail::Summary,
        Some(other) => {
            return Err(CookArtifactError::InvalidConfig(format!(
                "unknown --detail {other:?}; expected full or summary"
            )));
        }
    };
    let mut config = match kind {
        CookKind::ContinuumRecipe => CookConfig::continuum(),
        CookKind::TesseraGeometryRecipe => CookConfig::tessera(),
    }
    .with_settings(CookSettings::with_detail(detail));
    if let Some(version) = option(args, "--compiler-version") {
        config = config.with_compiler_version(version);
    }
    let artifact = match kind {
        CookKind::ContinuumRecipe => {
            let recipe = ContinuumRecipe::from_json(&source).map_err(|error| {
                CookArtifactError::InvalidRecipe {
                    kind,
                    message: error.to_string(),
                }
            })?;
            cook_continuum_recipe(&recipe, &config)?
        }
        CookKind::TesseraGeometryRecipe => {
            let recipe = TesseraGeometryRecipe::from_json(&source).map_err(|error| {
                CookArtifactError::InvalidRecipe {
                    kind,
                    message: error.to_string(),
                }
            })?;
            cook_tessera_recipe(&recipe, &config)?
        }
    };

    let cache = CookArtifactCache::open(cache_dir);
    let report = cache.publish(&artifact)?;
    let manifest = &artifact.manifest;
    let detail = artifact.payload_envelope()?.detail;
    let value = json!({
        "command": "cook",
        "kind": manifest.kind.key(),
        "asset_id": manifest.asset_id,
        "source_revision": manifest.source_revision,
        "source_schema": manifest.source_schema,
        "source_digest": manifest.source_digest.to_string(),
        "compiler_id": manifest.compiler_id,
        "compiler_version": manifest.compiler_version,
        "settings_hash": manifest.settings_hash.to_string(),
        "detail": detail,
        "payload_schema": manifest.payload_schema,
        "payload_digest": manifest.payload_digest.to_string(),
        "payload_bytes": manifest.payload_bytes,
        "units": manifest.units.label(),
        "content_address": manifest.content_address.to_string(),
        "store_outcome": report.store.label(),
        "previous_last_good": report.previous_last_good.map(|a| a.to_string()),
        "last_good": report.last_good.to_string(),
        "manifest_path": cache.manifest_path(&manifest.content_address).display().to_string(),
        "payload_path": cache.payload_path(&manifest.payload_digest).display().to_string(),
    });
    println!("{}", pretty(&value)?);
    Ok(())
}

fn show(args: &[String]) -> Result<(), CookArtifactError> {
    let cache_dir = args.first().ok_or_else(|| {
        CookArtifactError::InvalidConfig("missing cache dir for `show`".to_owned())
    })?;
    let address_text = args.get(1).ok_or_else(|| {
        CookArtifactError::InvalidConfig("missing content address for `show`".to_owned())
    })?;
    let address = ContentAddress::parse_prefixed(address_text)?;
    let cache = CookArtifactCache::open(cache_dir);
    let artifact = cache.load(&address)?;
    let envelope = artifact.payload_envelope()?;
    let value = json!({
        "command": "show",
        "verified": true,
        "manifest": artifact.manifest,
        "detail": envelope.detail,
        "recipe_present": envelope.recipe.is_some(),
        "summary_present": envelope.summary.is_some(),
    });
    println!("{}", pretty(&value)?);
    Ok(())
}

fn last_good(args: &[String]) -> Result<(), CookArtifactError> {
    let cache_dir = args.first().ok_or_else(|| {
        CookArtifactError::InvalidConfig("missing cache dir for `last-good`".to_owned())
    })?;
    let kind = args.get(1).ok_or_else(|| {
        CookArtifactError::InvalidConfig("missing recipe kind for `last-good`".to_owned())
    })?;
    let kind = CookKind::from_short_name(kind)?;
    let asset_id = args.get(2).ok_or_else(|| {
        CookArtifactError::InvalidConfig("missing asset id for `last-good`".to_owned())
    })?;
    let cache = CookArtifactCache::open(cache_dir);
    let value = match cache.load_last_good(kind, asset_id)? {
        Some(artifact) => json!({
            "command": "last-good",
            "asset_id": asset_id,
            "last_good": artifact.manifest.content_address.to_string(),
            "verified": true,
            "manifest": artifact.manifest,
        }),
        None => json!({
            "command": "last-good",
            "asset_id": asset_id,
            "last_good": null,
        }),
    };
    println!("{}", pretty(&value)?);
    Ok(())
}

fn pretty(value: &Value) -> Result<String, CookArtifactError> {
    serde_json::to_string_pretty(value).map_err(|error| CookArtifactError::Json(error.to_string()))
}
