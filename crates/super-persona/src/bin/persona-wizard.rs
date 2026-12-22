// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::{env, fs::File, io::Read, path::Path, process::ExitCode};

use foreplay_persona::provider_jobs::ProviderJobLedger;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use super_persona::{
    CharacterSourceProvenance,
    wizard::{PersonaWizard, Stage},
};

const USAGE: &str = "\
persona-wizard init <project.wizard.json> <title>
persona-wizard status <project.wizard.json>
persona-wizard put <project.wizard.json> <revision> <stage> <asset> <origin> <label>
persona-wizard provider-result <project.wizard.json> <revision> <stage> <asset> <ledger.json> <job-id>
persona-wizard review <project.wizard.json> <revision> <stage> <approved|changes-requested|pending>
persona-wizard clear <project.wizard.json> <revision> <stage>
persona-wizard publish <project.wizard.json> <revision> <output.persona.json>

Stages: front, profile, preview, body, face, hair, outfit, assembly.
Origins: local, humanoit, meta_human, tripo, meshy, persona, other.
";

fn parse_enum<T: DeserializeOwned>(name: &str) -> Result<T, String> {
    serde_json::from_value(Value::String(name.to_owned())).map_err(|e| e.to_string())
}

fn revision(value: &str) -> Result<u64, String> {
    value
        .parse()
        .map_err(|_| "revision must be an unsigned integer".into())
}

fn ledger(path: &str) -> Result<ProviderJobLedger, String> {
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|file| file.take(1_048_577).read_to_end(&mut bytes))
        .map_err(|error| error.to_string())?;
    if bytes.len() > 1_048_576 {
        return Err("provider ledger exceeds its size budget".into());
    }
    serde_json::from_slice(&bytes).map_err(|error| error.to_string())
}

fn wizard_status(wizard: PersonaWizard) -> Value {
    let ready = wizard
        .stages
        .get(&Stage::Assembly)
        .is_some_and(|candidate| candidate.review == super_persona::wizard::Review::Approved)
        && wizard.pending_inputs().is_empty();
    json!({
        "pending_inputs": wizard.pending_inputs(),
        "assembly_reviewed": ready,
        "wizard": wizard,
    })
}

fn run(args: &[String]) -> Result<Value, String> {
    #[cfg(all(feature = "provider-http", not(target_arch = "wasm32")))]
    if let Some((provider, action)) = args.first().and_then(|arg| arg.split_once('-')) {
        use super_persona::provider_http::Generator;
        if provider == "nano" {
            return run_nano(args, action);
        }
        let generator = match provider {
            "meshy" => Some(Generator::Meshy),
            "tripo" => Some(Generator::Tripo),
            _ => None,
        };
        if let Some(generator) = generator {
            return run_provider(args, generator, action);
        }
    }
    let result = match args {
        [command, path, title] if command == "init" => {
            PersonaWizard::create(Path::new(path), title)
        }
        [command, path] if command == "status" => PersonaWizard::open(Path::new(path)),
        [command, path, version, stage, asset, origin, label] if command == "put" => {
            PersonaWizard::record_local(
                Path::new(path),
                revision(version)?,
                parse_enum(stage)?,
                Path::new(asset),
                CharacterSourceProvenance {
                    origin: parse_enum(origin)?,
                    label: label.clone(),
                },
            )
        }
        [command, path, version, stage, asset, receipts, job] if command == "provider-result" => {
            PersonaWizard::attach_provider(
                Path::new(path),
                revision(version)?,
                parse_enum(stage)?,
                Path::new(asset),
                &ledger(receipts)?,
                job,
            )
        }
        [command, path, version, stage, decision] if command == "review" => PersonaWizard::review(
            Path::new(path),
            revision(version)?,
            parse_enum(stage)?,
            parse_enum(decision)?,
        ),
        [command, path, version, stage] if command == "clear" => {
            PersonaWizard::clear(Path::new(path), revision(version)?, parse_enum(stage)?)
        }
        [command, path, version, output] if command == "publish" => {
            let document =
                PersonaWizard::publish(Path::new(path), revision(version)?, Path::new(output))
                    .map_err(|error| error.to_string())?;
            return Ok(json!(document));
        }
        _ => return Err(USAGE.into()),
    };
    result.map(wizard_status).map_err(|error| error.to_string())
}

#[cfg(all(feature = "provider-http", not(target_arch = "wasm32")))]
const PROVIDER_USAGE: &str = "\
persona-wizard <meshy|tripo>-plan <project.wizard.json> <job-id> <request.json> <estimated-credits>
persona-wizard <meshy|tripo>-approve <project.wizard.json> <job-id> <review-digest>
persona-wizard <meshy|tripo>-status <project.wizard.json> <job-id>
persona-wizard <meshy|tripo>-submit <project.wizard.json> <job-id> <request.json>
persona-wizard <meshy|tripo>-recover <project.wizard.json> <job-id> <request.json> <remote-task-id>
persona-wizard <meshy|tripo>-poll <project.wizard.json> <job-id>
persona-wizard <meshy|tripo>-download <project.wizard.json> <job-id> <output.glb>

For image-driven jobs, replace prompt with reference_views, e.g. [\"front\",\"left\"].
The selected Wizard references must be approved. Tripo requires front and one profile.
";

#[cfg(all(feature = "provider-http", not(target_arch = "wasm32")))]
const NANO_USAGE: &str = "\
persona-wizard nano-plan <project.wizard.json> <job-id> <request.json> <estimated-us-cents>
persona-wizard nano-approve <project.wizard.json> <job-id> <review-digest>
persona-wizard nano-status <project.wizard.json> <job-id>
persona-wizard nano-submit <project.wizard.json> <job-id> <request.json>
persona-wizard nano-recover <project.wizard.json> <job-id>
persona-wizard nano-export <project.wizard.json> <job-id> <output.png|output.jpg>

Use optional reference_views, e.g. [\"front\",\"right\"], with the prompt to edit from approved references.
";

#[cfg(all(feature = "provider-http", not(target_arch = "wasm32")))]
fn run_nano(args: &[String], action: &str) -> Result<Value, String> {
    use super_persona::provider_http::nano_banana::{NanoBananaClient, NanoBananaJobs};

    let [_, wizard_path, job, tail @ ..] = args else {
        return Err(NANO_USAGE.into());
    };
    let jobs = NanoBananaJobs::open(Path::new(wizard_path)).map_err(|error| error.to_string())?;
    let receipt = match (action, tail) {
        ("plan", [request, estimate]) => jobs.plan(
            job,
            Path::new(request),
            estimate
                .parse()
                .map_err(|_| "estimated US cents must be an unsigned integer")?,
        ),
        ("approve", [review_digest]) => jobs.approve(job, review_digest),
        ("status", []) => jobs.status(job),
        ("submit", [request]) => {
            let key = env::var("GEMINI_API_KEY").map_err(|_| "set GEMINI_API_KEY to submit")?;
            let client = NanoBananaClient::new(&key).map_err(|error| error.to_string())?;
            jobs.submit(&client, job, Path::new(request))
        }
        ("recover", []) => jobs.recover(job),
        ("export", [output]) => jobs.export(job, Path::new(output)),
        _ => return Err(NANO_USAGE.into()),
    }
    .map_err(|error| error.to_string())?;
    serde_json::to_value(receipt).map_err(|error| error.to_string())
}

#[cfg(all(feature = "provider-http", not(target_arch = "wasm32")))]
fn run_provider(
    args: &[String],
    generator: super_persona::provider_http::Generator,
    action: &str,
) -> Result<Value, String> {
    use super_persona::provider_http::{ProviderClient, ProviderHttpError, ProviderJobs};

    let [_, wizard_path, job, tail @ ..] = args else {
        return Err(PROVIDER_USAGE.into());
    };
    let jobs =
        ProviderJobs::open(Path::new(wizard_path), generator).map_err(|error| error.to_string())?;
    let client = || {
        let variable = generator.credential_env();
        let key =
            env::var(variable).map_err(|_| ProviderHttpError::Credential(variable).to_string())?;
        ProviderClient::new(generator, &key).map_err(|error| error.to_string())
    };
    let receipt = match (action, tail) {
        ("plan", [request, estimate]) => jobs.plan(
            job,
            Path::new(request),
            estimate
                .parse()
                .map_err(|_| "estimated credits must be an unsigned integer")?,
        ),
        ("approve", [review_digest]) => jobs.approve(job, review_digest),
        ("status", []) => jobs.status(job),
        ("submit", [request]) => jobs.submit(&client()?, job, Path::new(request)),
        ("recover", [request, task]) => jobs.recover(&client()?, job, Path::new(request), task),
        ("poll", []) => jobs.poll(&client()?, job),
        ("download", [output]) => jobs.download(&client()?, job, Path::new(output)),
        _ => return Err(PROVIDER_USAGE.into()),
    }
    .map_err(|error| error.to_string())?;
    serde_json::to_value(receipt).map_err(|error| error.to_string())
}

fn main() -> ExitCode {
    let args = env::args().skip(1).collect::<Vec<_>>();
    if args
        .first()
        .is_some_and(|arg| ["--help", "-h", "help"].contains(&arg.as_str()))
    {
        print!("{USAGE}");
        #[cfg(all(feature = "provider-http", not(target_arch = "wasm32")))]
        print!("\n{PROVIDER_USAGE}\n{NANO_USAGE}");
        return ExitCode::SUCCESS;
    }
    match run(&args) {
        Ok(result) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&result).expect("wizard result serializes")
            );
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("persona-wizard: {error}");
            ExitCode::FAILURE
        }
    }
}
