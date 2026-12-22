//! Offline Polymour exchange for a topology-locked Persona GLB component.

use std::{
    error::Error,
    ffi::OsString,
    fs::{self, File},
    io::Write,
    path::Path,
};

use foreplay_polyamour::{
    io::import_obj,
    persona_bridge::{
        GroomCardPrimitive, GroomGuideAnchor, GroomGuideId, GroomRootProposal, PersonaSculpt,
        SculptOrigin, SculptProposal, apply_groom_root, attach_secondary_motion, groom_guides,
        inspect_secondary_motion, propose_groom_root,
    },
};

const USAGE: &str = "persona-sculpt list SOURCE.glb
persona-sculpt checkout SOURCE.glb MESH PRIMITIVE REVISION NEW_DIRECTORY
persona-sculpt propose SOURCE.glb CHECKOUT_DIRECTORY EDITED.obj NEW_PROPOSAL.json
persona-sculpt apply SOURCE.glb CURRENT_REVISION PROPOSAL.json NEW_COPY.glb
persona-sculpt groom-list SOURCE.glb
persona-sculpt groom-propose SOURCE.glb REVISION NODE PRIMITIVE CARD TANGENT_M BITANGENT_M NORMAL_M NEW_PROPOSAL.json
persona-sculpt groom-apply SOURCE.glb CURRENT_REVISION PROPOSAL.json NEW_COPY.glb
persona-sculpt tissue-inspect SOURCE.glb
persona-sculpt tissue-attach SOURCE.glb PROFILE.json NEW_COPY.glb";

fn main() -> std::process::ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match run(&args) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn run(args: &[OsString]) -> Result<(), Box<dyn Error>> {
    let command = args.first().and_then(|argument| argument.to_str());
    let paths = args.get(1..).unwrap_or_default();
    match (command, paths) {
        (Some("list"), [source]) => {
            let source = fs::read(source)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&PersonaSculpt::components(&source)?)?
            );
        }
        (Some("checkout"), [source, mesh, primitive, revision, checkout]) => {
            let source = fs::read(source)?;
            let session = PersonaSculpt::open(
                &source,
                mesh.to_string_lossy().parse()?,
                primitive.to_string_lossy().parse()?,
                revision.to_string_lossy().parse()?,
            )?;
            let directory = Path::new(checkout);
            fs::create_dir(directory)?;
            write_new(
                &directory.join("component.obj"),
                session.checkout_obj().as_bytes(),
            )?;
            write_new(
                &directory.join("origin.json"),
                &serde_json::to_vec_pretty(session.origin())?,
            )?;
            println!("{}", directory.join("component.obj").display());
        }
        (Some("propose"), [source, checkout, edited, proposal]) => {
            let source = fs::read(source)?;
            let origin: SculptOrigin =
                serde_json::from_slice(&fs::read(Path::new(checkout).join("origin.json"))?)?;
            let session =
                PersonaSculpt::open(&source, origin.mesh, origin.primitive, origin.revision)?;
            if session.origin() != &origin {
                return Err("The character source changed; check out the current source".into());
            }
            let edited = fs::read_to_string(edited)?;
            if edited
                .lines()
                .filter_map(|line| line.split_whitespace().next())
                .any(|keyword| matches!(keyword, "l" | "p" | "fo" | "curv" | "curv2" | "surf"))
            {
                return Err("Sculpt exchange requires the original triangle connectivity".into());
            }
            let proposal_data = session.propose(&import_obj(&edited)?)?;
            write_new(
                Path::new(proposal),
                &serde_json::to_vec_pretty(&proposal_data)?,
            )?;
            println!("{} changed vertices", proposal_data.offsets.len());
        }
        (Some("apply"), [source, revision, proposal, output]) => {
            let source = fs::read(source)?;
            let revision = revision.to_string_lossy().parse()?;
            let proposal: SculptProposal = serde_json::from_slice(&fs::read(proposal)?)?;
            let session = PersonaSculpt::open(
                &source,
                proposal.origin.mesh,
                proposal.origin.primitive,
                revision,
            )?;
            let edited = session.apply(&source, revision, &proposal)?;
            write_new(Path::new(output), &edited)?;
            println!("{}", Path::new(output).display());
        }
        (Some("groom-list"), [source]) => {
            let guides = groom_guides(&fs::read(source)?)?;
            println!("{}", serde_json::to_string_pretty(&guides)?);
        }
        (
            Some("groom-propose"),
            [
                source,
                revision,
                node,
                primitive,
                card,
                tangent,
                bitangent,
                normal,
                output,
            ],
        ) => {
            let source = fs::read(source)?;
            let guide = GroomGuideId {
                cards: GroomCardPrimitive {
                    node: node.to_string_lossy().parse()?,
                    primitive: primitive.to_string_lossy().parse()?,
                },
                card: card.to_string_lossy().parse()?,
            };
            let anchor = GroomGuideAnchor {
                guide,
                offset_m: [
                    tangent.to_string_lossy().parse()?,
                    bitangent.to_string_lossy().parse()?,
                    normal.to_string_lossy().parse()?,
                ],
            };
            let proposal =
                propose_groom_root(&source, revision.to_string_lossy().parse()?, anchor)?;
            write_new(Path::new(output), &serde_json::to_vec_pretty(&proposal)?)?;
            println!("{}", Path::new(output).display());
        }
        (Some("groom-apply"), [source, revision, proposal, output]) => {
            let source = fs::read(source)?;
            let proposal: GroomRootProposal = serde_json::from_slice(&fs::read(proposal)?)?;
            let edited = apply_groom_root(&source, revision.to_string_lossy().parse()?, &proposal)?;
            write_new(Path::new(output), &edited)?;
            println!("{}", Path::new(output).display());
        }
        (Some("tissue-inspect"), [source]) => {
            let profile = inspect_secondary_motion(&fs::read(source)?)?;
            println!("{}", serde_json::to_string_pretty(&profile)?);
        }
        (Some("tissue-attach"), [source, profile, output]) => {
            let profile = serde_json::from_slice(&fs::read(profile)?)?;
            let edited = attach_secondary_motion(&fs::read(source)?, &profile)?;
            write_new(Path::new(output), &edited)?;
            println!("{}", Path::new(output).display());
        }
        (Some("--help" | "-h"), []) => println!("{USAGE}"),
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn write_new(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = File::create_new(path)?;
    if let Err(error) = file.write_all(bytes) {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(error);
    }
    Ok(())
}
