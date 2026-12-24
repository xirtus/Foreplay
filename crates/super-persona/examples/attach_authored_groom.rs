// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::{env, error::Error, path::Path};

use super_persona::{CharacterDocument, CharacterSourceOrigin, CharacterSourceProvenance};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [document, source, binding, curves] = args.as_slice() else {
        return Err(
            "Use attach_authored_groom NEW.persona.json SOURCE.glb ROOTS.pgbind CURVES.pgdraw"
                .into(),
        );
    };
    let source = Path::new(source);
    let provenance = CharacterSourceProvenance {
        origin: CharacterSourceOrigin::MetaHuman,
        label: source
            .file_stem()
            .ok_or("Missing source label")?
            .to_string_lossy()
            .into_owned(),
    };
    let document = Path::new(document);
    let created = CharacterDocument::create_with_authored_groom(
        document,
        source,
        provenance,
        Path::new(binding),
        Path::new(curves),
    )?;
    println!(
        "{} · Persona revision {}",
        document.display(),
        created.revision()
    );
    Ok(())
}
