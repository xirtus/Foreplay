//! Executable-relative launcher conventions for portable Persona Studio packages.

use std::path::{Path, PathBuf};

pub const APP_ID: &str = "dev.sexos.persona";

pub fn requested(args: &[String], executable: Option<&Path>) -> bool {
    args.iter().skip(1).any(|arg| arg == "--persona-studio")
        || executable
            .and_then(Path::file_name)
            .and_then(|name| name.to_str())
            .is_some_and(|name| {
                name.eq_ignore_ascii_case("Persona-Studio")
                    || name.eq_ignore_ascii_case("Persona-Studio.exe")
            })
}

pub fn embedded_starter(executable: &Path, portable: bool) -> Option<PathBuf> {
    let bin_folder = executable.parent()?;
    let resources = if portable {
        bin_folder
    } else {
        bin_folder.parent()?
    };
    let starter = resources.join("Resources/PersonaStarter/Starter.glb");
    starter.is_file().then_some(starter)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_persona_flag_or_exact_package_alias_selects_studio() {
        let args = vec!["foreplay-editor".to_owned()];
        assert!(requested(&args, Some(Path::new("Persona-Studio"))));
        assert!(requested(&args, Some(Path::new("persona-studio.EXE"))));
        assert!(!requested(&args, Some(Path::new("Persona-Studio.bak"))));
        assert!(!requested(&args, Some(Path::new("ForeplaySandbox"))));
        assert!(requested(
            &[args[0].clone(), "--persona-studio".to_owned()],
            None
        ));
    }

    #[test]
    fn relocated_portable_and_macos_layouts_find_only_their_local_starter() {
        let root = std::env::temp_dir().join(format!("persona-entry-{}", std::process::id()));
        let relative = "Resources/PersonaStarter/Starter.glb";
        let bundle_contents = root.join("Persona Preview.app/Contents");
        let portable = root.join("Moved Studio");
        for folder in [&bundle_contents, &portable] {
            let file = folder.join(relative);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, "test").unwrap();
        }
        let alias = portable.join("Persona-Studio.exe");
        assert_eq!(
            embedded_starter(&alias, true),
            Some(portable.join(relative))
        );
        assert_eq!(embedded_starter(&alias, false), None);
        let macos = bundle_contents.join("MacOS/ForeplaySandbox");
        assert_eq!(
            embedded_starter(&macos, false),
            Some(bundle_contents.join(relative))
        );
        std::fs::remove_dir_all(root).unwrap();
    }
}
