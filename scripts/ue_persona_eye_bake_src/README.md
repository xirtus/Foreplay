# Unreal DCC eye bake for Persona

This editor-only commandlet uses the installed MetaHuman Creator DCC eye texture graph to bake the actual left and right preview eye materials into two local color PNGs. It creates its materials and graph instances transiently and exports the PNGs into a new folder.

Create a local scratch Unreal project called PersonaEyeBake, add PersonaEyeBake as an editor module, and enable the MetaHumanCharacter and TextureGraph plugins. Put the module source and build rules in Source/PersonaEyeBake and the editor target in Source. Mount the character content using its normal project asset path. Add this to the scratch project's DefaultEngine.ini.

```ini
[ConsoleVariables]
TextureGraph.AllowCommandlets=1
```

Build and run with the installed UE 5.9 editor. Use the actual Creator asset path and an empty local output directory. The rendering RHI is required.

```sh
"$UE_ROOT/Engine/Build/BatchFiles/Mac/Build.sh" PersonaEyeBakeEditor Mac Development \
  "$project/PersonaEyeBake.uproject" -NoHotReload -NoUBA
mkdir "$project/EyeMaps"
"$UE_ROOT/Engine/Binaries/Mac/UnrealEditor-Cmd" "$project/PersonaEyeBake.uproject" \
  -run=PersonaEyeBake -Character=/Game/Tina/MC_Tina.MC_Tina -Out="$project/EyeMaps" \
  -AllowCommandletRendering -RenderOffScreen -unattended -nosplash -nop4 -stdout
```

The commandlet checks that Texture Graph allocated its Blobber before loading the character. If only a rendering RHI is enabled, the default commandlet guard still prevents its texture subsystem from initializing. The graph evaluates the eye object's DCC base color. Persona applies its native eye material and corneal highlights when opening that base color. [Studio eye map import](../../docs/persona/authored-eye-import.md)
