use foreplay_editor::persona_studio::{FaceBoardPreset, PersonaStudioPanel, PersonaStudioTab};
use foreplay_persona::{
    PersonaToolCommand,
    face_library::{PersonaFaceId, PersonaFacePose},
};

#[test]
fn studio_presents_selected_identity_and_pose_from_the_live_renderer() {
    let mut studio = PersonaStudioPanel::new("Portrait check");
    studio.select_tab(PersonaStudioTab::Face);
    studio
        .dispatch(PersonaToolCommand::SetFaceIdentity {
            identity: PersonaFaceId::Malik,
        })
        .unwrap();
    let malik = studio.session.archetype.identity_hash;
    studio
        .dispatch(PersonaToolCommand::SetFaceIdentity {
            identity: PersonaFaceId::Ellis,
        })
        .unwrap();
    assert_ne!(studio.session.archetype.identity_hash, malik);
    assert!(studio.undo());
    assert_eq!(
        studio.session.archetype.face_identity,
        Some(PersonaFaceId::Malik)
    );
    assert_eq!(studio.session.archetype.identity_hash, malik);
    assert!(studio.redo());
    studio.apply_face_board_preset(FaceBoardPreset::Blink);
    assert_eq!(
        studio.session.expression.raw_expressions,
        PersonaFacePose::Blink.weights()
    );

    let ctx = egui::Context::default();
    let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
    loop {
        let mut frame = ctx.run_ui(egui::RawInput::default(), |ui| studio.draw(ui));
        let observed = frame
            .textures_delta
            .set
            .iter()
            .flat_map(|(_, images)| images)
            .any(|image| image.image.size() == [384, 384]);
        frame.textures_delta.clear();
        if observed {
            break;
        }
        assert!(
            std::time::Instant::now() < until,
            "live portrait did not reach Studio"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}
