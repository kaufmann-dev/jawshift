//! Headless desktop GUI tests driving `JawShiftApp` through `egui_kittest` + `wgpu`.
//! `JAWSHIFT_PICTURES=<folder>` saves what the app looks like.

mod common;

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use eframe::App as _;
use egui::accesskit::Role;
use egui::{Key, Vec2, vec2};
use egui_kittest::{
    Harness,
    kittest::{NodeT as _, Queryable},
};
use glam::DMat3;
use jawshift::{
    app::{JawShiftApp, Stage},
    commands::{Command, execute},
    engine::default_cuts,
    error::CancellationToken,
    geometry::{Geometry, mat3_to_row_major},
    model::{CutGeometry, CutId, Document},
    nifti::write_u8_nifti_gz,
    surfaces::make_surfaces,
};

const SIZE: Vec2 = vec2(1280.0, 860.0);

/// Renders the app and, when asked to, saves the picture.
fn picture(harness: &mut Harness<'_, JawShiftApp>, name: &str) -> image::RgbaImage {
    let picture = harness.render().unwrap();
    if let Some(folder) = std::env::var_os("JAWSHIFT_PICTURES") {
        picture
            .save(Path::new(&folder).join(format!("{name}.png")))
            .unwrap();
    }
    picture
}

fn build_app_empty() -> Harness<'static, JawShiftApp> {
    let mut harness = Harness::builder()
        .with_size(SIZE)
        .wgpu()
        .build_eframe(|cc| JawShiftApp::new(cc, None));
    harness.run_steps(4);
    harness
}

fn build_app_with_document(long_scenario: bool) -> Harness<'static, JawShiftApp> {
    let mut doc = common::make_document();
    if long_scenario {
        execute(
            &mut doc,
            None,
            Command::CreateScenario {
                name: "Bimaxillary Advancement with Counterclockwise Pitch and Genioplasty Plan"
                    .into(),
                source: Some("Scenario 1".into()),
            },
            None,
            None,
        )
        .unwrap();
    }
    let cancel = CancellationToken::new();
    let meshes = make_surfaces(&doc.anatomy, &doc.geometry, None, &cancel).unwrap();
    let mut counts = vec![0u64; 16];
    for &lbl in doc.anatomy.iter() {
        counts[lbl as usize] += 1;
    }

    let mut harness = Harness::builder()
        .with_size(SIZE)
        .wgpu()
        .build_eframe(move |cc| {
            let mut app = JawShiftApp::new(cc, None);
            app.load_document_for_test(doc, meshes, counts);
            app
        });
    harness.run_steps(8);
    harness
}

#[test]
fn launches_empty_with_toolbar_and_stage_tabs() {
    let mut harness = build_app_empty();
    // In the toolbar and on the start card.
    for label in ["Import volume…", "Open project…"] {
        assert_eq!(harness.get_all_by_label(label).count(), 2, "{label}");
    }
    harness.get_by_label("Orient");
    let frame = picture(&mut harness, "empty");
    assert_eq!(frame.dimensions(), (1280, 860));
}

#[test]
fn loaded_document_renders_four_panes_and_toggles_expand_3d() {
    let mut harness = build_app_with_document(false);
    assert!(harness.state().doc.is_some());
    assert!(!harness.state().views.expanded_3d);

    let four_pane = picture(&mut harness, "loaded");
    assert_eq!(four_pane.dimensions(), (1280, 860));

    // Toggle Expand 3D with F11 and restore with Escape.
    harness.key_press(Key::F11);
    harness.run_steps(4);
    assert!(harness.state().views.expanded_3d);
    let expanded = picture(&mut harness, "expanded");
    assert_ne!(four_pane.as_raw(), expanded.as_raw());

    harness.key_press(Key::Escape);
    harness.run_steps(4);
    assert!(!harness.state().views.expanded_3d);
}

#[test]
fn all_four_stages_fit_narrow_sidebar_with_long_names() {
    let mut harness = build_app_with_document(true);
    harness.set_size(vec2(1024.0, 760.0));
    harness.run_steps(4);

    for (label, expected) in [
        ("Orient", Stage::Orient),
        ("Separate", Stage::Separate),
        ("Cut", Stage::Cut),
        ("Move", Stage::Move),
    ] {
        harness.get_by_label(label).click();
        harness.run_steps(6);
        assert_eq!(harness.state().stage, expected);
        // Ensure rendering succeeds cleanly across every stage at compact width.
        let img = picture(&mut harness, &format!("stage-{}", label.to_lowercase()));
        assert_eq!(img.dimensions(), (1024, 760));
    }
}

#[test]
fn dialogs_are_modal_and_keep_typed_text_on_a_backdrop_click() {
    let mut harness = build_app_with_document(false);
    harness.set_size(vec2(920.0, 620.0));
    harness.get_by_label("Move").click();
    harness.run_steps(6);
    let duplicate = harness.get_by_label("Duplicate scenario…");
    duplicate.scroll_to_me();
    harness.run_steps(6);
    harness.get_by_label("Duplicate scenario…").click();
    harness.run_steps(6);
    harness.get_by_label("Scenario name");
    picture(&mut harness, "dialog");

    // A click beside the dialog must not discard the name.
    let beside = egui::pos2(10.0, 600.0);
    harness.hover_at(beside);
    harness.drag_at(beside);
    harness.run_steps(2);
    harness.drop_at(beside);
    harness.run_steps(4);
    assert!(harness.query_by_label("Scenario name").is_some());

    harness.key_press(Key::Escape);
    harness.run_steps(4);
    assert!(harness.query_by_label("Scenario name").is_none());
}

/// Presses the window's close button while the desktop does not draw the window, so only
/// `App::logic` runs. Returns whether the window closes.
fn closes_while_not_drawn(harness: &mut Harness<'_, JawShiftApp>) -> bool {
    let mut input = egui::RawInput::default();
    input
        .viewports
        .entry(egui::ViewportId::ROOT)
        .or_default()
        .events
        .push(egui::ViewportEvent::Close);
    let ctx = harness.ctx.clone();
    let output = ctx.run_logic(&input, |ctx| {
        harness
            .state_mut()
            .logic(ctx, &mut eframe::Frame::_new_kittest());
    });
    !output
        .viewport_commands
        .get(&egui::ViewportId::ROOT)
        .is_some_and(|commands| commands.contains(&egui::ViewportCommand::CancelClose))
}

#[test]
fn closing_a_window_that_is_not_drawn_asks_about_unsaved_changes() {
    let mut harness = build_app_with_document(false);
    harness.state_mut().dirty = false;
    assert!(closes_while_not_drawn(&mut harness));

    harness.state_mut().dirty = true;
    assert!(!closes_while_not_drawn(&mut harness));
    harness.run_steps(4);
    harness.get_by_label("Save changes before closing?");
}

#[derive(Debug)]
struct Dropped(PathBuf);

impl egui::DroppedFile for Dropped {
    fn path(&self) -> &Path {
        &self.0
    }

    fn bytes(&self) -> Result<Vec<u8>, String> {
        std::fs::read(&self.0).map_err(|err| err.to_string())
    }
}

#[test]
fn discarding_for_a_file_that_does_not_open_keeps_the_changes_unsaved() {
    let mut harness = build_app_with_document(false);
    harness.state_mut().dirty = true;
    let missing = tempfile::TempDir::new().unwrap().path().join("gone.nii.gz");
    harness
        .input_mut()
        .dropped_files
        .push(Arc::new(Dropped(missing)));
    harness.run_steps(4);
    harness.get_by_label("Discard").click();
    harness.run_steps(4);
    while harness.state().is_busy() {
        harness.step();
    }
    assert!(harness.state().doc.is_some());
    assert!(harness.state().dirty);
}

#[test]
fn closing_during_a_computation_still_asks_about_unsaved_changes() {
    let mut harness = build_app_with_document(false);
    harness.state_mut().dirty = true;
    // Large enough to still be loading when the dialog is answered.
    let size = 200;
    let geometry = Geometry::new(
        [size; 3],
        [1.0; 3],
        [0.0; 3],
        mat3_to_row_major(DMat3::IDENTITY),
    )
    .unwrap();
    let mut data = vec![0; geometry.voxel_count()];
    data[..size * size * size / 2].fill(1);
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("large.nii.gz");
    write_u8_nifti_gz(&path, &data, &geometry).unwrap();
    harness.state_mut().load_path(path);
    assert!(!closes_while_not_drawn(&mut harness));
    harness.run_steps(4);
    harness.get_by_label("Yes, cancel and close").click();
    harness.run_steps(4);
    while harness.state().is_busy() {
        harness.step();
    }
    assert!(!closes_while_not_drawn(&mut harness));
    harness.run_steps(4);
    harness.get_by_label("Save changes before closing?");
}

/// Clicks into the numeric field `index` and out again without typing.
fn visit_field(harness: &mut Harness<'_, JawShiftApp>, index: usize, beside: &str) {
    let field = harness
        .get_all_by_role(Role::SpinButton)
        .nth(index)
        .unwrap();
    field.click();
    harness.run_steps(4);
    harness.get_by_label(beside).click();
    harness.run_steps(4);
}

#[test]
fn visiting_a_numeric_field_without_typing_changes_nothing() {
    let mut harness = build_app_with_document(false);
    let doc = harness.state_mut().doc.as_mut().unwrap();
    let cut = doc.cuts.get_mut(&CutId::Lefort1).unwrap();
    if let CutGeometry::Lefort { planes, region, .. } = &mut cut.geometry {
        let plane = planes.get_mut("upper").unwrap();
        plane.origin[0] = 12.3456;
        plane.normal = [
            0.0,
            0.123_456_789,
            -(1.0 - 0.123_456_789_f64.powi(2)).sqrt(),
        ];
        region.min[0] = 0.1234;
    }
    let cuts = doc.cuts.clone();
    let revision = doc.revision;

    // The first angle of the head reference frame, which resets the cuts when it changes.
    visit_field(&mut harness, 3, "Orient the skull");
    assert_eq!(harness.state().doc.as_ref().unwrap().revision, revision);

    harness.get_by_label("Cut").click();
    harness.run_steps(6);
    for index in [0, 4, 6] {
        visit_field(&mut harness, index, "Define bone fragments");
        let doc = harness.state().doc.as_ref().unwrap();
        assert_eq!(doc.cuts, cuts, "field {index}");
        assert_eq!(doc.revision, revision, "field {index}");
    }
}

#[test]
fn opening_another_volume_resets_the_editing_region() {
    let mut harness = build_app_with_document(false);
    let geometry = Geometry::new(
        [8, 9, 10],
        [1.0; 3],
        [0.0; 3],
        mat3_to_row_major(DMat3::IDENTITY),
    )
    .unwrap();
    let count = geometry.voxel_count();
    let mut doc = Document::new(
        geometry,
        vec![1; count],
        vec![1; count],
        vec![0; count],
        vec![0; count],
        "small.nii.gz".into(),
    );
    doc.cuts = default_cuts(&doc).unwrap();
    harness
        .state_mut()
        .load_document_for_test(doc, Default::default(), vec![0; 16]);
    harness.run_steps(4);
    harness.get_by_label("Separate").click();
    harness.run_steps(6);
    // Brush diameter, start X, Y, Z, then end X, Y, Z.
    let ends: Vec<_> = harness
        .get_all_by_role(Role::SpinButton)
        .skip(4)
        .take(3)
        .map(|field| field.accesskit_node().numeric_value())
        .collect();
    assert_eq!(ends, [Some(10.0), Some(9.0), Some(8.0)]);
}
