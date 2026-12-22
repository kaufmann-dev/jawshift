//! Headless desktop GUI tests driving `JawShiftApp` through `egui_kittest` + `wgpu`.
//! `JAWSHIFT_PICTURES=<folder>` saves what the app looks like.

mod common;

use eframe::App as _;
use egui::{Key, Vec2, vec2};
use egui_kittest::{Harness, kittest::Queryable};
use jawshift::{
    app::{JawShiftApp, Stage},
    commands::{Command, execute},
    error::CancellationToken,
    surfaces::make_surfaces,
};

const SIZE: Vec2 = vec2(1280.0, 860.0);

/// Renders the app and, when asked to, saves the picture.
fn picture(harness: &mut Harness<'_, JawShiftApp>, name: &str) -> image::RgbaImage {
    let picture = harness.render().unwrap();
    if let Some(folder) = std::env::var_os("JAWSHIFT_PICTURES") {
        picture
            .save(std::path::Path::new(&folder).join(format!("{name}.png")))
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
