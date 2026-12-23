//! Native cross-platform desktop application (`eframe` + `egui` + `wgpu`).

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use egui::{
    Align, ComboBox, Context, DragValue, FontId, Frame, Key, Layout, Margin, Modifiers, Panel,
    RichText, ScrollArea, TextureHandle, Ui, Vec2, ViewportCommand, vec2,
};
use glam::DVec3;

use crate::{
    aligners::export_aligner_movements,
    commands::{Command, MovementUpdate, ProximalUpdate, RotationUpdate, execute},
    engine::{
        VoxelRoi, default_cuts, fragment_transforms, required_fragment_labels,
        validate_fragment_preview,
    },
    error::{JawShiftError, Result},
    geometry::{frame_from_euler_deg, frame_to_euler_deg},
    history::{Edit, History, MetadataState, SparsePatch, VolumeField},
    jobs::{JobOutput, JobRequest, JobRunner},
    model::{
        ANATOMY_NAMES, BoxRegion, CutGeometry, CutId, CutKind, Document, MeasurementKind,
        MotionTarget, Plane, ProximalId, Scenario, ScenarioMap, anatomy_color, anatomy_name,
        fragment_color,
    },
    prepared::{PreparedGeometry, load_options},
    report::CaseInfo,
    storage::{FileVersion, file_version},
    surfaces::Mesh,
    symmetry::{active_fragment_ids, landmark_results, measurement_results},
    theme,
    ui::{
        self, Button, Icon, Kind, Severity, field_label, full_button, full_button_of, note,
        primary_button, section_card, truncate_ellipsis, vec3_inputs,
    },
    views::{FourViews, SliceTool, ViewEvent},
};

const SCENE_CACHE_BYTES: usize = 768 * 1024 * 1024;
const REMESH_DEBOUNCE: Duration = Duration::from_millis(1200);

#[cfg(target_os = "macos")]
const CMD_KEY: &str = "Cmd";
#[cfg(not(target_os = "macos"))]
const CMD_KEY: &str = "Ctrl";

enum DialogPurpose {
    LoadFile,
    SaveProject,
    ExportImagesFolder,
    ExportLabelmapsFolder,
    ExportAlignersSource,
    ExportAlignersDest { source: PathBuf },
    ExportReport { case: CaseInfo },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Orient,
    Separate,
    Cut,
    Move,
}

impl Stage {
    const ALL: [(Self, &'static str); 4] = [
        (Self::Orient, "Orient"),
        (Self::Separate, "Separate"),
        (Self::Cut, "Cut"),
        (Self::Move, "Move"),
    ];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PickMode {
    Component,
    PlaneOrigin,
    RegionMin,
    RegionMax,
    Confirm,
    SymmetryReference,
    Pivot,
    Landmark,
}

impl PickMode {
    fn label(self) -> &'static str {
        match self {
            Self::Component => "connected piece",
            Self::PlaneOrigin => "plane origin",
            Self::RegionMin => "region minimum",
            Self::RegionMax => "region maximum",
            Self::Confirm => "fragment confirmation",
            Self::SymmetryReference => "symmetry reference",
            Self::Pivot => "pivot",
            Self::Landmark => "landmark",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MotionSelection {
    Target(MotionTarget),
    Proximal(ProximalId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExportFolderKind {
    Labelmaps,
    Images,
}

#[derive(Clone, Debug)]
enum PendingAction {
    ImportDialog,
    OpenDialog,
    LoadPath(PathBuf),
}

enum Modal {
    ConfirmDiscard {
        action: PendingAction,
    },
    ConfirmCloseSave,
    ConfirmCloseBusy,
    ConfirmFrameReset {
        angles: [f64; 3],
    },
    DuplicateScenario {
        name: String,
    },
    ExportFolder {
        kind: ExportFolderKind,
        parent: PathBuf,
        name: String,
    },
    ReportDetails {
        case: CaseInfo,
    },
    Notice {
        title: String,
        body: String,
        is_error: bool,
    },
}

type PendingSeparation = (Arc<Vec<u8>>, BTreeMap<u8, Mesh>, Vec<u64>);

struct CachedSceneEntry {
    key: String,
    fragments: Arc<Vec<u8>>,
    meshes: BTreeMap<u8, Mesh>,
}

impl CachedSceneEntry {
    fn byte_size(&self) -> usize {
        self.fragments.len() + self.meshes.values().map(Mesh::byte_size).sum::<usize>()
    }
}

pub struct JawShiftApp {
    pub doc: Option<Document>,
    pub stage: Stage,
    pub dirty: bool,
    pub views: FourViews,
    pub status: String,
    project_path: Option<PathBuf>,
    project_version: Option<FileVersion>,
    history: History,
    jobs: JobRunner,
    job_progress: Option<(f32, String)>,

    // Loaded & provisional geometry
    loaded_anatomy_meshes: Option<BTreeMap<u8, Mesh>>,
    loaded_fragment_meshes: Option<BTreeMap<u8, Mesh>>,
    anatomy_counts: Option<Vec<u64>>,
    pending_separation: Option<PendingSeparation>,
    pending_fragments: Option<PreparedGeometry>,
    scene_cache: VecDeque<CachedSceneEntry>,
    remesh_deadline: Option<Instant>,

    // Control editing states
    orientation_draft: [f64; 3],
    frame_draft: [f64; 3],
    separate_tool: SliceTool,
    separate_label: u8,
    brush_mm: f64,
    roi_enabled: bool,
    roi_start: [f64; 3],
    roi_end: [f64; 3],

    edited_cut: CutId,
    edited_plane_key: String,
    plane_origin_draft: [f64; 3],
    plane_normal_draft: [f64; 3],
    region_min_draft: [f64; 3],
    region_max_draft: [f64; 3],
    midline_draft: f64,
    confirm_target_label: Option<u8>,

    motion_selection: MotionSelection,
    motion_values_draft: [f64; 6],
    motion_edit_before: Option<ScenarioMap>,

    symmetry_right_draft: f64,
    selected_landmark: String,
    landmark_name_draft: String,
    landmark_fragment_draft: String,
    landmark_point_draft: [f64; 3],
    selected_measurement: String,
    measurement_name_draft: String,
    measurement_kind_draft: MeasurementKind,
    measurement_roles_draft: [String; 4],

    egui_ctx: Context,
    logo: TextureHandle,
    file_dialog: Option<(DialogPurpose, crossbeam_channel::Receiver<Option<PathBuf>>)>,
    pick_mode: Option<PickMode>,
    last_point_lps: Option<DVec3>,
    modal: Option<Modal>,
    after_save_close: bool,
    close_after_cancel: bool,
    allow_close: bool,
}

impl JawShiftApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial_path: Option<PathBuf>) -> Self {
        theme::apply(&cc.egui_ctx);
        let ctx_wake = cc.egui_ctx.clone();
        let wake = Arc::new(move || ctx_wake.request_repaint());
        let mut app = Self {
            doc: None,
            stage: Stage::Orient,
            dirty: false,
            views: FourViews::new(cc.wgpu_render_state.clone()),
            status: "Open a binary bone volume to begin.".into(),
            project_path: None,
            project_version: None,
            history: History::new(),
            jobs: JobRunner::new(Some(wake)),
            job_progress: None,
            loaded_anatomy_meshes: None,
            loaded_fragment_meshes: None,
            anatomy_counts: None,
            pending_separation: None,
            pending_fragments: None,
            scene_cache: VecDeque::new(),
            remesh_deadline: None,
            orientation_draft: [0.0; 3],
            frame_draft: [0.0; 3],
            separate_tool: SliceTool::Navigate,
            separate_label: 2,
            brush_mm: 3.0,
            roi_enabled: false,
            roi_start: [0.0; 3],
            roi_end: [0.0; 3],
            edited_cut: CutId::Lefort1,
            edited_plane_key: "upper".into(),
            plane_origin_draft: [0.0; 3],
            plane_normal_draft: [0.0, 0.0, -1.0],
            region_min_draft: [0.0; 3],
            region_max_draft: [0.0; 3],
            midline_draft: 0.0,
            confirm_target_label: None,
            motion_selection: MotionSelection::Target(MotionTarget::Linked),
            motion_values_draft: [0.0; 6],
            motion_edit_before: None,
            symmetry_right_draft: 0.0,
            selected_landmark: String::new(),
            landmark_name_draft: String::new(),
            landmark_fragment_draft: "mandible".into(),
            landmark_point_draft: [0.0; 3],
            selected_measurement: String::new(),
            measurement_name_draft: String::new(),
            measurement_kind_draft: MeasurementKind::Midline,
            measurement_roles_draft: Default::default(),
            egui_ctx: cc.egui_ctx.clone(),
            logo: ui::load_logo(&cc.egui_ctx),
            file_dialog: None,
            pick_mode: None,
            last_point_lps: None,
            modal: None,
            after_save_close: false,
            close_after_cancel: false,
            allow_close: false,
        };
        if let Some(path) = initial_path {
            app.load_path(path);
        }
        app
    }

    /// Loads an already-constructed `Document` and anatomy surfaces directly (used by UI tests).
    pub fn load_document_for_test(
        &mut self,
        doc: Document,
        anatomy_meshes: BTreeMap<u8, Mesh>,
        anatomy_counts: Vec<u64>,
    ) {
        self.apply_opened(false, None, None, doc, anatomy_meshes, None, anatomy_counts);
    }

    pub fn is_busy(&self) -> bool {
        self.jobs.is_busy() || self.file_dialog.is_some()
    }

    fn spawn_file_dialog(
        &mut self,
        purpose: DialogPurpose,
        future: impl std::future::Future<Output = Option<rfd::FileHandle>> + Send + 'static,
    ) {
        if self.file_dialog.is_some() {
            return;
        }
        let (tx, rx) = crossbeam_channel::bounded(1);
        let ctx = self.egui_ctx.clone();
        std::thread::spawn(move || {
            let path = pollster::block_on(future).map(|handle| handle.path().to_path_buf());
            let _ = tx.send(path);
            ctx.request_repaint();
        });
        self.file_dialog = Some((purpose, rx));
    }

    fn poll_file_dialog(&mut self) {
        // The chosen path waits until a computation that started meanwhile is done.
        if self.jobs.is_busy() {
            return;
        }
        let received = match self.file_dialog.as_ref() {
            Some((_, rx)) => match rx.try_recv() {
                Ok(path) => Some(path),
                Err(crossbeam_channel::TryRecvError::Empty) => return,
                Err(crossbeam_channel::TryRecvError::Disconnected) => Some(None),
            },
            None => return,
        };
        let (purpose, _) = self.file_dialog.take().expect("dialog checked above");
        let path = received.flatten();
        match purpose {
            DialogPurpose::LoadFile => {
                if let Some(path) = path {
                    self.load_path(path);
                }
            }
            DialogPurpose::SaveProject => {
                if let Some(path) = path {
                    self.save_to_path(path);
                } else {
                    self.after_save_close = false;
                }
            }
            DialogPurpose::ExportImagesFolder => {
                if let Some(parent) = path {
                    self.modal = Some(Modal::ExportFolder {
                        kind: ExportFolderKind::Images,
                        parent,
                        name: "jawshift-images".into(),
                    });
                }
            }
            DialogPurpose::ExportLabelmapsFolder => {
                if let Some(parent) = path {
                    self.modal = Some(Modal::ExportFolder {
                        kind: ExportFolderKind::Labelmaps,
                        parent,
                        name: "jawshift-labelmaps".into(),
                    });
                }
            }
            DialogPurpose::ExportAlignersSource => {
                if let Some(source) = path {
                    let future = rfd::AsyncFileDialog::new()
                        .set_title("Export aligner movements")
                        .set_file_name("movements.toml")
                        .add_filter("TOML", &["toml"])
                        .save_file();
                    self.spawn_file_dialog(DialogPurpose::ExportAlignersDest { source }, future);
                }
            }
            DialogPurpose::ExportAlignersDest { source } => {
                if let Some(mut dest) = path {
                    if !dest
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("toml"))
                    {
                        let mut s = dest.into_os_string();
                        s.push(".toml");
                        dest = PathBuf::from(s);
                    }
                    if let Some(doc) = self.doc.as_mut() {
                        match export_aligner_movements(doc, &source, &dest) {
                            Ok(exported) => {
                                self.status =
                                    format!("Aligner movements exported: {}", exported.display());
                            }
                            Err(err) => self.show_error(err.to_string()),
                        }
                    }
                }
            }
            DialogPurpose::ExportReport { case } => {
                if let Some(mut out_path) = path {
                    if !out_path
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("pdf"))
                    {
                        let mut s = out_path.into_os_string();
                        s.push(".pdf");
                        out_path = PathBuf::from(s);
                    }
                    if let (Some(doc), Some(meshes)) =
                        (self.doc.clone(), self.loaded_fragment_meshes.clone())
                    {
                        let rev = doc.revision;
                        let hidden = self.views.hidden_labels();
                        self.submit_job(
                            JobRequest::ExportReport {
                                doc,
                                meshes,
                                hidden,
                                out_path,
                                project_path: self.project_path.clone(),
                                dirty: self.dirty,
                                patient: case.patient.trim().into(),
                                birth_date: case.birth_date.trim().into(),
                                case_id: case.case_id.trim().into(),
                                surgeon: case.surgeon.trim().into(),
                                notes: case.notes.trim().into(),
                            },
                            Some(rev),
                            "Rendering pre-op and planned views for the report…",
                        );
                    }
                }
            }
        }
    }

    pub fn load_path(&mut self, path: PathBuf) {
        let is_jawshift = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("jawshift"));
        let req = if is_jawshift {
            JobRequest::OpenProject { path }
        } else {
            JobRequest::ImportVolume { path }
        };
        self.submit_job(req, None, "Loading volume and extracting display surfaces…");
    }

    fn submit_job(&mut self, request: JobRequest, revision: Option<u64>, status: &str) {
        self.remesh_deadline = None;
        match self.jobs.submit(request, revision) {
            Ok(_) => {
                self.job_progress = Some((0.0, status.to_string()));
                self.status = status.to_string();
            }
            Err(err) => self.show_error(err.to_string()),
        }
    }

    fn show_error(&mut self, message: impl Into<String>) {
        let body = message.into();
        self.after_save_close = false;
        self.status = body.clone();
        self.modal = Some(Modal::Notice {
            title: "JawShift".into(),
            body,
            is_error: true,
        });
    }

    fn show_info(&mut self, title: impl Into<String>, body: impl Into<String>) {
        let body = body.into();
        self.status = body.clone();
        self.modal = Some(Modal::Notice {
            title: title.into(),
            body,
            is_error: false,
        });
    }

    fn update_window_title(&self, ctx: &Context) {
        let title = match &self.doc {
            Some(doc) if self.dirty => format!("JawShift — {} *", doc.source_name),
            Some(doc) => format!("JawShift — {}", doc.source_name),
            None => "JawShift".into(),
        };
        ctx.send_viewport_cmd(ViewportCommand::Title(title));
    }

    fn request_open_or_import(&mut self, action: PendingAction) {
        if self.jobs.is_busy() {
            return;
        }
        if self.dirty {
            self.modal = Some(Modal::ConfirmDiscard { action });
        } else {
            self.execute_pending_action(action);
        }
    }

    fn execute_pending_action(&mut self, action: PendingAction) {
        match action {
            PendingAction::ImportDialog => {
                let future = rfd::AsyncFileDialog::new()
                    .set_title("Import binary bone volume")
                    .add_filter("Binary NIfTI", &["nii", "gz"])
                    .pick_file();
                self.spawn_file_dialog(DialogPurpose::LoadFile, future);
            }
            PendingAction::OpenDialog => {
                let future = rfd::AsyncFileDialog::new()
                    .set_title("Open JawShift project")
                    .add_filter("JawShift project", &["jawshift"])
                    .pick_file();
                self.spawn_file_dialog(DialogPurpose::LoadFile, future);
            }
            PendingAction::LoadPath(path) => self.load_path(path),
        }
    }

    fn trigger_save(&mut self, save_as: bool) {
        if self.is_busy() {
            return;
        }
        self.finish_motion_edit();
        if self.doc.is_none() {
            return;
        }
        if !save_as && let Some(existing) = self.project_path.clone() {
            self.save_to_path(existing);
            return;
        }
        let default_name = self
            .project_path
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("simulation.jawshift");
        let future = rfd::AsyncFileDialog::new()
            .set_title("Save JawShift project")
            .set_file_name(default_name)
            .add_filter("JawShift project", &["jawshift"])
            .save_file();
        self.spawn_file_dialog(DialogPurpose::SaveProject, future);
    }

    fn save_to_path(&mut self, mut path: PathBuf) {
        if self.jobs.is_busy() {
            return;
        }
        let Some(doc) = self.doc.clone() else {
            return;
        };
        if !path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("jawshift"))
        {
            let mut s = path.into_os_string();
            s.push(".jawshift");
            path = PathBuf::from(s);
        }
        let expected_version = if self.project_path.as_ref() == Some(&path) {
            self.project_version.clone()
        } else {
            file_version(&path)
        };
        let rev = doc.revision;
        self.submit_job(
            JobRequest::SaveProject {
                doc,
                path,
                expected_version,
            },
            Some(rev),
            "Saving portable project…",
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_opened(
        &mut self,
        is_import: bool,
        path: Option<PathBuf>,
        version: Option<FileVersion>,
        doc: Document,
        anatomy_meshes: BTreeMap<u8, Mesh>,
        fragment_meshes: Option<BTreeMap<u8, Mesh>>,
        anatomy_counts: Vec<u64>,
    ) {
        self.views.set_document(&doc);
        let has_frags = fragment_meshes.is_some() && doc.fragments.is_some();
        self.loaded_anatomy_meshes = Some(anatomy_meshes.clone());
        self.loaded_fragment_meshes = fragment_meshes.clone();
        self.doc = Some(doc);
        self.project_path = if is_import { None } else { path };
        self.project_version = if is_import { None } else { version };
        self.anatomy_counts = Some(anatomy_counts);
        self.history.clear();
        self.pending_separation = None;
        self.pending_fragments = None;
        self.scene_cache.clear();
        self.pick_mode = None;
        self.last_point_lps = None;
        self.roi_end = [0.0; 3];
        self.dirty = is_import;
        self.stage = Stage::Orient;
        self.cache_active_scene();

        if let Some(doc) = &self.doc {
            if has_frags {
                if let Some(fm) = fragment_meshes {
                    self.views.set_surfaces(doc, fm, true);
                }
            } else {
                self.views.set_surfaces(doc, anatomy_meshes, false);
            }
        }
        self.sync_controls_from_doc();
        self.status = "Volume ready. Source voxels and physical geometry are preserved.".into();
    }

    fn cache_active_scene(&mut self) {
        let Some(doc) = self.doc.as_mut() else {
            return;
        };
        if !doc.cuts_accepted() {
            return;
        }
        let Ok(key) = doc.configuration_key() else {
            return;
        };
        let (Some(fragments), Some(meshes)) = (&doc.fragments, &self.loaded_fragment_meshes) else {
            return;
        };
        if doc.fragments_key.as_deref() != Some(key.as_str()) {
            return;
        }
        self.scene_cache.retain(|e| e.key != key);
        self.scene_cache.push_back(CachedSceneEntry {
            key,
            fragments: Arc::clone(fragments),
            meshes: meshes.clone(),
        });
        while self.scene_cache.len() > 1
            && self
                .scene_cache
                .iter()
                .map(CachedSceneEntry::byte_size)
                .sum::<usize>()
                > SCENE_CACHE_BYTES
        {
            self.scene_cache.pop_front();
        }
    }

    fn run_command(
        &mut self,
        command: Command,
        scenario: Option<String>,
        action_label: Option<&str>,
    ) -> Result<()> {
        self.finish_motion_edit();
        self.cache_active_scene();
        let is_orient = matches!(command, Command::SetOrientation { .. });
        let Some(doc) = self.doc.as_mut() else {
            return Ok(());
        };
        let outcome = execute(
            doc,
            Some(&mut self.history),
            command,
            scenario.as_deref(),
            action_label,
        )?;
        if outcome.changed {
            self.dirty = true;
        }
        if doc.fragments.is_none() {
            self.loaded_fragment_meshes = None;
            self.pending_fragments = None;
            self.views.invalidate_surfaces(true);
        }
        self.sync_controls_from_doc();
        if is_orient && let Some(doc) = &self.doc {
            self.views.profile_view(doc);
        }
        self.activate_scene();
        Ok(())
    }

    fn activate_scene(&mut self) {
        self.pending_fragments = None;
        self.pending_separation = None;
        self.pick_mode = None;
        if let Some(doc) = self.doc.as_mut() {
            let accepted = doc.cuts_accepted();
            let key = if accepted {
                doc.configuration_key().ok()
            } else {
                None
            };
            if !accepted || doc.fragments_key != key {
                doc.fragments = None;
                doc.fragments_key = None;
                self.loaded_fragment_meshes = None;
                self.views.invalidate_surfaces(true);
            }
            if accepted
                && doc.fragments.is_none()
                && let Some(k) = key
                && let Some(pos) = self.scene_cache.iter().position(|e| e.key == k)
            {
                let entry = self.scene_cache.remove(pos).unwrap();
                doc.fragments = Some(Arc::clone(&entry.fragments));
                doc.fragments_key = Some(k);
                self.loaded_fragment_meshes = Some(entry.meshes.clone());
                self.scene_cache.push_back(entry);
            }
        }
        self.sync_controls_from_doc();
        self.on_stage_changed(self.stage);
    }

    fn on_stage_changed(&mut self, next: Stage) {
        self.stage = next;
        self.pick_mode = None;
        self.views.set_tool(SliceTool::Navigate);
        self.views.set_plane(DVec3::ZERO, DVec3::Z, false);

        if let Some(doc) = self.doc.as_mut() {
            let accepted = doc.cuts_accepted();
            if accepted
                && doc.fragments.is_none()
                && next != Stage::Separate
                && !self.jobs.is_busy()
                && let Ok(key) = doc.configuration_key()
            {
                if doc.artifacts.contains_key(&key)
                    && let Ok(options) = load_options(doc)
                {
                    self.submit_job(
                        JobRequest::LoadPrepared { options },
                        None,
                        "Loading saved combination…",
                    );
                } else {
                    let rev = doc.revision;
                    let clone = doc.clone();
                    self.submit_job(
                        JobRequest::PrepareScene { doc: clone },
                        Some(rev),
                        "Preparing this combination once…",
                    );
                }
            }
        }

        self.refresh_displayed_scene();

        if next != Stage::Move {
            self.views.transforms.clear();
        }
        match next {
            Stage::Orient => {}
            Stage::Separate => {
                self.views.set_tool(self.separate_tool);
                self.views.paint_label = self.separate_label;
                self.views.brush_mm = self.brush_mm;
            }
            Stage::Cut => {
                self.sync_cut_controls();
                self.update_cut_plane_gizmo();
            }
            Stage::Move => {
                self.sync_motion_controls();
                self.update_transforms_and_markers();
            }
        }
    }

    fn refresh_displayed_scene(&mut self) {
        let Some(doc) = &self.doc else {
            return;
        };
        let mut mode = doc.fragments.is_some() && self.stage != Stage::Separate;
        let meshes = if self.stage == Stage::Separate
            && let Some((_, m, _)) = &self.pending_separation
        {
            mode = false;
            Some(m.clone())
        } else if self.stage == Stage::Cut
            && let Some(pf) = &self.pending_fragments
        {
            mode = true;
            Some(pf.surfaces.clone())
        } else if mode {
            self.loaded_fragment_meshes.clone()
        } else {
            self.loaded_anatomy_meshes.clone()
        };

        if let Some(m) = meshes {
            self.views.set_surfaces(doc, m, mode);
        } else {
            self.views.set_surfaces(doc, BTreeMap::new(), mode);
            if !self.jobs.is_busy() {
                self.request_surface_refresh();
            }
        }
    }

    fn request_surface_refresh(&mut self) {
        if self.jobs.is_busy() {
            return;
        }
        self.remesh_deadline = None;
        let Some(doc) = &self.doc else {
            return;
        };
        let mode = doc.fragments.is_some() && self.stage != Stage::Separate;
        if (mode && self.loaded_fragment_meshes.is_some())
            || (!mode && self.loaded_anatomy_meshes.is_some())
        {
            self.refresh_displayed_scene();
            return;
        }
        let rev = doc.revision;
        let clone = doc.clone();
        self.submit_job(
            JobRequest::BuildSurfaces {
                doc: clone,
                anatomy_only: !mode,
            },
            Some(rev),
            "Updating 3D display surfaces…",
        );
    }

    fn sync_controls_from_doc(&mut self) {
        let Some(doc) = &self.doc else {
            return;
        };
        let shape = doc.geometry.shape;
        if self.roi_end == [0.0; 3] {
            self.roi_start = [0.0; 3];
            self.roi_end = [shape[2] as f64, shape[1] as f64, shape[0] as f64];
        }
        self.orientation_draft = doc.view_angles;
        self.frame_draft = frame_to_euler_deg(&doc.frame);
        if let Some(sr) = doc.symmetry_right {
            self.symmetry_right_draft = sr;
        }

        // Update confirm_target_label list
        let mut required = required_fragment_labels(doc).unwrap_or_default();
        if self
            .anatomy_counts
            .as_ref()
            .is_some_and(|c| c.get(3).copied().unwrap_or(0) > 0)
        {
            required.insert(5);
        }
        if self
            .confirm_target_label
            .is_none_or(|l| !required.contains(&l))
        {
            self.confirm_target_label = required.iter().next().copied();
        }

        // Keep motion_selection valid for current cuts
        let selected_cuts = &doc.scenario().cut_ids;
        match self.motion_selection {
            MotionSelection::Target(MotionTarget::Chin)
                if !selected_cuts.contains(&CutId::Genio) =>
            {
                self.motion_selection = MotionSelection::Target(MotionTarget::Linked);
            }
            MotionSelection::Proximal(_) if !selected_cuts.contains(&CutId::Bsso) => {
                self.motion_selection = MotionSelection::Target(MotionTarget::Linked);
            }
            MotionSelection::Target(t)
                if !matches!(
                    t,
                    MotionTarget::Linked | MotionTarget::Mandible | MotionTarget::Chin
                ) =>
            {
                let still_active = doc
                    .upper_cuts()
                    .unwrap_or_default()
                    .iter()
                    .any(|cid| cid.to_motion_target() == Some(t));
                if !still_active {
                    self.motion_selection = MotionSelection::Target(MotionTarget::Linked);
                }
            }
            _ => {}
        }

        // Keep landmark/measurement combos synced
        let active_frags = active_fragment_ids(doc).unwrap_or_default();
        if !active_frags.contains(&self.landmark_fragment_draft)
            || matches!(
                self.landmark_fragment_draft.as_str(),
                "excluded" | "unassigned"
            )
        {
            self.landmark_fragment_draft = "mandible".into();
        }
        if !doc
            .scenario()
            .landmarks
            .iter()
            .any(|l| l.name == self.selected_landmark)
        {
            self.selected_landmark = doc
                .scenario()
                .landmarks
                .first()
                .map(|l| l.name.clone())
                .unwrap_or_default();
        }
        if !doc
            .scenario()
            .measurements
            .contains_key(&self.selected_measurement)
        {
            self.selected_measurement = doc
                .scenario()
                .measurements
                .keys()
                .next()
                .cloned()
                .unwrap_or_default();
        }

        self.sync_cut_controls();
        self.sync_motion_controls();
        self.update_transforms_and_markers();
    }

    fn plane_keys_for_cut(&self, cut_id: CutId) -> Vec<(String, String)> {
        let Some(doc) = &self.doc else {
            return Vec::new();
        };
        let Some(cut) = doc.cuts.get(&cut_id) else {
            return Vec::new();
        };
        match &cut.geometry {
            CutGeometry::Bsso { .. } => [
                ("left.front", "Left front"),
                ("left.upper", "Left upper"),
                ("left.sagittal", "Left sagittal"),
                ("right.front", "Right front"),
                ("right.upper", "Right upper"),
                ("right.sagittal", "Right sagittal"),
            ]
            .into_iter()
            .map(|(k, l)| (k.to_string(), l.to_string()))
            .collect(),
            CutGeometry::Lefort { planes, .. } => planes
                .keys()
                .map(|k| {
                    let pretty = k
                        .split('_')
                        .map(|w| {
                            let mut c = w.chars();
                            match c.next() {
                                Some(first) => first.to_uppercase().to_string() + c.as_str(),
                                None => String::new(),
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(" ");
                    (k.clone(), pretty)
                })
                .collect(),
            CutGeometry::Genio { .. } => vec![("plane".into(), "Cut plane".into())],
        }
    }

    fn selected_plane_from_doc(&self) -> Option<Plane> {
        let doc = self.doc.as_ref()?;
        let cut = doc.cuts.get(&self.edited_cut)?;
        match &cut.geometry {
            CutGeometry::Lefort { planes, .. } => planes.get(&self.edited_plane_key).cloned(),
            CutGeometry::Bsso { left, right, .. } => match self.edited_plane_key.as_str() {
                "left.front" => Some(left.front.clone()),
                "left.upper" => Some(left.upper.clone()),
                "left.sagittal" => Some(left.sagittal.clone()),
                "right.front" => Some(right.front.clone()),
                "right.upper" => Some(right.upper.clone()),
                "right.sagittal" => Some(right.sagittal.clone()),
                _ => Some(left.front.clone()),
            },
            CutGeometry::Genio { plane, .. } => Some(plane.clone()),
        }
    }

    fn sync_cut_controls(&mut self) {
        let keys = self.plane_keys_for_cut(self.edited_cut);
        if !keys.iter().any(|(k, _)| k == &self.edited_plane_key)
            && let Some((first, _)) = keys.first()
        {
            self.edited_plane_key = first.clone();
        }
        if let Some(doc) = &self.doc
            && let Some(cut) = doc.cuts.get(&self.edited_cut)
        {
            match &cut.geometry {
                CutGeometry::Lefort { region, .. } | CutGeometry::Genio { region, .. } => {
                    self.region_min_draft = region.min;
                    self.region_max_draft = region.max;
                }
                CutGeometry::Bsso { midline, .. } => {
                    self.midline_draft = *midline;
                }
            }
        }
        if let Some(plane) = self.selected_plane_from_doc() {
            self.plane_origin_draft = plane.origin;
            self.plane_normal_draft = plane.normal;
        }
        self.update_cut_plane_gizmo();
    }

    fn update_cut_plane_gizmo(&mut self) {
        if self.stage != Stage::Cut {
            self.views.set_plane(DVec3::ZERO, DVec3::Z, false);
            return;
        }
        let Some(doc) = &self.doc else {
            return;
        };
        let Some(plane) = self.selected_plane_from_doc() else {
            return;
        };
        let enabled = doc.scenario().cut_ids.contains(&self.edited_cut);
        let origin = doc.plan_to_world(DVec3::from_array(plane.origin));
        let rot = crate::geometry::mat3_from_mat4(doc.frame);
        let normal = rot.transpose() * DVec3::from_array(plane.normal);
        self.views.set_plane(origin, normal, enabled);
    }

    fn commit_plane_edit(&mut self) {
        let Some(doc) = &self.doc else {
            return;
        };
        let n = DVec3::from_array(self.plane_normal_draft);
        if n.length() < 1e-8 || !n.is_finite() {
            self.show_error("A cut plane needs a nonzero normal.");
            self.sync_cut_controls();
            return;
        }
        if self.selected_plane_from_doc().is_some_and(|plane| {
            plane.origin == self.plane_origin_draft && plane.normal == self.plane_normal_draft
        }) {
            return;
        }
        let unit_n = (n / n.length()).to_array();
        let mut geom = doc.cuts[&self.edited_cut].geometry.clone();
        match &mut geom {
            CutGeometry::Lefort { planes, .. } => {
                if let Some(p) = planes.get_mut(&self.edited_plane_key) {
                    p.origin = self.plane_origin_draft;
                    p.normal = unit_n;
                }
            }
            CutGeometry::Bsso { left, right, .. } => {
                let target = match self.edited_plane_key.as_str() {
                    "left.front" => &mut left.front,
                    "left.upper" => &mut left.upper,
                    "left.sagittal" => &mut left.sagittal,
                    "right.front" => &mut right.front,
                    "right.upper" => &mut right.upper,
                    "right.sagittal" => &mut right.sagittal,
                    _ => &mut left.front,
                };
                target.origin = self.plane_origin_draft;
                target.normal = unit_n;
            }
            CutGeometry::Genio { plane, .. } => {
                plane.origin = self.plane_origin_draft;
                plane.normal = unit_n;
            }
        }
        if let Err(err) = self.run_command(
            Command::ReplaceCut {
                cut_id: self.edited_cut,
                geometry: Box::new(geom),
            },
            None,
            Some("Adjust cut plane"),
        ) {
            self.show_error(err.to_string());
            self.sync_cut_controls();
        }
    }

    fn commit_region_edit(&mut self) {
        let Some(doc) = &self.doc else {
            return;
        };
        let mut geom = doc.cuts[&self.edited_cut].geometry.clone();
        match &mut geom {
            CutGeometry::Lefort { region, .. } | CutGeometry::Genio { region, .. } => {
                *region = BoxRegion {
                    min: self.region_min_draft,
                    max: self.region_max_draft,
                };
            }
            CutGeometry::Bsso { midline, .. } => {
                *midline = self.midline_draft;
            }
        }
        if geom == doc.cuts[&self.edited_cut].geometry {
            return;
        }
        if let Err(err) = self.run_command(
            Command::ReplaceCut {
                cut_id: self.edited_cut,
                geometry: Box::new(geom),
            },
            None,
            Some("Adjust cut region"),
        ) {
            self.show_error(err.to_string());
            self.sync_cut_controls();
        }
    }

    fn sync_motion_controls(&mut self) {
        let Some(doc) = &self.doc else {
            return;
        };
        match self.motion_selection {
            MotionSelection::Target(t) => {
                let m = &doc.scenario().motions[&t];
                self.motion_values_draft = [
                    m.translation[0],
                    m.translation[1],
                    -m.translation[2],
                    m.angles[0],
                    m.angles[1],
                    m.angles[2],
                ];
            }
            MotionSelection::Proximal(pid) => {
                let r = &doc.scenario().proximal_rotations[&pid];
                self.motion_values_draft = [0.0, 0.0, 0.0, r.angles[0], r.angles[1], r.angles[2]];
            }
        }
    }

    fn apply_live_motion_draft(&mut self) {
        let Some(doc) = self.doc.as_mut() else {
            return;
        };
        if doc.fragments.is_none() {
            return;
        }
        if self.motion_edit_before.is_none() {
            self.motion_edit_before = Some(doc.scenarios.clone());
        }
        let v = self.motion_values_draft;
        let rot = RotationUpdate {
            pitch: Some(v[3]),
            roll: Some(v[4]),
            yaw: Some(v[5]),
        };
        let active = doc.active_scenario.clone();
        let cmd = match self.motion_selection {
            MotionSelection::Target(target) => {
                let mut targets = BTreeMap::new();
                targets.insert(
                    target,
                    MovementUpdate {
                        translation: Some([v[0], v[1], -v[2]]),
                        pivot: None,
                        rotation: Some(rot),
                    },
                );
                Command::SetMovements { targets }
            }
            MotionSelection::Proximal(pid) => {
                let mut targets = BTreeMap::new();
                targets.insert(
                    pid,
                    ProximalUpdate {
                        pivot: None,
                        rotation: Some(rot),
                    },
                );
                Command::SetProximalRotations { targets }
            }
        };
        if let Ok(outcome) = execute(doc, None, cmd, Some(&active), None)
            && outcome.changed
        {
            self.dirty = true;
        }
        self.update_transforms_and_markers();
    }

    fn finish_motion_edit(&mut self) {
        if let (Some(doc), Some(before_scenarios)) = (&self.doc, self.motion_edit_before.take())
            && before_scenarios != doc.scenarios
        {
            self.history.push(Edit {
                name: "Move fragment".into(),
                patches: Vec::new(),
                before: MetadataState {
                    scenarios: Some(before_scenarios),
                    ..Default::default()
                },
                after: MetadataState {
                    scenarios: Some(doc.scenarios.clone()),
                    ..Default::default()
                },
            });
        }
    }

    fn update_transforms_and_markers(&mut self) {
        let Some(doc) = &self.doc else {
            return;
        };
        let transforms = fragment_transforms(doc).unwrap_or_default();
        self.views.transforms = if doc.fragments.is_some() && self.stage == Stage::Move {
            transforms
        } else {
            BTreeMap::new()
        };

        let (pivot, pivot_set) = match self.motion_selection {
            MotionSelection::Target(t) => {
                let m = &doc.scenario().motions[&t];
                (m.pivot, m.pivot_set)
            }
            MotionSelection::Proximal(pid) => {
                let r = &doc.scenario().proximal_rotations[&pid];
                (r.pivot, r.pivot_set)
            }
        };
        self.views.pivot_lps = if pivot_set {
            Some(doc.plan_to_world(DVec3::from_array(pivot)))
        } else {
            None
        };

        let mut displayed = Vec::new();
        if let Ok(lms) = landmark_results(doc) {
            for lm in lms {
                if lm.status == "valid" {
                    let pt_plan = if self.stage == Stage::Move && doc.fragments.is_some() {
                        lm.moved.unwrap_or(lm.baseline)
                    } else {
                        lm.baseline
                    };
                    displayed.push((lm.name, doc.plan_to_world(DVec3::from_array(pt_plan))));
                }
            }
        }
        self.views.landmarks = displayed;
    }

    fn handle_view_events(&mut self, events: Vec<ViewEvent>) {
        for event in events {
            match event {
                ViewEvent::PointPicked {
                    world_lps,
                    fragment,
                } => self.on_point_picked(DVec3::from_array(world_lps), fragment),
                ViewEvent::StrokeFinished {
                    tool,
                    label,
                    indices,
                } => self.on_stroke_finished(tool, label, indices),
                ViewEvent::PlaneChanged {
                    origin_lps,
                    normal_lps,
                } => self
                    .on_plane_dragged(DVec3::from_array(origin_lps), DVec3::from_array(normal_lps)),
            }
        }
    }

    fn on_plane_dragged(&mut self, origin_lps: DVec3, normal_lps: DVec3) {
        if self.stage != Stage::Cut {
            return;
        }
        if self.jobs.is_busy() {
            self.update_cut_plane_gizmo();
            return;
        }
        let Some(doc) = &self.doc else {
            return;
        };
        let plan_origin = doc.world_to_plan(origin_lps);
        let rot = crate::geometry::mat3_from_mat4(doc.frame);
        let plan_normal = (rot * normal_lps).normalize_or_zero();
        self.plane_origin_draft = plan_origin.to_array();
        self.plane_normal_draft = plan_normal.to_array();
        self.commit_plane_edit();
    }

    fn picked_voxel(
        doc: &Document,
        point_lps: DVec3,
        labels: &[u8],
        actor: Option<u8>,
    ) -> Option<([usize; 3], u8)> {
        let [nz, ny, nx] = doc.geometry.shape;
        let idx = doc.geometry.world_to_index(point_lps);
        let cx = idx.x.round() as isize;
        let cy = idx.y.round() as isize;
        let cz = idx.z.round() as isize;
        if let Some(expected) = actor {
            let mut best: Option<(f64, [usize; 3])> = None;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let (x, y, z) = (cx + dx, cy + dy, cz + dz);
                        if x < 0
                            || y < 0
                            || z < 0
                            || x >= nx as isize
                            || y >= ny as isize
                            || z >= nz as isize
                        {
                            continue;
                        }
                        let flat = doc.geometry.flat_index(z as usize, y as usize, x as usize);
                        if labels[flat] == expected {
                            let w = doc
                                .geometry
                                .index_to_world(DVec3::new(x as f64, y as f64, z as f64));
                            let d = w.distance_squared(point_lps);
                            if best.is_none_or(|(bd, _)| d < bd) {
                                best = Some((d, [x as usize, y as usize, z as usize]));
                            }
                        }
                    }
                }
            }
            best.map(|(_, xyz)| (xyz, expected))
        } else {
            if cx < 0
                || cy < 0
                || cz < 0
                || cx >= nx as isize
                || cy >= ny as isize
                || cz >= nz as isize
            {
                return None;
            }
            let flat = doc
                .geometry
                .flat_index(cz as usize, cy as usize, cx as usize);
            Some(([cx as usize, cy as usize, cz as usize], labels[flat]))
        }
    }

    fn on_point_picked(&mut self, point_lps: DVec3, picked_fragment: Option<u8>) {
        if self.jobs.is_busy() {
            return;
        }
        let Some(doc) = &self.doc else {
            return;
        };
        self.last_point_lps = Some(point_lps);
        let plan = doc.world_to_plan(point_lps).to_array();
        let mode = self.pick_mode;
        match mode {
            Some(PickMode::Component) => {
                let idx = doc.geometry.world_to_index(point_lps);
                let xyz = [idx.x.round(), idx.y.round(), idx.z.round()];
                let clone = doc.clone();
                let rev = doc.revision;
                self.submit_job(
                    JobRequest::SelectComponent {
                        doc: clone,
                        xyz,
                        label: self.separate_label,
                    },
                    Some(rev),
                    "Finding connected bone component…",
                );
                return;
            }
            Some(PickMode::PlaneOrigin) => {
                self.plane_origin_draft = plan;
                self.commit_plane_edit();
            }
            Some(PickMode::RegionMin) => {
                if self.edited_cut == CutId::Bsso {
                    self.status = "BSSO uses a midline and three planes per side.".into();
                } else {
                    self.region_min_draft = plan;
                    self.commit_region_edit();
                }
            }
            Some(PickMode::RegionMax) => {
                if self.edited_cut == CutId::Bsso {
                    self.status = "BSSO uses a midline and three planes per side.".into();
                } else {
                    self.region_max_draft = plan;
                    self.commit_region_edit();
                }
            }
            Some(PickMode::Confirm) => {
                let Some(pf) = &self.pending_fragments else {
                    self.status = "Preview fragments before confirming pieces.".into();
                    return;
                };
                let Some(expected) = self.confirm_target_label else {
                    self.status = "Select a fragment to confirm.".into();
                    return;
                };
                let Some((xyz, actual)) =
                    Self::picked_voxel(doc, point_lps, &pf.fragments, picked_fragment)
                else {
                    self.status = "Pick inside the fragment or on its displayed surface.".into();
                    return;
                };
                let names = doc.fragment_names().unwrap_or_default();
                if actual != expected {
                    self.status = format!(
                        "That point is {}; select a point inside {}.",
                        names
                            .get(&actual)
                            .map(String::as_str)
                            .unwrap_or("background"),
                        names
                            .get(&expected)
                            .map(String::as_str)
                            .unwrap_or("fragment")
                    );
                    return;
                }
                let descriptors = doc.fragment_descriptors().unwrap_or_default();
                let frag_id = descriptors[&expected].id.clone();
                let voxel_plan = doc
                    .world_to_plan(doc.geometry.index_to_world(DVec3::new(
                        xyz[0] as f64,
                        xyz[1] as f64,
                        xyz[2] as f64,
                    )))
                    .to_array();
                let active = doc.active_scenario.clone();
                // Keep pending_fragments intact across confirmation pick!
                let pending_backup = self.pending_fragments.take();
                let _ = self.run_command(
                    Command::ConfirmFragment {
                        fragment: frag_id,
                        point: voxel_plan,
                    },
                    Some(active),
                    Some("Confirm fragment"),
                );
                self.pending_fragments = pending_backup;
                self.refresh_displayed_scene();
            }
            Some(PickMode::SymmetryReference) => {
                if let Err(err) = self.run_command(
                    Command::SetSymmetryReference {
                        right: None,
                        point: Some(plan),
                    },
                    None,
                    None,
                ) {
                    self.show_error(err.to_string());
                }
            }
            Some(PickMode::Pivot) => {
                let active = doc.active_scenario.clone();
                match self.motion_selection {
                    MotionSelection::Proximal(pid) => {
                        let Some(frags) = &doc.fragments else {
                            self.status = "Accept fragments before setting a pivot.".into();
                            return;
                        };
                        let ok = Self::picked_voxel(doc, point_lps, frags, picked_fragment)
                            .is_some_and(|(_, lbl)| lbl == pid.label());
                        if !ok {
                            self.status =
                                "Pick a condyle point on the selected proximal segment.".into();
                            return;
                        }
                        let mut targets = BTreeMap::new();
                        targets.insert(
                            pid,
                            ProximalUpdate {
                                pivot: Some(plan),
                                rotation: None,
                            },
                        );
                        if let Err(err) = self.run_command(
                            Command::SetProximalRotations { targets },
                            Some(active),
                            Some("Place pivot"),
                        ) {
                            self.show_error(err.to_string());
                        }
                    }
                    MotionSelection::Target(target) => {
                        let mut targets = BTreeMap::new();
                        targets.insert(
                            target,
                            MovementUpdate {
                                translation: None,
                                pivot: Some(plan),
                                rotation: None,
                            },
                        );
                        if let Err(err) = self.run_command(
                            Command::SetMovements { targets },
                            Some(active),
                            Some("Place pivot"),
                        ) {
                            self.show_error(err.to_string());
                        }
                    }
                }
            }
            Some(PickMode::Landmark) => {
                let Some(frags) = &doc.fragments else {
                    self.status = "Accept fragments before adding measurement landmarks.".into();
                    return;
                };
                let Some((_, frag_label)) =
                    Self::picked_voxel(doc, point_lps, frags, picked_fragment)
                else {
                    self.status = "Pick a bone fragment for a measurement landmark.".into();
                    return;
                };
                if frag_label == 0 {
                    self.status = "Pick a bone fragment for a measurement landmark.".into();
                    return;
                }
                let descriptors = doc.fragment_descriptors().unwrap_or_default();
                let frag_id = descriptors[&frag_label].id.clone();
                let name = if self.landmark_name_draft.trim().is_empty() {
                    format!("Point {}", doc.scenario().landmarks.len() + 1)
                } else {
                    self.landmark_name_draft.trim().to_string()
                };
                let active = doc.active_scenario.clone();
                if let Err(err) = self.run_command(
                    Command::SetLandmark {
                        name: name.clone(),
                        fragment: Some(frag_id.clone()),
                        point: Some(plan),
                        remove: false,
                    },
                    Some(active),
                    Some("Add landmark"),
                ) {
                    self.show_error(err.to_string());
                } else {
                    self.selected_landmark = name.clone();
                    self.landmark_name_draft = name;
                    self.landmark_fragment_draft = frag_id;
                    self.landmark_point_draft = plan;
                }
            }
            None => {
                self.status = format!(
                    "Planning coordinates: R {:.2}, A {:.2}, S {:.2} mm",
                    plan[0], plan[1], plan[2]
                );
            }
        }
        if mode.is_some() {
            self.pick_mode = None;
            self.views.set_tool(if self.stage == Stage::Separate {
                self.separate_tool
            } else {
                SliceTool::Navigate
            });
        }
    }

    fn on_stroke_finished(&mut self, tool: SliceTool, label: u8, mut indices: Vec<u32>) {
        if self.jobs.is_busy() || self.stage != Stage::Separate {
            return;
        }
        let Some(doc) = &self.doc else {
            return;
        };
        indices.sort_unstable();
        indices.dedup();
        indices.retain(|&i| doc.source[i as usize] != 0);
        if indices.is_empty() {
            return;
        }
        match tool {
            SliceTool::Seed | SliceTool::Unseed => {
                if tool == SliceTool::Seed && label == 1 {
                    self.status = "Choose skull, mandible or excluded material for a seed.".into();
                    return;
                }
                let val = if tool == SliceTool::Unseed { 0 } else { label };
                self.apply_array_edit("Paint seeds", VolumeField::Seeds, indices, val);
            }
            SliceTool::Barrier | SliceTool::Unbarrier => {
                let val = u8::from(tool == SliceTool::Barrier);
                self.apply_array_edit("Edit barrier", VolumeField::Barriers, indices, val);
            }
            SliceTool::Paint | SliceTool::Erase | SliceTool::Polygon => {
                let val = if tool == SliceTool::Erase { 1 } else { label };
                self.apply_array_edit("Assign bone", VolumeField::Anatomy, indices, val);
            }
            _ => {}
        }
    }

    fn apply_array_edit(&mut self, name: &str, field: VolumeField, indices: Vec<u32>, value: u8) {
        let Some(doc) = self.doc.as_mut() else {
            return;
        };
        let mut kept_idx = Vec::new();
        let mut before_vals = Vec::new();
        let mut after_vals = Vec::new();
        match field {
            VolumeField::Anatomy => {
                for idx in indices {
                    let prev = doc.anatomy[idx as usize];
                    if prev != value {
                        kept_idx.push(idx);
                        before_vals.push(prev);
                        after_vals.push(value);
                    }
                }
            }
            VolumeField::Seeds => {
                for idx in indices {
                    let prev = doc.seeds[idx as usize];
                    if prev != value {
                        kept_idx.push(idx);
                        before_vals.push(prev);
                        after_vals.push(value);
                    }
                }
            }
            VolumeField::Barriers => {
                for idx in indices {
                    let prev = doc.barriers[idx as usize];
                    if prev != value {
                        kept_idx.push(idx);
                        before_vals.push(prev);
                        after_vals.push(value);
                    }
                }
            }
        }
        if kept_idx.is_empty() {
            return;
        }

        let meta_before = if field == VolumeField::Anatomy {
            MetadataState {
                cuts: Some(doc.cuts.clone()),
                scenarios: Some(doc.scenarios.clone()),
                reviews: Some(doc.reviews.clone()),
                ..Default::default()
            }
        } else {
            MetadataState::default()
        };

        match field {
            VolumeField::Anatomy => {
                let target = Arc::make_mut(&mut doc.anatomy);
                for (&i, &v) in kept_idx.iter().zip(after_vals.iter()) {
                    target[i as usize] = v;
                }
                if let Some(counts) = self.anatomy_counts.as_mut() {
                    for (&b, &a) in before_vals.iter().zip(after_vals.iter()) {
                        counts[b as usize] = counts[b as usize].saturating_sub(1);
                        counts[a as usize] += 1;
                    }
                }
                self.loaded_anatomy_meshes = None;
                self.invalidate_all_anatomy();
            }
            VolumeField::Seeds => {
                for (&i, &v) in kept_idx.iter().zip(after_vals.iter()) {
                    doc.seeds[i as usize] = v;
                }
                self.pending_separation = None;
            }
            VolumeField::Barriers => {
                for (&i, &v) in kept_idx.iter().zip(after_vals.iter()) {
                    doc.barriers[i as usize] = v;
                }
                self.pending_separation = None;
            }
        }

        let doc = self.doc.as_mut().unwrap();
        let meta_after = if field == VolumeField::Anatomy {
            MetadataState {
                cuts: Some(doc.cuts.clone()),
                scenarios: Some(doc.scenarios.clone()),
                reviews: Some(doc.reviews.clone()),
                ..Default::default()
            }
        } else {
            MetadataState::default()
        };
        doc.revision += 1;
        self.dirty = true;
        self.history.push(Edit {
            name: name.into(),
            patches: vec![SparsePatch {
                field,
                indices: kept_idx,
                before: before_vals,
                after: after_vals,
            }],
            before: meta_before,
            after: meta_after,
        });
        self.views.invalidate_slices();
        self.status = "Edit applied. Refresh 3D surfaces when ready.".into();
        if field == VolumeField::Anatomy {
            self.remesh_deadline = Some(Instant::now() + REMESH_DEBOUNCE);
        }
    }

    fn invalidate_all_anatomy(&mut self) {
        if let Some(doc) = self.doc.as_mut() {
            for cut in doc.cuts.values_mut() {
                cut.confirmations.clear();
                cut.accepted = false;
                cut.revision += 1;
            }
            for sc in doc.scenarios.values_mut() {
                sc.landmarks.clear();
            }
            doc.anatomy_revision += 1;
            doc.reviews.clear();
            doc.fragments = None;
            doc.fragments_key = None;
        }
        self.scene_cache.clear();
        self.loaded_fragment_meshes = None;
        self.pending_fragments = None;
        self.pending_separation = None;
        self.views.invalidate_surfaces(true);
        self.views.transforms.clear();
    }

    fn undo_or_redo(&mut self, forward: bool) {
        if self.jobs.is_busy() || self.doc.is_none() {
            return;
        }
        self.finish_motion_edit();
        let Some(peek) = self.history.peek(forward) else {
            return;
        };
        let orient_only = peek.is_orientation_only();
        let anat_changed = peek.changes_anatomy();
        let replaced_anat = peek.before.anatomy.is_some();
        let anat_patches: Vec<(Vec<u8>, Vec<u8>)> = peek
            .patches
            .iter()
            .filter(|p| p.field == VolumeField::Anatomy)
            .map(|p| (p.before.clone(), p.after.clone()))
            .collect();

        let doc = self.doc.as_mut().unwrap();
        if !self.history.apply(doc, forward) {
            return;
        }
        self.dirty = true;
        if orient_only {
            self.sync_controls_from_doc();
            if let Some(d) = &self.doc {
                self.views.profile_view(d);
            }
            return;
        }
        if anat_changed {
            self.loaded_anatomy_meshes = None;
            if replaced_anat {
                self.anatomy_counts = None;
            } else if let Some(counts) = self.anatomy_counts.as_mut() {
                for (before, after) in anat_patches {
                    for (b, a) in before.into_iter().zip(after) {
                        if forward {
                            counts[b as usize] = counts[b as usize].saturating_sub(1);
                            counts[a as usize] += 1;
                        } else {
                            counts[a as usize] = counts[a as usize].saturating_sub(1);
                            counts[b as usize] += 1;
                        }
                    }
                }
            }
        }
        if self.doc.as_ref().is_some_and(|d| d.fragments.is_none()) {
            self.loaded_fragment_meshes = None;
            self.views.invalidate_surfaces(true);
        }
        self.pending_fragments = None;
        self.pending_separation = None;
        self.views.invalidate_slices();
        self.activate_scene();
    }

    fn poll_jobs(&mut self, ctx: &Context) {
        let (progress, finished) = self.jobs.poll();
        if let Some((frac, msg)) = progress {
            self.job_progress = Some((frac, msg.clone()));
            self.status = msg;
        }
        if let Some((job_rev, result)) = finished {
            self.job_progress = None;
            match result {
                Err(JawShiftError::Cancelled) => {
                    self.after_save_close = false;
                    self.status = "Computation cancelled.".into();
                }
                Err(err) => self.show_error(err.to_string()),
                Ok(output) => self.handle_job_output(ctx, job_rev, output),
            }
            if std::mem::take(&mut self.close_after_cancel) {
                ctx.send_viewport_cmd(ViewportCommand::Close);
            }
        }

        if let Some(deadline) = self.remesh_deadline
            && !self.jobs.is_busy()
            && self.modal.is_none()
            && Instant::now() >= deadline
        {
            self.remesh_deadline = None;
            self.request_surface_refresh();
        }
    }

    fn handle_job_output(&mut self, ctx: &Context, job_rev: Option<u64>, output: JobOutput) {
        // Discard stale results from earlier document revisions
        if let (Some(doc), Some(rev)) = (&self.doc, job_rev)
            && !matches!(output, JobOutput::Opened { .. })
            && rev != doc.revision
        {
            self.status = "Discarded an outdated computation result.".into();
            return;
        }
        match output {
            JobOutput::Opened {
                is_import,
                path,
                file_version,
                document,
                anatomy_meshes,
                fragment_meshes,
                anatomy_counts,
            } => {
                self.apply_opened(
                    is_import,
                    Some(path),
                    file_version,
                    *document,
                    anatomy_meshes,
                    fragment_meshes,
                    anatomy_counts,
                );
            }
            JobOutput::Separated {
                proposal,
                surfaces,
                anatomy_counts,
            } => {
                self.pending_separation = Some((proposal, surfaces, anatomy_counts));
                self.refresh_displayed_scene();
                self.status =
                    "Separation proposal ready. Inspect the slices, then accept or discard.".into();
            }
            JobOutput::CutsPreview(prepared) => {
                if let Some(doc) = self.doc.as_mut() {
                    if prepared.document_id != doc.identity
                        || doc.configuration_key().ok().as_deref()
                            != Some(prepared.configuration_key.as_str())
                    {
                        self.status = "Discarded a result for different cuts or anatomy.".into();
                        return;
                    }
                    doc.set_cached_anatomy_digest(
                        prepared.anatomy_revision,
                        prepared.anatomy_digest.clone(),
                    );
                    doc.artifacts.extend(prepared.artifacts.clone());
                }
                self.pending_fragments = Some(prepared);
                self.sync_controls_from_doc();
                self.refresh_displayed_scene();
                self.views.transforms.clear();
                self.status = "Fragment preview ready. Existing confirmations are reused; identify any new pieces, then accept.".into();
            }
            JobOutput::ScenePrepared(prepared) => {
                let Some(doc) = self.doc.as_mut() else {
                    return;
                };
                if prepared.document_id != doc.identity
                    || doc.configuration_key().ok().as_deref()
                        != Some(prepared.configuration_key.as_str())
                {
                    self.status = "Discarded a result for different cuts or anatomy.".into();
                    return;
                }
                if !prepared.anatomy_digest.is_empty() {
                    doc.set_cached_anatomy_digest(
                        prepared.anatomy_revision,
                        prepared.anatomy_digest.clone(),
                    );
                }
                doc.artifacts.extend(prepared.artifacts.clone());
                if let Err(err) = validate_fragment_preview(
                    doc,
                    &prepared.fragments,
                    &prepared.fragment_counts,
                    &prepared.anatomy_counts,
                ) {
                    self.show_error(err.to_string());
                    return;
                }
                doc.fragments = Some(prepared.fragments);
                doc.fragments_key = Some(prepared.configuration_key);
                self.loaded_fragment_meshes = Some(prepared.surfaces);
                self.cache_active_scene();
                self.on_stage_changed(self.stage);
                self.status = "Saved combination ready.".into();
            }
            JobOutput::NeedsPreparation {
                configuration_key,
                document_id,
            } => {
                if let Some(doc) = self.doc.as_mut()
                    && doc.identity == document_id
                    && doc.configuration_key().ok().as_deref() == Some(configuration_key.as_str())
                {
                    let rev = doc.revision;
                    let clone = doc.clone();
                    self.submit_job(
                        JobRequest::PrepareScene { doc: clone },
                        Some(rev),
                        "Preparing this combination once…",
                    );
                }
            }
            JobOutput::SurfacesBuilt {
                fragment_mode,
                surfaces,
                anatomy_counts,
                configuration_key,
                artifacts,
                anatomy_revision,
                anatomy_digest,
                document_id,
            } => {
                if let Some(doc) = self.doc.as_mut() {
                    if doc.identity != document_id
                        || doc.configuration_key().ok().as_deref()
                            != Some(configuration_key.as_str())
                    {
                        return;
                    }
                    doc.set_cached_anatomy_digest(anatomy_revision, anatomy_digest);
                    doc.artifacts.extend(artifacts);
                }
                if fragment_mode {
                    self.loaded_fragment_meshes = Some(surfaces);
                } else {
                    self.loaded_anatomy_meshes = Some(surfaces);
                }
                self.anatomy_counts = Some(anatomy_counts);
                self.refresh_displayed_scene();
                self.status = "Display surfaces updated.".into();
            }
            JobOutput::ComponentSelected { indices, label } => {
                self.apply_array_edit("Assign component", VolumeField::Anatomy, indices, label);
            }
            JobOutput::Saved {
                path,
                file_version,
                artifacts,
                document_id,
            } => {
                if let Some(doc) = self.doc.as_mut()
                    && doc.identity == document_id
                {
                    doc.artifacts.extend(artifacts);
                }
                self.project_path = Some(path.clone());
                self.project_version = Some(file_version);
                self.dirty = false;
                self.status = format!("Project saved: {}", path.display());
                if self.after_save_close {
                    self.after_save_close = false;
                    self.allow_close = true;
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                }
            }
            JobOutput::ExportedLabelmaps {
                manifest_path,
                artifacts,
            } => {
                if let Some(doc) = self.doc.as_mut() {
                    doc.artifacts.extend(artifacts);
                }
                let dir = manifest_path
                    .parent()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default();
                self.show_info(
                    "Export complete",
                    format!("Separate binary fragments and manifest saved to:\n{dir}"),
                );
            }
            JobOutput::ExportedImages { paths } => {
                let dir = paths
                    .first()
                    .and_then(|p| p.parent())
                    .map(|p| p.display().to_string())
                    .unwrap_or_default();
                self.status = format!("Exported {} scenario images to {dir}.", paths.len());
            }
            JobOutput::ExportedReport { path } => {
                self.status = format!("Scenario report exported: {}", path.display());
            }
        }
    }

    fn handle_shortcuts(&mut self, ctx: &Context) {
        if self.modal.is_some() {
            return;
        }
        let wants_kb = ctx.egui_wants_keyboard_input();
        let has_doc = self.doc.is_some();
        let busy = self.is_busy();

        ctx.input_mut(|i| {
            if !busy && i.consume_key(Modifiers::COMMAND, Key::I) {
                self.request_open_or_import(PendingAction::ImportDialog);
            }
            if !busy && i.consume_key(Modifiers::COMMAND, Key::O) {
                self.request_open_or_import(PendingAction::OpenDialog);
            }
            if !busy && has_doc && i.consume_key(Modifiers::COMMAND | Modifiers::SHIFT, Key::S) {
                self.trigger_save(true);
            } else if !busy && has_doc && i.consume_key(Modifiers::COMMAND, Key::S) {
                self.trigger_save(false);
            }
            if !busy && has_doc && i.consume_key(Modifiers::COMMAND | Modifiers::SHIFT, Key::Z) {
                self.undo_or_redo(true);
            } else if !busy && has_doc && i.consume_key(Modifiers::COMMAND, Key::Z) {
                self.undo_or_redo(false);
            }
            if !busy && has_doc && i.consume_key(Modifiers::COMMAND, Key::Y) {
                self.undo_or_redo(true);
            }
            if !wants_kb
                && has_doc
                && i.consume_key(Modifiers::NONE, Key::Num1)
                && let Some(doc) = &self.doc
            {
                self.views.profile_view(doc);
            }
            if i.consume_key(Modifiers::NONE, Key::F11) {
                self.views.expanded_3d = !self.views.expanded_3d;
            }
            if self.views.expanded_3d && !wants_kb && i.consume_key(Modifiers::NONE, Key::Escape) {
                self.views.expanded_3d = false;
            }
        });

        // Handle dropped files
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect()
        });
        if let Some(path) = dropped.into_iter().next() {
            self.request_open_or_import(PendingAction::LoadPath(path));
        }
    }

    fn show_toolbar(&mut self, ui: &mut Ui) {
        let has_doc = self.doc.is_some();
        let busy = self.is_busy();

        Panel::top("toolbar")
            .frame(
                Frame::new()
                    .fill(theme::BACKGROUND)
                    .inner_margin(Margin::symmetric(10, 7)),
            )
            .show_separator_line(true)
            .show(ui, |ui| {
                let compact = ui.available_width() < 1060.0;
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui::brand_mark(ui, &self.logo, vec2(24.0, 28.0), 22.0);
                    if Button::new("Import volume…", Kind::Secondary)
                        .icon(Icon::Import)
                        .enabled(!busy)
                        .show(ui)
                        .on_hover_text(format!("Import binary NIfTI volume ({CMD_KEY}+I)"))
                        .clicked()
                    {
                        self.request_open_or_import(PendingAction::ImportDialog);
                    }
                    if Button::new("Open project…", Kind::Secondary)
                        .icon(Icon::FolderOpen)
                        .enabled(!busy)
                        .show(ui)
                        .on_hover_text(format!("Open .jawshift project ({CMD_KEY}+O)"))
                        .clicked()
                    {
                        self.request_open_or_import(PendingAction::OpenDialog);
                    }
                    if ui::collapsing_button(
                        ui,
                        Icon::Save,
                        "Save",
                        has_doc && !busy,
                        compact,
                        &format!("Save project ({CMD_KEY}+S)"),
                    )
                    .clicked()
                    {
                        self.trigger_save(false);
                    }
                    if ui::collapsing_button(
                        ui,
                        Icon::SaveAs,
                        "Save as…",
                        has_doc && !busy,
                        compact,
                        &format!("Save project to a new file ({CMD_KEY}+Shift+S)"),
                    )
                    .clicked()
                    {
                        self.trigger_save(true);
                    }
                    ui::separator(ui);
                    if ui::icon_button(
                        ui,
                        Icon::Undo,
                        "Undo",
                        has_doc && !busy && self.history.can_undo(),
                        &format!("Undo ({CMD_KEY}+Z)"),
                    )
                    .clicked()
                    {
                        self.undo_or_redo(false);
                    }
                    if ui::icon_button(
                        ui,
                        Icon::Redo,
                        "Redo",
                        has_doc && !busy && self.history.can_redo(),
                        &format!("Redo ({CMD_KEY}+Shift+Z / {CMD_KEY}+Y)"),
                    )
                    .clicked()
                    {
                        self.undo_or_redo(true);
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let (expand_icon, expand_label) = if self.views.expanded_3d {
                            (Icon::Restore, "Show four views")
                        } else {
                            (Icon::Maximize, "Expand 3D")
                        };
                        if ui::collapsing_button(
                            ui,
                            expand_icon,
                            expand_label,
                            has_doc,
                            compact,
                            "Toggle expanded 3D workspace (F11 / Esc)",
                        )
                        .clicked()
                        {
                            self.views.expanded_3d = !self.views.expanded_3d;
                        }
                        if ui::collapsing_button(
                            ui,
                            Icon::Profile,
                            "Right profile",
                            has_doc,
                            compact,
                            "Align 3D view to right profile (1)",
                        )
                        .clicked()
                            && let Some(doc) = &self.doc
                        {
                            self.views.profile_view(doc);
                        }
                        if self.jobs.is_busy()
                            && Button::new("Cancel computation", Kind::Danger)
                                .icon(Icon::Close)
                                .show(ui)
                                .clicked()
                        {
                            self.jobs.cancel();
                        }
                    });
                });
            });
    }

    fn show_status_bar(&self, ui: &mut Ui) {
        Panel::bottom("status_bar")
            .frame(
                Frame::new()
                    .fill(theme::BACKGROUND)
                    .inner_margin(Margin::symmetric(10, 4)),
            )
            .show_separator_line(true)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.set_min_height(20.0);
                        if let Some((fraction, _)) = &self.job_progress {
                            ui.label(
                                RichText::new(format!("{:.0} %", fraction * 100.0))
                                    .font(FontId::monospace(11.0))
                                    .color(theme::MUTED),
                            );
                            ui::progress_bar(ui, 100.0, *fraction);
                        }
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&self.status)
                                        .size(11.5)
                                        .color(theme::TEXT_SECONDARY),
                                )
                                .truncate(),
                            );
                        });
                    });
                });
            });
    }

    /// The start card, shown in place of the four views until a volume is open.
    fn show_start_card(&mut self, ui: &mut Ui) {
        let area = ui.max_rect();
        ui.painter().rect_filled(area, 0.0, theme::BACKGROUND);
        let loading = self.jobs.is_busy();
        let size = vec2(
            456.0_f32.min(area.width() - 32.0),
            if loading { 190.0 } else { 264.0 },
        );
        let card = egui::Align2::CENTER_CENTER.align_size_within_rect(size, area);
        ui.scope_builder(egui::UiBuilder::new().max_rect(card), |ui| {
            ui::card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.vertical_centered(|ui| {
                    ui::brand_mark(ui, &self.logo, Vec2::splat(48.0), 48.0);
                    ui.add_space(10.0);
                    if loading {
                        ui.label(RichText::new("Loading…").size(16.0));
                        ui.add_space(6.0);
                        if let Some((fraction, message)) = &self.job_progress {
                            ui.label(RichText::new(message).size(12.0).color(theme::MUTED));
                            ui.add_space(6.0);
                            ui::progress_bar(ui, 200.0, *fraction);
                        }
                        return;
                    }
                    ui.label(RichText::new("Drop a bone volume or project here").size(17.0));
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(
                            "One 3D .nii or .nii.gz file with values 0 and 1, or a .jawshift project",
                        )
                        .size(12.0)
                        .color(theme::MUTED),
                    );
                    ui.add_space(14.0);
                    let enabled = !self.is_busy();
                    let shortcut = |key| {
                        ui.ctx()
                            .format_shortcut(&egui::KeyboardShortcut::new(Modifiers::COMMAND, key))
                    };
                    let (import, open) = (shortcut(Key::I), shortcut(Key::O));
                    if Button::new("Import volume…", Kind::Primary)
                        .icon(Icon::Import)
                        .shortcut(&import)
                        .enabled(enabled)
                        .show(ui)
                        .clicked()
                    {
                        self.request_open_or_import(PendingAction::ImportDialog);
                    }
                    if Button::new("Open project…", Kind::Secondary)
                        .icon(Icon::FolderOpen)
                        .shortcut(&open)
                        .enabled(enabled)
                        .show(ui)
                        .clicked()
                    {
                        self.request_open_or_import(PendingAction::OpenDialog);
                    }
                });
            });
        });
    }

    fn show_sidebar(&mut self, ui: &mut Ui) {
        let has_doc = self.doc.is_some();
        let busy = self.jobs.is_busy();

        Panel::left("sidebar")
            .resizable(true)
            .default_size(375.0)
            .size_range(350.0..=460.0)
            .frame(
                Frame::new()
                    .fill(theme::BACKGROUND)
                    .inner_margin(Margin::same(10)),
            )
            .show_separator_line(true)
            .show(ui, |ui| {
                // Scenario selector
                ui.add_enabled_ui(has_doc && !busy, |ui| {
                    ui.horizontal(|ui| {
                        field_label(ui, "Scenario");
                        let active = self
                            .doc
                            .as_ref()
                            .map(|d| d.active_scenario.clone())
                            .unwrap_or_else(|| "—".into());
                        let names: Vec<String> = self
                            .doc
                            .as_ref()
                            .map(|d| d.scenarios.keys().map(String::from).collect())
                            .unwrap_or_default();
                        let combo_w = (ui.available_width() - 4.0).max(120.0);
                        let mut chosen = active.clone();
                        ComboBox::from_id_salt("scenario_combo")
                            .width(combo_w)
                            .selected_text(truncate_ellipsis(&active, 34))
                            .show_ui(ui, |ui| {
                                for name in &names {
                                    ui.selectable_value(
                                        &mut chosen,
                                        name.clone(),
                                        truncate_ellipsis(name, 42),
                                    )
                                    .on_hover_text(name);
                                }
                            })
                            .response
                            .on_hover_text(&active);
                        if chosen != active {
                            let _ = self.run_command(Command::SelectScenario, Some(chosen), None);
                        }
                    });
                });

                ui.add_space(6.0);

                // 4-stage workflow tab bar
                let stages = Stage::ALL
                    .map(|(stage, title)| (stage, title, stage == Stage::Orient || has_doc));
                let next_stage = ui
                    .add_enabled_ui(!busy, |ui| ui::segmented_toggle(ui, self.stage, &stages))
                    .inner;
                if let Some(stage) = next_stage {
                    self.on_stage_changed(stage);
                }

                ui.add_space(8.0);

                // Reserve bottom height for Visible structures card
                let visible_entries: Vec<(u8, String, [f32; 3])> = self
                    .views
                    .active_meshes()
                    .map(|meshes| {
                        let names = if self.views.fragment_mode {
                            self.doc
                                .as_ref()
                                .and_then(|d| d.fragment_names().ok())
                                .unwrap_or_default()
                        } else {
                            ANATOMY_NAMES
                                .into_iter()
                                .map(|(k, v)| (k, v.to_string()))
                                .collect()
                        };
                        meshes
                            .keys()
                            .map(|&l| {
                                let name = names
                                    .get(&l)
                                    .cloned()
                                    .unwrap_or_else(|| format!("Label {l}"));
                                let col = if self.views.fragment_mode {
                                    fragment_color(l)
                                } else {
                                    anatomy_color(l)
                                };
                                (l, name, col)
                            })
                            .collect()
                    })
                    .unwrap_or_default();

                let vis_rows = visible_entries.len().div_ceil(2);
                let bottom_reserve = if visible_entries.is_empty() {
                    0.0
                } else {
                    42.0 + vis_rows as f32 * 32.0
                };
                let scroll_h = (ui.available_height() - bottom_reserve - 6.0).max(160.0);

                ScrollArea::vertical()
                    .max_height(scroll_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.add_enabled_ui(!busy, |ui| match self.stage {
                            Stage::Orient => self.show_orient_tab(ui),
                            Stage::Separate => self.show_separate_tab(ui),
                            Stage::Cut => self.show_cut_tab(ui),
                            Stage::Move => self.show_move_tab(ui),
                        });
                    });

                if !visible_entries.is_empty() {
                    ui.add_space(6.0);
                    section_card(ui, "Visible structures", |ui| {
                        egui::Grid::new("visible_structures_grid")
                            .num_columns(2)
                            .spacing([8.0, 4.0])
                            .show(ui, |ui| {
                                for (i, (label, name, rgb)) in visible_entries.iter().enumerate() {
                                    let mut checked = self.views.is_visible(*label);
                                    ui.horizontal(|ui| {
                                        let (dot_rect, _) = ui.allocate_exact_size(
                                            Vec2::splat(8.0),
                                            egui::Sense::hover(),
                                        );
                                        ui.painter().circle_filled(
                                            dot_rect.center(),
                                            4.0,
                                            theme::rgb_to_color32(*rgb),
                                        );
                                        if ui::checkbox(
                                            ui,
                                            &mut checked,
                                            &truncate_ellipsis(name, 20),
                                        )
                                        .on_hover_text(name)
                                        .changed()
                                        {
                                            self.views.set_visibility(*label, checked);
                                        }
                                    });
                                    if i % 2 == 1 {
                                        ui.end_row();
                                    }
                                }
                            });
                    });
                }
            });
    }

    fn show_orient_tab(&mut self, ui: &mut Ui) {
        let has_doc = self.doc.is_some();
        ui::stage_heading(
            ui,
            "Orient the skull",
            "Explore bone movement using an unsegmented binary bone volume.",
        );

        if let Some(doc) = &self.doc {
            let g = &doc.geometry;
            note(
                ui,
                &format!(
                    "{}\n{} × {} × {} voxels · {:.3} × {:.3} × {:.3} mm\nSource mask is retained unchanged.",
                    doc.source_name,
                    g.shape[2],
                    g.shape[1],
                    g.shape[0],
                    g.spacing[0],
                    g.spacing[1],
                    g.spacing[2]
                ),
            );
        } else {
            note(
                ui,
                "Input: one 3D .nii or .nii.gz file with values 0 and 1. Prepare the bone volume before import.",
            );
        }

        ui.add_space(6.0);
        section_card(ui, "Whole-skull orientation", |ui| {
            let (_, committed) = vec3_inputs(
                ui,
                "orient_angles",
                "Pitch / roll / yaw °",
                ["P", "R", "Y"],
                &mut self.orientation_draft,
                -180.0,
                180.0,
                0.5,
                2,
                has_doc,
            );
            if committed {
                let angles = self.orientation_draft;
                if let Err(err) = self.run_command(Command::SetOrientation { angles }, None, None) {
                    self.show_error(err.to_string());
                }
            }
            note(
                ui,
                "Align the whole skull for viewing and image export. Shared by all scenarios.",
            );
            if full_button(ui, "Reset orientation", has_doc).clicked() {
                self.orientation_draft = [0.0; 3];
                let _ = self.run_command(Command::SetOrientation { angles: [0.0; 3] }, None, None);
            }
        });

        ui.add_space(6.0);
        section_card(ui, "Head reference frame", |ui| {
            let (_, committed) = vec3_inputs(
                ui,
                "frame_angles",
                "Pitch / roll / yaw °",
                ["P", "R", "Y"],
                &mut self.frame_draft,
                -180.0,
                180.0,
                0.5,
                2,
                has_doc,
            );
            let next = self.frame_draft;
            let current = self.doc.as_ref().map(|d| frame_to_euler_deg(&d.frame));
            if committed && current != Some(next) {
                let has_work = self.doc.as_ref().is_some_and(|d| {
                    d.symmetry_right.is_some()
                        || d.scenarios
                            .values()
                            .any(|s| !s.landmarks.is_empty() || !s.measurements.is_empty())
                        || d.cuts
                            .values()
                            .any(|c| c.accepted || !c.confirmations.is_empty())
                        || d.scenarios.values().any(|s| {
                            s.motions.values().any(|m| {
                                m.pivot_set || m.translation != [0.0; 3] || m.angles != [0.0; 3]
                            })
                        })
                });
                if has_work {
                    self.modal = Some(Modal::ConfirmFrameReset { angles: next });
                } else {
                    self.apply_frame_change(next);
                }
            }
            note(
                ui,
                "The reference starts in patient Right / Anterior / Superior coordinates. Adjust it before placing cuts and movement pivots.",
            );
        });

        ui.add_space(6.0);
        if primary_button(ui, "Continue to separation", has_doc).clicked() {
            self.on_stage_changed(Stage::Separate);
        }
        ui.add_space(8.0);
        note(
            ui,
            "Personal geometric simulation. Cut shapes and movement do not predict fracture, bite or soft-tissue behavior.",
        );
    }

    fn apply_frame_change(&mut self, angles: [f64; 3]) {
        let Some(doc) = self.doc.as_mut() else {
            return;
        };
        let before = MetadataState {
            frame: Some(doc.frame),
            cuts: Some(doc.cuts.clone()),
            scenarios: Some(doc.scenarios.clone()),
            active_scenario: Some(doc.active_scenario.clone()),
            reviews: Some(doc.reviews.clone()),
            symmetry_right: Some(doc.symmetry_right),
            ..Default::default()
        };
        doc.frame = frame_from_euler_deg(angles);
        doc.symmetry_right = None;
        if let Ok(cuts) = default_cuts(doc) {
            doc.cuts = cuts;
        }
        let mut sc = ScenarioMap::new();
        sc.insert("Scenario 1".into(), Scenario::new(Vec::new()));
        doc.scenarios = sc;
        doc.active_scenario = "Scenario 1".into();
        doc.revision += 1;
        let after = MetadataState {
            frame: Some(doc.frame),
            cuts: Some(doc.cuts.clone()),
            scenarios: Some(doc.scenarios.clone()),
            active_scenario: Some(doc.active_scenario.clone()),
            reviews: Some(doc.reviews.clone()),
            symmetry_right: Some(doc.symmetry_right),
            ..Default::default()
        };
        self.invalidate_all_anatomy();
        self.history.push(Edit {
            name: "Change reference".into(),
            patches: Vec::new(),
            before,
            after,
        });
        self.dirty = true;
        self.sync_controls_from_doc();
    }

    fn show_separate_tab(&mut self, ui: &mut Ui) {
        ui::stage_heading(
            ui,
            "Separate the anatomy",
            "Mark the skull with upper teeth, and the mandible with lower teeth. Preview separation, then correct fused contacts in the slice views.",
        );
        ui.add_space(4.0);

        section_card(ui, "Tools", |ui| {
            let combo_w = (ui.available_width() - 4.0).max(160.0);
            field_label(ui, "Assign to");
            ComboBox::from_id_salt("separate_label_combo")
                .width(combo_w)
                .selected_text(anatomy_name(self.separate_label))
                .show_ui(ui, |ui| {
                    for (val, name) in ANATOMY_NAMES {
                        if ui
                            .selectable_value(&mut self.separate_label, val, name)
                            .changed()
                        {
                            self.views.paint_label = val;
                        }
                    }
                });

            ui.add_space(4.0);
            field_label(ui, "Tool");
            let current_tool_name = SliceTool::ALL_SEPARATE
                .iter()
                .find(|(t, _)| *t == self.separate_tool)
                .map(|(_, n)| *n)
                .unwrap_or("Navigate / pick");
            ComboBox::from_id_salt("separate_tool_combo")
                .width(combo_w)
                .selected_text(current_tool_name)
                .show_ui(ui, |ui| {
                    for (tool, label) in SliceTool::ALL_SEPARATE {
                        if ui
                            .selectable_value(&mut self.separate_tool, tool, label)
                            .changed()
                        {
                            self.pick_mode =
                                (tool == SliceTool::Component).then_some(PickMode::Component);
                            self.views.set_tool(tool);
                            self.views.paint_label = self.separate_label;
                        }
                    }
                });

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                field_label(ui, "Brush diameter");
                if ui::numeric_field(
                    ui,
                    vec2(110.0, 26.0),
                    DragValue::new(&mut self.brush_mm)
                        .range(0.4..=40.0)
                        .speed(0.2)
                        .fixed_decimals(1)
                        .suffix(" mm"),
                )
                .changed()
                {
                    self.views.brush_mm = self.brush_mm;
                }
            });
            note(
                ui,
                "Paint on slices. For polygons, click vertices and double-click to finish. Seeds guide a proposal; assignment painting changes labels directly.",
            );
        });

        ui.add_space(6.0);
        section_card(ui, "Editing region (voxel XYZ, end exclusive)", |ui| {
            ui::checkbox(ui, &mut self.roi_enabled, "Limit separation to this region");
            vec3_inputs(
                ui,
                "roi_start",
                "Start XYZ",
                ["X", "Y", "Z"],
                &mut self.roi_start,
                0.0,
                100_000.0,
                1.0,
                0,
                self.roi_enabled,
            );
            vec3_inputs(
                ui,
                "roi_end",
                "End XYZ",
                ["X", "Y", "Z"],
                &mut self.roi_end,
                0.0,
                100_000.0,
                1.0,
                0,
                self.roi_enabled,
            );
            if full_button(ui, "Center 80 mm region at last pick", self.doc.is_some()).clicked() {
                if let (Some(doc), Some(pt)) = (&self.doc, self.last_point_lps) {
                    let center = doc.geometry.world_to_index(pt);
                    let shape = doc.geometry.shape;
                    let dims = [shape[2] as f64, shape[1] as f64, shape[0] as f64];
                    for i in 0..3 {
                        let half = 40.0 / doc.geometry.spacing[i];
                        self.roi_start[i] = (center[i] - half).floor().max(0.0);
                        self.roi_end[i] = (center[i] + half + 1.0).floor().min(dims[i]);
                    }
                    self.roi_enabled = true;
                } else {
                    self.status = "Pick a point in a view first.".into();
                }
            }
        });

        ui.add_space(6.0);
        // The proposal's next step is the main action: preview it first, then accept it.
        let has_proposal = self.pending_separation.is_some();
        let (preview, accept) = if has_proposal {
            (Kind::Secondary, Kind::Primary)
        } else {
            (Kind::Primary, Kind::Secondary)
        };
        if full_button_of(ui, "Preview separation", preview, self.doc.is_some()).clicked() {
            self.trigger_separate();
        }
        if full_button_of(ui, "Accept separation", accept, has_proposal).clicked() {
            self.accept_separation();
        }
        if full_button(ui, "Discard proposal", has_proposal).clicked() {
            self.pending_separation = None;
            self.refresh_displayed_scene();
        }
        if full_button(ui, "Refresh 3D surfaces", self.doc.is_some()).clicked() {
            self.request_surface_refresh();
        }

        if let Some(counts) = &self.anatomy_counts {
            let summary = ANATOMY_NAMES
                .iter()
                .map(|&(id, name)| {
                    format!("{name}: {}", counts.get(id as usize).copied().unwrap_or(0))
                })
                .collect::<Vec<_>>()
                .join(" · ");
            note(ui, &summary);
        } else {
            note(ui, "Updating assignment counts in the background…");
        }

        ui.add_space(4.0);
        if full_button(ui, "Continue to cuts", self.doc.is_some()).clicked() {
            self.on_stage_changed(Stage::Cut);
        }
    }

    fn trigger_separate(&mut self) {
        let Some(doc) = &self.doc else {
            return;
        };
        let roi = if self.roi_enabled {
            let s = self.roi_start.map(|v| v.max(0.0) as usize);
            let e = self.roi_end.map(|v| v.max(0.0) as usize);
            let r = VoxelRoi {
                z: s[2]..e[2],
                y: s[1]..e[1],
                x: s[0]..e[0],
            };
            if let Err(err) = r.validate(doc.geometry.shape) {
                self.show_error(err.to_string());
                return;
            }
            Some(r)
        } else {
            None
        };
        let rev = doc.revision;
        let clone = doc.clone();
        self.submit_job(
            JobRequest::Separate { doc: clone, roi },
            Some(rev),
            "Separating seeded bone regions at native resolution…",
        );
    }

    fn accept_separation(&mut self) {
        let Some((proposal, meshes, counts)) = self.pending_separation.take() else {
            return;
        };
        let Some(doc) = self.doc.as_mut() else {
            return;
        };
        let before_anatomy = Arc::clone(&doc.anatomy);
        let before_meta = MetadataState {
            anatomy: Some(before_anatomy),
            cuts: Some(doc.cuts.clone()),
            scenarios: Some(doc.scenarios.clone()),
            reviews: Some(doc.reviews.clone()),
            ..Default::default()
        };
        doc.anatomy = Arc::clone(&proposal);
        self.loaded_anatomy_meshes = Some(meshes.clone());
        self.invalidate_all_anatomy();
        self.anatomy_counts = Some(counts);
        let doc = self.doc.as_mut().unwrap();
        doc.revision += 1;
        let after_meta = MetadataState {
            anatomy: Some(proposal),
            cuts: Some(doc.cuts.clone()),
            scenarios: Some(doc.scenarios.clone()),
            reviews: Some(doc.reviews.clone()),
            ..Default::default()
        };
        self.history.push(Edit {
            name: "Accept separation".into(),
            patches: Vec::new(),
            before: before_meta,
            after: after_meta,
        });
        self.dirty = true;
        self.remesh_deadline = None;
        self.refresh_displayed_scene();
        self.status =
            "Separation accepted. Resolve unassigned bone or mark it excluded before cutting."
                .into();
    }

    fn show_cut_tab(&mut self, ui: &mut Ui) {
        ui::stage_heading(
            ui,
            "Define bone fragments",
            "Adjust geometric cuts in the unmoved anatomy. BSSO uses a stepped split; each proximal segment can rotate independently about a picked condyle pivot.",
        );
        ui.add_space(4.0);

        section_card(ui, "Active scenario cuts", |ui| {
            let mut toggled: Option<(CutId, bool)> = None;
            if let Some(doc) = &self.doc {
                for cid in CutId::ALL {
                    let mut checked = doc.scenario().cut_ids.contains(&cid);
                    let name = doc
                        .cuts
                        .get(&cid)
                        .map(|c| c.name.as_str())
                        .unwrap_or(cid.default_name());
                    if ui::checkbox(ui, &mut checked, &truncate_ellipsis(name, 34))
                        .on_hover_text(name)
                        .changed()
                    {
                        toggled = Some((cid, checked));
                    }
                }
            }
            if let Some((cid, enabled)) = toggled
                && let Some(doc) = &self.doc
            {
                let mut selected = doc.scenario().cut_ids.clone();
                if enabled && !selected.contains(&cid) {
                    if cid.kind() == CutKind::Lefort {
                        selected
                            .retain(|k| !(k.kind() == CutKind::Lefort && k.level() == cid.level()));
                    }
                    selected.push(cid);
                } else if !enabled {
                    selected.retain(|&k| k != cid);
                }
                let active = doc.active_scenario.clone();
                if let Err(err) = self.run_command(
                    Command::SelectCuts { cut_ids: selected },
                    Some(active),
                    None,
                ) {
                    self.show_error(err.to_string());
                }
            }
            note(
                ui,
                "Shared edits affect every scenario using that cut. Modified templates need review before use.",
            );
        });

        ui.add_space(6.0);
        section_card(ui, "Edit shared cut geometry", |ui| {
            let combo_w = (ui.available_width() - 4.0).max(160.0);
            let cut_label = self
                .doc
                .as_ref()
                .and_then(|d| d.cuts.get(&self.edited_cut))
                .map(|c| c.name.clone())
                .unwrap_or_else(|| self.edited_cut.default_name().into());
            field_label(ui, "Edit shared cut");
            let mut chosen_cut = self.edited_cut;
            ComboBox::from_id_salt("edit_cut_combo")
                .width(combo_w)
                .selected_text(truncate_ellipsis(&cut_label, 34))
                .show_ui(ui, |ui| {
                    for cid in CutId::ALL {
                        let name = self
                            .doc
                            .as_ref()
                            .and_then(|d| d.cuts.get(&cid))
                            .map(|c| c.name.as_str())
                            .unwrap_or(cid.default_name());
                        ui.selectable_value(&mut chosen_cut, cid, truncate_ellipsis(name, 38))
                            .on_hover_text(name);
                    }
                })
                .response
                .on_hover_text(&cut_label);
            if chosen_cut != self.edited_cut {
                self.edited_cut = chosen_cut;
                self.sync_cut_controls();
            }

            let plane_keys = self.plane_keys_for_cut(self.edited_cut);
            let plane_label = plane_keys
                .iter()
                .find(|(k, _)| k == &self.edited_plane_key)
                .map(|(_, l)| l.clone())
                .unwrap_or_else(|| self.edited_plane_key.clone());
            ui.add_space(4.0);
            field_label(ui, "Cut plane");
            let mut chosen_plane = self.edited_plane_key.clone();
            ComboBox::from_id_salt("edit_plane_combo")
                .width(combo_w)
                .selected_text(truncate_ellipsis(&plane_label, 34))
                .show_ui(ui, |ui| {
                    for (k, l) in &plane_keys {
                        ui.selectable_value(&mut chosen_plane, k.clone(), l);
                    }
                });
            if chosen_plane != self.edited_plane_key {
                self.edited_plane_key = chosen_plane;
                self.sync_cut_controls();
            }

            ui.add_space(4.0);
            let (_, orig_committed) = vec3_inputs(
                ui,
                "plane_origin",
                "Origin R/A/S mm",
                ["R", "A", "S"],
                &mut self.plane_origin_draft,
                -10_000.0,
                10_000.0,
                0.5,
                2,
                self.doc.is_some(),
            );
            let (_, norm_committed) = vec3_inputs(
                ui,
                "plane_normal",
                "Normal R/A/S",
                ["R", "A", "S"],
                &mut self.plane_normal_draft,
                -1.0,
                1.0,
                0.02,
                4,
                self.doc.is_some(),
            );
            if orig_committed || norm_committed {
                self.commit_plane_edit();
            }

            let is_bsso = self.edited_cut == CutId::Bsso;
            if is_bsso {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    field_label(ui, "BSSO midline R");
                    let before = self.midline_draft;
                    let resp = ui::numeric_field(
                        ui,
                        vec2(110.0, 26.0),
                        DragValue::new(&mut self.midline_draft)
                            .range(-10_000.0..=10_000.0)
                            .speed(0.5)
                            .fixed_decimals(2)
                            .suffix(" mm"),
                    );
                    ui::keep_unedited(&resp, before, &mut self.midline_draft, 2);
                    if resp.drag_stopped() || resp.lost_focus() {
                        self.commit_region_edit();
                    }
                });
            } else {
                let (_, min_c) = vec3_inputs(
                    ui,
                    "region_min",
                    "Region minimum",
                    ["R", "A", "S"],
                    &mut self.region_min_draft,
                    -10_000.0,
                    10_000.0,
                    0.5,
                    2,
                    self.doc.is_some(),
                );
                let (_, max_c) = vec3_inputs(
                    ui,
                    "region_max",
                    "Region maximum",
                    ["R", "A", "S"],
                    &mut self.region_max_draft,
                    -10_000.0,
                    10_000.0,
                    0.5,
                    2,
                    self.doc.is_some(),
                );
                if min_c || max_c {
                    self.commit_region_edit();
                }
            }

            ui.add_space(4.0);
            if full_button(ui, "Place plane origin at next pick", self.doc.is_some()).clicked() {
                self.arm_pick(PickMode::PlaneOrigin);
            }
            if !is_bsso {
                if full_button(ui, "Set region minimum at next pick", self.doc.is_some()).clicked()
                {
                    self.arm_pick(PickMode::RegionMin);
                }
                if full_button(ui, "Set region maximum at next pick", self.doc.is_some()).clicked()
                {
                    self.arm_pick(PickMode::RegionMax);
                }
            }
        });

        ui.add_space(6.0);
        section_card(ui, "Review & accept", |ui| {
            let can_accept = self.pending_fragments.is_some();
            let (preview, accept) = if can_accept {
                (Kind::Secondary, Kind::Primary)
            } else {
                (Kind::Primary, Kind::Secondary)
            };
            if full_button_of(ui, "Preview fragments", preview, self.doc.is_some()).clicked()
                && let Some(doc) = &self.doc
            {
                let rev = doc.revision;
                let clone = doc.clone();
                self.submit_job(
                    JobRequest::CutsPreview { doc: clone },
                    Some(rev),
                    "Partitioning bone fragments at native resolution…",
                );
            }

            let combo_w = (ui.available_width() - 4.0).max(160.0);
            if let Some(doc) = &self.doc {
                let mut required = required_fragment_labels(doc).unwrap_or_default();
                if self
                    .anatomy_counts
                    .as_ref()
                    .is_some_and(|c| c.get(3).copied().unwrap_or(0) > 0)
                {
                    required.insert(5);
                }
                let names = doc.fragment_names().unwrap_or_default();
                let selected_label = self
                    .confirm_target_label
                    .and_then(|l| names.get(&l))
                    .map(String::as_str)
                    .unwrap_or("—");
                field_label(ui, "Confirm piece");
                ComboBox::from_id_salt("confirm_piece_combo")
                    .width(combo_w)
                    .selected_text(selected_label)
                    .show_ui(ui, |ui| {
                        for l in &required {
                            let label_name = names.get(l).map(String::as_str).unwrap_or("Fragment");
                            ui.selectable_value(
                                &mut self.confirm_target_label,
                                Some(*l),
                                label_name,
                            );
                        }
                    });
            }

            if full_button(ui, "Identify piece at next pick", self.doc.is_some()).clicked() {
                self.arm_pick(PickMode::Confirm);
            }

            if let Some(doc) = self.doc.as_mut() {
                let confirmed_names: Vec<String> = doc
                    .configuration_key()
                    .ok()
                    .and_then(|k| doc.reviews.get(&k))
                    .map(|rev| {
                        let labels = doc.fragment_labels().unwrap_or_default();
                        let names = doc.fragment_names().unwrap_or_default();
                        rev.confirmations
                            .keys()
                            .filter_map(|id| labels.get(id).and_then(|l| names.get(l)).cloned())
                            .collect()
                    })
                    .unwrap_or_default();
                if confirmed_names.is_empty() {
                    note(
                        ui,
                        "Confirm the enabled fragments by picking a point inside each one.",
                    );
                } else {
                    note(ui, &format!("Confirmed: {}", confirmed_names.join(", ")));
                }
            }

            if full_button_of(ui, "Accept combination", accept, can_accept).clicked() {
                self.accept_cuts();
            }
            if full_button(ui, "Continue to movement", self.doc.is_some()).clicked() {
                self.on_stage_changed(Stage::Move);
            }
        });
    }

    fn accept_cuts(&mut self) {
        let Some(pf) = self.pending_fragments.clone() else {
            return;
        };
        let Some(doc) = self.doc.as_mut() else {
            return;
        };
        if doc.configuration_key().ok().as_deref() != Some(pf.configuration_key.as_str()) {
            return;
        }
        let active = doc.active_scenario.clone();
        match execute(
            doc,
            Some(&mut self.history),
            Command::AcceptCombination {
                fragments: Arc::clone(&pf.fragments),
                fragment_counts: pf.fragment_counts.clone(),
                anatomy_counts: pf.anatomy_counts.clone(),
            },
            Some(&active),
            Some("Accept combination"),
        ) {
            Ok(_) => {
                doc.fragments = Some(pf.fragments);
                doc.fragments_key = Some(pf.configuration_key);
                self.loaded_fragment_meshes = Some(pf.surfaces);
                self.pending_fragments = None;
                self.remesh_deadline = None;
                self.dirty = true;
                self.cache_active_scene();
                self.sync_controls_from_doc();
                self.on_stage_changed(Stage::Move);
                self.status =
                    "Cuts accepted. Move fragments with numeric controls and a visible pivot."
                        .into();
            }
            Err(err) => self.show_error(err.to_string()),
        }
    }

    fn show_move_tab(&mut self, ui: &mut Ui) {
        ui::stage_heading(ui, "Move the jaws", "");
        let (cut_summary, accepted, can_move, can_export) = if let Some(doc) = self.doc.as_mut() {
            let names: Vec<String> = doc
                .scenario()
                .cut_ids
                .iter()
                .filter_map(|cid| doc.cuts.get(cid).map(|c| c.name.clone()))
                .collect();
            let joined = if names.is_empty() {
                "No cuts selected".into()
            } else {
                names.join(" + ")
            };
            let acc = doc.cuts_accepted();
            let has_frags = doc.fragments.is_some();
            (joined, acc, has_frags, has_frags)
        } else {
            (String::new(), false, false, false)
        };
        if self.doc.is_some() {
            note(ui, &cut_summary);
            if accepted {
                ui::status_pill(ui, Severity::Success, "Cuts accepted");
            } else {
                ui::status_pill(ui, Severity::Warning, "Preview and accept the cuts first");
            }
        }
        ui.add_space(4.0);

        section_card(ui, "Fragment movement", |ui| {
            let combo_w = (ui.available_width() - 4.0).max(160.0);
            let motion_options = self.motion_combo_options();
            let current_label = motion_options
                .iter()
                .find(|(sel, _, _)| *sel == self.motion_selection)
                .map(|(_, label, _)| label.clone())
                .unwrap_or_else(|| "Linked jaws".into());
            ui.add_enabled_ui(can_move, |ui| {
                field_label(ui, "Move");
                let mut next_sel = self.motion_selection;
                ComboBox::from_id_salt("motion_target_combo")
                    .width(combo_w)
                    .selected_text(truncate_ellipsis(&current_label, 34))
                    .show_ui(ui, |ui| {
                        for (sel, label, enabled) in &motion_options {
                            ui.add_enabled_ui(*enabled, |ui| {
                                ui.selectable_value(&mut next_sel, *sel, label);
                            });
                        }
                    });
                if next_sel != self.motion_selection {
                    self.finish_motion_edit();
                    self.motion_selection = next_sel;
                    self.sync_motion_controls();
                    self.update_transforms_and_markers();
                }
            });

            let is_proximal = matches!(self.motion_selection, MotionSelection::Proximal(_));
            let (pivot_set, pivot_coords, has_any_pivot_or_rot) = self
                .doc
                .as_ref()
                .map(|doc| match self.motion_selection {
                    MotionSelection::Target(t) => {
                        let m = &doc.scenario().motions[&t];
                        (
                            m.pivot_set,
                            m.pivot,
                            m.pivot_set || m.pivot != [0.0; 3] || m.angles != [0.0; 3],
                        )
                    }
                    MotionSelection::Proximal(pid) => {
                        let r = &doc.scenario().proximal_rotations[&pid];
                        (
                            r.pivot_set,
                            r.pivot,
                            r.pivot_set || r.pivot != [0.0; 3] || r.angles != [0.0; 3],
                        )
                    }
                })
                .unwrap_or((false, [0.0; 3], false));

            ui.add_space(4.0);
            let mut changed_any = false;
            let mut finished_any = false;
            let field_specs = [
                ("Right (+) mm", 0, !is_proximal, " mm"),
                ("Advance (+) mm", 1, !is_proximal, " mm"),
                ("Downgraft (+) mm", 2, !is_proximal, " mm"),
                ("CCW pitch (+) °", 3, true, " °"),
                ("Roll °", 4, true, " °"),
                ("Yaw °", 5, true, " °"),
            ];
            egui::Grid::new("motion_grid")
                .num_columns(2)
                .spacing([8.0, 4.0])
                .show(ui, |ui| {
                    for (label, idx, visible, suffix) in field_specs {
                        if !visible {
                            continue;
                        }
                        let enabled = can_move && (idx < 3 || pivot_set);
                        field_label(ui, label);
                        let before = self.motion_values_draft[idx];
                        let resp = ui
                            .add_enabled_ui(enabled, |ui| {
                                ui::numeric_field(
                                    ui,
                                    vec2(110.0, 26.0),
                                    DragValue::new(&mut self.motion_values_draft[idx])
                                        .range(-180.0..=180.0)
                                        .speed(0.25)
                                        .fixed_decimals(2)
                                        .suffix(suffix),
                                )
                            })
                            .inner;
                        ui::keep_unedited(&resp, before, &mut self.motion_values_draft[idx], 2);
                        if resp.changed() {
                            changed_any = true;
                        }
                        if resp.drag_stopped() || resp.lost_focus() {
                            finished_any = true;
                        }
                        ui.end_row();
                    }
                });
            if changed_any {
                self.apply_live_motion_draft();
            }
            if finished_any {
                self.finish_motion_edit();
            }

            if is_proximal {
                note(
                    ui,
                    "For BSSO proximal segments, pick a condyle pivot: it is a geometric approximation of the joint center. Only the selected segment rotates; its baseline pivot stays fixed.",
                );
            } else {
                note(
                    ui,
                    "Positive pitch is counterclockwise in the right-profile view (anterior to screen-right). Place a pivot before rotating.",
                );
            }
            if pivot_set {
                note(
                    ui,
                    &format!(
                        "Pivot R/A/S: {:.2}, {:.2}, {:.2} mm",
                        pivot_coords[0], pivot_coords[1], pivot_coords[2]
                    ),
                );
            } else {
                note(ui, "Place a pivot to enable rotation.");
            }

            if full_button(ui, "Place pivot at next pick", self.doc.is_some()).clicked() {
                self.arm_pick(PickMode::Pivot);
            }
            if full_button(
                ui,
                "Reset pivot",
                has_any_pivot_or_rot || self.pick_mode == Some(PickMode::Pivot),
            )
            .clicked()
            {
                self.reset_selected_pivot();
            }
            if full_button(
                ui,
                "Use this pivot for all jaw controls",
                self.doc.is_some() && !is_proximal,
            )
            .clicked()
            {
                self.share_selected_pivot();
            }
            if full_button(ui, "Reset selected movement", self.doc.is_some()).clicked() {
                self.reset_selected_motion();
            }
            if full_button(ui, "Duplicate scenario…", self.doc.is_some()).clicked()
                && let Some(doc) = &self.doc
            {
                self.modal = Some(Modal::DuplicateScenario {
                    name: format!("Scenario {}", doc.scenarios.len() + 1),
                });
            }
            ui::checkbox(ui, &mut self.views.show_baseline, "Show baseline overlay");
            if full_button(ui, "Right-profile view", self.doc.is_some()).clicked()
                && let Some(doc) = &self.doc
            {
                self.views.profile_view(doc);
            }
            if full_button(
                ui,
                "Add measurement landmark at next pick",
                self.doc.is_some(),
            )
            .clicked()
            {
                self.landmark_name_draft.clear();
                self.landmark_point_draft = [0.0; 3];
                self.arm_pick(PickMode::Landmark);
            }

            if let Some(doc) = &self.doc {
                let lines: Vec<String> = landmark_results(doc)
                    .unwrap_or_default()
                    .into_iter()
                    .map(|lm| {
                        if let (Some(d), Some(dist)) = (lm.displacement, lm.distance_mm) {
                            format!(
                                "{}: {:.2} mm (R {:+.2}, A {:+.2}, S {:+.2})",
                                lm.name, dist, d[0], d[1], d[2]
                            )
                        } else {
                            format!(
                                "{}: {}",
                                lm.name,
                                lm.error.unwrap_or_else(|| "invalid".into())
                            )
                        }
                    })
                    .collect();
                if lines.is_empty() {
                    note(ui, "Pick landmarks to measure displacement from baseline.");
                } else {
                    note(ui, &lines.join("\n"));
                }
            }
        });

        ui.add_space(6.0);
        self.show_symmetry_card(ui);

        ui.add_space(6.0);
        section_card(ui, "Save & export", |ui| {
            if full_button(ui, "Save project…", self.doc.is_some()).clicked() {
                self.trigger_save(false);
            }
            if full_button(ui, "Export scenario images…", can_export && !self.is_busy()).clicked()
            {
                let future = rfd::AsyncFileDialog::new()
                    .set_title("Choose parent folder for scenario images")
                    .pick_folder();
                self.spawn_file_dialog(DialogPurpose::ExportImagesFolder, future);
            }
            if primary_button(ui, "Export scenario report (PDF)…", can_export && accepted).clicked()
            {
                self.modal = Some(Modal::ReportDetails {
                    case: CaseInfo::default(),
                });
            }
            if full_button(
                ui,
                "Export fragment labelmaps…",
                can_export && !self.is_busy(),
            )
            .clicked()
            {
                let future = rfd::AsyncFileDialog::new()
                    .set_title("Choose parent folder for labelmap export")
                    .pick_folder();
                self.spawn_file_dialog(DialogPurpose::ExportLabelmapsFolder, future);
            }
            if full_button(ui, "Export aligner movements…", can_export && accepted).clicked() {
                self.trigger_export_aligners();
            }
        });
    }

    fn show_symmetry_card(&mut self, ui: &mut Ui) {
        section_card(ui, "Symmetry measurements", |ui| {
            let ref_text = match self.doc.as_ref().and_then(|d| d.symmetry_right) {
                Some(r) => format!("Reference plane: R = {r:.2} mm"),
                None => "Reference midline is unset; select a point or set an offset.".into(),
            };
            note(ui, &ref_text);

            ui.horizontal(|ui| {
                field_label(ui, "Reference Right");
                ui::numeric_field(
                    ui,
                    vec2(110.0, 26.0),
                    DragValue::new(&mut self.symmetry_right_draft)
                        .range(-10_000.0..=10_000.0)
                        .speed(0.5)
                        .fixed_decimals(2)
                        .suffix(" mm"),
                );
            });
            if full_button(ui, "Set reference offset", self.doc.is_some()).clicked() {
                let r = self.symmetry_right_draft;
                if let Err(err) = self.run_command(
                    Command::SetSymmetryReference {
                        right: Some(r),
                        point: None,
                    },
                    None,
                    None,
                ) {
                    self.show_error(err.to_string());
                }
            }
            if full_button(ui, "Set reference at next pick", self.doc.is_some()).clicked() {
                self.arm_pick(PickMode::SymmetryReference);
            }

            ui::hairline(ui);
            let combo_w = (ui.available_width() - 4.0).max(160.0);
            let lm_names: Vec<String> = self
                .doc
                .as_ref()
                .map(|d| {
                    d.scenario()
                        .landmarks
                        .iter()
                        .map(|l| l.name.clone())
                        .collect()
                })
                .unwrap_or_default();

            field_label(ui, "Landmark");
            let mut chosen_lm = self.selected_landmark.clone();
            ComboBox::from_id_salt("sym_landmark_combo")
                .width(combo_w)
                .selected_text(truncate_ellipsis(&chosen_lm, 34))
                .show_ui(ui, |ui| {
                    for n in &lm_names {
                        ui.selectable_value(&mut chosen_lm, n.clone(), n);
                    }
                });
            if chosen_lm != self.selected_landmark {
                self.selected_landmark = chosen_lm.clone();
                if let Some(doc) = &self.doc
                    && let Some(item) = doc
                        .scenario()
                        .landmarks
                        .iter()
                        .find(|l| l.name == chosen_lm)
                {
                    self.landmark_name_draft = item.name.clone();
                    self.landmark_fragment_draft = item.fragment.clone();
                    self.landmark_point_draft = item.point;
                }
            }

            ui.horizontal(|ui| {
                field_label(ui, "Name");
                ui.text_edit_singleline(&mut self.landmark_name_draft);
            });

            if let Some(doc) = &self.doc {
                let active_ids = active_fragment_ids(doc).unwrap_or_default();
                let descs = doc.fragment_descriptors().unwrap_or_default();
                let current_frag_name = descs
                    .values()
                    .find(|f| f.id == self.landmark_fragment_draft)
                    .map(|f| f.name.as_str())
                    .unwrap_or(&self.landmark_fragment_draft);
                field_label(ui, "Attached fragment");
                ComboBox::from_id_salt("sym_lm_frag_combo")
                    .width(combo_w)
                    .selected_text(current_frag_name)
                    .show_ui(ui, |ui| {
                        for f in descs.values() {
                            if active_ids.contains(&f.id)
                                && f.id != "excluded"
                                && f.id != "unassigned"
                            {
                                ui.selectable_value(
                                    &mut self.landmark_fragment_draft,
                                    f.id.clone(),
                                    &f.name,
                                );
                            }
                        }
                    });
            }

            vec3_inputs(
                ui,
                "lm_point_inputs",
                "Baseline R/A/S (mm)",
                ["R", "A", "S"],
                &mut self.landmark_point_draft,
                -10_000.0,
                10_000.0,
                0.5,
                2,
                self.doc.is_some(),
            );

            let clicked = ui::equal_buttons(
                ui,
                &[
                    ("New", Kind::Secondary),
                    ("Save", Kind::Secondary),
                    ("Pick", Kind::Secondary),
                    ("Delete", Kind::Danger),
                ],
            );
            if clicked == Some(0) {
                self.landmark_name_draft.clear();
                self.landmark_point_draft = [0.0; 3];
            }
            if clicked == Some(1)
                && let Some(doc) = &self.doc
            {
                let active = doc.active_scenario.clone();
                let name = self.landmark_name_draft.trim().to_string();
                if let Err(err) = self.run_command(
                    Command::SetLandmark {
                        name: name.clone(),
                        fragment: Some(self.landmark_fragment_draft.clone()),
                        point: Some(self.landmark_point_draft),
                        remove: false,
                    },
                    Some(active),
                    None,
                ) {
                    self.show_error(err.to_string());
                } else {
                    self.selected_landmark = name;
                }
            }
            if clicked == Some(2) {
                self.arm_pick(PickMode::Landmark);
            }
            if clicked == Some(3)
                && let Some(doc) = &self.doc
            {
                let active = doc.active_scenario.clone();
                let name = self.landmark_name_draft.trim().to_string();
                if let Err(err) = self.run_command(
                    Command::SetLandmark {
                        name,
                        fragment: None,
                        point: None,
                        remove: true,
                    },
                    Some(active),
                    None,
                ) {
                    self.show_error(err.to_string());
                }
            }

            ui::hairline(ui);
            let meas_names: Vec<String> = self
                .doc
                .as_ref()
                .map(|d| d.scenario().measurements.keys().cloned().collect())
                .unwrap_or_default();
            field_label(ui, "Measurement");
            let mut chosen_meas = self.selected_measurement.clone();
            ComboBox::from_id_salt("sym_meas_combo")
                .width(combo_w)
                .selected_text(truncate_ellipsis(&chosen_meas, 34))
                .show_ui(ui, |ui| {
                    for n in &meas_names {
                        ui.selectable_value(&mut chosen_meas, n.clone(), n);
                    }
                });
            if chosen_meas != self.selected_measurement {
                self.selected_measurement = chosen_meas.clone();
                if let Some(doc) = &self.doc
                    && let Some(def) = doc.scenario().measurements.get(&chosen_meas)
                {
                    self.measurement_name_draft = chosen_meas;
                    self.measurement_kind_draft = def.kind;
                    for (i, role) in def.kind.roles().iter().enumerate() {
                        self.measurement_roles_draft[i] =
                            def.landmarks.get(*role).cloned().unwrap_or_default();
                    }
                }
            }

            ui.horizontal(|ui| {
                field_label(ui, "Name");
                ui.text_edit_singleline(&mut self.measurement_name_draft);
            });

            let kind_label = match self.measurement_kind_draft {
                MeasurementKind::Midline => "Midline deviation",
                MeasurementKind::Paired => "Paired symmetry",
                MeasurementKind::Ramus => "Ramus inclination",
            };
            field_label(ui, "Measure");
            ComboBox::from_id_salt("sym_kind_combo")
                .width(combo_w)
                .selected_text(kind_label)
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        &mut self.measurement_kind_draft,
                        MeasurementKind::Midline,
                        "Midline deviation",
                    );
                    ui.selectable_value(
                        &mut self.measurement_kind_draft,
                        MeasurementKind::Paired,
                        "Paired symmetry",
                    );
                    ui.selectable_value(
                        &mut self.measurement_kind_draft,
                        MeasurementKind::Ramus,
                        "Ramus inclination",
                    );
                });

            let roles = self.measurement_kind_draft.roles();
            for (idx, role) in roles.iter().enumerate() {
                let pretty = role.replace('_', " ");
                field_label(ui, &pretty);
                ComboBox::from_id_salt(("sym_role_combo", idx))
                    .width(combo_w)
                    .selected_text(truncate_ellipsis(&self.measurement_roles_draft[idx], 34))
                    .show_ui(ui, |ui| {
                        for n in &lm_names {
                            ui.selectable_value(
                                &mut self.measurement_roles_draft[idx],
                                n.clone(),
                                n,
                            );
                        }
                    });
            }

            let clicked = ui::equal_buttons(
                ui,
                &[
                    ("New", Kind::Secondary),
                    ("Save", Kind::Secondary),
                    ("Delete", Kind::Danger),
                ],
            );
            if clicked == Some(0) {
                self.measurement_name_draft.clear();
            }
            if clicked == Some(1)
                && let Some(doc) = &self.doc
            {
                let active = doc.active_scenario.clone();
                let name = self.measurement_name_draft.trim().to_string();
                let mut lm_map = BTreeMap::new();
                for (idx, role) in roles.iter().enumerate() {
                    lm_map.insert(
                        (*role).to_string(),
                        self.measurement_roles_draft[idx].clone(),
                    );
                }
                if let Err(err) = self.run_command(
                    Command::SetMeasurement {
                        name: name.clone(),
                        kind: Some(self.measurement_kind_draft),
                        landmarks: Some(lm_map),
                        remove: false,
                    },
                    Some(active),
                    None,
                ) {
                    self.show_error(err.to_string());
                } else {
                    self.selected_measurement = name;
                }
            }
            if clicked == Some(2)
                && let Some(doc) = &self.doc
            {
                let active = doc.active_scenario.clone();
                let name = self.measurement_name_draft.trim().to_string();
                if let Err(err) = self.run_command(
                    Command::SetMeasurement {
                        name,
                        kind: None,
                        landmarks: None,
                        remove: true,
                    },
                    Some(active),
                    None,
                ) {
                    self.show_error(err.to_string());
                }
            }

            // Live symmetry measurement results
            if let Some(doc) = &self.doc {
                let mut lines = Vec::new();
                for (name, res) in measurement_results(doc).unwrap_or_default() {
                    lines.push(name);
                    if res.status == "invalid" {
                        lines.push(res.error.unwrap_or_else(|| "Invalid".into()));
                    } else if let (Some(base), Some(moved)) = (res.baseline, res.moved) {
                        for (field, bval) in base {
                            let unit = if field.ends_with("_deg") { "°" } else { "mm" };
                            let title = field
                                .trim_end_matches("_deg")
                                .trim_end_matches("_mm")
                                .replace('_', " ");
                            let mval = moved.get(&field).copied().unwrap_or(0.0);
                            lines.push(format!(
                                "{title}: baseline {bval:+.2}, moved {mval:+.2} {unit}"
                            ));
                        }
                    }
                }
                if lines.is_empty() {
                    note(
                        ui,
                        "Create a named measurement to compare baseline and moved results.",
                    );
                } else {
                    note(ui, &lines.join("\n"));
                }
            }
        });
    }

    fn motion_combo_options(&self) -> Vec<(MotionSelection, String, bool)> {
        let mut out = vec![(
            MotionSelection::Target(MotionTarget::Linked),
            "Linked jaws".into(),
            true,
        )];
        let Some(doc) = &self.doc else {
            return out;
        };
        let labels = doc.fragment_labels().unwrap_or_default();
        let names = doc.fragment_names().unwrap_or_default();
        for cid in doc.upper_cuts().unwrap_or_default().into_iter().rev() {
            if let Some(target) = cid.to_motion_target() {
                let name = labels
                    .get(&cid.fragment_id())
                    .and_then(|l| names.get(l))
                    .cloned()
                    .unwrap_or_else(|| cid.default_name().into());
                out.push((MotionSelection::Target(target), name, true));
            }
        }
        out.push((
            MotionSelection::Target(MotionTarget::Mandible),
            "Distal mandible".into(),
            true,
        ));
        let genio_enabled = doc.scenario().cut_ids.contains(&CutId::Genio);
        out.push((
            MotionSelection::Target(MotionTarget::Chin),
            "Chin".into(),
            genio_enabled,
        ));
        if doc.scenario().cut_ids.contains(&CutId::Bsso) {
            out.push((
                MotionSelection::Proximal(ProximalId::Left),
                "Left proximal segment".into(),
                true,
            ));
            out.push((
                MotionSelection::Proximal(ProximalId::Right),
                "Right proximal segment".into(),
                true,
            ));
        }
        out
    }

    fn arm_pick(&mut self, mode: PickMode) {
        if self.doc.is_none() {
            return;
        }
        self.pick_mode = Some(mode);
        self.views.set_tool(SliceTool::Pick);
        self.status = format!(
            "Pick a point in a slice or the 3D view to set {}.",
            mode.label()
        );
    }

    fn reset_selected_pivot(&mut self) {
        self.finish_motion_edit();
        if self.pick_mode == Some(PickMode::Pivot) {
            self.pick_mode = None;
            self.views.set_tool(SliceTool::Navigate);
            self.status = "Pivot pick cancelled.".into();
        }
        let Some(doc) = &self.doc else {
            return;
        };
        let active = doc.active_scenario.clone();
        match self.motion_selection {
            MotionSelection::Proximal(pid) => {
                let _ = self.run_command(
                    Command::ResetProximalRotations {
                        targets: vec![pid],
                        clear_pivots: true,
                    },
                    Some(active),
                    Some("Reset proximal pivot"),
                );
            }
            MotionSelection::Target(target) => {
                let _ = self.run_command(
                    Command::ResetPivot { target },
                    Some(active),
                    Some("Reset pivot"),
                );
            }
        }
        self.status = "Pivot and rotation reset; translation retained.".into();
    }

    fn share_selected_pivot(&mut self) {
        let Some(doc) = &self.doc else {
            return;
        };
        let MotionSelection::Target(target) = self.motion_selection else {
            return;
        };
        let motion = &doc.scenario().motions[&target];
        if !motion.pivot_set {
            self.status = "Place a pivot first.".into();
            return;
        }
        let pivot = motion.pivot;
        let targets: BTreeMap<MotionTarget, MovementUpdate> = MotionTarget::ALL
            .into_iter()
            .map(|t| {
                (
                    t,
                    MovementUpdate {
                        translation: None,
                        pivot: Some(pivot),
                        rotation: None,
                    },
                )
            })
            .collect();
        let active = doc.active_scenario.clone();
        let _ = self.run_command(
            Command::SetMovements { targets },
            Some(active),
            Some("Share pivot"),
        );
    }

    fn reset_selected_motion(&mut self) {
        let Some(doc) = &self.doc else {
            return;
        };
        let active = doc.active_scenario.clone();
        match self.motion_selection {
            MotionSelection::Proximal(pid) => {
                let _ = self.run_command(
                    Command::ResetProximalRotations {
                        targets: vec![pid],
                        clear_pivots: false,
                    },
                    Some(active),
                    Some("Reset proximal rotation"),
                );
            }
            MotionSelection::Target(target) => {
                let mut targets = BTreeMap::new();
                targets.insert(
                    target,
                    MovementUpdate {
                        translation: Some([0.0; 3]),
                        pivot: None,
                        rotation: Some(RotationUpdate {
                            pitch: Some(0.0),
                            roll: Some(0.0),
                            yaw: Some(0.0),
                        }),
                    },
                );
                let _ = self.run_command(
                    Command::SetMovements { targets },
                    Some(active),
                    Some("Reset movement"),
                );
            }
        }
    }

    fn trigger_export_aligners(&mut self) {
        if self.is_busy() {
            return;
        }
        let Some(doc) = self.doc.as_mut() else {
            return;
        };
        if !doc.cuts_accepted() || doc.fragments.is_none() {
            self.show_error(
                "Review and accept the active cut combination before exporting aligner movements.",
            );
            return;
        }
        let future = rfd::AsyncFileDialog::new()
            .set_title("Choose the aligners landmarks.json (out/surgery/)")
            .add_filter("Aligners landmarks", &["json"])
            .pick_file();
        self.spawn_file_dialog(DialogPurpose::ExportAlignersSource, future);
    }

    fn show_modals(&mut self, ctx: &Context) {
        let Some(mut modal) = self.modal.take() else {
            return;
        };
        let mut keep = true;
        match &mut modal {
            Modal::ConfirmDiscard { action } => {
                let pending = action.clone();
                let response = ui::modal(
                    ctx,
                    "Unsaved project",
                    400.0,
                    false,
                    &[("Cancel", Kind::Secondary), ("Discard", Kind::Danger)],
                    |ui| {
                        ui.label("Discard unsaved changes?");
                    },
                );
                if response.clicked == Some(1) {
                    keep = false;
                    self.execute_pending_action(pending);
                } else if response.clicked.is_some() || response.dismissed {
                    keep = false;
                }
            }
            Modal::ConfirmCloseSave => {
                let response = ui::modal(
                    ctx,
                    "Unsaved project",
                    400.0,
                    false,
                    &[
                        ("Cancel", Kind::Secondary),
                        ("Discard", Kind::Danger),
                        ("Save", Kind::Primary),
                    ],
                    |ui| {
                        ui.label("Save changes before closing?");
                    },
                );
                match response.clicked {
                    Some(2) => {
                        keep = false;
                        self.after_save_close = !self.is_busy();
                        self.trigger_save(false);
                    }
                    Some(1) => {
                        keep = false;
                        self.dirty = false;
                        self.allow_close = true;
                        ctx.send_viewport_cmd(ViewportCommand::Close);
                    }
                    Some(_) => keep = false,
                    None => keep = !response.dismissed,
                }
            }
            Modal::ConfirmCloseBusy => {
                let response = ui::modal(
                    ctx,
                    "Computation running",
                    400.0,
                    false,
                    &[
                        ("Keep running", Kind::Secondary),
                        ("Yes, cancel and close", Kind::Danger),
                    ],
                    |ui| {
                        ui.label("Cancel the running computation and close?");
                    },
                );
                if response.clicked == Some(1) {
                    keep = false;
                    if self.jobs.is_busy() {
                        self.close_after_cancel = true;
                        self.jobs.cancel();
                    } else {
                        ctx.send_viewport_cmd(ViewportCommand::Close);
                    }
                } else if response.clicked.is_some() || response.dismissed {
                    keep = false;
                }
            }
            Modal::ConfirmFrameReset { angles } => {
                let next_angles = *angles;
                let response = ui::modal(
                    ctx,
                    "Change head reference",
                    440.0,
                    false,
                    &[
                        ("Cancel", Kind::Secondary),
                        ("Reset and keep segmentation", Kind::Danger),
                    ],
                    |ui| {
                        ui.label(
                            "Changing the reference resets cuts, pivots, landmarks, symmetry measurements and movement scenarios. Keep the segmentation and reset these settings?",
                        );
                    },
                );
                if response.clicked == Some(1) {
                    keep = false;
                    self.apply_frame_change(next_angles);
                } else if response.clicked.is_some() || response.dismissed {
                    keep = false;
                    self.sync_controls_from_doc();
                }
            }
            Modal::DuplicateScenario { name } => {
                let mut confirm = false;
                let response = ui::modal(
                    ctx,
                    "Duplicate scenario",
                    400.0,
                    true,
                    &[("Cancel", Kind::Secondary), ("Create", Kind::Primary)],
                    |ui| {
                        field_label(ui, "Scenario name");
                        let resp =
                            ui.add(egui::TextEdit::singleline(name).desired_width(f32::INFINITY));
                        if resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                            confirm = true;
                        }
                    },
                );
                confirm |= response.clicked == Some(1);
                if response.clicked == Some(0) || response.dismissed {
                    keep = false;
                }
                if confirm {
                    keep = false;
                    let trimmed = name.trim().to_string();
                    if let Some(doc) = &self.doc {
                        let source = Some(doc.active_scenario.clone());
                        if let Err(err) = self.run_command(
                            Command::CreateScenario {
                                name: trimmed,
                                source,
                            },
                            None,
                            None,
                        ) {
                            self.show_error(err.to_string());
                        }
                    }
                }
            }
            Modal::ExportFolder { kind, parent, name } => {
                let kind_copy = *kind;
                let parent_copy = parent.clone();
                let title = match kind_copy {
                    ExportFolderKind::Labelmaps => "Export fragment labelmaps",
                    ExportFolderKind::Images => "Export scenario images",
                };
                let response = ui::modal(
                    ctx,
                    title,
                    400.0,
                    true,
                    &[("Cancel", Kind::Secondary), ("Export", Kind::Primary)],
                    |ui| {
                        field_label(ui, "New folder name");
                        ui.add(egui::TextEdit::singleline(name).desired_width(f32::INFINITY));
                    },
                );
                if response.clicked == Some(0) || response.dismissed {
                    keep = false;
                }
                if response.clicked == Some(1) {
                    keep = false;
                    let folder = name.trim().to_string();
                    let valid = !folder.is_empty()
                        && folder != "."
                        && folder != ".."
                        && Path::new(&folder).file_name().and_then(|s| s.to_str())
                            == Some(folder.as_str());
                    if !valid {
                        self.show_error("Enter a folder name without path separators.");
                    } else if let Some(doc) = &self.doc {
                        let target = parent_copy.join(&folder);
                        let rev = doc.revision;
                        let clone = doc.clone();
                        match kind_copy {
                            ExportFolderKind::Labelmaps => {
                                self.submit_job(
                                    JobRequest::ExportLabelmaps {
                                        doc: clone,
                                        path: target,
                                    },
                                    Some(rev),
                                    "Resampling positioned fragments to a shared output grid…",
                                );
                            }
                            ExportFolderKind::Images => {
                                if let Some(meshes) = self.loaded_fragment_meshes.clone() {
                                    let hidden: BTreeSet<u8> = self.views.hidden_labels();
                                    self.submit_job(
                                        JobRequest::ExportImages {
                                            doc: clone,
                                            meshes,
                                            hidden,
                                            out_dir: target,
                                        },
                                        Some(rev),
                                        "Rendering standardized scenario views…",
                                    );
                                }
                            }
                        }
                    }
                }
            }
            Modal::ReportDetails { case } => {
                let response = ui::modal(
                    ctx,
                    "Scenario report details",
                    440.0,
                    true,
                    &[("Cancel", Kind::Secondary), ("Continue…", Kind::Primary)],
                    |ui| {
                        note(
                            ui,
                            "Optional. Printed in the report only; not saved in the project.",
                        );
                        ui.add_space(4.0);
                        egui::Grid::new("report_case_grid")
                            .num_columns(2)
                            .spacing([12.0, 8.0])
                            .show(ui, |ui| {
                                for (label, value) in [
                                    ("Patient", &mut case.patient),
                                    ("Date of birth", &mut case.birth_date),
                                    ("Case ID", &mut case.case_id),
                                    ("Surgeon / planner", &mut case.surgeon),
                                ] {
                                    let label = field_label(ui, label);
                                    ui.add(egui::TextEdit::singleline(value).desired_width(280.0))
                                        .labelled_by(label.id);
                                    ui.end_row();
                                }
                                let label = field_label(ui, "Notes");
                                ui.add(
                                    egui::TextEdit::multiline(&mut case.notes)
                                        .desired_rows(4)
                                        .desired_width(280.0),
                                )
                                .labelled_by(label.id);
                                ui.end_row();
                            });
                    },
                );
                if response.clicked == Some(0) || response.dismissed {
                    keep = false;
                }
                if response.clicked == Some(1) {
                    keep = false;
                    let case_clone = case.clone();
                    if let Some(doc) = &self.doc {
                        let default_name = format!("{}-report.pdf", doc.active_scenario);
                        let future = rfd::AsyncFileDialog::new()
                            .set_title("Export scenario report")
                            .set_file_name(&default_name)
                            .add_filter("PDF", &["pdf"])
                            .save_file();
                        self.spawn_file_dialog(
                            DialogPurpose::ExportReport { case: case_clone },
                            future,
                        );
                    }
                }
            }
            Modal::Notice {
                title,
                body,
                is_error,
            } => {
                let heading = title.clone();
                let msg = body.clone();
                let err_flag = *is_error;
                let response = ui::modal(
                    ctx,
                    &heading,
                    440.0,
                    false,
                    &[("OK", Kind::Primary)],
                    |ui| {
                        ui.label(RichText::new(msg).color(if err_flag {
                            theme::ERROR
                        } else {
                            theme::TEXT
                        }));
                    },
                );
                if response.clicked.is_some() || response.dismissed {
                    keep = false;
                }
            }
        }
        if keep && self.modal.is_none() {
            self.modal = Some(modal);
        }
    }
}

impl eframe::App for JawShiftApp {
    // Runs even while the desktop does not draw the window, when `ui` does not. Closing has to be
    // decided here, or the window would close without asking about unsaved changes.
    fn logic(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        self.poll_jobs(ctx);
        self.poll_file_dialog();

        if ctx.input(|i| i.viewport().close_requested()) && !self.allow_close {
            if self.jobs.is_busy() {
                ctx.send_viewport_cmd(ViewportCommand::CancelClose);
                self.modal = Some(Modal::ConfirmCloseBusy);
            } else if self.dirty {
                ctx.send_viewport_cmd(ViewportCommand::CancelClose);
                self.modal = Some(Modal::ConfirmCloseSave);
            }
        }
    }

    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.handle_shortcuts(&ctx);
        self.update_window_title(&ctx);
        self.show_toolbar(ui);
        self.show_status_bar(ui);
        self.show_sidebar(ui);

        let mut events = Vec::new();
        egui::CentralPanel::default()
            .frame(Frame::new().fill(theme::CANVAS))
            .show(ui, |ui| {
                if self.doc.is_none() {
                    self.show_start_card(ui);
                    return;
                }
                let override_labels = if self.stage == Stage::Separate {
                    self.pending_separation.as_ref().map(|(p, _, _)| p)
                } else if self.stage == Stage::Cut {
                    self.pending_fragments.as_ref().map(|pf| &pf.fragments)
                } else {
                    None
                };
                self.views
                    .show(ui, self.doc.as_ref(), override_labels, &mut events);
            });
        self.handle_view_events(events);
        self.show_modals(&ctx);
        ui::drop_overlay(&ctx, "Drop a volume or project to open");

        if self.is_busy() || self.remesh_deadline.is_some() {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
    }
}
