//! Background worker tests.

mod common;

use std::{
    sync::Arc,
    thread::sleep,
    time::{Duration, Instant},
};

use jawshift::{
    error::CancellationToken,
    jobs::{JobOutput, JobRequest, JobRunner},
    storage::save_project,
};

#[test]
fn a_cancel_after_the_file_was_written_still_reports_the_save() {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("case.jawshift");
    let mut runner = JobRunner::new(None);
    let request = JobRequest::SaveProject {
        doc: common::make_document(),
        path: path.clone(),
        expected_version: None,
    };
    runner.submit(request, None).unwrap();
    while !path.exists() {
        sleep(Duration::from_millis(2));
    }
    runner.cancel();
    let (_, result) = loop {
        if let Some(finished) = runner.poll().1 {
            break finished;
        }
        sleep(Duration::from_millis(2));
    };
    let Ok(JobOutput::Saved { file_version, .. }) = result else {
        panic!("the save was reported as cancelled");
    };
    // The next save needs the version of the file on disk, or it fails as an external conflict.
    let mut doc = common::make_document();
    let cancel = CancellationToken::new();
    save_project(
        &mut doc,
        &path,
        Some(Some(file_version)),
        false,
        None,
        &cancel,
    )
    .unwrap();
}

#[test]
fn a_crashed_computation_leaves_the_runner_usable() {
    let mut doc = common::make_document();
    doc.source = Arc::new(Vec::new()); // Shorter than the geometry says, so reading a voxel panics.
    let mut runner = JobRunner::new(None);
    let request = JobRequest::SelectComponent {
        doc,
        xyz: [10.0; 3],
        label: 2,
    };
    runner.submit(request, None).unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    let result = loop {
        if let Some((_, result)) = runner.poll().1 {
            break result;
        }
        assert!(Instant::now() < deadline, "the runner stayed busy");
        sleep(Duration::from_millis(2));
    };
    assert!(result.is_err());
    assert!(!runner.is_busy());
}
