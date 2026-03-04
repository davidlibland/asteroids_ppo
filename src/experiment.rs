use std::collections::VecDeque;
use std::fs;
use std::path::Path;
use bincode;

use burn::tensor::backend::{AutodiffBackend, Backend};

use crate::config::HyperParams;
use crate::rl::{RLInner, StateActionReward};

const EXPERIMENTS_DIR: &str = "experiments";

/// Everything the caller needs to start a training run.
pub struct RunSetup {
    /// Directory for this run: models, TensorBoard events, step counter, trajectory data.
    pub run_dir: String,
    pub initial_step: usize,
    pub data_buffer: VecDeque<StateActionReward>,
    #[allow(unused_variables)]
    pub resumed: bool,
}

/// Decide which run to use and load its state into `inner`.
///
/// Strategy:
/// 1. If `fresh` is false, find the highest-numbered `experiments/run_<n>/` and
///    try to resume it (all-or-nothing: trajectory + step + both nets).
/// 2. If `fresh` is true, or if resumption fails, increment the highest ID to get
///    a new run directory, create it, and return with step=0 and an empty buffer.
///
/// In both cases the resolved `HyperParams` are written to `{run_dir}/hparams.yaml`
/// so the configuration is always archived alongside the weights.
pub fn setup_run<B>(fresh: bool, inner: &mut RLInner<B>, hp: &HyperParams) -> RunSetup
where
    B: AutodiffBackend,
    <B as Backend>::Device: Default,
{
    fs::create_dir_all(EXPERIMENTS_DIR).ok();
    let highest_id = find_highest_run_id();

    if !fresh {
        if let Some(id) = highest_id {
            let dir = format!("{EXPERIMENTS_DIR}/run_{id}");
            if let Some(setup) = try_resume(&dir, inner, hp.net_hidden_dim) {
                println!("[experiment] Resumed run {id} from {dir} at step {}", setup.initial_step);
                save_hparams(hp, &dir);
                return setup;
            }
            eprintln!("[experiment] Resume from {dir} failed; starting a new run.");
        }
    }

    let new_id = highest_id.map(|id| id + 1).unwrap_or(0);
    let dir = format!("{EXPERIMENTS_DIR}/run_{new_id}");
    fs::create_dir_all(&dir).ok();
    println!("[experiment] Starting fresh run {new_id} at {dir}");
    save_hparams(hp, &dir);

    RunSetup {
        run_dir: dir,
        initial_step: 0,
        data_buffer: VecDeque::new(),
        resumed: false,
    }
}

/// Serialize `hp` to `{dir}/hparams.yaml`.  Errors are non-fatal.
fn save_hparams(hp: &HyperParams, dir: &str) {
    match serde_yaml::to_string(hp) {
        Ok(yaml) => {
            let path = format!("{dir}/hparams.yaml");
            if let Err(e) = fs::write(&path, yaml) {
                eprintln!("[experiment] Failed to write {path}: {e}");
            } else {
                println!("[experiment] Hyperparameters saved to {path}");
            }
        }
        Err(e) => eprintln!("[experiment] Failed to serialise hparams: {e}"),
    }
}

// --- Internals ---

/// Returns the path to the latest run directory, or `None` if no runs exist.
pub fn find_latest_run_dir() -> Option<String> {
    let id = find_highest_run_id()?;
    Some(format!("{EXPERIMENTS_DIR}/run_{id}"))
}

fn find_highest_run_id() -> Option<u32> {
    let entries = fs::read_dir(EXPERIMENTS_DIR).ok()?;
    let mut max_id: Option<u32> = None;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if let Some(suffix) = name.strip_prefix("run_") {
            if let Ok(id) = suffix.parse::<u32>() {
                max_id = Some(max_id.map_or(id, |m: u32| m.max(id)));
            }
        }
    }
    max_id
}

/// Try to resume a run from `dir`.  Returns `None` if any required file is
/// missing, unparseable, or the nets fail to load.  The check is all-or-nothing:
/// `inner` is only mutated when all components load successfully.
fn try_resume<B>(dir: &str, inner: &mut RLInner<B>, net_hidden_dim: usize) -> Option<RunSetup>
where
    B: AutodiffBackend,
    <B as Backend>::Device: Default,
{
    let traj_path = format!("{dir}/trajectory_data.bin");
    let step_path = format!("{dir}/step.txt");

    // Bail early if files are absent — avoids touching inner at all.
    if !Path::new(&traj_path).exists() || !Path::new(&step_path).exists() {
        return None;
    }

    let raw = fs::read(&traj_path).ok()?;
    let traj_list: Vec<StateActionReward> = bincode::deserialize(&raw).ok()?;
    let step_str = fs::read_to_string(&step_path).ok()?;
    let initial_step: usize = step_str.trim().parse().ok()?;

    // try_load_rlinner is all-or-nothing for the two nets; optimizers are best-effort.
    if !crate::rl::try_load_rlinner(inner, dir, net_hidden_dim) {
        return None;
    }

    let mut data_buffer: VecDeque<StateActionReward> = VecDeque::new();
    data_buffer.extend(traj_list);
    println!(
        "[experiment] Loaded {} trajectory samples from {traj_path}",
        data_buffer.len()
    );

    Some(RunSetup {
        run_dir: dir.to_string(),
        initial_step,
        data_buffer,
        resumed: true,
    })
}
