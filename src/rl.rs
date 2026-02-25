use bevy::{prelude::*};
use rand::Rng;
use serde::{Deserialize, Serialize};
use burn::{prelude::*, nn::{Linear, LinearConfig, LayerNorm, LayerNormConfig}, backend::{NdArray, Autodiff}};
use burn::module::AutodiffModule;
use burn::module::Initializer;
use burn::optim::{Adam, GradientsParams, Optimizer};
use burn::optim::adaptor::OptimizerAdaptor;
use burn::tensor::{TensorData, activation::log_softmax, activation::silu};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::sync::mpsc::{SyncSender, Receiver};
use std::time::Duration;
use tensorboard_rs::summary_writer::SummaryWriter;
use std::fs;

use crate::constants::*;
use crate::components::{ActivePowerups, Asteroid, EnemyShip, PlayerShip, Velocity, POWERUP_BIT_RAPID_FIRE};

// Constants:

const USE_VALUE_NET: bool = true;
const USE_PPO_CLIP: bool = true;
const PPO_EPSILON: f32 = 0.2;
const MODEL_DIR: &str = "asteroids_rl_model";

// --- Trajectory Types ---

#[allow(dead_code)]
#[derive(Clone, Copy, Serialize, Deserialize)]
pub enum SpaceObjectKind {
    Ship,
    Asteroid,
    Gold,
    PowerUp,
}

#[allow(dead_code)]
#[derive(Clone, Serialize, Deserialize)]
pub struct ShipState {
    pub vel: f32,
    pub powerup: u8, // bitfield: 1 = rapid fire active, 2 = reserved for future
    pub objects: Vec<SpaceObject>,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct SpaceObject {
    pub pos: Vec2,
    pub vel: Vec2,
    pub kind: SpaceObjectKind,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum TurnAction { Left, Right, None }

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum ThrustAction { On, Off }

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum LaserAction { Fire, None }

#[allow(dead_code)]
#[derive(Clone, Serialize, Deserialize)]
pub struct Action {
    pub turn: TurnAction,
    pub thrust: ThrustAction,
    pub laser: LaserAction,
}

#[derive(Component, Clone, Serialize, Deserialize)]
pub struct Trajectory {
    pub states: Vec<ShipState>,
    pub actions: Vec<Action>,
    /// Per-step rewards.  Initialised to 0; retroactively incremented when a
    /// laser fired at that step later destroys something.
    pub rewards: Vec<i32>,
}

#[allow(dead_code)]
#[derive(Serialize, Deserialize)]
pub struct StateActionReward {
    pub flat_state: Vec<f32>,
    pub action: Action,
    pub advantage: f32,
    pub value_target: f32,
    pub old_log_prob: f32,
}

impl Trajectory {
    pub fn new() -> Self {
        Self {
            states: Vec::new(),
            actions: Vec::new(),
            rewards: Vec::new(),
        }
    }
}

// --- Policy & Value Network ---

/// The NdArray CPU backend used for all policy inference.
pub type AiBackend = NdArray;
/// Autodiff wrapper around AiBackend; used during training.
pub type TrainBackend = Autodiff<AiBackend>;
/// Concrete optimizer type for the policy network.
pub type RLOptim = OptimizerAdaptor<Adam, RLNet<TrainBackend>, TrainBackend>;

/// Two-layer policy network shared by all AI ships.
/// Input: nearest object features; output: 7 logits (3 turn + 2 thrust + 2 laser).
#[derive(Module, Debug)]
pub struct RLNet<B: Backend> {
    efc1: Linear<B>,
    norm1: LayerNorm<B>,
    efc2: Linear<B>,
    norm2: LayerNorm<B>,
    dfc1: Linear<B>,
    norm3: LayerNorm<B>,
    dfc2: Linear<B>,
}

impl<B: Backend> RLNet<B> {
    pub fn new(device: &B::Device, output_dim: usize) -> Self {
        Self {
            efc1: LinearConfig::new(NET_INPUT_DIM, NET_HIDDEN_DIM).init(device),
            norm1: LayerNormConfig::new( NET_HIDDEN_DIM).init(device),
            efc2: LinearConfig::new(NET_HIDDEN_DIM, NET_HIDDEN_DIM).init(device),
            norm2: LayerNormConfig::new(NET_HIDDEN_DIM).init(device),
            dfc1: LinearConfig::new(NET_HIDDEN_DIM, NET_HIDDEN_DIM).init(device),
            norm3: LayerNormConfig::new(NET_HIDDEN_DIM).init(device),
            dfc2: LinearConfig::new(NET_HIDDEN_DIM, output_dim)
                .with_initializer(Initializer::Zeros)
                .init(device),
        }
    }

    pub fn forward(&self, xs: Tensor<B, 3>) -> Tensor<B, 2> {
        let xs: Tensor<B, 3> = self.efc1.forward(xs);
        let xs = self.norm1.forward(xs);
        let xs = silu(xs);
        let xs = self.efc2.forward(xs);
        // Max-pool over the object dimension → [B, H]
        let x: Tensor<B, 2> = xs.max_dim(1).squeeze_dim(1);
        let x = self.norm2.forward(x);
        let x = silu(x);
        let x = self.dfc1.forward(x);
        let x = self.norm3.forward(x);
        let x = silu(x);
        let x = self.dfc2.forward(x);
        x
    }
}

/// The training state owned entirely by the background thread.
pub struct RLInner {
    pub policy_net: Option<RLNet<TrainBackend>>,
    pub value_net: Option<RLNet<TrainBackend>>,
    pub policy_optim: RLOptim,
    pub value_optim: RLOptim,
}

/// Bevy resource.  Slimmed down to only what the game thread needs:
/// a read-only view of the latest inference weights and a channel to
/// send completed trajectories to the training thread.
#[derive(Resource)]
pub struct RLResource {
    /// Latest policy weights in inference mode; updated by training thread.
    pub inference_policy: Arc<Mutex<RLNet<AiBackend>>>,
    /// Non-blocking send: trajectories are dropped if the channel is full.
    pub traj_tx: SyncSender<Trajectory>,
    pub device: <AiBackend as Backend>::Device,
}

// --- Helper functions ---

pub fn next_run_dir(base: &str) -> String {
    let max = fs::read_dir(base)
        .map(|entries| {
            entries
                .filter_map(|e| e.ok())
                .filter_map(|e| e.file_name().into_string().ok())
                .filter_map(|name| name.strip_prefix("run_")?.parse::<u32>().ok())
                .max()
                .unwrap_or(0)
        })
        .unwrap_or(0);
    format!("{}/run_{:03}", base, max + 1)
}

/// Save the policy and value nets (and their Adam optimizer states) to `MODEL_DIR`.
/// Errors are printed to stderr but are not fatal — the game keeps running.
pub fn save_rlinner(inner: &RLInner) {
    use burn::record::{BinFileRecorder, FullPrecisionSettings, Recorder};
    use std::path::PathBuf;
    let recorder = BinFileRecorder::<FullPrecisionSettings>::default();
    fs::create_dir_all(MODEL_DIR).ok();
    if let Some(net) = &inner.policy_net {
        if let Err(e) = net.clone().save_file(format!("{MODEL_DIR}/policy"), &recorder) {
            eprintln!("[rl] Failed to save policy net: {e}");
        }
    }
    if let Some(net) = &inner.value_net {
        if let Err(e) = net.clone().save_file(format!("{MODEL_DIR}/value"), &recorder) {
            eprintln!("[rl] Failed to save value net: {e}");
        }
    }
    if let Err(e) = Recorder::<TrainBackend>::record(
        &recorder,
        inner.policy_optim.to_record(),
        PathBuf::from(format!("{MODEL_DIR}/policy_optim")),
    ) {
        eprintln!("[rl] Failed to save policy optim: {e}");
    }
    if let Err(e) = Recorder::<TrainBackend>::record(
        &recorder,
        inner.value_optim.to_record(),
        PathBuf::from(format!("{MODEL_DIR}/value_optim")),
    ) {
        eprintln!("[rl] Failed to save value optim: {e}");
    }
}

/// Try to load previously saved nets and optimizer states from `MODEL_DIR` into `inner`.
/// If a file is missing or corrupt, the freshly-initialised value already in `inner`
/// is left in place and the failure is printed to stderr.
pub fn try_load_rlinner(inner: &mut RLInner) {
    use burn::optim::AdamConfig;
    use burn::record::{BinFileRecorder, FullPrecisionSettings, Recorder};
    use std::path::PathBuf;
    let recorder = BinFileRecorder::<FullPrecisionSettings>::default();
    let device: <TrainBackend as Backend>::Device = Default::default();

    match RLNet::<TrainBackend>::new(&device, POLICY_OUTPUT_DIM)
        .load_file(format!("{MODEL_DIR}/policy"), &recorder, &device)
    {
        Ok(net) => {
            inner.policy_net = Some(net);
            println!("[rl] Loaded policy net from {MODEL_DIR}/policy.bin");
        }
        Err(e) => eprintln!("[rl] Could not load policy net (starting fresh): {e}"),
    }

    match RLNet::<TrainBackend>::new(&device, 1)
        .load_file(format!("{MODEL_DIR}/value"), &recorder, &device)
    {
        Ok(net) => {
            inner.value_net = Some(net);
            println!("[rl] Loaded value net from {MODEL_DIR}/value.bin");
        }
        Err(e) => eprintln!("[rl] Could not load value net (starting fresh): {e}"),
    }

    match Recorder::<TrainBackend>::load(
        &recorder,
        PathBuf::from(format!("{MODEL_DIR}/policy_optim")),
        &device,
    ) {
        Ok(record) => {
            let old = std::mem::replace(&mut inner.policy_optim, AdamConfig::new().init());
            inner.policy_optim = old.load_record(record);
            println!("[rl] Loaded policy optim from {MODEL_DIR}/policy_optim.bin");
        }
        Err(e) => eprintln!("[rl] Could not load policy optim (starting fresh): {e}"),
    }

    match Recorder::<TrainBackend>::load(
        &recorder,
        PathBuf::from(format!("{MODEL_DIR}/value_optim")),
        &device,
    ) {
        Ok(record) => {
            let old = std::mem::replace(&mut inner.value_optim, AdamConfig::new().init());
            inner.value_optim = old.load_record(record);
            println!("[rl] Loaded value optim from {MODEL_DIR}/value_optim.bin");
        }
        Err(e) => eprintln!("[rl] Could not load value optim (starting fresh): {e}"),
    }
}

/// Sample an index from a slice of raw logits using the softmax distribution.
pub fn softmax_sample(logits: &[f32], rng: &mut impl Rng) -> usize {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let r: f32 = rng.gen_range(0.0f32..1.0f32);
    let mut cumsum = 0.0f32;
    for (i, &e) in exps.iter().enumerate() {
        cumsum += e / sum;
        if r <= cumsum {
            return i;
        }
    }
    exps.len() - 1
}

/// Validate trajectory invariants then ship it to the training thread.
/// Returns immediately; all computation runs in the background.
pub fn validate_trajectory(traj: &Trajectory, rl: &RLResource) {
    let ns = traj.states.len();
    let na = traj.actions.len();
    let nr = traj.rewards.len();
    assert_eq!(
        ns, na,
        "Trajectory invariant violated on death: states.len()={ns} != actions.len()={na}"
    );
    assert_eq!(
        ns, nr,
        "Trajectory invariant violated on death: states.len()={ns} != rewards.len()={nr}"
    );
    for (i, (action, reward)) in traj.actions.iter().zip(&traj.rewards).enumerate() {
        if *reward != 0 {
            match action.laser {
                LaserAction::Fire => {},
                _ => panic!(
                    "Trajectory invariant violated on death: reward at step {i} without laser fire"
                ),
            }
        }
    }

    // Non-blocking: if the training thread is busy and the channel is full,
    // this trajectory is dropped rather than stalling the game thread.
    rl.traj_tx.try_send(traj.clone()).ok();
}

fn smallest_by_key<T, K, F>(v: &[T], k: usize, key_fn: F) -> Vec<&T>
where
    K: Ord,
    F: Fn(&T) -> K,
{
    let mut indices: Vec<usize> = (0..v.len()).collect();
    indices.sort_by_key(|&i| key_fn(&v[i]));
    indices[..k.min(v.len())].iter().map(|&i| &v[i]).collect()
}

/// Flatten a [`ShipState`] into the fixed-length input vector fed to the policy network.
///
/// **Layout** — each row corresponds to one nearby object; there are `NET_NUM_OBJECTS`
/// rows, zero-padded if fewer objects are visible.  Within each row:
///
/// | index | meaning                          |
/// |-------|----------------------------------|
/// | 0–1   | relative position (x, y) of the object in ship-local frame |
/// | 2–3   | velocity (x, y) of the object in ship-local frame |
/// | 4     | own speed (scalar)               |
/// | 5     | rapid-fire active? (0.0 or 1.0)  |
/// | 6     | reserved powerup bit (0.0 or 1.0) |
/// | 7–10  | one-hot object kind (Ship, Asteroid, Gold, PowerUp) |
///
/// Total per-row width = `NET_INPUT_DIM` (currently 11).
///
/// **Adding a new powerup** — append its bit as a new float to each row, then bump
/// `NET_INPUT_DIM` in `constants.rs` by 1.  ⚠ This invalidates saved model weights.
/// See the [`ActivePowerups`] doc block in `components.rs` for the full checklist.
pub fn state_to_flat_vector(state: &ShipState) -> Vec<f32> {
    let closest_objects = smallest_by_key(&state.objects, NET_NUM_OBJECTS, |o| {
        let dx = o.pos.x;
        let dy = o.pos.y;
        ordered_float::OrderedFloat(dx * dx + dy * dy)
    });
    let one_hot_kind = |kind: SpaceObjectKind| match kind {
        SpaceObjectKind::Ship => [1.0, 0.0, 0.0, 0.0],
        SpaceObjectKind::Asteroid => [0.0, 1.0, 0.0, 0.0],
        SpaceObjectKind::Gold => [0.0, 0.0, 1.0, 0.0],
        SpaceObjectKind::PowerUp => [0.0, 0.0, 0.0, 1.0],
    };
    // Layout (must match NET_INPUT_DIM = 11):
    //   pos(2) + vel(2) + own_speed(1) + powerup_bits(2) + one_hot_kind(4)
    let powerup_rapid  = ((state.powerup & POWERUP_BIT_RAPID_FIRE) != 0) as u8 as f32;
    let powerup_reserv = ((state.powerup >> 1) & 1) as f32;
    let closest_states: Vec<[f32; NET_INPUT_DIM]> = closest_objects.iter().map(|o|
        [o.pos.x, o.pos.y, o.vel.x, o.vel.y, state.vel,
         powerup_rapid, powerup_reserv,
         one_hot_kind(o.kind)[0], one_hot_kind(o.kind)[1], one_hot_kind(o.kind)[2], one_hot_kind(o.kind)[3]]
    ).collect();
    let mut padded = closest_states;
    while padded.len() < NET_NUM_OBJECTS {
        padded.push([0.0; NET_INPUT_DIM]);
    }
    padded.into_iter()
        .flat_map(|arr: [f32; NET_INPUT_DIM]| arr.into_iter())
        .collect()
}

// --- Training thread internals ---

/// GAE computation + buffer update.  Runs on the training thread.
fn process_trajectory_on_thread(
    traj: &Trajectory,
    inner: &RLInner,
    data_buffer: &mut VecDeque<StateActionReward>,
    device: &<AiBackend as Backend>::Device,
    writer: &mut SummaryWriter,
    step: usize,
) {
    let t = traj.states.len();
    if t == 0 { return; }

    let flat_states: Vec<Vec<f32>> = traj.states.iter().map(state_to_flat_vector).collect();

    // Single batched value-net forward pass over the whole trajectory.
    let values: Vec<f32> = if USE_VALUE_NET {
        let net = inner.value_net.as_ref().unwrap().valid();
        let batch_data: Vec<f32> = flat_states.iter().flat_map(|v| v.iter().cloned()).collect();
        let input = Tensor::<AiBackend, 3>::from_data(
            TensorData::new(batch_data, [t, NET_NUM_OBJECTS, NET_INPUT_DIM]),
            device,
        );
        net.forward(input).into_data().into_vec().unwrap()
    } else {
        vec![0.0f32; t]
    };

    // GAE backward sweep.
    let mut gae = 0.0f32;
    let mut advantages = vec![0.0f32; t];
    let mut value_targets = vec![0.0f32; t];
    for i in (0..t).rev() {
        let r = traj.rewards[i] as f32 + if i == t - 1 { DEALTH_PENALTY as f32 } else { 0.0 };
        let v_next = if i + 1 < t { values[i + 1] } else { 0.0 };
        let delta = r + DISCOUNT_FACTOR * v_next - values[i];
        gae = delta + DISCOUNT_FACTOR * GAE_LAMBDA * gae;
        advantages[i] = gae;
        value_targets[i] = gae + values[i];
    }

    // Compute the current policy's action probabilities for this trajectory, to use as the "old policy" in PPO.
    let old_log_probs: Vec<f32> = if USE_PPO_CLIP {
        let net = inner.policy_net.as_ref().unwrap().valid();
        let batch_data: Vec<f32> = flat_states.iter().flat_map(|v| v.iter().cloned()).collect();
        let input = Tensor::<AiBackend, 3>::from_data(
            TensorData::new(batch_data, [t, NET_NUM_OBJECTS, NET_INPUT_DIM]),
            device,
        );
        let ti = Tensor::<AiBackend, 2, Int>::from_data(
            TensorData::new(traj.actions.iter().map(|a| match a.turn {
                TurnAction::Left => 0,
                TurnAction::Right => 1,
                TurnAction::None => 2,
            }).collect(), [t, 1]), device);
        let ui = Tensor::<AiBackend, 2, Int>::from_data(
            TensorData::new(traj.actions.iter().map(|a| match a.thrust {
                ThrustAction::On => 0,
                ThrustAction::Off => 1,
            }).collect(), [t, 1]), device);
        let li = Tensor::<AiBackend, 2, Int>::from_data(
            TensorData::new(traj.actions.iter().map(|a| match a.laser {
                LaserAction::Fire => 0,
                LaserAction::None => 1,
            }).collect(), [t, 1]), device);
        let logits = net.forward(input);
        let turn_lps   = log_softmax(logits.clone().narrow(1, 0, 3), 1);
        let thrust_lps = log_softmax(logits.clone().narrow(1, 3, 2), 1);
        let laser_lps  = log_softmax(logits.narrow(1, 5, 2), 1);
        let log_probs = turn_lps.clone().gather(1, ti)
                + thrust_lps.clone().gather(1, ui)
                + laser_lps.clone().gather(1, li);
        log_probs.into_data().into_vec().unwrap()
    } else {
        vec![0.0f32; t]
    };

    let sar_list: Vec<StateActionReward> = flat_states.into_iter()
        .zip(traj.actions.iter())
        .zip(advantages)
        .zip(value_targets)
        .zip(old_log_probs)
        .map(|((((flat_state, action), advantage), value_target), old_log_prob)| StateActionReward {
            flat_state,
            action: action.clone(),
            advantage,
            value_target,
            old_log_prob,
        })
        .collect();

    data_buffer.extend(sar_list);
    if data_buffer.len() > MAX_TRAJECTORY_LENGTH {
        let drain_len = data_buffer.len() - MAX_TRAJECTORY_LENGTH;
        data_buffer.drain(..drain_len);
    }

    let yaml_string = serde_yaml::to_string(data_buffer).unwrap();
    std::fs::write("trajectory_data.yaml", yaml_string).unwrap();

    let total_return: f32 = traj.rewards.iter().sum::<i32>() as f32 + DEALTH_PENALTY as f32;
    writer.add_scalar("reward", total_return, step);
}

/// Run `n_steps` gradient updates.  Runs on the training thread with direct
/// (mutex-free) access to nets and buffer.
fn train_steps_on_thread(
    inner: &mut RLInner,
    data_buffer: &VecDeque<StateActionReward>,
    device: &<AiBackend as Backend>::Device,
    writer: &mut SummaryWriter,
    step: &mut usize,
    n_steps: usize,
) {
    if data_buffer.len() < BATCH_SIZE { return; }
    let n_data = data_buffer.len();
    let mut rng = rand::thread_rng();

    for _ in 0..n_steps {
        let (states_tensor, advantage_tensor, value_target_tensor, old_log_probs, ti, ui, li) = {
            let batch: Vec<&StateActionReward> = (0..BATCH_SIZE)
                .map(|_| &data_buffer[rng.gen_range(0..n_data)])
                .collect();

            let state_data: Vec<f32>        = batch.iter().flat_map(|s| s.flat_state.iter().cloned()).collect();
            let advantage_data: Vec<f32>    = batch.iter().map(|s| s.advantage).collect();
            let value_target_data: Vec<f32> = batch.iter().map(|s| s.value_target).collect();
            let old_log_prob_data: Vec<f32> = batch.iter().map(|s| s.old_log_prob).collect();
            let turn_idxs: Vec<i64>   = batch.iter().map(|s| match s.action.turn   { TurnAction::Left  => 0, TurnAction::Right => 1, TurnAction::None => 2 }).collect();
            let thrust_idxs: Vec<i64> = batch.iter().map(|s| match s.action.thrust { ThrustAction::On  => 0, ThrustAction::Off => 1 }).collect();
            let laser_idxs: Vec<i64>  = batch.iter().map(|s| match s.action.laser  { LaserAction::Fire => 0, LaserAction::None => 1 }).collect();

            let states        = Tensor::<TrainBackend, 3>::from_data(TensorData::new(state_data,          [BATCH_SIZE, NET_NUM_OBJECTS, NET_INPUT_DIM]), device);
            let advantages    = Tensor::<TrainBackend, 2>::from_data(TensorData::new(advantage_data,      [BATCH_SIZE, 1]), device);
            let value_targets = Tensor::<TrainBackend, 2>::from_data(TensorData::new(value_target_data,   [BATCH_SIZE, 1]), device);
            let old_log_probs    = Tensor::<TrainBackend, 2>::from_data(TensorData::new(old_log_prob_data,      [BATCH_SIZE, 1]), device);
            let ti = Tensor::<TrainBackend, 2, Int>::from_data(TensorData::new(turn_idxs,   [BATCH_SIZE, 1]), device);
            let ui = Tensor::<TrainBackend, 2, Int>::from_data(TensorData::new(thrust_idxs, [BATCH_SIZE, 1]), device);
            let li = Tensor::<TrainBackend, 2, Int>::from_data(TensorData::new(laser_idxs,  [BATCH_SIZE, 1]), device);
            (states, advantages, value_targets, old_log_probs, ti, ui, li)
        };

        // Value net: train against pre-computed GAE targets.
        if USE_VALUE_NET {
            let value_grads = {
                let net = inner.value_net.as_ref().unwrap();
                let values = net.forward(states_tensor.clone());
                let value_loss = (values - value_target_tensor).square().mean();

                if *step % 100 == 0 {
                    let v = value_loss.clone().into_scalar().to_f64();
                    writer.add_scalar("train/value_loss", v as f32, *step);
                }

                let raw = value_loss.backward();
                GradientsParams::from_grads(raw, net)
            };
            let value_net = inner.value_net.take().unwrap();
            let value_net = inner.value_optim.step(LEARNING_RATE, value_net, value_grads);
            inner.value_net = Some(value_net);
        }

        // Policy net: REINFORCE loss with GAE advantage.
        let grads = {
            let net = inner.policy_net.as_ref().unwrap();
            let logits = net.forward(states_tensor);                           // [N, 7]

            let turn_lps   = log_softmax(logits.clone().narrow(1, 0, 3), 1);  // [N, 3]
            let thrust_lps = log_softmax(logits.clone().narrow(1, 3, 2), 1);  // [N, 2]
            let laser_lps  = log_softmax(logits.narrow(1, 5, 2), 1);          // [N, 2]

            let log_prob = turn_lps.clone().gather(1, ti)
                + thrust_lps.clone().gather(1, ui)
                + laser_lps.clone().gather(1, li);
            let entropy = (-(turn_lps.clone().mul(turn_lps.exp())).sum_dim(1)
                - thrust_lps.clone().mul(thrust_lps.exp()).sum_dim(1)
                - laser_lps.clone().mul(laser_lps.exp()).sum_dim(1)).mean();
            let pure_loss = if USE_PPO_CLIP {
                let ratio = (log_prob - old_log_probs).exp();
                let clipped_ratio = ratio.clamp(1.0-PPO_EPSILON, 1.0+PPO_EPSILON);
                let clipped_product = clipped_ratio * advantage_tensor;
                clipped_product.mean().neg()
            } else {
                let product: Tensor<TrainBackend, 2> = log_prob * advantage_tensor;
                product.mean().neg()
            };
            let loss = pure_loss.clone() + ENTROPY_COEFF * entropy.clone().neg();

            if *step % 100 == 0 {
                let loss_val = pure_loss.clone().into_scalar().to_f64();
                let entropy_val = entropy.into_scalar().to_f64();
                writer.add_scalar("train/loss", loss_val as f32, *step);
                writer.add_scalar("train/entropy", entropy_val as f32, *step);
            }

            let raw = loss.backward();
            GradientsParams::from_grads(raw, net)
        };

        let net = inner.policy_net.take().unwrap();
        let net = inner.policy_optim.step(LEARNING_RATE, net, grads);
        inner.policy_net = Some(net);
        *step += 1;
    }
}

/// Spawn the background training thread.  Returns a join handle (can be ignored).
/// The thread owns `inner`, `data_buffer`, logging, and pushes weight updates to
/// `inference_policy` so the game thread always has fresh weights.
pub fn spawn_training_thread(
    inner: RLInner,
    data_buffer: VecDeque<StateActionReward>,
    traj_rx: Receiver<Trajectory>,
    inference_policy: Arc<Mutex<RLNet<AiBackend>>>,
    log_dir: String,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut inner = inner;
        let mut data_buffer = data_buffer;
        let mut writer = SummaryWriter::new(&log_dir);
        let mut step = 0usize;
        let device: <AiBackend as Backend>::Device = Default::default();

        loop {
            // Block up to one frame waiting for a new trajectory.
            match traj_rx.recv_timeout(Duration::from_millis(16)) {
                Ok(traj) => {
                    process_trajectory_on_thread(
                        &traj, &inner, &mut data_buffer, &device, &mut writer, step,
                    );
                    train_steps_on_thread(
                        &mut inner, &mut data_buffer, &device, &mut writer, &mut step,
                        DEATH_SGD_STEPS,
                    );
                    save_rlinner(&inner);
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            }

            // Steady-state: keep training as long as buffer is warm.
            train_steps_on_thread(
                &mut inner, &mut data_buffer, &device, &mut writer, &mut step,
                FRAME_SGD_STEPS,
            );

            // Push fresh inference weights after each loop iteration.
            let updated = inner.policy_net.as_ref().unwrap().valid();
            *inference_policy.lock().unwrap() = updated;
        }
    })
}

// --- Bevy Systems ---

pub fn record_trajectories(
    rl: Res<RLResource>,
    mut param_set: ParamSet<(
        Query<(Entity, &Transform, &Velocity, &mut Trajectory, &ActivePowerups), With<EnemyShip>>,
        Query<(Entity, &Transform, &Velocity), With<EnemyShip>>,
    )>,
    player_query: Query<(&Transform, &Velocity), With<PlayerShip>>,
    asteroid_query: Query<(&Transform, &Velocity), With<Asteroid>>,
) {
    let mut rng = rand::thread_rng();
    // Clone the inference net once per frame (small model, fast clone).
    let inference_net: RLNet<AiBackend> = rl.inference_policy.lock().unwrap().clone();

    // Immutable world snapshot collected into Vecs to release the borrow before p0.
    let enemy_ships: Vec<(Entity, Vec2, Vec2)> = param_set.p1()
        .iter()
        .map(|(e, tf, vel)| (e, tf.translation.truncate(), vel.0))
        .collect();

    let player: Option<(Vec2, Vec2)> = player_query
        .get_single()
        .ok()
        .map(|(tf, vel)| (tf.translation.truncate(), vel.0));

    let asteroids: Vec<(Vec2, Vec2)> = asteroid_query
        .iter()
        .map(|(tf, vel)| (tf.translation.truncate(), vel.0))
        .collect();

    for (entity, tf, vel_comp, mut traj, ship_powerups) in param_set.p0().iter_mut() {
        let ship_pos = tf.translation.truncate();
        let ship_vel = vel_comp.0;
        let ship_dir = tf.rotation * Vec3::Y;

        // Build rotation R that maps ship_dir onto the +X axis.
        let angle = -ship_dir.y.atan2(ship_dir.x);
        let (sin_a, cos_a) = angle.sin_cos();
        let rotate_r = |v: Vec2| Vec2::new(
            v.x * cos_a - v.y * sin_a,
            v.x * sin_a + v.y * cos_a,
        );

        let hw = WINDOW_WIDTH / 2.0;
        let hh = WINDOW_HEIGHT / 2.0;
        let relative_pos = |obj_pos: Vec2| -> Vec2 {
            let mut rel = obj_pos - ship_pos;
            if rel.x >  hw { rel.x -= WINDOW_WIDTH;  }
            if rel.x < -hw { rel.x += WINDOW_WIDTH;  }
            if rel.y >  hh { rel.y -= WINDOW_HEIGHT; }
            if rel.y < -hh { rel.y += WINDOW_HEIGHT; }
            rotate_r(rel)
        };

        let mut objects: Vec<SpaceObject> = Vec::new();
        for &(e, epos, evel) in &enemy_ships {
            if e == entity { continue; }
            objects.push(SpaceObject { pos: relative_pos(epos), vel: rotate_r(evel), kind: SpaceObjectKind::Ship });
        }
        if let Some((ppos, pvel)) = player {
            objects.push(SpaceObject { pos: relative_pos(ppos), vel: rotate_r(pvel), kind: SpaceObjectKind::Ship });
        }
        for &(apos, avel) in &asteroids {
            objects.push(SpaceObject { pos: relative_pos(apos), vel: rotate_r(avel), kind: SpaceObjectKind::Asteroid });
        }

        let closest_objects = smallest_by_key(&objects, NET_NUM_OBJECTS, |o| {
            let dx = o.pos.x;
            let dy = o.pos.y;
            ordered_float::OrderedFloat(dx * dx + dy * dy)
        }).into_iter().cloned().collect();

        let state = ShipState { vel: ship_vel.length(), powerup: ship_powerups.flags, objects: closest_objects };
        let flat_state = state_to_flat_vector(&state);
        let reward = 0i32;

        let input = Tensor::<AiBackend, 3>::from_data(
            TensorData::new(flat_state, vec![1, NET_NUM_OBJECTS, NET_INPUT_DIM]),
            &rl.device,
        );
        let logits_tensor = inference_net.forward(input);
        let logits: Vec<f32> = logits_tensor.into_data().into_vec().expect("logit extraction failed");

        let turn_idx   = softmax_sample(&logits[0..3], &mut rng);
        let thrust_idx = softmax_sample(&logits[3..5], &mut rng);
        let laser_idx  = softmax_sample(&logits[5..7], &mut rng);

        let action = Action {
            turn:   match turn_idx   { 0 => TurnAction::Left, 1 => TurnAction::Right, _ => TurnAction::None },
            thrust: if thrust_idx == 0 { ThrustAction::On } else { ThrustAction::Off },
            laser:  if laser_idx  == 0 { LaserAction::Fire } else { LaserAction::None },
        };

        traj.states.push(state);
        traj.actions.push(action);
        traj.rewards.push(reward);
    }
}
