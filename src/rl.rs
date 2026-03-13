use bevy::math::FloatPow;
use bevy::prelude::*;
use burn::module::AutodiffModule;
use burn::module::Initializer;
use burn::optim::adaptor::OptimizerAdaptor;
use burn::optim::{Adam, GradientsParams, Optimizer};
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::{TensorData, activation::log_softmax, activation::silu, activation::softmax};
use burn::{
    backend::{Autodiff, ndarray::NdArray, wgpu::Wgpu},
    nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig},
    prelude::*,
};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::f32::consts::PI;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tensorboard_rs::summary_writer::SummaryWriter;

use crate::components::{
    ActivePowerups, Asteroid, EnemyFireCooldown, EnemyShip, Gold, POWERUP_BIT_RAPID_FIRE,
    PlayerShip, Powerup, SimConfig, Velocity,
};
use crate::constants::*;
use crate::{components::Laser, config::HyperParams};

// --- Trajectory Types ---

#[allow(dead_code)]
#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum SpaceObjectKind {
    Ship,
    Asteroid,
    Gold,
    PowerUp,
    Laser,
}

#[allow(dead_code)]
#[derive(Clone, Serialize, Deserialize)]
pub struct ShipState {
    pub vel: Vec2,
    pub powerup: u8, // bitfield: 1 = rapid fire active, 2 = reserved for future
    /// Remaining seconds until the ship can fire again (0 = ready).
    pub laser_cooldown_remaining: f32,
    pub objects: Vec<SpaceObject>,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct SpaceObject {
    pub pos: Vec2,
    pub vel: Vec2,
    pub kind: SpaceObjectKind,
    pub radius: f32,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum TurnAction {
    Left,
    Right,
    None,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum ThrustAction {
    On,
    Off,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum LaserAction {
    Fire,
    None,
}

#[allow(dead_code)]
#[derive(Clone, Serialize, Deserialize)]
pub struct Action {
    pub turn: TurnAction,
    pub thrust: ThrustAction,
    pub laser: LaserAction,
}

#[derive(Component, Clone, Serialize, Deserialize)]
pub struct ProxyAward {
    value: f32,
    name: String,
}

#[derive(Component, Clone, Serialize, Deserialize)]
pub struct ProxyAwardCollection {
    components: Vec<ProxyAward>,
}

impl ProxyAwardCollection {
    fn total(&self) -> f32 {
        let mut total = 0.0f32;
        for ProxyAward { value, .. } in &self.components {
            total += value;
        }
        return total;
    }
}

fn log_proxy_awards(
    writer: &mut SummaryWriter,
    all_awards: &Vec<ProxyAwardCollection>,
    step: usize,
) {
    let mut name_to_proxy_traj: HashMap<String, Vec<f32>> = HashMap::new();
    for award_collection in all_awards {
        for ProxyAward { name, value } in &award_collection.components {
            name_to_proxy_traj
                .entry(name.clone())
                .and_modify(|traj| traj.push(*value))
                .or_insert(vec![*value]);
        }
    }
    for (name, traj) in name_to_proxy_traj {
        let traj_length = traj.len() as f32;
        let total = traj.iter().sum();
        writer.add_scalar(&format!("proxy_reward/{name}"), total, step);
        writer.add_scalar(
            &format!("proxy_reward/{name}_pf"),
            total / traj_length,
            step,
        );
    }
}

#[derive(Component, Clone, Serialize, Deserialize)]
pub struct Trajectory {
    pub states: Vec<ShipState>,
    pub actions: Vec<Action>,
    /// Per-step rewards.  Initialised to 0; retroactively incremented when a
    /// laser fired at that step later destroys something, or when a pickup is
    /// collected on that step.
    pub rewards: Vec<i32>,
    /// Log probability of each action under the inference policy that generated
    /// it.  Stored at action-selection time so PPO ratios are always correct,
    /// even when the training network has advanced further.
    pub old_log_probs: Vec<f32>,
    /// Shaped / proxy rewards.  proxy_rewards[t] is computed at the *next* NN
    /// query (when state s_{t+1} is observed) so it correctly reflects the
    /// outcome of action t without violating causality.  The last entry stays 0
    /// until filled in, or is left as 0 if the ship dies before the next query.
    pub proxy_rewards: Vec<f32>,
    pub penalized_death: bool,
    pub proxy_reward_collection: Vec<ProxyAwardCollection>,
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
            old_log_probs: Vec::new(),
            proxy_rewards: Vec::new(),
            penalized_death: false,
            proxy_reward_collection: Vec::new(),
        }
    }
}

// --- Backend type aliases ---

/// GPU inference backend (game thread, default).
pub type GpuInferBackend = Wgpu;
/// GPU training backend (background thread, default).
pub type GpuTrainBackend = Autodiff<Wgpu>;
/// CPU inference backend (game thread, low-latency option).
pub type CpuInferBackend = NdArray;
/// CPU training backend (background thread, no-GPU option).
pub type CpuTrainBackend = Autodiff<NdArray>;

// --- Policy & Value Network ---

/// The WGPU/Metal backend used for all policy inference.

#[derive(Module, Debug)]
pub struct ResNetBlock<B: Backend> {
    norm: LayerNorm<B>,
    fc1: Linear<B>,
    fc2: Linear<B>,
}

impl<B: Backend> ResNetBlock<B> {
    pub fn new(device: &B::Device, dim: usize) -> Self {
        Self {
            norm: LayerNormConfig::new(dim).init(device),
            fc1: LinearConfig::new(dim, dim).init(device),
            // Zero-init fc2 so the block is an identity at the start of training.
            fc2: LinearConfig::new(dim, dim)
                .with_initializer(Initializer::Zeros)
                .init(device),
        }
    }
}

impl<B: Backend> ResNetBlock<B> {
    pub fn forward<const D: usize>(&self, x: Tensor<B, D>) -> Tensor<B, D> {
        let h = self.norm.forward(x.clone());
        let h = self.fc1.forward(h);
        let h = silu(h);
        let h = self.fc2.forward(h);
        x + h
    }
}

#[derive(Module, Debug)]
pub struct NetBlock<B: Backend> {
    norm: LayerNorm<B>,
    fc: Linear<B>,
}

impl<B: Backend> NetBlock<B> {
    pub fn new(device: &B::Device, dim: usize) -> Self {
        Self {
            norm: LayerNormConfig::new(dim).init(device),
            fc: LinearConfig::new(dim, dim)
                .with_initializer(Initializer::XavierNormal { gain: 1.52 })
                .init(device),
        }
    }
}

impl<B: Backend> NetBlock<B> {
    pub fn forward<const D: usize>(&self, x: Tensor<B, D>) -> Tensor<B, D> {
        let x = self.norm.forward(x);
        let x = self.fc.forward(x);
        let x = silu(x);
        x
    }
}

type Block<B> = NetBlock<B>;

/// Policy / value network.
///
/// Architecture overview
/// ─────────────────────
/// Input tensor: [B, N, NET_INPUT_DIM=12] where each row encodes one nearby object.
/// Feature layout per row (indices):
///   0-3  : object pos(2) + vel(2)   ─┐ OBJECT stream
///   8-11 : one-hot kind(4)           ─┘
///   4-7  : own speed(1) + laser_cd(1) + powerup(2) ─ SELF stream (identical in every row)
///
/// 1. **Object encoder**: strips pos+vel+kind → [B, N, H] via Linear + 2 ResNetBlocks.
/// 2. **Self encoder**:   strips own-state → [B, H] via a 2-layer MLP.
/// 3. **Attention**:      self-enc as query, object-enc as keys/values (single head,
///                        scaled dot-product).  Output: [B, H].
/// 4. **Merge**:          concat(attn_out, self_enc) → Linear → [B, H].
/// 5. **Decoder**:        2 ResNetBlocks + LayerNorm + SiLU → output projection.
///
/// Regularisation: weight-decay (AdamW) on all parameters.  No dropout.
#[derive(Module, Debug)]
pub struct RLNet<B: Backend> {
    // hidden_dim is needed in forward() for the attention scale factor.
    // #[module(skip)] excludes it from the saved record; it is restored
    // correctly because RLNet::new() is always called before load_record().
    #[module(skip)]
    hidden_dim: usize,

    // --- Object encoder ---
    obj_embed: Linear<B>, // OBJECT_INPUT_DIM → H
    eblock1: Block<B>,    // H → H
    eblock2: Block<B>,    // H → H

    // --- Self encoder (2-layer MLP) ---
    self_embed: Linear<B>, // SELF_INPUT_DIM → H
    self_fc2: Linear<B>,   // H → H

    // --- Single-head attention (self as Q, objects as K/V) ---
    q_proj: Linear<B>, // H → H
    k_proj: Linear<B>, // H → H
    v_proj: Linear<B>, // H → H

    // --- Post-attention merge: concat(attn[H], self[H]) → H ---
    merge_proj: Linear<B>, // 2H → H

    // --- Decoder ---
    dblock1: Block<B>, // H → H
    dblock2: Block<B>, // H → H
    norm: LayerNorm<B>,
    output: Linear<B>, // H → output_dim
}

impl<B: Backend> RLNet<B> {
    pub fn new(device: &B::Device, hidden_dim: usize, output_dim: usize) -> Self {
        Self {
            hidden_dim,
            obj_embed: LinearConfig::new(OBJECT_INPUT_DIM, hidden_dim).init(device),
            eblock1: Block::new(device, hidden_dim),
            eblock2: Block::new(device, hidden_dim),
            self_embed: LinearConfig::new(SELF_INPUT_DIM, hidden_dim).init(device),
            self_fc2: LinearConfig::new(hidden_dim, hidden_dim).init(device),
            q_proj: LinearConfig::new(hidden_dim, hidden_dim).init(device),
            k_proj: LinearConfig::new(hidden_dim, hidden_dim).init(device),
            v_proj: LinearConfig::new(hidden_dim, hidden_dim).init(device),
            merge_proj: LinearConfig::new(hidden_dim * 2, hidden_dim).init(device),
            dblock1: Block::new(device, hidden_dim),
            dblock2: Block::new(device, hidden_dim),
            norm: LayerNormConfig::new(hidden_dim).init(device),
            output: LinearConfig::new(hidden_dim, output_dim)
                .with_initializer(Initializer::Zeros)
                .init(device),
        }
    }

    pub fn forward(&self, xs: Tensor<B, 3>) -> Tensor<B, 2> {
        // xs: [B, N, 12]
        // --- Split into object features [B, N, OBJECT_INPUT_DIM] and self features [B, SELF_INPUT_DIM] ---
        let self_feat = xs
            .clone()
            .narrow(2, 0, SELF_INPUT_DIM) // [B, N, SELF_INPUT_DIM]
            .narrow(1, 0, 1) // [B, 1, SELF_INPUT_DIM]
            .squeeze_dim(1); // [B, SELF_INPUT_DIM]
        // Self features are identical across all N object rows; take row 0.
        let obj_feat = xs.clone().narrow(2, SELF_INPUT_DIM, OBJECT_INPUT_DIM); // [B, N, OBJECT_INPUT_DIM]

        // --- Object encoder: [B, N, 8] → [B, N, H] ---
        let obj_enc = self.obj_embed.forward(obj_feat);
        let obj_enc = self.eblock1.forward(obj_enc);
        let obj_enc = self.eblock2.forward(obj_enc);

        // --- Self encoder: [B, 4] → [B, H] ---
        let self_enc = silu(self.self_embed.forward(self_feat));
        let self_enc = silu(self.self_fc2.forward(self_enc));

        // --- Scaled dot-product attention ---
        // Query from self, keys and values from object encodings.
        let scale = (self.hidden_dim as f64).sqrt() as f32;
        let q = self.q_proj.forward(self_enc.clone()).unsqueeze_dim::<3>(1); // [B, 1, H]
        let k = self.k_proj.forward(obj_enc.clone()).swap_dims(1, 2); // [B, H, N]
        let v = self.v_proj.forward(obj_enc); // [B, N, H]

        let scores = q.matmul(k).div_scalar(scale); // [B, 1, N]
        let weights = softmax(scores, 2); // [B, 1, N]
        let attn_out = weights.matmul(v).squeeze_dim(1); // [B, H]

        // --- Merge: concat(attn_out, self_enc) → H ---
        let merged = Tensor::cat(vec![attn_out, self_enc], 1); // [B, 2H]
        let x = silu(self.merge_proj.forward(merged)); // [B, H]

        // --- Decoder ---
        let x = self.dblock1.forward(x);
        let x = self.dblock2.forward(x);
        let x = self.norm.forward(x);
        let x = silu(x);
        self.output.forward(x)
    }
}

// --- InferenceNet: runtime-dispatch wrapper for the game thread ---

/// Holds the inference policy net for the game thread.
/// Dispatch on the variant to run on GPU or CPU without any compile-time coupling
/// between inference and training backends.
pub enum InferenceNet {
    Gpu(RLNet<GpuInferBackend>),
    Cpu(RLNet<CpuInferBackend>),
}

impl InferenceNet {
    /// Run a batched forward pass.  `batch_flat` is a flattened
    /// `[n, num_objects, NET_INPUT_DIM]` tensor; returns flat `[n, POLICY_OUTPUT_DIM]`.
    pub fn run_inference(&self, batch_flat: Vec<f32>, n: usize, num_objects: usize) -> Vec<f32> {
        match self {
            InferenceNet::Gpu(net) => {
                let device: <GpuInferBackend as Backend>::Device = Default::default();
                let input = Tensor::<GpuInferBackend, 3>::from_data(
                    TensorData::new(batch_flat, [n, num_objects, NET_INPUT_DIM]),
                    &device,
                );
                net.forward(input)
                    .into_data()
                    .into_vec()
                    .expect("logit extraction failed")
            }
            InferenceNet::Cpu(net) => {
                let device: <CpuInferBackend as Backend>::Device = Default::default();
                let input = Tensor::<CpuInferBackend, 3>::from_data(
                    TensorData::new(batch_flat, [n, num_objects, NET_INPUT_DIM]),
                    &device,
                );
                net.forward(input)
                    .into_data()
                    .into_vec()
                    .expect("logit extraction failed")
            }
        }
    }

    /// Clone the wrapped net (deep copy of all weights).
    pub fn deep_clone(&self) -> Self {
        match self {
            InferenceNet::Gpu(net) => InferenceNet::Gpu(net.clone()),
            InferenceNet::Cpu(net) => InferenceNet::Cpu(net.clone()),
        }
    }
}

// --- Byte serialization helpers for cross-backend weight sync ---

/// Serialize any inference-mode net to bytes (backend-agnostic binary format).
pub fn net_to_bytes<B: Backend>(net: RLNet<B>) -> Vec<u8> {
    use burn::record::{BinBytesRecorder, FullPrecisionSettings, Recorder};
    let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
    Recorder::<B>::record(&recorder, net.into_record(), ())
        .expect("failed to serialize net to bytes")
}

/// Deserialize bytes into a GPU inference net.
pub fn net_from_bytes_gpu(bytes: Vec<u8>, hidden_dim: usize) -> RLNet<GpuInferBackend> {
    use burn::record::{BinBytesRecorder, FullPrecisionSettings, Recorder};
    let device: <GpuInferBackend as Backend>::Device = Default::default();
    let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
    let record = Recorder::<GpuInferBackend>::load(&recorder, bytes, &device)
        .expect("failed to deserialize GPU net from bytes");
    RLNet::<GpuInferBackend>::new(&device, hidden_dim, POLICY_OUTPUT_DIM).load_record(record)
}

/// Deserialize bytes into a CPU inference net.
pub fn net_from_bytes_cpu(bytes: Vec<u8>, hidden_dim: usize) -> RLNet<CpuInferBackend> {
    use burn::record::{BinBytesRecorder, FullPrecisionSettings, Recorder};
    let device: <CpuInferBackend as Backend>::Device = Default::default();
    let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
    let record = Recorder::<CpuInferBackend>::load(&recorder, bytes, &device)
        .expect("failed to deserialize CPU net from bytes");
    RLNet::<CpuInferBackend>::new(&device, hidden_dim, POLICY_OUTPUT_DIM).load_record(record)
}

/// Load just the policy net from a run directory into a CPU inference net.
/// Returns `None` and prints an error if loading fails.
pub fn load_policy_net_from_dir_cpu(
    dir: &str,
    hidden_dim: usize,
) -> Option<RLNet<CpuInferBackend>> {
    use burn::record::{BinFileRecorder, FullPrecisionSettings};
    let recorder = BinFileRecorder::<FullPrecisionSettings>::default();
    let device: <CpuInferBackend as Backend>::Device = Default::default();
    match RLNet::<CpuInferBackend>::new(&device, hidden_dim, POLICY_OUTPUT_DIM).load_file(
        format!("{dir}/policy"),
        &recorder,
        &device,
    ) {
        Ok(net) => {
            println!("[rl] Loaded policy net for inference from {dir}");
            Some(net)
        }
        Err(e) => {
            eprintln!("[rl] Failed to load policy net from {dir}: {e}");
            None
        }
    }
}

/// Load just the policy net from a run directory into a GPU inference net.
/// Returns `None` and prints an error if loading fails.
pub fn load_policy_net_from_dir_gpu(
    dir: &str,
    hidden_dim: usize,
) -> Option<RLNet<GpuInferBackend>> {
    use burn::record::{BinFileRecorder, FullPrecisionSettings};
    let recorder = BinFileRecorder::<FullPrecisionSettings>::default();
    let device: <GpuInferBackend as Backend>::Device = Default::default();
    match RLNet::<GpuInferBackend>::new(&device, hidden_dim, POLICY_OUTPUT_DIM).load_file(
        format!("{dir}/policy"),
        &recorder,
        &device,
    ) {
        Ok(net) => {
            println!("[rl] Loaded policy net for inference from {dir}");
            Some(net)
        }
        Err(e) => {
            eprintln!("[rl] Failed to load policy net from {dir}: {e}");
            None
        }
    }
}

// --- Generic training state ---

/// The training state owned entirely by the background thread.
/// Generic over `B: AutodiffBackend` so the same code runs on either GPU or CPU.
pub struct RLInner<B: AutodiffBackend> {
    pub policy_net: Option<RLNet<B>>,
    pub value_net: Option<RLNet<B>>,
    pub policy_optim: OptimizerAdaptor<Adam, RLNet<B>, B>,
    pub value_optim: OptimizerAdaptor<Adam, RLNet<B>, B>,
}

/// Bevy resource.  Slimmed down to only what the game thread needs:
/// a read-only view of the latest inference weights and a channel to
/// send completed trajectories to the training thread.
#[derive(Resource)]
pub struct RLResource {
    /// Latest policy weights in inference mode; updated by training thread.
    pub inference_policy: Arc<Mutex<InferenceNet>>,
    /// Incremented by the training thread each time inference weights are refreshed.
    /// The game thread uses this to skip cloning the model on frames with no update.
    pub net_generation: Arc<AtomicUsize>,
    /// Non-blocking send: trajectories are dropped if the channel is full.
    pub traj_tx: SyncSender<Trajectory>,
}

// --- Helper functions ---

/// Save the policy and value nets, optimizer states, step counter, and trajectory
/// data to `dir`.  All experiment state lives in one directory so that a
/// later run can resume seamlessly.  Errors are printed to stderr but are not
/// fatal — the game keeps running.
pub fn save_rlinner<B>(
    inner: &RLInner<B>,
    dir: &str,
    step: usize,
    data_buffer: &VecDeque<StateActionReward>,
) where
    B: AutodiffBackend,
    <B as Backend>::Device: Default,
{
    use burn::record::{BinFileRecorder, FullPrecisionSettings, Recorder};
    use std::path::PathBuf;
    let recorder = BinFileRecorder::<FullPrecisionSettings>::default();
    fs::create_dir_all(dir).ok();
    if let Some(net) = &inner.policy_net {
        if let Err(e) = net.clone().save_file(format!("{dir}/policy"), &recorder) {
            eprintln!("[rl] Failed to save policy net: {e}");
        }
    }
    if let Some(net) = &inner.value_net {
        if let Err(e) = net.clone().save_file(format!("{dir}/value"), &recorder) {
            eprintln!("[rl] Failed to save value net: {e}");
        }
    }
    if let Err(e) = Recorder::<B>::record(
        &recorder,
        inner.policy_optim.to_record(),
        PathBuf::from(format!("{dir}/policy_optim")),
    ) {
        eprintln!("[rl] Failed to save policy optim: {e}");
    }
    if let Err(e) = Recorder::<B>::record(
        &recorder,
        inner.value_optim.to_record(),
        PathBuf::from(format!("{dir}/value_optim")),
    ) {
        eprintln!("[rl] Failed to save value optim: {e}");
    }
    // Step counter — read back on resume to produce continuous tensorboard curves.
    if let Err(e) = fs::write(format!("{dir}/step.txt"), step.to_string()) {
        eprintln!("[rl] Failed to save step counter: {e}");
    }
    // Trajectory replay buffer — keeps warm-start experience across restarts.
    match bincode::serialize(data_buffer) {
        Ok(bytes) => {
            if let Err(e) = fs::write(format!("{dir}/trajectory_data.bin"), bytes) {
                eprintln!("[rl] Failed to save trajectory data: {e}");
            }
        }
        Err(e) => eprintln!("[rl] Failed to serialize trajectory data: {e}"),
    }
}

/// Try to load previously saved nets and optimizer states from `dir` into `inner`.
/// Returns `true` only if **both** the policy and value nets loaded successfully —
/// the caller uses this to decide whether to resume the step counter.
/// Net loading is all-or-nothing: `inner` is only modified when both succeed.
/// Optimizer loading is best-effort (training can continue from a fresh optimizer).
pub fn try_load_rlinner<B>(inner: &mut RLInner<B>, dir: &str, net_hidden_dim: usize) -> bool
where
    B: AutodiffBackend,
    <B as Backend>::Device: Default,
{
    use burn::optim::AdamConfig;
    use burn::record::{BinFileRecorder, FullPrecisionSettings, Recorder};
    use std::path::PathBuf;
    let recorder = BinFileRecorder::<FullPrecisionSettings>::default();
    let device: <B as Backend>::Device = Default::default();

    let policy_result = RLNet::<B>::new(&device, net_hidden_dim, POLICY_OUTPUT_DIM).load_file(
        format!("{dir}/policy"),
        &recorder,
        &device,
    );
    let value_result = RLNet::<B>::new(&device, net_hidden_dim, 1).load_file(
        format!("{dir}/value"),
        &recorder,
        &device,
    );

    match (policy_result, value_result) {
        (Ok(policy_net), Ok(value_net)) => {
            inner.policy_net = Some(policy_net);
            inner.value_net = Some(value_net);
            println!("[rl] Loaded policy and value nets from {dir}");
        }
        (Err(e), _) => {
            eprintln!("[rl] Could not load policy net: {e}");
            return false;
        }
        (_, Err(e)) => {
            eprintln!("[rl] Could not load value net: {e}");
            return false;
        }
    }

    match Recorder::<B>::load(
        &recorder,
        PathBuf::from(format!("{dir}/policy_optim")),
        &device,
    ) {
        Ok(record) => {
            let old = std::mem::replace(&mut inner.policy_optim, AdamConfig::new().init());
            inner.policy_optim = old.load_record(record);
            println!("[rl] Loaded policy optim from {dir}");
        }
        Err(e) => eprintln!("[rl] Could not load policy optim (fresh optimizer): {e}"),
    }

    match Recorder::<B>::load(
        &recorder,
        PathBuf::from(format!("{dir}/value_optim")),
        &device,
    ) {
        Ok(record) => {
            let old = std::mem::replace(&mut inner.value_optim, AdamConfig::new().init());
            inner.value_optim = old.load_record(record);
            println!("[rl] Loaded value optim from {dir}");
        }
        Err(e) => eprintln!("[rl] Could not load value optim (fresh optimizer): {e}"),
    }

    true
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
    let nlp = traj.old_log_probs.len();
    let nproxy = traj.proxy_rewards.len();
    assert_eq!(
        ns, na,
        "Trajectory invariant violated on death: states.len()={ns} != actions.len()={na}"
    );
    assert_eq!(
        ns, nr,
        "Trajectory invariant violated on death: states.len()={ns} != rewards.len()={nr}"
    );
    assert_eq!(
        ns, nlp,
        "Trajectory invariant violated on death: states.len()={ns} != old_log_probs.len()={nlp}"
    );
    assert_eq!(
        ns, nproxy,
        "Trajectory invariant violated on death: states.len()={ns} != proxy_rewards.len()={nproxy}"
    );
    // println!("New trajectory of len {ns}");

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

fn angle_to_hit(proj_vel: f32, obj_pos: Vec2, obj_vel: Vec2) -> Option<f32> {
    let a = obj_vel.length_squared() - proj_vel.squared();
    if a == 0.0 {
        return None;
    }
    let b = 2.0 * (obj_pos.x * obj_vel.x + obj_pos.y * obj_vel.y);
    let c = obj_pos.length_squared();
    let disc_sq = b.squared() - 4.0 * a * c;
    if disc_sq < 0.0 {
        return None;
    }
    let disc = disc_sq.sqrt();
    let t1 = (-b + disc) / (2.0 * a);
    let t2 = (-b - disc) / (2.0 * a);
    if t1 < 0.0 && t2 < 0.0 {
        return None;
    }
    let t = if t1 < 0.0 {
        t2
    } else if t2 < 0.0 {
        t1
    } else if t1 < t2 {
        t1
    } else {
        t2
    };
    let contact_pos = obj_pos + t * obj_vel;
    return Some(contact_pos.y.atan2(contact_pos.x));
}

fn angle_indicator(maybe_angle: Option<f32>) -> f32 {
    maybe_angle
        .map(|a| {
            // Wrap to (-π, π] so that e.g. 2π is treated the same as 0.
            ((a + PI).rem_euclid(2.0 * PI) - PI).abs()
        })
        .map(|angle_error| {
            if angle_error < (PI / 2.0) {
                4.0 * (angle_error - PI / 2.0).powi(2) / PI.powi(2)
            } else {
                0.0
            }
        })
        .unwrap_or(0.0)
}

/// Flatten a [`ShipState`] into the fixed-length input vector fed to the policy network.
///
/// **Layout** — each row corresponds to one nearby object; there are `num_objects`
/// rows, zero-padded if fewer objects are visible.  Within each row:
///
/// | index | meaning                          |
/// |-------|----------------------------------|
/// | 0–1   | relative position (x, y) of the object in ship-local frame |
/// | 2–3   | velocity (x, y) of the object in ship-local frame |
/// | 4     | own speed (scalar)               |
/// | 5     | laser cooldown remaining (seconds, normalised to [0,1]) |
/// | 6     | rapid-fire active? (0.0 or 1.0)  |
/// | 7     | reserved powerup bit (0.0 or 1.0) |
/// | 8–11  | one-hot object kind (Ship, Asteroid, Gold, PowerUp) |
///
/// Total per-row width = `NET_INPUT_DIM` (currently 12).
pub fn state_to_flat_vector(state: &ShipState, num_objects: usize) -> Vec<f32> {
    let closest_objects = smallest_by_key(&state.objects, num_objects, |o| {
        let dx = o.pos.x;
        let dy = o.pos.y;
        ordered_float::OrderedFloat(dx * dx + dy * dy)
    });
    let one_hot_kind = |kind: SpaceObjectKind| match kind {
        SpaceObjectKind::Ship => [1.0, 0.0, 0.0, 0.0, 0.0],
        SpaceObjectKind::Asteroid => [0.0, 1.0, 0.0, 0.0, 0.0],
        SpaceObjectKind::Gold => [0.0, 0.0, 1.0, 0.0, 0.0],
        SpaceObjectKind::PowerUp => [0.0, 0.0, 0.0, 1.0, 0.0],
        SpaceObjectKind::Laser => [0.0, 0.0, 0.0, 0.0, 1.0],
    };
    // Layout (must match NET_INPUT_DIM = 12):
    //   pos(2) + vel(2) + own_speed(1) + laser_cooldown(1) + powerup_bits(2) + one_hot_kind(4)
    let laser_cd = (state.laser_cooldown_remaining / ENEMY_FIRE_COOLDOWN_MAX).clamp(0.0, 1.0);
    let powerup_rapid = ((state.powerup & POWERUP_BIT_RAPID_FIRE) != 0) as u8 as f32;
    let powerup_reserv = ((state.powerup >> 1) & 1) as f32;

    let closest_states: Vec<[f32; NET_INPUT_DIM]> = closest_objects
        .iter()
        .map(|o| {
            let laser_angle = angle_to_hit(LASER_SPEED, o.pos, o.vel);
            let ship_angle = angle_to_hit(ENEMY_SHIP_SPEED, o.pos, o.vel - state.vel);
            let length_scale = ENEMY_SHIP_RADIUS + o.radius;
            [
                state.vel.x,
                state.vel.y,
                laser_cd,
                powerup_rapid,
                powerup_reserv,
                o.pos.x,
                o.pos.y,
                o.vel.x,
                o.vel.y,
                length_scale / (length_scale + o.pos.length()),
                laser_angle.unwrap_or(0.0),
                ship_angle.unwrap_or(0.0),
                angle_indicator(laser_angle),
                angle_indicator(ship_angle),
                one_hot_kind(o.kind)[0],
                one_hot_kind(o.kind)[1],
                one_hot_kind(o.kind)[2],
                one_hot_kind(o.kind)[3],
                one_hot_kind(o.kind)[4],
            ]
        })
        .collect();
    let mut padded = closest_states;
    while padded.len() < num_objects {
        padded.push([0.0; NET_INPUT_DIM]);
    }
    padded
        .into_iter()
        .flat_map(|arr: [f32; NET_INPUT_DIM]| arr.into_iter())
        .collect()
}

// --- Training thread internals ---

/// GAE computation + buffer update.  Runs on the training thread.
fn process_trajectory_on_thread<B>(
    traj: &Trajectory,
    inner: &RLInner<B>,
    data_buffer: &mut VecDeque<StateActionReward>,
    infer_device: &<B::InnerBackend as Backend>::Device,
    writer: &mut SummaryWriter,
    step: usize,
    hp: &HyperParams,
) where
    B: AutodiffBackend,
{
    let death_penalty = if traj.penalized_death {
        hp.death_penalty
    } else {
        0
    } as f32;
    let t = traj.states.len();
    // println!("Received new trajectory of length {}", traj.states.len());
    if t == 0 {
        return;
    }

    let flat_states: Vec<Vec<f32>> = traj
        .states
        .iter()
        .map(|s| state_to_flat_vector(s, hp.net_num_objects))
        .collect();

    // Single batched value-net forward pass over the whole trajectory.
    let values: Vec<f32> = if hp.use_value_net {
        let net = inner.value_net.as_ref().unwrap().valid();
        let batch_data: Vec<f32> = flat_states.iter().flat_map(|v| v.iter().cloned()).collect();
        let input = Tensor::<B::InnerBackend, 3>::from_data(
            TensorData::new(batch_data, [t, hp.net_num_objects, NET_INPUT_DIM]),
            infer_device,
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
        let r = traj.rewards[i] as f32
            + traj.proxy_rewards[i]
            + if i == t - 1 { death_penalty } else { 0.0 };
        let v_next = if i + 1 < t { values[i + 1] } else { 0.0 };
        let delta = r + hp.discount_factor * v_next - values[i];
        gae = delta + hp.discount_factor * hp.gae_lambda * gae;
        advantages[i] = gae;
        value_targets[i] = gae + values[i];
    }

    // Use the log probabilities recorded at action-selection time.  These are
    // anchored to the exact inference policy that generated each action, so PPO
    // ratios are always correct regardless of how many gradient steps have run
    // since the trajectory was collected.
    let old_log_probs: Vec<f32> = traj.old_log_probs.clone();

    let sar_list: Vec<StateActionReward> = flat_states
        .into_iter()
        .zip(traj.actions.iter())
        .zip(advantages.clone())
        .zip(value_targets)
        .zip(old_log_probs)
        .map(
            |((((flat_state, action), advantage), value_target), old_log_prob)| StateActionReward {
                flat_state,
                action: action.clone(),
                advantage,
                value_target,
                old_log_prob,
            },
        )
        .collect();

    data_buffer.extend(sar_list);
    if data_buffer.len() > hp.max_trajectory_length {
        let drain_len = data_buffer.len() - hp.max_trajectory_length;
        data_buffer.drain(..drain_len);
    }

    let score_return: f32 = traj.rewards.iter().sum::<i32>() as f32;
    let proxy_return: f32 = traj.proxy_rewards.iter().sum();
    let total_return: f32 = score_return.clone() + death_penalty;
    let traj_length = traj.states.len() as f32;
    writer.add_scalar("reward/total", total_return, step);
    writer.add_scalar(
        "reward/score_pf",
        score_return.clone() / (1.0 + traj_length.clone()),
        step,
    );
    writer.add_scalar("reward/score", score_return, step);
    writer.add_scalar("reward/trajectory_length", traj_length, step);
    writer.add_scalar("reward/proxy", proxy_return, step);
    log_proxy_awards(writer, &traj.proxy_reward_collection, step);
    // Compute the explained variance:
    if hp.use_value_net {
        let var_returns = advantages
            .clone()
            .iter()
            .zip(&values)
            .map(|(a, v)| (a - v).powi(2))
            .sum::<f32>()
            / t as f32;
        let var_residuals = advantages.iter().map(|&a| a.powi(2)).sum::<f32>() / t as f32;
        let explained_var = 1.0 - var_residuals / (var_returns + 1e-8);
        writer.add_scalar("train/explained_variance", explained_var, step);
    }
}

/// Accumulator for per-batch advantage diagnostics.  Advantage stats are summed
/// each step (already on CPU) and flushed (averaged) to TensorBoard at the
/// 100-step log interval.  Ratio stats require tensor materialisation so they are
/// written directly at the log boundary without accumulation.
struct StepStats {
    adv_mean_sum: f64,
    adv_std_sum: f64,
    n_batches: usize,
}

impl StepStats {
    fn new() -> Self {
        Self {
            adv_mean_sum: 0.0,
            adv_std_sum: 0.0,
            n_batches: 0,
        }
    }
    fn flush(&mut self, writer: &mut SummaryWriter, step: usize) {
        if self.n_batches == 0 {
            return;
        }
        let n = self.n_batches as f64;
        writer.add_scalar("train/advantage_mean", (self.adv_mean_sum / n) as f32, step);
        writer.add_scalar("train/advantage_std", (self.adv_std_sum / n) as f32, step);
        *self = Self::new();
    }
}

/// Run `n_steps` gradient updates on the training thread.
fn train_steps_on_thread<B>(
    inner: &mut RLInner<B>,
    data_buffer: &VecDeque<StateActionReward>,
    device: &<B as Backend>::Device,
    writer: &mut SummaryWriter,
    step: &mut usize,
    n_steps: usize,
    stats: &mut StepStats,
    hp: &HyperParams,
) where
    B: AutodiffBackend,
{
    if data_buffer.len() < hp.batch_size {
        return;
    }
    let n_data = data_buffer.len();
    let mut rng = rand::thread_rng();

    for _ in 0..n_steps {
        let (
            states_tensor,
            advantage_tensor,
            value_target_tensor,
            old_log_probs,
            ti,
            ui,
            li,
            raw_advantages,
        ) = {
            let batch: Vec<&StateActionReward> = (0..hp.batch_size)
                .map(|_| &data_buffer[rng.gen_range(0..n_data)])
                .collect();

            let state_data: Vec<f32> = batch
                .iter()
                .flat_map(|s| s.flat_state.iter().cloned())
                .collect();
            let raw_advantages: Vec<f32> = batch.iter().map(|s| s.advantage).collect();
            // Normalize advantages per mini-batch for stable PPO updates.
            let adv_mean = raw_advantages.iter().sum::<f32>() / raw_advantages.len() as f32;
            let adv_var = raw_advantages
                .iter()
                .map(|&x| (x - adv_mean).powi(2))
                .sum::<f32>()
                / raw_advantages.len() as f32;
            let adv_std = adv_var.sqrt() + 1e-8;
            let advantage_data: Vec<f32> = raw_advantages
                .iter()
                .map(|&x| (x - adv_mean) / adv_std)
                .collect();
            let value_target_data: Vec<f32> = batch.iter().map(|s| s.value_target).collect();
            let old_log_prob_data: Vec<f32> = batch.iter().map(|s| s.old_log_prob).collect();
            let turn_idxs: Vec<i64> = batch
                .iter()
                .map(|s| match s.action.turn {
                    TurnAction::Left => 0,
                    TurnAction::Right => 1,
                    TurnAction::None => 2,
                })
                .collect();
            let thrust_idxs: Vec<i64> = batch
                .iter()
                .map(|s| match s.action.thrust {
                    ThrustAction::On => 0,
                    ThrustAction::Off => 1,
                })
                .collect();
            let laser_idxs: Vec<i64> = batch
                .iter()
                .map(|s| match s.action.laser {
                    LaserAction::Fire => 0,
                    LaserAction::None => 1,
                })
                .collect();

            let states = Tensor::<B, 3>::from_data(
                TensorData::new(
                    state_data,
                    [hp.batch_size, hp.net_num_objects, NET_INPUT_DIM],
                ),
                device,
            );
            let advantages = Tensor::<B, 2>::from_data(
                TensorData::new(advantage_data, [hp.batch_size, 1]),
                device,
            );
            let value_targets = Tensor::<B, 2>::from_data(
                TensorData::new(value_target_data, [hp.batch_size, 1]),
                device,
            );
            let old_log_probs = Tensor::<B, 2>::from_data(
                TensorData::new(old_log_prob_data, [hp.batch_size, 1]),
                device,
            );
            let ti = Tensor::<B, 2, Int>::from_data(
                TensorData::new(turn_idxs, [hp.batch_size, 1]),
                device,
            );
            let ui = Tensor::<B, 2, Int>::from_data(
                TensorData::new(thrust_idxs, [hp.batch_size, 1]),
                device,
            );
            let li = Tensor::<B, 2, Int>::from_data(
                TensorData::new(laser_idxs, [hp.batch_size, 1]),
                device,
            );
            (
                states,
                advantages,
                value_targets,
                old_log_probs,
                ti,
                ui,
                li,
                raw_advantages,
            )
        };

        // Value net: Huber loss against pre-computed GAE targets, trained
        // value_sgd_multiplier times per policy step.
        if hp.use_value_net {
            for vi in 0..hp.value_sgd_multiplier {
                let value_grads = {
                    let net = inner.value_net.as_ref().unwrap();
                    let values = net.forward(states_tensor.clone());
                    let diff = values - value_target_tensor.clone();
                    let abs_diff = diff.clone().abs();
                    // Huber: quadratic for |e| <= delta, linear beyond.
                    let small_part = abs_diff.clone().clamp(0.0, hp.huber_delta).square() * 0.5;
                    let large_part =
                        (abs_diff - hp.huber_delta).clamp(0.0, 1e9_f32) * hp.huber_delta;
                    let value_loss = (small_part + large_part).mean();

                    if *step % 100 == 0 && vi == 0 {
                        let v = value_loss.clone().into_scalar().to_f64();
                        let v_var = value_target_tensor
                            .clone()
                            .square()
                            .mean()
                            .into_scalar()
                            .to_f32();
                        writer.add_scalar("train/value_loss", v as f32, *step);
                        writer.add_scalar(
                            "train/val_tgt_mean",
                            value_target_tensor.clone().mean().into_scalar().to_f32(),
                            *step,
                        );
                        writer.add_scalar("train/val_tgt_var", v_var, *step);
                        writer.add_scalar("train/val_tgt_std", v_var.sqrt(), *step);
                        writer.add_scalar(
                            "train/val_bias",
                            diff.mean().into_scalar().to_f32(),
                            *step,
                        );
                    }

                    let raw = value_loss.backward();
                    GradientsParams::from_grads(raw, net)
                };
                let value_net = inner.value_net.take().unwrap();
                let value_net = inner.value_optim.step(hp.value_lr, value_net, value_grads);
                inner.value_net = Some(value_net);
            }
        }

        // Policy net: PPO or REINFORCE loss with GAE advantage.
        let grads = {
            let net = inner.policy_net.as_ref().unwrap();
            let logits = net.forward(states_tensor); // [N, 7]

            let turn_lps = log_softmax(logits.clone().narrow(1, 0, 3), 1); // [N, 3]
            let thrust_lps = log_softmax(logits.clone().narrow(1, 3, 2), 1); // [N, 2]
            let laser_lps = log_softmax(logits.narrow(1, 5, 2), 1); // [N, 2]

            let log_prob = turn_lps.clone().gather(1, ti)
                + thrust_lps.clone().gather(1, ui)
                + laser_lps.clone().gather(1, li);
            let entropy = (-(turn_lps.clone().mul(turn_lps.exp())).sum_dim(1)
                - thrust_lps.clone().mul(thrust_lps.exp()).sum_dim(1)
                - laser_lps.clone().mul(laser_lps.exp()).sum_dim(1))
            .mean();
            let pure_loss = if hp.use_ppo_clip {
                let log_prob_diff = log_prob - old_log_probs;
                let ratio = log_prob_diff.clone().exp();

                // Advantage stats: raw_advantages is already a CPU Vec, accumulate every step.
                let adv_mean = raw_advantages.iter().map(|&x| x as f64).sum::<f64>()
                    / raw_advantages.len() as f64;
                let adv_var = raw_advantages
                    .iter()
                    .map(|&x| (x as f64 - adv_mean).powi(2))
                    .sum::<f64>()
                    / raw_advantages.len() as f64;
                stats.adv_mean_sum += adv_mean;
                stats.adv_std_sum += adv_var.sqrt();
                stats.n_batches += 1;

                // Ratio stats: only materialise the tensor at the log boundary to avoid
                // a per-step tensor copy on every one of the 16+ gradient steps per frame.
                if *step % 100 == 0 {
                    let ratio_vals: Vec<f32> = ratio.clone().into_data().into_vec().unwrap();
                    let n = ratio_vals.len() as f64;
                    let mean_ratio = ratio_vals.iter().map(|&r| r as f64).sum::<f64>() / n;
                    let frac_clipped = ratio_vals
                        .iter()
                        .filter(|&&r| r < 1.0 - hp.ppo_epsilon || r > 1.0 + hp.ppo_epsilon)
                        .count() as f64
                        / n;
                    let frac_no_grad = ratio_vals
                        .iter()
                        .zip(raw_advantages.iter())
                        .filter(|&(&r, &a)| {
                            (r > 1.0 + hp.ppo_epsilon && a > 0.0)
                                || (r < 1.0 - hp.ppo_epsilon && a < 0.0)
                        })
                        .count() as f64
                        / n;
                    writer.add_scalar("train/mean_ratio", mean_ratio as f32, *step);
                    writer.add_scalar("train/frac_clipped", frac_clipped as f32, *step);
                    writer.add_scalar("train/frac_no_grad", frac_no_grad as f32, *step);

                    // KL divergence between old and new policy (for diagnostics, not used in the loss).
                    // Note that the expected value of ratio - 1 is zero, so this equals -log_prob_diff in expectation.
                    // However, this estimator is lower variance. See http://joschu.net/blog/kl-approx.html
                    let kl_divergence = ((ratio.clone() - 1.0) - log_prob_diff)
                        .mean()
                        .into_scalar()
                        .to_f32();
                    writer.add_scalar("train/kl_divergence", kl_divergence, *step);
                }

                let clipped_ratio = ratio
                    .clone()
                    .clamp(1.0 - hp.ppo_epsilon, 1.0 + hp.ppo_epsilon);
                let clipped_product = (ratio * advantage_tensor.clone())
                    .min_pair(clipped_ratio * advantage_tensor.clone());
                clipped_product.mean().neg()
            } else {
                let product: Tensor<B, 2> = log_prob * advantage_tensor;
                product.mean().neg()
            };
            let loss = pure_loss.clone() + hp.entropy_coeff * entropy.clone().neg();

            if *step % 100 == 0 {
                let loss_val = pure_loss.clone().into_scalar().to_f64();
                let entropy_val = entropy.into_scalar().to_f64();
                writer.add_scalar("train/loss", loss_val as f32, *step);
                writer.add_scalar("train/entropy", entropy_val as f32, *step);
                stats.flush(writer, *step);
            }

            let raw = loss.backward();
            GradientsParams::from_grads(raw, net)
        };

        let net = inner.policy_net.take().unwrap();
        let net = inner.policy_optim.step(hp.learning_rate, net, grads);
        inner.policy_net = Some(net);
        *step += 1;
    }
}

/// Spawn the background training thread.  Returns a join handle (can be ignored).
/// The thread owns `inner`, `data_buffer`, logging, and pushes weight updates to
/// `inference_policy` so the game thread always has fresh weights.
pub fn spawn_training_thread<B>(
    inner: RLInner<B>,
    data_buffer: VecDeque<StateActionReward>,
    traj_rx: Receiver<Trajectory>,
    inference_policy: Arc<Mutex<InferenceNet>>,
    net_generation: Arc<AtomicUsize>,
    run_dir: String,
    initial_step: usize,
    hp: HyperParams,
) -> std::thread::JoinHandle<()>
where
    B: AutodiffBackend + Send + 'static,
    <B as Backend>::Device: Default + Send + Sync,
    B::InnerBackend: Backend + Send + Sync + 'static,
    <B::InnerBackend as Backend>::Device: Default + Send + Sync,
{
    std::thread::spawn(move || {
        let mut inner = inner;
        let mut data_buffer = data_buffer;
        let mut writer = SummaryWriter::new(&run_dir);
        let mut step = initial_step;
        let mut stats = StepStats::new();
        // Device for gradient-bearing tensors (train step).
        let train_device: <B as Backend>::Device = Default::default();
        // Device for no-grad passes (value estimate during GAE).
        let infer_device: <B::InnerBackend as Backend>::Device = Default::default();
        let mut last_throughput_log = Instant::now();
        let mut samples_since_log: usize = 0;
        let mut steps_since_log: usize = 0;

        // Log all hyperparameters to TensorBoard at step 0.
        writer.add_scalar("hparams/learning_rate", hp.learning_rate as f32, 0);
        writer.add_scalar("hparams/batch_size", hp.batch_size as f32, 0);
        writer.add_scalar("hparams/gae_lambda", hp.gae_lambda, 0);
        writer.add_scalar("hparams/discount_factor", hp.discount_factor, 0);
        writer.add_scalar("hparams/entropy_coeff", hp.entropy_coeff, 0);
        writer.add_scalar("hparams/ppo_epsilon", hp.ppo_epsilon, 0);
        writer.add_scalar("hparams/death_penalty", hp.death_penalty as f32, 0);
        writer.add_scalar("hparams/net_hidden_dim", hp.net_hidden_dim as f32, 0);
        writer.add_scalar("hparams/net_num_objects", hp.net_num_objects as f32, 0);
        writer.add_scalar(
            "hparams/max_trajectory_length",
            hp.max_trajectory_length as f32,
            0,
        );
        writer.add_scalar("hparams/frame_sgd_steps", hp.frame_sgd_steps as f32, 0);
        writer.add_scalar("hparams/death_sgd_steps", hp.death_sgd_steps as f32, 0);
        writer.add_scalar("hparams/use_value_net", hp.use_value_net as u8 as f32, 0);
        writer.add_scalar("hparams/use_ppo_clip", hp.use_ppo_clip as u8 as f32, 0);
        writer.add_scalar("hparams/value_lr", hp.value_lr as f32, 0);
        writer.add_scalar(
            "hparams/value_sgd_multiplier",
            hp.value_sgd_multiplier as f32,
            0,
        );
        writer.add_scalar("hparams/huber_delta", hp.huber_delta, 0);
        writer.add_scalar("hparams/nn_query_time_ms", hp.nn_query_time_ms as f32, 0);
        writer.add_scalar(
            "hparams/pickup_proximity_scale",
            hp.pickup_proximity_scale,
            0,
        );
        writer.add_scalar(
            "hparams/asteroid_collision_scale",
            hp.asteroid_collision_scale,
            0,
        );
        writer.add_scalar("hparams/aim_alignment_scale", hp.aim_alignment_scale, 0);
        writer.add_scalar("hparams/pickup_aim_scale", hp.pickup_aim_scale, 0);
        writer.add_scalar(
            "hparams/vel_toward_pickup_scale",
            hp.vel_toward_pickup_scale,
            0,
        );
        writer.add_scalar(
            "hparams/asteroid_proximity_scale",
            hp.asteroid_proximity_scale,
            0,
        );
        writer.add_scalar("hparams/weight_decay", hp.weight_decay as f32, 0);

        loop {
            let mut got_traj = false;
            match traj_rx.recv_timeout(Duration::from_millis(16)) {
                Ok(traj) => {
                    samples_since_log += traj.states.len();
                    process_trajectory_on_thread(
                        &traj,
                        &inner,
                        &mut data_buffer,
                        &infer_device,
                        &mut writer,
                        step,
                        &hp,
                    );
                    got_traj = true;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    // Game has exited — save everything and shut down.
                    save_rlinner(&inner, &run_dir, step, &data_buffer);
                    break;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            }

            // Drain all remaining queued trajectories before SGD so we don't
            // drop data while the training thread is busy with gradient steps.
            while let Ok(traj) = traj_rx.try_recv() {
                samples_since_log += traj.states.len();
                process_trajectory_on_thread(
                    &traj,
                    &inner,
                    &mut data_buffer,
                    &infer_device,
                    &mut writer,
                    step,
                    &hp,
                );
                got_traj = true;
            }

            if got_traj {
                let step_before = step;
                train_steps_on_thread(
                    &mut inner,
                    &mut data_buffer,
                    &train_device,
                    &mut writer,
                    &mut step,
                    hp.death_sgd_steps,
                    &mut stats,
                    &hp,
                );
                steps_since_log += step - step_before;
            }

            // Steady-state: keep training as long as buffer is warm.
            let step_before = step;
            train_steps_on_thread(
                &mut inner,
                &mut data_buffer,
                &train_device,
                &mut writer,
                &mut step,
                hp.frame_sgd_steps,
                &mut stats,
                &hp,
            );
            steps_since_log += step - step_before;

            // Push fresh inference weights via byte serialization (backend-agnostic).
            let bytes = net_to_bytes(inner.policy_net.as_ref().unwrap().valid());
            {
                let mut lock = inference_policy.lock().unwrap();
                match &mut *lock {
                    InferenceNet::Gpu(net) => *net = net_from_bytes_gpu(bytes, hp.net_hidden_dim),
                    InferenceNet::Cpu(net) => *net = net_from_bytes_cpu(bytes, hp.net_hidden_dim),
                }
            }
            net_generation.fetch_add(1, Ordering::Relaxed);

            // Throughput logging every 60 seconds.
            let elapsed = last_throughput_log.elapsed();
            if elapsed >= Duration::from_secs(60) {
                let secs = elapsed.as_secs_f32();
                let sps = samples_since_log as f32 / secs;
                let gps = steps_since_log as f32 / secs;
                writer.add_scalar("throughput/samples_per_sec", sps, step);
                writer.add_scalar("throughput/sgd_steps_per_sec", gps, step);
                println!("[rl] step={step}  {sps:.01} samples/s  {gps:.01} sgd/s");
                samples_since_log = 0;
                steps_since_log = 0;
                last_throughput_log = Instant::now();
                save_rlinner(&inner, &run_dir, step, &data_buffer);
            }
        }
    })
}

// --- Bevy Systems ---

/// Numerically stable log-softmax computed in plain Rust (no tensor ops).
/// Used to record action log-probabilities at selection time for PPO.
fn log_softmax_cpu(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let log_sum_exp = logits.iter().map(|&x| (x - max).exp()).sum::<f32>().ln();
    logits.iter().map(|&x| (x - max) - log_sum_exp).collect()
}

pub fn record_trajectories(
    rl: Res<RLResource>,
    hp: Res<HyperParams>,
    config: Res<SimConfig>,
    mut local: Local<(usize, Option<InferenceNet>, Option<Instant>)>,
    mut param_set: ParamSet<(
        Query<
            (
                Entity,
                &Transform,
                &Velocity,
                &mut Trajectory,
                &ActivePowerups,
                &EnemyFireCooldown,
            ),
            With<EnemyShip>,
        >,
        Query<(Entity, &Transform, &Velocity), With<EnemyShip>>,
    )>,
    player_query: Query<(&Transform, &Velocity), With<PlayerShip>>,
    asteroid_query: Query<(&Transform, &Velocity, &Asteroid)>,
    gold_query: Query<(&Transform, &Velocity), With<Gold>>,
    powerup_query: Query<(&Transform, &Velocity), With<Powerup>>,
    laser_query: Query<(&Transform, &Velocity, &Laser)>,
) {
    // Throttle: only query the NN (and push SAR triples) once per nn_query_time_ms.
    // Between queries, enemy_ai_control already repeats the last action via traj.actions.last().
    let query_interval = Duration::from_millis(hp.nn_query_time_ms);
    let now = Instant::now();
    if let Some(last) = local.2 {
        if now.duration_since(last) < query_interval {
            return;
        }
    }
    local.2 = Some(now);

    let mut rng = rand::thread_rng();
    let world_w = config.world_w;
    let world_h = config.world_h;

    // Only clone the inference net when the training thread has pushed new weights.
    let current_gen = rl.net_generation.load(Ordering::Relaxed);
    if local.1.is_none() || local.0 != current_gen {
        local.1 = Some(rl.inference_policy.lock().unwrap().deep_clone());
        local.0 = current_gen;
    }
    let inference_net = local.1.as_ref().unwrap();

    // Immutable world snapshot collected into Vecs to release the borrow before p0.
    let enemy_ships: Vec<(Entity, Vec2, Vec2)> = param_set
        .p1()
        .iter()
        .map(|(e, tf, vel)| (e, tf.translation.truncate(), vel.0))
        .collect();

    let player: Option<(Vec2, Vec2)> = player_query
        .get_single()
        .ok()
        .map(|(tf, vel)| (tf.translation.truncate(), vel.0));

    let asteroids: Vec<(Vec2, Vec2, f32)> = asteroid_query
        .iter()
        .map(|(tf, vel, ast)| (tf.translation.truncate(), vel.0, ast.radius))
        .collect();

    let gold: Vec<(Vec2, Vec2)> = gold_query
        .iter()
        .map(|(tf, vel)| (tf.translation.truncate(), vel.0))
        .collect();

    let powerups: Vec<(Vec2, Vec2)> = powerup_query
        .iter()
        .map(|(tf, vel)| (tf.translation.truncate(), vel.0))
        .collect();

    let lasers: Vec<(Vec2, Vec2, &Laser)> = laser_query
        .iter()
        .map(|(tf, vel, las)| (tf.translation.truncate(), vel.0, las))
        .collect();

    // Pass 1: build a ShipState, flat_state, and proxy_reward for every enemy ship.
    let mut ship_data: Vec<(Entity, ShipState, Vec<f32>, ProxyAwardCollection)> = Vec::new();
    for (entity, tf, vel_comp, _traj, ship_powerups, fire_cooldown) in param_set.p0().iter() {
        let ship_pos = tf.translation.truncate();
        let ship_vel = vel_comp.0;
        let ship_dir = tf.rotation * Vec3::Y;

        // Build rotation R that maps ship_dir onto the +X axis.
        let angle = -ship_dir.y.atan2(ship_dir.x);
        let (sin_a, cos_a) = angle.sin_cos();
        let rotate_r = |v: Vec2| Vec2::new(v.x * cos_a - v.y * sin_a, v.x * sin_a + v.y * cos_a);
        let rship_vel = rotate_r(ship_vel);

        let hw = world_w / 2.0;
        let hh = world_h / 2.0;
        let relative_pos = |obj_pos: Vec2| -> Vec2 {
            let mut rel = obj_pos - ship_pos;
            if rel.x > hw {
                rel.x -= world_w;
            }
            if rel.x < -hw {
                rel.x += world_w;
            }
            if rel.y > hh {
                rel.y -= world_h;
            }
            if rel.y < -hh {
                rel.y += world_h;
            }
            rotate_r(rel)
        };

        let mut objects: Vec<SpaceObject> = Vec::new();
        for &(e, epos, evel) in &enemy_ships {
            if e == entity {
                continue;
            }
            objects.push(SpaceObject {
                pos: relative_pos(epos),
                vel: rotate_r(evel),
                kind: SpaceObjectKind::Ship,
                radius: ENEMY_SHIP_RADIUS,
            });
        }
        if let Some((ppos, pvel)) = player {
            objects.push(SpaceObject {
                pos: relative_pos(ppos),
                vel: rotate_r(pvel),
                kind: SpaceObjectKind::Ship,
                radius: ENEMY_SHIP_RADIUS,
            });
        }
        for &(apos, avel, radius) in &asteroids {
            objects.push(SpaceObject {
                pos: relative_pos(apos),
                vel: rotate_r(avel),
                kind: SpaceObjectKind::Asteroid,
                radius: radius,
            });
        }
        for &(apos, avel) in &gold {
            objects.push(SpaceObject {
                pos: relative_pos(apos),
                vel: rotate_r(avel),
                kind: SpaceObjectKind::Gold,
                radius: PICKUP_RADIUS,
            });
        }
        for &(apos, avel) in &powerups {
            objects.push(SpaceObject {
                pos: relative_pos(apos),
                vel: rotate_r(avel),
                kind: SpaceObjectKind::PowerUp,
                radius: PICKUP_RADIUS,
            });
        }
        for &(apos, avel, las) in &lasers {
            match las.owner {
                Some((e, _)) => {
                    if e == entity {
                        continue;
                    }
                }
                _ => {}
            };
            objects.push(SpaceObject {
                pos: relative_pos(apos),
                vel: rotate_r(avel),
                kind: SpaceObjectKind::Laser,
                radius: LASER_RADIUS,
            });
        }

        let closest_objects: Vec<SpaceObject> =
            smallest_by_key(&objects, hp.net_num_objects, |o| {
                let dx = o.pos.x;
                let dy = o.pos.y;
                ordered_float::OrderedFloat(dx * dx + dy * dy)
            })
            .into_iter()
            .cloned()
            .collect();

        // --- Proxy reward: computed from the CURRENT state s_t, assigned
        // retroactively to the PREVIOUS SAR entry (action t-1) in Pass 2.
        // This satisfies causality: proxy_rewards[t-1] = f(s_t), i.e. it
        // reflects the outcome of the action that led us here.
        let mut proxy_award_collection = ProxyAwardCollection { components: vec![] };

        let pickup_prox_award = ProximityAward {
            name: "pickup_proximity".to_owned(),
            scale: hp.pickup_proximity_scale,
            objects: HashSet::from([SpaceObjectKind::Gold, SpaceObjectKind::PowerUp]),
        };
        proxy_award_collection
            .components
            .push(pickup_prox_award.compute(&closest_objects));

        let pickup_col_reward = CollisionAward {
            self_vel: rship_vel,
            name: "pickup_approach".to_owned(),
            scale: hp.vel_toward_pickup_scale,
            objects: HashSet::from([SpaceObjectKind::Gold, SpaceObjectKind::PowerUp]),
        };
        proxy_award_collection
            .components
            .push(pickup_col_reward.compute(&closest_objects));

        let asteroid_prox_award = ProximityAward {
            name: "asteroid_proximity".to_owned(),
            scale: -hp.asteroid_proximity_scale,
            objects: HashSet::from([SpaceObjectKind::Asteroid]),
        };
        proxy_award_collection
            .components
            .push(asteroid_prox_award.compute(&closest_objects));

        let asteroid_col_reward = CollisionAward {
            self_vel: rship_vel,
            name: "asteroid_collision".to_owned(),
            scale: -hp.asteroid_collision_scale,
            objects: HashSet::from([SpaceObjectKind::Asteroid]),
        };
        proxy_award_collection
            .components
            .push(asteroid_col_reward.compute(&closest_objects));

        let laser_col_reward = CollisionAward {
            self_vel: rship_vel,
            name: "laser_collision".to_owned(),
            scale: -hp.laser_collision_scale,
            objects: HashSet::from([SpaceObjectKind::Laser]),
        };
        proxy_award_collection
            .components
            .push(laser_col_reward.compute(&closest_objects));

        let movement_reward = MovementAward {
            self_vel: rship_vel,
            name: "movement".to_owned(),
            scale: hp.movement_reward_scale,
        };
        proxy_award_collection
            .components
            .push(movement_reward.compute(&closest_objects));

        let pickup_aim_award = AimAward {
            proj_vel: ENEMY_SHIP_SPEED,
            self_vel: rship_vel,
            name: "pickup_aim".to_owned(),
            scale: hp.pickup_aim_scale,
            objects: HashSet::from([SpaceObjectKind::Gold, SpaceObjectKind::PowerUp]),
        };
        proxy_award_collection
            .components
            .push(pickup_aim_award.compute(&closest_objects));

        // Aim reward only makes sense when the ship can actually fire: scale it down
        // linearly as the laser cooldown timer counts down toward zero.
        let laser_ready_factor =
            (1.0 - fire_cooldown.0.remaining_secs() / ENEMY_FIRE_COOLDOWN_MAX).clamp(0.0, 1.0);
        let asteroid_aim_award = AimAward {
            proj_vel: LASER_SPEED,
            self_vel: Vec2::ZERO,
            name: "asteroid_aim".to_owned(),
            scale: hp.aim_alignment_scale * laser_ready_factor,
            objects: HashSet::from([SpaceObjectKind::Asteroid, SpaceObjectKind::Ship]),
        };
        proxy_award_collection
            .components
            .push(asteroid_aim_award.compute(&closest_objects));

        let state = ShipState {
            vel: rship_vel,
            powerup: ship_powerups.flags,
            laser_cooldown_remaining: fire_cooldown.0.remaining_secs(),
            objects: closest_objects,
        };
        let flat_state = state_to_flat_vector(&state, hp.net_num_objects);

        ship_data.push((entity, state, flat_state, proxy_award_collection));
    }
    // p0 borrow is dropped here; it can be re-acquired mutably below.

    if ship_data.is_empty() {
        return;
    }

    // Single batched forward pass: [N, net_num_objects, NET_INPUT_DIM] → [N, POLICY_OUTPUT_DIM].
    let n = ship_data.len();
    let batch_flat: Vec<f32> = ship_data
        .iter()
        .flat_map(|(_, _, fs, _)| fs.iter().cloned())
        .collect();
    let all_logits: Vec<f32> = inference_net.run_inference(batch_flat, n, hp.net_num_objects);

    // Pass 2: sample actions and push to each ship's trajectory (mutable p0).
    // The proxy_reward computed above is assigned retroactively to the *last*
    // existing entry (action t-1), then a fresh 0.0 is pushed for action t.
    let mut p0 = param_set.p0();
    for (i, (entity, state, _, proxy_reward_collection)) in ship_data.into_iter().enumerate() {
        let logits = &all_logits[i * POLICY_OUTPUT_DIM..(i + 1) * POLICY_OUTPUT_DIM];

        let temp = hp.infer_temp;
        let turn_l: Vec<f32> = logits[0..3].iter().map(|&x| x / temp).collect();
        let thrust_l: Vec<f32> = logits[3..5].iter().map(|&x| x / temp).collect();
        let laser_l: Vec<f32> = logits[5..7].iter().map(|&x| x / temp).collect();

        let turn_idx = softmax_sample(&turn_l, &mut rng);
        let thrust_idx = softmax_sample(&thrust_l, &mut rng);
        let laser_idx = softmax_sample(&laser_l, &mut rng);

        // Compute and store log prob at selection time so PPO ratios are always
        // anchored to the policy that actually generated this action.
        let turn_lps = log_softmax_cpu(&turn_l);
        let thrust_lps = log_softmax_cpu(&thrust_l);
        let laser_lps = log_softmax_cpu(&laser_l);
        let old_log_prob = turn_lps[turn_idx] + thrust_lps[thrust_idx] + laser_lps[laser_idx];

        let action = Action {
            turn: match turn_idx {
                0 => TurnAction::Left,
                1 => TurnAction::Right,
                _ => TurnAction::None,
            },
            thrust: if thrust_idx == 0 {
                ThrustAction::On
            } else {
                ThrustAction::Off
            },
            laser: if laser_idx == 0 {
                LaserAction::Fire
            } else {
                LaserAction::None
            },
        };

        if let Ok((_, _, _, mut traj, _, _)) = p0.get_mut(entity) {
            let proxy_reward = proxy_reward_collection.total();
            // Retroactively fill in the proxy reward for the previous action.
            if let Some(last) = traj.proxy_rewards.last_mut() {
                *last = proxy_reward;
            }
            traj.states.push(state);
            traj.actions.push(action);
            traj.rewards.push(0);
            traj.old_log_probs.push(old_log_prob);
            // Forward fill, so that the last frame gets a reasonable proxy_reward
            // Note, this is actually the reward from the last action,
            // We are just using it as an estimate for the reward at the next step.
            // It will be backfilled by the actual proxy reward for the next step
            // unless we die.
            traj.proxy_rewards.push(proxy_reward);
            traj.proxy_reward_collection.push(proxy_reward_collection);
        }
    }
}

trait ProxyAwardComputer {
    fn compute(&self, objects: &[SpaceObject]) -> ProxyAward;
}

struct ProximityAward {
    name: String,
    scale: f32,
    objects: HashSet<SpaceObjectKind>,
}

impl ProxyAwardComputer for ProximityAward {
    fn compute(&self, objects: &[SpaceObject]) -> ProxyAward {
        let relevant_objects = objects
            .into_iter()
            .filter(|SpaceObject { kind, .. }| self.objects.contains(&kind));
        let mut prox_reward = 0.0f32;
        if self.scale != 0.0 {
            for SpaceObject { pos, .. } in relevant_objects {
                let dist = pos.length();
                if dist > 1.0 {
                    prox_reward += self.scale / dist;
                }
            }
        }
        return ProxyAward {
            name: self.name.clone(),
            value: prox_reward,
        };
    }
}

struct CollisionAward {
    self_vel: Vec2,
    name: String,
    scale: f32,
    objects: HashSet<SpaceObjectKind>,
}

impl ProxyAwardComputer for CollisionAward {
    fn compute(&self, objects: &[SpaceObject]) -> ProxyAward {
        let relevant_objects = objects
            .into_iter()
            .filter(|SpaceObject { kind, .. }| self.objects.contains(&kind));
        let mut col_reward = 0.0f32;
        for SpaceObject {
            pos, vel, radius, ..
        } in relevant_objects
        {
            let length_scale = radius + ENEMY_SHIP_RADIUS;
            let rel_vel = vel - self.self_vel;
            let dist_sq = pos.length_squared();
            if dist_sq < 1e-6 {
                continue;
            }
            // dot < 0  ⟹  asteroid is closing on the ship
            let dot = pos.dot(rel_vel);
            if dot >= 0.0 {
                continue;
            }
            // time = distance / speed_towards = dist² / (-dot)
            let time_to_hit = dist_sq / (-dot);
            let future_pos = pos + rel_vel * time_to_hit;
            let rel_distance = (length_scale) / (length_scale + future_pos.length());
            col_reward += self.scale * rel_distance / time_to_hit;
        }
        return ProxyAward {
            name: self.name.clone(),
            value: col_reward,
        };
    }
}

struct AimAward {
    proj_vel: f32,
    self_vel: Vec2,
    name: String,
    scale: f32,
    objects: HashSet<SpaceObjectKind>,
}

impl ProxyAwardComputer for AimAward {
    fn compute(&self, objects: &[SpaceObject]) -> ProxyAward {
        let relevant_objects = objects
            .iter()
            .filter(|SpaceObject { kind, .. }| self.objects.contains(kind));
        let mut aim_reward = 0.0f32;
        for SpaceObject { pos, vel, .. } in relevant_objects {
            let rel_vel = *vel - self.self_vel;
            // angle_to_hit returns the lead angle relative to the ship's forward (+X).
            // |angle| = 0 means perfectly aimed; π/2 means 90° off.
            // cos(|angle|).max(0) falls smoothly from 1 (on target) to 0 (≥90° off).
            // None (no intercept possible) is treated as angle = π → reward = 0.
            let maybe_angle = angle_to_hit(self.proj_vel, *pos, rel_vel);
            aim_reward += self.scale * angle_indicator(maybe_angle);
        }
        ProxyAward {
            name: self.name.clone(),
            value: aim_reward,
        }
    }
}

struct MovementAward {
    self_vel: Vec2,
    name: String,
    scale: f32,
}

impl ProxyAwardComputer for MovementAward {
    fn compute(&self, _objects: &[SpaceObject]) -> ProxyAward {
        return ProxyAward {
            name: self.name.clone(),
            value: self.self_vel.length() * self.scale,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    // --- angle_indicator ---

    #[test]
    fn test_angle_indicator_standard() {
        // None → 0
        assert_eq!(angle_indicator(None), 0.0);

        // angle = 0 → 1
        assert_eq!(angle_indicator(Some(0.0)), 1.0);

        // |angle| = π/2 → 0 (boundary; tolerance for float rounding in the wrap step)
        assert!(
            angle_indicator(Some(PI / 2.0)) < 1e-6,
            "expected ~0 at π/2, got {}",
            angle_indicator(Some(PI / 2.0))
        );
        assert!(
            angle_indicator(Some(-PI / 2.0)) < 1e-6,
            "expected ~0 at -π/2, got {}",
            angle_indicator(Some(-PI / 2.0))
        );

        // |angle| > π/2 → 0
        assert_eq!(angle_indicator(Some(PI)), 0.0);
        assert_eq!(angle_indicator(Some(-PI)), 0.0);

        // always in [0, 1] across [-π, π]
        for i in -100..=100 {
            let angle = i as f32 * PI / 100.0;
            let v = angle_indicator(Some(angle));
            assert!(
                (0.0..=1.0).contains(&v),
                "angle={angle:.4}, value={v} out of [0,1]"
            );
        }
    }

    #[test]
    fn test_angle_indicator_wraps_large_angles() {
        // 2π ≡ 0 → should give 1
        assert!(
            (angle_indicator(Some(2.0 * PI)) - 1.0).abs() < 1e-5,
            "2π should wrap to 0 → 1.0"
        );

        // π/4 + 2π ≡ π/4; -π/4 - 2π ≡ -π/4; both should equal angle_indicator(π/4)
        let expected = angle_indicator(Some(PI / 4.0));
        assert!(
            (angle_indicator(Some(PI / 4.0 + 2.0 * PI)) - expected).abs() < 1e-5,
            "π/4 + 2π should match π/4"
        );
        assert!(
            (angle_indicator(Some(-PI / 4.0 - 2.0 * PI)) - expected).abs() < 1e-5,
            "-π/4 - 2π should match π/4"
        );

        // always in [0, 1] even for large out-of-range angles
        for i in -300..=300 {
            let angle = i as f32 * PI / 10.0;
            let v = angle_indicator(Some(angle));
            assert!(
                (0.0..=1.0).contains(&v),
                "angle={angle:.4}, value={v} out of [0,1]"
            );
        }
    }

    /// Solve for the intersection of the proj ray (from origin at `angle`) and the
    /// object ray (from `obj_pos` with velocity `obj_vel`), then assert the travel
    /// times for both parties are equal to within 1e-4.
    fn assert_times_match(proj_vel: f32, obj_pos: Vec2, obj_vel: Vec2, angle: f32) {
        let proj_dir = Vec2::new(angle.cos(), angle.sin());
        // Solve: s * proj_dir - t * obj_vel = obj_pos  (2x2 linear system)
        let det = proj_dir.x * (-obj_vel.y) - (-obj_vel.x) * proj_dir.y;

        let (proj_time, obj_time) = if det.abs() > 1e-6 {
            // Non-collinear: standard 2x2 Cramer's rule
            let s = (obj_pos.x * (-obj_vel.y) - (-obj_vel.x) * obj_pos.y) / det;
            let t = (proj_dir.x * obj_pos.y - proj_dir.y * obj_pos.x) / det;
            assert!(s >= -1e-5, "projectile travels backward (s={s})");
            assert!(t >= -1e-5, "object travels backward (t={t})");
            (s / proj_vel, (t * obj_vel).length() / obj_vel.length())
        } else {
            // Collinear rays: fall back to solving the quadratic (same algebra as
            // angle_to_hit itself) to locate the contact point, then derive times.
            let a = obj_vel.length_squared() - proj_vel * proj_vel;
            let b = 2.0 * obj_pos.dot(obj_vel);
            let c = obj_pos.length_squared();
            let disc = (b * b - 4.0 * a * c).sqrt();
            let t1 = (-b + disc) / (2.0 * a);
            let t2 = (-b - disc) / (2.0 * a);
            let t = if t1 < 0.0 {
                t2
            } else if t2 < 0.0 {
                t1
            } else {
                t1.min(t2)
            };
            assert!(
                t >= -1e-5,
                "object travels backward in collinear case (t={t})"
            );
            let contact = obj_pos + t * obj_vel;
            let s = contact.length(); // proj_dir is a unit vector, so s = projection distance
            (s / proj_vel, (t * obj_vel).length() / obj_vel.length())
        };

        assert!(
            (proj_time - obj_time).abs() < 1e-4,
            "times don't match: proj_time={proj_time}, obj_time={obj_time}"
        );
    }

    // --- hit cases ---

    /// Diagonal approach: proj faster than object (a < 0), standard path.
    #[test]
    fn test_angle_to_hit_diagonal_approach() {
        let proj_vel = 5.0_f32;
        let obj_pos = Vec2::new(3.0, 4.0);
        let obj_vel = Vec2::new(-1.0, -2.0);
        let angle = angle_to_hit(proj_vel, obj_pos, obj_vel).unwrap();
        assert_times_match(proj_vel, obj_pos, obj_vel, angle);
    }

    /// Object moving directly toward the origin; expected intercept angle is 0.
    #[test]
    fn test_angle_to_hit_directly_toward_origin() {
        let proj_vel = 10.0_f32;
        let obj_pos = Vec2::new(10.0, 0.0);
        let obj_vel = Vec2::new(-5.0, 0.0);
        let angle = angle_to_hit(proj_vel, obj_pos, obj_vel).unwrap();
        assert!(angle.abs() < 1e-4, "expected angle≈0, got {angle}");
        assert_times_match(proj_vel, obj_pos, obj_vel, angle);
    }

    /// Object moving perpendicular to the origin–object axis.
    #[test]
    fn test_angle_to_hit_perpendicular_movement() {
        let proj_vel = 5.0_f32;
        let obj_pos = Vec2::new(0.0, 5.0);
        let obj_vel = Vec2::new(-3.0, 0.0);
        let angle = angle_to_hit(proj_vel, obj_pos, obj_vel).unwrap();
        assert_times_match(proj_vel, obj_pos, obj_vel, angle);
    }

    /// Object faster than projectile but heading toward the origin (a > 0, both t > 0);
    /// the function should return the sooner of the two intercept times.
    #[test]
    fn test_angle_to_hit_object_faster_heading_toward_origin() {
        let proj_vel = 3.0_f32;
        let obj_pos = Vec2::new(5.0, 0.0);
        let obj_vel = Vec2::new(-10.0, 0.0);
        let angle = angle_to_hit(proj_vel, obj_pos, obj_vel).unwrap();
        assert!(angle.abs() < 1e-4, "expected angle≈0, got {angle}");
        assert_times_match(proj_vel, obj_pos, obj_vel, angle);
    }

    /// Negative-y quadrant: mirror of the diagonal case.
    #[test]
    fn test_angle_to_hit_negative_y_quadrant() {
        let proj_vel = 5.0_f32;
        let obj_pos = Vec2::new(3.0, -4.0);
        let obj_vel = Vec2::new(-1.0, 2.0);
        let angle = angle_to_hit(proj_vel, obj_pos, obj_vel).unwrap();
        assert!(
            angle < 0.0,
            "expected negative angle for lower-half intercept"
        );
        assert_times_match(proj_vel, obj_pos, obj_vel, angle);
    }

    // --- None cases ---

    /// a == 0: projectile speed equals object speed — quadratic degenerates.
    #[test]
    fn test_angle_to_hit_none_equal_speeds() {
        // obj_vel = (3,4) has length 5 == proj_vel
        let result = angle_to_hit(5.0, Vec2::new(3.0, 4.0), Vec2::new(3.0, 4.0));
        assert!(result.is_none(), "expected None when speeds are equal");
    }

    /// disc_sq < 0: object moves fast across the field of fire, no real solution.
    #[test]
    fn test_angle_to_hit_none_no_real_intersection() {
        // Object much faster, moving perpendicular → discriminant < 0
        let result = angle_to_hit(1.0, Vec2::new(0.0, 5.0), Vec2::new(10.0, 0.0));
        assert!(
            result.is_none(),
            "expected None when discriminant is negative"
        );
    }

    /// Both quadratic roots negative: object is faster and fleeing.
    #[test]
    fn test_angle_to_hit_none_object_escaping() {
        // proj_vel=3 < obj_vel=10, object moving away along x-axis
        let result = angle_to_hit(3.0, Vec2::new(5.0, 0.0), Vec2::new(10.0, 0.0));
        assert!(result.is_none(), "expected None when object is escaping");
    }

    /// Object directly behind origin and moving further away.
    #[test]
    fn test_angle_to_hit_none_object_behind_and_away() {
        let result = angle_to_hit(5.0, Vec2::new(-10.0, 0.0), Vec2::new(-5.0, 0.0));
        assert!(
            result.is_none(),
            "expected None for object behind and retreating"
        );
    }
}
