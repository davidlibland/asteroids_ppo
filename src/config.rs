use bevy::prelude::Resource;
use clap::Parser;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;

/// Which compute device to use for inference or training.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum DeviceChoice {
    #[default]
    Gpu,
    Cpu,
}
impl fmt::Display for DeviceChoice {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        // Use write! to format the data into the Formatter
        match self {
            DeviceChoice::Gpu => write!(f, "GPU"),
            DeviceChoice::Cpu => write!(f, "CPU"),
        }
    }
}

/// All tuneable hyperparameters for the RL training run.
///
/// Layer order (lowest → highest priority):
///   1. `HyperParams::default()` — the baked-in defaults
///   2. YAML config file (`--config path` or `./config.yaml` if it exists)
///   3. Individual CLI flags (e.g. `--learning-rate 1e-3`)
#[derive(Debug, Clone, Serialize, Deserialize, Resource)]
pub struct HyperParams {
    // --- Network architecture ---
    /// Width of all hidden layers in the policy and value networks.
    pub net_hidden_dim: usize,
    /// Number of nearest objects fed to the network per step.
    pub net_num_objects: usize,

    // --- Returns / GAE ---
    pub gae_lambda: f32,
    pub discount_factor: f32,

    // --- Losses ---
    pub entropy_coeff: f32,
    pub ppo_epsilon: f32,

    // --- Rewards ---
    pub death_penalty: i32,

    // --- Replay buffer ---
    pub max_trajectory_length: usize,

    // --- SGD schedule ---
    pub frame_sgd_steps: usize,
    pub death_sgd_steps: usize,
    pub learning_rate: f64,
    /// Separate learning rate for the value network (can be higher than policy lr).
    pub value_lr: f64,
    /// Number of value network gradient steps taken per policy gradient step.
    pub value_sgd_multiplier: usize,
    pub batch_size: usize,

    // --- Value loss ---
    /// Delta parameter for Huber loss on value function (controls quadratic/linear threshold).
    pub huber_delta: f32,

    // --- Algorithm flags ---
    pub use_value_net: bool,
    pub use_ppo_clip: bool,

    // --- Proxy rewards ---
    /// Scale factor for the pickup-proximity shaping reward (1/distance per pickup).
    /// Applied retroactively to the action that led to the observed state.
    pub pickup_proximity_scale: f32,
    /// Scale factor for the asteroid-collision penalty (-1/time_to_collision).
    /// Applied retroactively to the action that led to the observed state.
    pub laser_collision_scale: f32,
    /// Scale factor for the asteroid-collision penalty (-1/time_to_collision).
    /// Applied retroactively to the action that led to the observed state.
    pub asteroid_collision_scale: f32,
    /// Scale factor for aim-alignment reward: cos(lead angle to nearest asteroid/enemy ship).
    /// Uses LASER_SPEED intercept geometry. Encourages facing targets before firing.
    pub aim_alignment_scale: f32,
    /// Scale factor for aim-alignment reward toward pickups.
    /// Uses ENEMY_SHIP_SPEED intercept geometry (ship movement, not laser).
    pub pickup_aim_scale: f32,
    /// Scale factor for velocity-toward-nearest-pickup reward.
    /// Encourages actively moving toward gold/powerups.
    pub vel_toward_pickup_scale: f32,
    /// Scale factor for safety-distance penalty: -1/distance to nearest asteroid.
    /// Penalises loitering close to any asteroid regardless of heading.
    pub asteroid_proximity_scale: f32,
    // Scale to reward movement (exploration)
    pub movement_reward_scale: f32,

    // --- Regularisation ---
    /// L2 weight-decay applied to all network parameters via AdamW-style decay.
    /// Replaces dropout as the primary regulariser.  Typical range: 1e-5 – 1e-3.
    pub weight_decay: f64,

    // --- Inference throttling ---
    /// Minimum milliseconds between neural-network queries per ship.
    /// Between queries the last action is simply repeated.
    pub nn_query_time_ms: u64,

    // --- Inference sampling ---
    /// Temperature for action sampling: logits are divided by this before softmax.
    /// < 1.0 = more deterministic, > 1.0 = more random, 1.0 = default.
    pub infer_temp: f32,

    // --- Device selection ---
    /// Backend used for policy inference on the game thread (gpu or cpu).
    #[serde(default)]
    pub infer_device: DeviceChoice,
    /// Backend used for training in the background thread (gpu or cpu).
    #[serde(default)]
    pub train_device: DeviceChoice,
}

impl fmt::Display for HyperParams {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        writeln!(f, "=== HyperParams ===")?;

        writeln!(f, "\n  [Network Architecture]")?;
        writeln!(f, "    net_hidden_dim:        {}", self.net_hidden_dim)?;
        writeln!(f, "    net_num_objects:       {}", self.net_num_objects)?;

        writeln!(f, "\n  [Returns / GAE]")?;
        writeln!(f, "    gae_lambda:            {}", self.gae_lambda)?;
        writeln!(f, "    discount_factor:       {}", self.discount_factor)?;

        writeln!(f, "\n  [Losses]")?;
        writeln!(f, "    entropy_coeff:         {}", self.entropy_coeff)?;
        writeln!(f, "    ppo_epsilon:           {}", self.ppo_epsilon)?;

        writeln!(f, "\n  [Rewards]")?;
        writeln!(f, "    death_penalty:         {}", self.death_penalty)?;

        writeln!(f, "\n  [Replay Buffer]")?;
        writeln!(
            f,
            "    max_trajectory_length: {}",
            self.max_trajectory_length
        )?;

        writeln!(f, "\n  [SGD Schedule]")?;
        writeln!(f, "    frame_sgd_steps:       {}", self.frame_sgd_steps)?;
        writeln!(f, "    death_sgd_steps:       {}", self.death_sgd_steps)?;
        writeln!(f, "    learning_rate:         {}", self.learning_rate)?;
        writeln!(f, "    value_lr:              {}", self.value_lr)?;
        writeln!(
            f,
            "    value_sgd_multiplier:  {}",
            self.value_sgd_multiplier
        )?;
        writeln!(f, "    batch_size:            {}", self.batch_size)?;

        writeln!(f, "\n  [Value Loss]")?;
        writeln!(f, "    huber_delta:           {}", self.huber_delta)?;

        writeln!(f, "\n  [Algorithm Flags]")?;
        writeln!(f, "    use_value_net:         {}", self.use_value_net)?;
        writeln!(f, "    use_ppo_clip:          {}", self.use_ppo_clip)?;

        writeln!(f, "\n  [Proxy Rewards]")?;
        writeln!(
            f,
            "    pickup_proximity_scale:    {}",
            self.pickup_proximity_scale
        )?;
        writeln!(
            f,
            "    laser_collision_scale:  {}",
            self.laser_collision_scale
        )?;
        writeln!(
            f,
            "    asteroid_collision_scale:  {}",
            self.asteroid_collision_scale
        )?;
        writeln!(
            f,
            "    aim_alignment_scale:       {}",
            self.aim_alignment_scale
        )?;
        writeln!(
            f,
            "    pickup_aim_scale:          {}",
            self.pickup_aim_scale
        )?;
        writeln!(
            f,
            "    vel_toward_pickup_scale:   {}",
            self.vel_toward_pickup_scale
        )?;
        writeln!(
            f,
            "    asteroid_proximity_scale:  {}",
            self.asteroid_proximity_scale
        )?;
        writeln!(
            f,
            "    movement_reward_scale:  {}",
            self.movement_reward_scale
        )?;

        writeln!(f, "\n  [Regularisation]")?;
        writeln!(f, "    weight_decay:          {}", self.weight_decay)?;

        writeln!(f, "\n  [Inference Throttling]")?;
        writeln!(f, "    nn_query_time_ms:      {}", self.nn_query_time_ms)?;
        writeln!(f, "    infer_temp:            {}", self.infer_temp)?;

        writeln!(f, "\n  [Device Selection]")?;
        writeln!(f, "    infer_device:          {}", self.infer_device)?;
        write!(f, "    train_device:          {}", self.train_device)
    }
}

impl Default for HyperParams {
    fn default() -> Self {
        Self {
            net_hidden_dim: 128,
            net_num_objects: 10,
            gae_lambda: 0.95,
            discount_factor: 0.99,
            entropy_coeff: 0.01,
            ppo_epsilon: 0.2,
            death_penalty: -200,
            max_trajectory_length: 50_000,
            frame_sgd_steps: 32,
            death_sgd_steps: 64,
            learning_rate: 3e-4,
            value_lr: 1e-3,
            value_sgd_multiplier: 3,
            batch_size: 1024,
            huber_delta: 10.0,
            use_value_net: true,
            use_ppo_clip: true,
            pickup_proximity_scale: 0.0,
            laser_collision_scale: 0.0,
            asteroid_collision_scale: 0.0,
            aim_alignment_scale: 0.0,
            pickup_aim_scale: 0.0,
            vel_toward_pickup_scale: 0.0,
            asteroid_proximity_scale: 0.0,
            movement_reward_scale: 0.0,
            weight_decay: 1e-4,
            nn_query_time_ms: 500,
            infer_temp: 1.0,
            infer_device: DeviceChoice::Cpu,
            train_device: DeviceChoice::Gpu,
        }
    }
}

/// Command-line interface.  All hyperparameter fields are `Option<T>` so that
/// only explicitly-provided flags override the config file / defaults.
#[derive(Parser, Debug)]
#[command(about = "Asteroids RL trainer")]
pub struct Cli {
    /// Run in headless mode (no window, no vsync).
    #[arg(long)]
    pub headless: bool,

    /// Inference-only mode: load the latest saved model and watch it play.
    /// Skips the training pipeline and trajectory recording entirely.
    /// Always runs in windowed mode (incompatible with --headless).
    #[arg(long)]
    pub infer: bool,

    /// Start a brand-new experiment instead of resuming the latest run.
    #[arg(long)]
    pub fresh: bool,

    /// Number of AI ships to spawn (default: 4 windowed / 32 headless).
    #[arg(long)]
    pub ships: Option<u32>,

    /// Path to a YAML config file.  If omitted, `./config.yaml` is used when present.
    #[arg(long)]
    pub config: Option<PathBuf>,

    // --- Hyperparameter overrides ---
    #[arg(long)]
    pub net_hidden_dim: Option<usize>,
    #[arg(long)]
    pub net_num_objects: Option<usize>,
    #[arg(long)]
    pub gae_lambda: Option<f32>,
    #[arg(long)]
    pub discount_factor: Option<f32>,
    #[arg(long)]
    pub entropy_coeff: Option<f32>,
    #[arg(long)]
    pub ppo_epsilon: Option<f32>,
    #[arg(long)]
    pub death_penalty: Option<i32>,
    #[arg(long)]
    pub max_trajectory_length: Option<usize>,
    #[arg(long)]
    pub frame_sgd_steps: Option<usize>,
    #[arg(long)]
    pub death_sgd_steps: Option<usize>,
    #[arg(long)]
    pub learning_rate: Option<f64>,
    #[arg(long)]
    pub value_lr: Option<f64>,
    #[arg(long)]
    pub value_sgd_multiplier: Option<usize>,
    #[arg(long)]
    pub batch_size: Option<usize>,
    #[arg(long)]
    pub huber_delta: Option<f32>,
    #[arg(long)]
    pub use_value_net: Option<bool>,
    #[arg(long)]
    pub use_ppo_clip: Option<bool>,
    #[arg(long, value_enum)]
    pub infer_device: Option<DeviceChoice>,
    #[arg(long, value_enum)]
    pub train_device: Option<DeviceChoice>,
    #[arg(long)]
    pub pickup_proximity_scale: Option<f32>,
    #[arg(long)]
    pub laser_collision_scale: Option<f32>,
    #[arg(long)]
    pub asteroid_collision_scale: Option<f32>,
    #[arg(long)]
    pub aim_alignment_scale: Option<f32>,
    #[arg(long)]
    pub pickup_aim_scale: Option<f32>,
    #[arg(long)]
    pub vel_toward_pickup_scale: Option<f32>,
    #[arg(long)]
    pub asteroid_proximity_scale: Option<f32>,
    #[arg(long)]
    pub movement_reward_scale: Option<f32>,
    #[arg(long)]
    pub weight_decay: Option<f64>,
    #[arg(long)]
    pub nn_query_time_ms: Option<u64>,
    #[arg(long)]
    pub infer_temp: Option<f32>,
}

/// Load and merge hyperparameters:
///   defaults → YAML file (if any) → CLI overrides
pub fn load_config(cli: &Cli) -> HyperParams {
    // Step 1: find config file path
    let file_path: Option<PathBuf> = cli.config.clone().or_else(|| {
        let default = PathBuf::from("config.yaml");
        if default.exists() {
            Some(default)
        } else {
            None
        }
    });

    // Step 2: parse file (or use defaults)
    let mut hp = if let Some(path) = &file_path {
        match std::fs::read_to_string(path) {
            Ok(text) => match serde_yaml::from_str::<HyperParams>(&text) {
                Ok(parsed) => {
                    println!("[config] Loaded hyperparameters from {}", path.display());
                    parsed
                }
                Err(e) => {
                    eprintln!(
                        "[config] Failed to parse {}: {e}; using defaults.",
                        path.display()
                    );
                    HyperParams::default()
                }
            },
            Err(e) => {
                eprintln!(
                    "[config] Cannot read {}: {e}; using defaults.",
                    path.display()
                );
                HyperParams::default()
            }
        }
    } else {
        HyperParams::default()
    };

    // Step 3: apply individual CLI overrides
    if let Some(v) = cli.net_hidden_dim {
        hp.net_hidden_dim = v;
    }
    if let Some(v) = cli.net_num_objects {
        hp.net_num_objects = v;
    }
    if let Some(v) = cli.gae_lambda {
        hp.gae_lambda = v;
    }
    if let Some(v) = cli.discount_factor {
        hp.discount_factor = v;
    }
    if let Some(v) = cli.entropy_coeff {
        hp.entropy_coeff = v;
    }
    if let Some(v) = cli.ppo_epsilon {
        hp.ppo_epsilon = v;
    }
    if let Some(v) = cli.death_penalty {
        hp.death_penalty = v;
    }
    if let Some(v) = cli.max_trajectory_length {
        hp.max_trajectory_length = v;
    }
    if let Some(v) = cli.frame_sgd_steps {
        hp.frame_sgd_steps = v;
    }
    if let Some(v) = cli.death_sgd_steps {
        hp.death_sgd_steps = v;
    }
    if let Some(v) = cli.learning_rate {
        hp.learning_rate = v;
    }
    if let Some(v) = cli.value_lr {
        hp.value_lr = v;
    }
    if let Some(v) = cli.value_sgd_multiplier {
        hp.value_sgd_multiplier = v;
    }
    if let Some(v) = cli.batch_size {
        hp.batch_size = v;
    }
    if let Some(v) = cli.huber_delta {
        hp.huber_delta = v;
    }
    if let Some(v) = cli.use_value_net {
        hp.use_value_net = v;
    }
    if let Some(v) = cli.use_ppo_clip {
        hp.use_ppo_clip = v;
    }
    if let Some(v) = cli.infer_device {
        hp.infer_device = v;
    }
    if let Some(v) = cli.train_device {
        hp.train_device = v;
    }
    if let Some(v) = cli.pickup_proximity_scale {
        hp.pickup_proximity_scale = v;
    }
    if let Some(v) = cli.laser_collision_scale {
        hp.laser_collision_scale = v;
    }
    if let Some(v) = cli.asteroid_collision_scale {
        hp.asteroid_collision_scale = v;
    }
    if let Some(v) = cli.aim_alignment_scale {
        hp.aim_alignment_scale = v;
    }
    if let Some(v) = cli.pickup_aim_scale {
        hp.pickup_aim_scale = v;
    }
    if let Some(v) = cli.vel_toward_pickup_scale {
        hp.vel_toward_pickup_scale = v;
    }
    if let Some(v) = cli.asteroid_proximity_scale {
        hp.asteroid_proximity_scale = v;
    }
    if let Some(v) = cli.movement_reward_scale {
        hp.movement_reward_scale = v;
    }
    if let Some(v) = cli.weight_decay {
        hp.weight_decay = v;
    }
    if let Some(v) = cli.nn_query_time_ms {
        hp.nn_query_time_ms = v;
    }
    if let Some(v) = cli.infer_temp {
        hp.infer_temp = v;
    }

    hp
}
