use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};
use burn::{prelude::*, nn::{Linear, LinearConfig, Relu}, backend::{NdArray, Autodiff}};
use burn::module::AutodiffModule;
use burn::module::Initializer;
use burn::optim::{Adam, GradientsParams, Optimizer};
use burn::optim::adaptor::OptimizerAdaptor;
use burn::tensor::{TensorData, activation::log_softmax};
use std::collections::VecDeque;
use std::sync::Mutex;
use tensorboard_rs::summary_writer::SummaryWriter;
use std::fs;

use crate::constants::*;
use crate::components::{Asteroid, EnemyShip, PlayerShip, Velocity};

// --- Trajectory Types ---

#[allow(dead_code)]
#[derive(Clone, Copy, Serialize, Deserialize)]
pub enum SpaceObjectKind {
    Ship,
    Asteroid,
}

#[allow(dead_code)]
#[derive(Clone, Serialize, Deserialize)]
pub struct ShipState {
    pub vel: f32,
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

#[derive(Component, Serialize, Deserialize)]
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
    pub state: ShipState,
    pub action: Action,
    pub reward: f32,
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

// --- Policy Network ---

/// The NdArray CPU backend used for all policy inference.
pub type AiBackend = NdArray;
/// Autodiff wrapper around AiBackend; used during training.
pub type TrainBackend = Autodiff<AiBackend>;
/// Concrete optimizer type for the policy network.
pub type PolicyOptim = OptimizerAdaptor<Adam, PolicyNet<TrainBackend>, TrainBackend>;

/// Two-layer policy network shared by all AI ships.
/// Input: nearest object features; output: 7 logits (3 turn + 2 thrust + 2 laser).
#[derive(Module, Debug)]
pub struct PolicyNet<B: Backend> {
    efc1: Linear<B>,
    activation1: Relu,
    efc2: Linear<B>,
    activation2: Relu,
    dfc1: Linear<B>,
    activation3: Relu,
    dfc2: Linear<B>,
}

impl<B: Backend> PolicyNet<B> {
    pub fn new(device: &B::Device) -> Self {
        Self {
            efc1: LinearConfig::new(NET_INPUT_DIM, NET_HIDDEN_DIM).init(device),
            activation1: Relu::new(),
            efc2: LinearConfig::new(NET_HIDDEN_DIM, NET_HIDDEN_DIM).init(device),
            activation2: Relu::new(),
            dfc1: LinearConfig::new(NET_HIDDEN_DIM, NET_HIDDEN_DIM).init(device),
            activation3: Relu::new(),
            dfc2: LinearConfig::new(NET_HIDDEN_DIM, POLICY_OUTPUT_DIM)
                .with_initializer(Initializer::Zeros)
                .init(device),
        }
    }

    pub fn forward(&self, xs: Tensor<B, 3>) -> Tensor<B, 2> {
        let xs: Tensor<B, 3> = self.efc1.forward(xs);
        let xs = self.activation1.forward(xs);
        let xs = self.efc2.forward(xs);
        let xs = self.activation2.forward(xs);
        // Max-pool over the object dimension → [B, H]
        let x: Tensor<B, 2> = xs.max_dim(1).squeeze_dim(1);
        let x = self.dfc1.forward(x);
        let x = self.activation3.forward(x);
        let x = self.dfc2.forward(x);
        x
    }
}

/// Bevy resource holding the shared policy network and optimizer.
/// `PolicyNet<TrainBackend>` and `PolicyOptim` are not `Sync` (burn's autodiff
/// tensors use `OnceCell` internally), so we wrap them in `Mutex` to satisfy
/// Bevy's `Resource: Sync` bound.  The mutexes are never actually contended
/// since Bevy serialises `Res`/`ResMut` access at the scheduler level.
#[derive(Resource)]
pub struct RLResource {
    pub policy_net: Mutex<Option<PolicyNet<TrainBackend>>>,
    pub optimizer: Mutex<PolicyOptim>,
    pub device: <AiBackend as Backend>::Device,
    pub data_buffer: VecDeque<StateActionReward>,
    pub writer: SummaryWriter,
    pub step: usize,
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

/// Validate trajectory invariants, compute discounted returns, persist to disk,
/// and run a burst of gradient updates.
pub fn validate_trajectory(traj: &Trajectory, rl_resource: &mut RLResource) {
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

    let mut sar_list: Vec<StateActionReward> = Vec::new();
    let mut discounted_return: f32 = DEALTH_PENALTY as f32;
    for ((state, action), reward) in traj.states.iter().zip(traj.actions.iter()).zip(traj.rewards.iter()).rev() {
        let (state, action, reward) = (state.clone(), action.clone(), *reward);
        let orientation_reward = 0.0;
        discounted_return = reward as f32 + DISCOUNT_FACTOR * discounted_return;
        sar_list.push(StateActionReward { state, action, reward: orientation_reward + discounted_return });
    }

    rl_resource.data_buffer.extend(sar_list);
    if rl_resource.data_buffer.len() > MAX_TRAJECTORY_LENGTH {
        let drain_len = rl_resource.data_buffer.len() - MAX_TRAJECTORY_LENGTH;
        rl_resource.data_buffer.drain(..drain_len);
    }

    let yaml_string = serde_yaml::to_string(&rl_resource.data_buffer).unwrap();
    std::fs::write("trajectory_data.yaml", yaml_string).unwrap();

    train_network_steps(rl_resource, DEATH_SGD_STEPS);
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

pub fn state_to_flat_vector(state: &ShipState) -> Vec<f32> {
    let closest_objects = smallest_by_key(&state.objects, NET_NUM_OBJECTS, |o| {
        let dx = o.pos.x;
        let dy = o.pos.y;
        ordered_float::OrderedFloat(dx * dx + dy * dy)
    });
    let closest_states: Vec<[f32; NET_INPUT_DIM]> = closest_objects.iter().map(|o|
        [o.pos.x, o.pos.y, o.vel.x, o.vel.y, state.vel,
            match o.kind { SpaceObjectKind::Ship => 1.0, SpaceObjectKind::Asteroid => 0.0 },
            match o.kind { SpaceObjectKind::Ship => 0.0, SpaceObjectKind::Asteroid => 1.0 }
        ]
    ).collect();
    let mut padded = closest_states;
    while padded.len() < NET_NUM_OBJECTS {
        padded.push([0.0; NET_INPUT_DIM]);
    }
    padded.into_iter()
        .flat_map(|arr: [f32; NET_INPUT_DIM]| arr.into_iter())
        .collect()
}

/// Run `steps` REINFORCE gradient updates, each on a randomly sampled mini-batch.
/// Loss = -mean(log π(a|s) · G) summed across the three independent action heads.
pub fn train_network_steps(rl: &mut RLResource, steps: usize) {
    if rl.data_buffer.len() < BATCH_SIZE { return; }
    let n_data = rl.data_buffer.len();
    let mut rng = rand::thread_rng();

    for _ in 0..steps {
        let (states_tensor, returns_tensor, ti, ui, li) = {
            let batch: Vec<&StateActionReward> = (0..BATCH_SIZE)
                .map(|_| &rl.data_buffer[rng.gen_range(0..n_data)])
                .collect();

            let state_data: Vec<f32> = batch.iter().flat_map(|s| {
                state_to_flat_vector(&s.state)
            }).collect();

            let return_data: Vec<f32> = batch.iter().map(|s| s.reward).collect();
            let turn_idxs: Vec<i64>   = batch.iter().map(|s| match s.action.turn   { TurnAction::Left  => 0, TurnAction::Right => 1, TurnAction::None => 2 }).collect();
            let thrust_idxs: Vec<i64> = batch.iter().map(|s| match s.action.thrust { ThrustAction::On  => 0, ThrustAction::Off => 1 }).collect();
            let laser_idxs: Vec<i64>  = batch.iter().map(|s| match s.action.laser  { LaserAction::Fire => 0, LaserAction::None => 1 }).collect();

            let states  = Tensor::<TrainBackend, 3>::from_data(TensorData::new(state_data,  [BATCH_SIZE, NET_NUM_OBJECTS, NET_INPUT_DIM]), &rl.device);
            let returns = Tensor::<TrainBackend, 2>::from_data(TensorData::new(return_data, [BATCH_SIZE, 1]), &rl.device);
            let ti = Tensor::<TrainBackend, 2, Int>::from_data(TensorData::new(turn_idxs,   [BATCH_SIZE, 1]), &rl.device);
            let ui = Tensor::<TrainBackend, 2, Int>::from_data(TensorData::new(thrust_idxs, [BATCH_SIZE, 1]), &rl.device);
            let li = Tensor::<TrainBackend, 2, Int>::from_data(TensorData::new(laser_idxs,  [BATCH_SIZE, 1]), &rl.device);
            (states, returns, ti, ui, li)
        }; // batch (data_buffer borrow) dropped here

        // Forward pass + REINFORCE loss (lock policy_net for the duration).
        let grads = {
            let net_guard = rl.policy_net.lock().unwrap();
            let net = net_guard.as_ref().unwrap();
            let logits = net.forward(states_tensor);                           // [N, 7]

            let turn_lps   = log_softmax(logits.clone().narrow(1, 0, 3), 1);  // [N, 3]
            let thrust_lps = log_softmax(logits.clone().narrow(1, 3, 2), 1);  // [N, 2]
            let laser_lps  = log_softmax(logits.narrow(1, 5, 2), 1);          // [N, 2]

            let log_prob = turn_lps.clone().gather(1, ti)
                + thrust_lps.clone().gather(1, ui)
                + laser_lps.clone().gather(1, li);                            // [N, 1]
            let product: Tensor<TrainBackend, 2> = log_prob * returns_tensor;
            let entropy = (turn_lps.clone().mul(turn_lps.exp())).sum_dim(1)
                + thrust_lps.clone().mul(thrust_lps.exp()).sum_dim(1)
                + laser_lps.clone().mul(laser_lps.exp()).sum_dim(1);          // [N]
            let loss = product.mean().neg() + ENTROPY_COEFF * entropy.clone().mean().neg();

            let loss_val = loss.clone().into_scalar().to_f64();
            let entropy_val = entropy.mean().into_scalar().to_f64();
            rl.writer.add_scalar("train/loss", loss_val as f32, rl.step);
            rl.writer.add_scalar("train/entropy", entropy_val as f32, rl.step);

            let raw = loss.backward();
            GradientsParams::from_grads(raw, net)
        }; // net_guard (lock) released here

        // Optimizer step: take model by value, update, store back.
        let net = rl.policy_net.lock().unwrap().take().unwrap();
        let net = rl.optimizer.lock().unwrap().step(LEARNING_RATE, net, grads);
        *rl.policy_net.lock().unwrap() = Some(net);
        rl.step += 1;
    }
}

// --- Bevy Systems ---

pub fn train_policy_frame(mut rl: ResMut<RLResource>) {
    train_network_steps(&mut *rl, FRAME_SGD_STEPS);
}

pub fn record_trajectories(
    rl: Res<RLResource>,
    mut param_set: ParamSet<(
        Query<(Entity, &Transform, &Velocity, &mut Trajectory), With<EnemyShip>>,
        Query<(Entity, &Transform, &Velocity), With<EnemyShip>>,
    )>,
    player_query: Query<(&Transform, &Velocity), With<PlayerShip>>,
    asteroid_query: Query<(&Transform, &Velocity), With<Asteroid>>,
) {
    let mut rng = rand::thread_rng();
    let inference_net = {
        let guard = rl.policy_net.lock().unwrap();
        guard.as_ref().unwrap().valid()
    };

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

    for (entity, tf, vel_comp, mut traj) in param_set.p0().iter_mut() {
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

        let state = ShipState { vel: ship_vel.length(), objects };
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
