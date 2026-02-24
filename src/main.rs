use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};
use burn::{prelude::*, nn::{Linear, LinearConfig, Relu}, backend::{NdArray, Autodiff}};
use burn::module::AutodiffModule;
use burn::module::Initializer;
use burn::optim::{Adam, AdamConfig, GradientsParams, Optimizer};
use burn::optim::adaptor::OptimizerAdaptor;
use burn::tensor::{TensorData, activation::log_softmax};
use std::{collections::VecDeque};
use std::sync::Mutex;
use tensorboard_rs::summary_writer::SummaryWriter;
use std::fs;

const WINDOW_WIDTH: f32 = 1200.0;
const WINDOW_HEIGHT: f32 = 800.0;
const SHIP_ROTATION_SPEED: f32 = 3.0;
const SHIP_THRUST: f32 = 200.0;
const SHIP_DRAG: f32 = 0.98;
const SHIP_MAX_SPEED: f32 = 400.0;
const LASER_SPEED: f32 = 500.0;
const LASER_LIFETIME: f32 = 1.2;
const LASER_COOLDOWN: f32 = 0.25;
const RESPAWN_DELAY: f32 = 2.0;
const NUM_LIVES: u32 = 30;

// Asteroid sizes
const ASTEROID_LARGE_RADIUS: f32 = 45.0;
const ASTEROID_MEDIUM_RADIUS: f32 = 22.0;
const ASTEROID_SMALL_RADIUS: f32 = 10.0;
const ASTEROID_LARGE_SPEED: f32 = 0.0; //60.0;
const ASTEROID_MEDIUM_SPEED: f32 = 5.0; //110.0;
const ASTEROID_SMALL_SPEED: f32 = 10.0; //170.0;
const ASTEROID_LARGE_POINTS: u32 = 100;
const ASTEROID_MEDIUM_POINTS: u32 = 25;
const ASTEROID_SMALL_POINTS: u32 = 5;
const INITIAL_ASTEROIDS: u32 = 4;
const INITIAL_ENEMY_SHIPS: u32 = 4;
const ENEMY_SHIP_POINTS: u32 = 200;
const ENEMY_SHIP_SPEED: f32 = 120.0;
const ENEMY_SHIP_RADIUS: f32 = 15.0;
const ENEMY_FIRE_COOLDOWN_MIN: f32 = 1.5;
const ENEMY_FIRE_COOLDOWN_MAX: f32 = 3.0;

// Policy network architecture dimensions
const NET_NUM_OBJECTS: usize = 1; // Number of nearby objects (asteroids + enemy ships) to consider in policy input; expand later
const NET_INPUT_DIM: usize = 7;   // Each object represented by (vel, pos.x, pos.y, vel.x, vel.y, kind_onehot[2]); for simplicity we encode ship speed as an additional feature on each object, even though it's redundant, to give the network easier access to that important info.
const NET_HIDDEN_DIM: usize = 32;
const POLICY_OUTPUT_DIM: usize = 7;  // 3 (turn) + 2 (thrust) + 2 (laser)

// RL constants:
const ENTROPY_COEFF: f32 = 0.01; // Coefficient for entropy regularization in the loss function to encourage exploration
const DISCOUNT_FACTOR: f32 = 0.5;
const DEALTH_PENALTY: i32 = -25;
const MAX_TRAJECTORY_LENGTH: usize = 1000; // Safety cap to prevent infinite trajectories
const FRAME_SGD_STEPS: usize = 16;
const DEATH_SGD_STEPS: usize = 128;
const LEARNING_RATE: f64 = 1e-3;
const BATCH_SIZE: usize = 512;
const RUN_DIR: &str = "asteroids_rl_logs";

fn next_run_dir(base: &str) -> String {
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

fn main() {
    let device: <AiBackend as Backend>::Device = Default::default();
    let policy_net = PolicyNet::<TrainBackend>::new(&device);
    let optimizer: PolicyOptim = AdamConfig::new().init();

    fs::create_dir_all(RUN_DIR).ok();
    let log_dir = next_run_dir(RUN_DIR);
    let mut rl_resource = RLResource {
        policy_net: Mutex::new(Some(policy_net)),
        optimizer: Mutex::new(optimizer),
        device,
        data_buffer: VecDeque::with_capacity(MAX_TRAJECTORY_LENGTH),
        writer: SummaryWriter::new(&log_dir),
        step: 0,
    };

    // load the data buffer with existing trajectories from disk, if any, so we have some data to train on from the start
    if let Ok(raw) = std::fs::read_to_string("trajectory_data.yaml") {
        let traj_list: Vec<StateActionReward> = serde_yaml::from_str(&raw).expect("trajectory deserialization failed");
        rl_resource.data_buffer.extend(traj_list);
    }
    // Ensure we don't exceed our cap on trajectory length
    if rl_resource.data_buffer.len() > MAX_TRAJECTORY_LENGTH {
        // Remove excess elements from the front
        let drain_len = rl_resource.data_buffer.len() - MAX_TRAJECTORY_LENGTH;
        rl_resource.data_buffer.drain(..drain_len);
    }

    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Asteroids".into(),
                resolution: (WINDOW_WIDTH, WINDOW_HEIGHT).into(),
                resizable: false,
                ..default()
            }),
            ..default()
        }))
        .init_state::<GameState>()
        .insert_resource(Score(0))
        .insert_resource(Lives(NUM_LIVES))
        .insert_resource(WaveCount(0))
        .insert_resource(RespawnTimer(Timer::from_seconds(RESPAWN_DELAY, TimerMode::Once)))
        .insert_resource(LaserCooldown(Timer::from_seconds(LASER_COOLDOWN, TimerMode::Once)))
        .insert_resource(rl_resource)
        .add_systems(Startup, setup)
        .add_systems(OnEnter(GameState::Playing), spawn_wave)
        .add_systems(OnEnter(GameState::Dead), on_player_death)
        .add_systems(OnEnter(GameState::GameOver), on_game_over)
        .add_systems(
            Update,
            (
                materialize_ships,
                ship_rotation,
                ship_thrust,
                ship_wrap,
                laser_fire,
                laser_move,
                laser_lifetime,
                asteroid_move,
                asteroid_wrap,
                enemy_ai_control,
                enemy_ship_move,
                enemy_ship_fire,
                enemy_laser_move,
                enemy_laser_lifetime,
                spawn_enemies,
            )
                .run_if(in_state(GameState::Playing).or(in_state(GameState::Dead))),
        )
        .add_systems(
            Update,
            (
                laser_asteroid_collision,
                laser_enemy_ship_collision,
                ship_asteroid_collision,
                ship_enemy_ship_collision,
                enemy_ship_asteroid_collision,
                enemy_laser_asteroid_collision,
                enemy_laser_player_ship_collision,
                respawn_player,
                update_score_ui,
                update_lives_ui,
                check_wave_clear,
            )
                .after(laser_lifetime)
                .after(enemy_laser_lifetime)
                .run_if(in_state(GameState::Playing).or(in_state(GameState::Dead))),
        )
        .add_systems(
            Update,
            game_over_input.run_if(in_state(GameState::GameOver)),
        )
        .add_systems(
            Update,
            record_trajectories
                .after(enemy_laser_asteroid_collision)
                .after(enemy_laser_player_ship_collision)
                .run_if(in_state(GameState::Playing).or(in_state(GameState::Dead))),
        )
        .add_systems(
            Update,
            train_policy_frame
                .after(record_trajectories)
                .run_if(in_state(GameState::Playing).or(in_state(GameState::Dead))),
        )
        .run();
}

// --- States ---

#[derive(States, Debug, Clone, PartialEq, Eq, Hash, Default)]
enum GameState {
    #[default]
    Playing,
    Dead,
    GameOver,
}

// --- Resources ---

#[derive(Resource)]
struct Score(u32);

#[derive(Resource)]
struct Lives(u32);

#[derive(Resource)]
struct WaveCount(u32);

#[derive(Resource)]
struct RespawnTimer(Timer);

#[derive(Resource)]
struct LaserCooldown(Timer);

// --- Components ---

#[derive(Component)]
struct Ship;

#[derive(Component)]
struct EnemyShip;

#[derive(Component)]
struct EnemyAI;

#[derive(Component)]
struct EnemyScore(u32);

#[derive(Component)]
struct EnemyFireCooldown(Timer);

#[derive(Component)]
struct EnemyLaser {
    lifetime: f32,
    owner: Entity,
    /// Index into `owner`'s Trajectory at which the laser was fired.
    /// Rewards from this laser's hits are assigned retroactively to this step.
    fired_at_step: usize,
}

#[derive(Component)]
struct Velocity(Vec2);

#[derive(Component)]
struct Laser {
    lifetime: f32,
}

#[derive(Component, Clone, Copy, PartialEq)]
enum AsteroidSize {
    Large,
    Medium,
    Small,
}

#[derive(Component)]
struct Asteroid {
    size: AsteroidSize,
    radius: f32,
}

#[derive(Component)]
struct ScoreText;

#[derive(Component)]
struct LivesText;

#[derive(Component)]
struct GameOverText;

// --- Trajectory Types ---

#[allow(dead_code)]
#[derive(Clone, Copy, Serialize, Deserialize)]
enum SpaceObjectKind {
    Ship,
    Asteroid,
}

#[allow(dead_code)]
#[derive(Clone, Serialize, Deserialize)]
struct ShipState {
 vel: f32, // The absolute velocity
 objects: Vec<SpaceObject>
}

#[allow(dead_code)]
#[derive(Clone, Copy, Serialize, Deserialize)]
struct SpaceObject {
  pos: Vec2,
  vel: Vec2,
  kind: SpaceObjectKind
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum TurnAction { Left, Right, None }

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum ThrustAction { On, Off }

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum LaserAction { Fire, None }

#[allow(dead_code)]
#[derive(Clone, Serialize, Deserialize)]
struct Action {
    turn: TurnAction,
    thrust: ThrustAction,
    laser: LaserAction,
}

#[derive(Component, Serialize, Deserialize)]
struct Trajectory {
    states: Vec<ShipState>,
    actions: Vec<Action>,
    /// Per-step rewards.  Initialised to 0; retroactively incremented when a
    /// laser fired at that step later destroys something.
    rewards: Vec<i32>,
}

#[allow(dead_code)]
#[derive(Serialize, Deserialize)]
struct StateActionReward {
    state: ShipState,
    action: Action,
    reward: f32,
}

impl Trajectory {
    fn new() -> Self {
        Self {
            states: Vec::new(),
            actions: Vec::new(),
            rewards: Vec::new(),
        }
    }
}

// --- Policy Network ---

/// The NdArray CPU backend used for all policy inference.
type AiBackend = NdArray;
/// Autodiff wrapper around AiBackend; used during training.
type TrainBackend = Autodiff<AiBackend>;
/// Concrete optimizer type for the policy network.
type PolicyOptim = OptimizerAdaptor<Adam, PolicyNet<TrainBackend>, TrainBackend>;

/// Dummy two-layer policy network.  All AI ships share one instance.
/// Input  : ship speed (1 scalar); output: 7 logits (3 turn + 2 thrust + 2 laser).
#[derive(Module, Debug)]
struct PolicyNet<B: Backend> {
    efc1: Linear<B>,
    activation1: Relu,
    efc2: Linear<B>,
    activation2: Relu,
    dfc1: Linear<B>,
    activation3: Relu,
    dfc2: Linear<B>,
}

impl<B: Backend> PolicyNet<B> {
    fn new(device: &B::Device) -> Self {
        Self {
            efc1: LinearConfig::new(NET_INPUT_DIM, NET_HIDDEN_DIM).init(device),
            activation1: Relu::new(),
            efc2: LinearConfig::new(NET_HIDDEN_DIM, NET_HIDDEN_DIM).init(device),
            activation2: Relu::new(),
            dfc1: LinearConfig::new(NET_HIDDEN_DIM, NET_HIDDEN_DIM).init(device),
            activation3: Relu::new(),
            dfc2: LinearConfig::new(NET_HIDDEN_DIM, POLICY_OUTPUT_DIM).with_initializer(Initializer::Zeros).init(device),
        }
    }

    fn forward(&self, xs: Tensor<B, 3>) -> Tensor<B, 2> {
        let xs: Tensor<B, 3> = self.efc1.forward(xs);
        let xs = self.activation1.forward(xs);
        let xs = self.efc2.forward(xs);
        let xs = self.activation2.forward(xs);
        // Take the maximum over xs to get a single [B, H] tensor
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
struct RLResource {
    policy_net: Mutex<Option<PolicyNet<TrainBackend>>>,
    optimizer: Mutex<PolicyOptim>,
    device: <AiBackend as Backend>::Device,
    data_buffer: VecDeque<StateActionReward>,
    writer: SummaryWriter,
    step: usize,
}

/// Sample an index from a slice of raw logits using the softmax distribution.
fn softmax_sample(logits: &[f32], rng: &mut impl Rng) -> usize {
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

/// Validate list-length invariants, write to disk, and (in the future) run a
/// training step.  `_policy` is unused now but will be needed for training.
fn validate_trajectory(traj: &Trajectory, rl_resource: &mut RLResource) {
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
    // Check that rewards only occur at steps where a laser was fired.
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
    
    // Reshape these to form a list of StateActionReward for potential future use in training.
    let mut sar_list: Vec<StateActionReward> = Vec::new();
    // Iterate through states, actions, rewards together in reverse order to calculate discounted returns.
    let mut discounted_return: f32 = DEALTH_PENALTY as f32;
    for ((state, action), reward) in traj.states.iter().zip(traj.actions.iter()).zip(traj.rewards.iter()).rev() {
        let (state, action, reward) = (state.clone(), action.clone(), *reward);
        // look through the objects in this state to see if any are in front of the ship 
        // (within a 90 degree cone centered on the ship's velocity vector); if so, 
        // add a small positive reward to incentivize the network to shoot at them
        let mut orientation_reward = 0.0;
        // for obj in &smallest_by_key(&state.objects, 1, |o| {
        //     let dx = o.pos.x;
        //     let dy = o.pos.y;
        //     ordered_float::OrderedFloat(dx * dx + dy * dy)
        // }) {
        //     let obj_distance = obj.pos.length();
        //     let dot_product = obj.pos.x/obj_distance;
        //     orientation_reward += 100.*(dot_product + 1.0) / (2.0 * obj_distance); // Scale from [-1, 1] to [0, 1]
        // }
        discounted_return = reward as f32 + DISCOUNT_FACTOR * discounted_return;
        sar_list.push(StateActionReward { state, action, reward: orientation_reward+discounted_return });
    }

    // Append the SAR list to the RL resource's data buffer.
    rl_resource.data_buffer.extend(sar_list);
    // Ensure we don't exceed our cap on trajectory length
    if rl_resource.data_buffer.len() > MAX_TRAJECTORY_LENGTH {
        // Remove excess elements from the front
        let drain_len = rl_resource.data_buffer.len() - MAX_TRAJECTORY_LENGTH;
        rl_resource.data_buffer.drain(..drain_len);
    }

    // Save the final deque of StateActionReward to disk as a YAML file for future training use.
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

fn state_to_flat_vector(state: &ShipState) -> Vec<f32> {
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
    // Pad with zeros if fewer than NET_NUM_OBJECTS in state
    let mut padded = closest_states;
    while padded.len() < NET_NUM_OBJECTS {
        padded.push([0.0; NET_INPUT_DIM]);
    }
    return padded.into_iter()
        .flat_map(|arr: [f32; NET_INPUT_DIM]| arr.into_iter())
        .collect();
}

/// Run `steps` REINFORCE gradient updates, each on a randomly sampled mini-batch.
/// Loss = -mean(log π(a|s) · G) summed across the three independent action heads.
fn train_network_steps(rl: &mut RLResource, steps: usize) {
    if rl.data_buffer.len() < BATCH_SIZE { return; }
    let n_data = rl.data_buffer.len();
    let mut rng = rand::thread_rng();

    for _ in 0..steps {
        // Copy batch data into owned Vecs so the data_buffer borrow ends before
        // we touch policy_net.
        let (states_tensor, returns_tensor, ti, ui, li) = {
            let batch: Vec<&StateActionReward> = (0..BATCH_SIZE)
                .map(|_| &rl.data_buffer[rng.gen_range(0..n_data)])
                .collect();


            // Flatten state_data to a single Vec<f32> and create tensors for states, returns, and action indices.
            let state_data: Vec<f32>  = batch.iter().flat_map(|s| {
                state_to_flat_vector(&s.state)
            }).collect();


            let return_data: Vec<f32> = batch.iter().map(|s| s.reward).collect();
            let turn_idxs: Vec<i64>   = batch.iter().map(|s| match s.action.turn   { TurnAction::Left  => 0, TurnAction::Right => 1, TurnAction::None => 2 }).collect();
            let thrust_idxs: Vec<i64> = batch.iter().map(|s| match s.action.thrust { ThrustAction::On  => 0, ThrustAction::Off => 1 }).collect();
            let laser_idxs: Vec<i64>  = batch.iter().map(|s| match s.action.laser  { LaserAction::Fire => 0, LaserAction::None => 1 }).collect();
            // For initial testing, use reward = ±10 for laser actions to see if the network can learn something at all.  Later, replace with actual discounted returns.
            // let return_data: Vec<f32> = batch.iter().map(|s| match s.action.laser  { LaserAction::Fire => -10., LaserAction::None => 10. }).collect();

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

            // Sum log-probs of chosen actions across all three heads, then scale by return.
            let log_prob = turn_lps.clone().gather(1, ti)
                + thrust_lps.clone().gather(1, ui)
                + laser_lps.clone().gather(1, li);                                     // [N, 1]
            let product: Tensor<TrainBackend, 2> = log_prob * returns_tensor;
            let entropy = (-(turn_lps.clone().mul(turn_lps.exp())).sum_dim(1)
                - thrust_lps.clone().mul(thrust_lps.exp()).sum_dim(1)
                - laser_lps.clone().mul(laser_lps.exp()).sum_dim(1)).mean();                // [N]
            let pure_loss = product.mean().neg();
            let loss = pure_loss.clone() + ENTROPY_COEFF * entropy.clone().neg(); // Maximize entropy to encourage exploration

            let loss_val = pure_loss.into_scalar().to_f64();
            let entropy_val = entropy.into_scalar().to_f64();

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

// --- Setup ---

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
) {
    commands.spawn(Camera2d::default());
    spawn_ship_with_mesh(&mut commands, &mut meshes, &mut materials);
    spawn_hud(&mut commands);
}

fn spawn_ship(commands: &mut Commands) {
    // Placeholder: real spawn needs mesh assets, so this is called from systems
    // that have access to them. For respawn, we use a marker and handle it.
    commands.spawn((
        Ship,
        Velocity(Vec2::ZERO),
        NeedsShipMesh,
        Transform::from_translation(Vec3::ZERO),
        Visibility::default(),
    ));
}

fn spawn_ship_with_mesh(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<ColorMaterial>>,
) {
    let ship_mesh = build_ship_mesh();
    commands.spawn((
        Ship,
        Velocity(Vec2::ZERO),
        Mesh2d(meshes.add(ship_mesh)),
        MeshMaterial2d(materials.add(ColorMaterial::from(Color::WHITE))),
        Transform::from_translation(Vec3::ZERO),
    ));
}

fn build_ship_mesh() -> Mesh {
    use bevy::render::mesh::{Indices, PrimitiveTopology};
    use bevy::render::render_asset::RenderAssetUsages;
    // Nose up, two wings back
    let verts: Vec<[f32; 3]> = vec![
        [0.0, 18.0, 0.0],   // tip
        [-12.0, -12.0, 0.0], // left wing
        [0.0, -6.0, 0.0],   // tail indent
        [12.0, -12.0, 0.0], // right wing
    ];
    let indices = vec![0u32, 1, 2,  0, 2, 3];
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD);
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, verts);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

#[derive(Component)]
struct NeedsShipMesh;

fn materialize_ships(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    query: Query<Entity, With<NeedsShipMesh>>,
) {
    for entity in &query {
        let ship_mesh = build_ship_mesh();
        commands.entity(entity)
            .remove::<NeedsShipMesh>()
            .insert(Mesh2d(meshes.add(ship_mesh)))
            .insert(MeshMaterial2d(materials.add(ColorMaterial::from(Color::WHITE))));
    }
}

fn spawn_hud(commands: &mut Commands) {
    commands.spawn((
        Text::new("Score: 0"),
        TextFont {
            font_size: 24.0,
            ..default()
        },
        TextColor(Color::WHITE),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(10.0),
            left: Val::Px(10.0),
            ..default()
        },
        ScoreText,
    ));

    commands.spawn((
        Text::new("Lives: 5"),
        TextFont {
            font_size: 24.0,
            ..default()
        },
        TextColor(Color::WHITE),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(10.0),
            right: Val::Px(10.0),
            ..default()
        },
        LivesText,
    ));
}

// --- Wave Spawning ---

fn spawn_wave(
    mut commands: Commands,
    wave: Res<WaveCount>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    existing_enemies: Query<Entity, With<EnemyShip>>,
) {
    // Clear any enemy ships remaining from the previous wave
    // for e in &existing_enemies {
    //     commands.entity(e).despawn();
    // }
    let count = INITIAL_ASTEROIDS + wave.0;
    for _ in 0..count {
        spawn_asteroid(
            &mut commands,
            &mut meshes,
            &mut materials,
            AsteroidSize::Large,
            random_edge_position(),
            random_velocity(ASTEROID_LARGE_SPEED),
        );
    }
    for _ in 0..(INITIAL_ENEMY_SHIPS - existing_enemies.iter().count() as u32) {
        spawn_enemy_ship(
            &mut commands,
            &mut meshes,
            &mut materials,
            random_edge_position(),
            random_velocity(ENEMY_SHIP_SPEED),
        );
    }
}

fn spawn_enemies(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    existing_enemies: Query<Entity, With<EnemyShip>>,
) {
    for _ in 0..(INITIAL_ENEMY_SHIPS - existing_enemies.iter().count() as u32) {
        spawn_enemy_ship(
            &mut commands,
            &mut meshes,
            &mut materials,
            random_edge_position(),
            random_velocity(ENEMY_SHIP_SPEED),
        );
    }
}

fn spawn_enemy_ship(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<ColorMaterial>>,
    pos: Vec2,
    vel: Vec2,
) {
    let ship_mesh = build_ship_mesh();
    // Rotate ship to face its direction of travel (mesh forward = +Y)
    let angle = f32::atan2(-vel.x, vel.y);
    // Randomize each ship's fire cooldown to stagger when they shoot
    let mut rng = rand::thread_rng();
    let cooldown_secs = rng.gen_range(ENEMY_FIRE_COOLDOWN_MIN..ENEMY_FIRE_COOLDOWN_MAX);
    commands.spawn((
        EnemyShip,
        EnemyAI,
        EnemyScore(0),
        EnemyFireCooldown(Timer::from_seconds(cooldown_secs, TimerMode::Repeating)),
        Trajectory::new(),
        Velocity(vel),
        Mesh2d(meshes.add(ship_mesh)),
        MeshMaterial2d(materials.add(ColorMaterial::from(Color::srgb(1.0, 0.3, 0.3)))),
        Transform::from_translation(pos.extend(0.0))
            .with_rotation(Quat::from_rotation_z(angle)),
    ));
}

fn random_edge_position() -> Vec2 {
    let mut rng = rand::thread_rng();
    let side = rng.gen_range(0..4);
    let hw = WINDOW_WIDTH / 2.0;
    let hh = WINDOW_HEIGHT / 2.0;
    match side {
        0 => Vec2::new(rng.gen_range(-hw..hw), hh),
        1 => Vec2::new(rng.gen_range(-hw..hw), -hh),
        2 => Vec2::new(-hw, rng.gen_range(-hh..hh)),
        _ => Vec2::new(hw, rng.gen_range(-hh..hh)),
    }
}

fn random_velocity(speed: f32) -> Vec2 {
    let mut rng = rand::thread_rng();
    let angle = rng.gen_range(0.0_f32..std::f32::consts::TAU);
    Vec2::new(angle.cos(), angle.sin()) * speed
}

fn spawn_asteroid(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<ColorMaterial>>,
    size: AsteroidSize,
    pos: Vec2,
    vel: Vec2,
) {
    let radius = match size {
        AsteroidSize::Large => ASTEROID_LARGE_RADIUS,
        AsteroidSize::Medium => ASTEROID_MEDIUM_RADIUS,
        AsteroidSize::Small => ASTEROID_SMALL_RADIUS,
    };

    let mut rng = rand::thread_rng();
    let segments = match size {
        AsteroidSize::Large => 10,
        AsteroidSize::Medium => 8,
        AsteroidSize::Small => 6,
    };

    // Build jagged polygon
    let mut verts: Vec<Vec2> = Vec::new();
    for i in 0..segments {
        let angle = (i as f32 / segments as f32) * std::f32::consts::TAU;
        let r = radius * rng.gen_range(0.75..1.25);
        verts.push(Vec2::new(angle.cos() * r, angle.sin() * r));
    }

    let mesh = polygon_mesh(&verts);

    commands.spawn((
        Asteroid { size, radius },
        Velocity(vel),
        Mesh2d(meshes.add(mesh)),
        MeshMaterial2d(materials.add(ColorMaterial::from(Color::WHITE))),
        Transform::from_translation(pos.extend(0.0)),
    ));
}

fn polygon_mesh(verts: &[Vec2]) -> Mesh {
    use bevy::render::mesh::{Indices, PrimitiveTopology};
    use bevy::render::render_asset::RenderAssetUsages;

    let positions: Vec<[f32; 3]> = verts.iter().map(|v| [v.x, v.y, 0.0]).collect();
    let n = verts.len();
    // Fan triangulation
    let mut indices: Vec<u32> = Vec::new();
    for i in 1..(n as u32 - 1) {
        indices.push(0);
        indices.push(i);
        indices.push(i + 1);
    }

    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD);
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

// --- Ship Systems ---

fn ship_rotation(
    keyboard: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut query: Query<&mut Transform, With<Ship>>,
) {
    let Ok(mut transform) = query.get_single_mut() else { return };
    let dt = time.delta_secs();
    if keyboard.pressed(KeyCode::ArrowLeft) {
        transform.rotate_z(SHIP_ROTATION_SPEED * dt);
    }
    if keyboard.pressed(KeyCode::ArrowRight) {
        transform.rotate_z(-SHIP_ROTATION_SPEED * dt);
    }
}

fn ship_thrust(
    keyboard: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut query: Query<(&Transform, &mut Velocity), With<Ship>>,
) {
    let Ok((transform, mut vel)) = query.get_single_mut() else { return };
    let dt = time.delta_secs();
    if keyboard.pressed(KeyCode::ArrowUp) {
        let forward = transform.rotation * Vec3::Y;
        vel.0 += forward.truncate() * SHIP_THRUST * dt;
    }
    vel.0 *= SHIP_DRAG.powf(dt * 60.0);
    if vel.0.length() > SHIP_MAX_SPEED {
        vel.0 = vel.0.normalize() * SHIP_MAX_SPEED;
    }
    // Apply velocity
    // (movement applied in wrap system to keep it unified)
}

fn ship_wrap(
    time: Res<Time>,
    mut query: Query<(&mut Transform, &Velocity), With<Ship>>,
) {
    let Ok((mut transform, vel)) = query.get_single_mut() else { return };
    let dt = time.delta_secs();
    transform.translation.x += vel.0.x * dt;
    transform.translation.y += vel.0.y * dt;
    wrap_position(&mut transform.translation);
}

fn wrap_position(pos: &mut Vec3) {
    let hw = WINDOW_WIDTH / 2.0;
    let hh = WINDOW_HEIGHT / 2.0;
    if pos.x > hw { pos.x -= WINDOW_WIDTH; }
    if pos.x < -hw { pos.x += WINDOW_WIDTH; }
    if pos.y > hh { pos.y -= WINDOW_HEIGHT; }
    if pos.y < -hh { pos.y += WINDOW_HEIGHT; }
}

// --- Laser Systems ---

fn laser_fire(
    mut commands: Commands,
    keyboard: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut cooldown: ResMut<LaserCooldown>,
    ship_query: Query<&Transform, With<Ship>>,
    state: Res<State<GameState>>,
) {
    cooldown.0.tick(time.delta());
    if *state.get() != GameState::Playing { return; }
    let Ok(ship_transform) = ship_query.get_single() else { return };
    if keyboard.pressed(KeyCode::Space) && cooldown.0.finished() {
        cooldown.0.reset();
        let forward = ship_transform.rotation * Vec3::Y;
        let tip = ship_transform.translation + forward * 20.0;
        let vel = forward.truncate() * LASER_SPEED;
        commands.spawn((
            Laser { lifetime: LASER_LIFETIME },
            Velocity(vel),
            Transform::from_translation(tip).with_rotation(ship_transform.rotation),
            Sprite {
                color: Color::srgb(1.0, 0.8, 0.2),
                custom_size: Some(Vec2::new(3.0, 12.0)),
                ..default()
            },
        ));
    }
}

fn laser_move(time: Res<Time>, mut query: Query<(&mut Transform, &Velocity), With<Laser>>) {
    let dt = time.delta_secs();
    for (mut transform, vel) in &mut query {
        transform.translation.x += vel.0.x * dt;
        transform.translation.y += vel.0.y * dt;
        wrap_position(&mut transform.translation);
    }
}

fn laser_lifetime(
    mut commands: Commands,
    time: Res<Time>,
    mut query: Query<(Entity, &mut Laser)>,
) {
    let dt = time.delta_secs();
    for (entity, mut laser) in &mut query {
        laser.lifetime -= dt;
        if laser.lifetime <= 0.0 {
            commands.entity(entity).despawn();
        }
    }
}

// --- Asteroid Systems ---

fn asteroid_move(time: Res<Time>, mut query: Query<(&mut Transform, &Velocity), With<Asteroid>>) {
    let dt = time.delta_secs();
    for (mut transform, vel) in &mut query {
        transform.translation.x += vel.0.x * dt;
        transform.translation.y += vel.0.y * dt;
    }
}

fn asteroid_wrap(mut query: Query<&mut Transform, With<Asteroid>>) {
    for mut transform in &mut query {
        wrap_position(&mut transform.translation);
    }
}

// --- Enemy Ship Systems ---

fn enemy_ai_control(
    time: Res<Time>,
    state: Res<State<GameState>>,
    mut query: Query<(Entity, &mut Transform, &mut Velocity, &Trajectory), With<EnemyAI>>
) {
    if *state.get() != GameState::Playing { return; }
    for (_enemy_entity, mut transform, mut vel, trajectory) in &mut query {
        let current_action: Option<&Action> = trajectory.actions.last();
        let dt = time.delta_secs();

        match current_action {
            None => {},
            Some(a) => {
                match a.turn {
                    TurnAction::Left => transform.rotate_z(SHIP_ROTATION_SPEED * dt),
                    TurnAction::Right => transform.rotate_z(-SHIP_ROTATION_SPEED * dt),
                    _ => { /* No rotation */ },
                }
                match a.thrust {
                    ThrustAction::On => {
                        let forward = transform.rotation * Vec3::Y;
                        vel.0 += forward.truncate() * SHIP_THRUST * dt;
                    },
                    _ => { /* No thrust */ },
                }
                vel.0 *= SHIP_DRAG.powf(dt * 60.0);
                if vel.0.length() > SHIP_MAX_SPEED {
                    vel.0 = vel.0.normalize() * SHIP_MAX_SPEED;
                }
            }
        }
    }
    // Dummy AI: does nothing — enemy ships just drift with their initial velocity
}

fn enemy_ship_move(
    time: Res<Time>,
    mut query: Query<(&mut Transform, &Velocity), With<EnemyShip>>,
) {
    let dt = time.delta_secs();
    for (mut transform, vel) in &mut query {
        transform.translation.x += vel.0.x * dt;
        transform.translation.y += vel.0.y * dt;
        wrap_position(&mut transform.translation);
    }
}

fn enemy_ship_fire(
    mut commands: Commands,
    time: Res<Time>,
    state: Res<State<GameState>>,
    mut query: Query<(Entity, &Transform, &mut EnemyFireCooldown, &Trajectory), With<EnemyShip>>,
) {
    if *state.get() != GameState::Playing { return; }
    for (enemy_entity, transform, mut cooldown, trajectory) in &mut query {
        cooldown.0.tick(time.delta());
        let current_action: Option<&Action> = trajectory.actions.last();
        let should_fire = current_action.map_or(false, |a| match a.laser {
            LaserAction::Fire => true,
            _ => false,
        });
        if cooldown.0.just_finished() & should_fire {
            let forward = transform.rotation * Vec3::Y;
            let tip = transform.translation + forward * 20.0;
            let vel = forward.truncate() * LASER_SPEED;
            // actions.last() is Some here (we checked above), so len() >= 1.
            let fired_at_step = trajectory.actions.len() - 1;
            commands.spawn((
                EnemyLaser { lifetime: LASER_LIFETIME, owner: enemy_entity, fired_at_step },
                Velocity(vel),
                Transform::from_translation(tip).with_rotation(transform.rotation),
                Sprite {
                    color: Color::srgb(0.3, 0.8, 1.0), // Cyan, distinct from player yellow
                    custom_size: Some(Vec2::new(3.0, 12.0)),
                    ..default()
                },
            ));
        }
    }
}

fn enemy_laser_move(time: Res<Time>, mut query: Query<(&mut Transform, &Velocity), With<EnemyLaser>>) {
    let dt = time.delta_secs();
    for (mut transform, vel) in &mut query {
        transform.translation.x += vel.0.x * dt;
        transform.translation.y += vel.0.y * dt;
        wrap_position(&mut transform.translation);
    }
}

fn enemy_laser_lifetime(
    mut commands: Commands,
    time: Res<Time>,
    mut query: Query<(Entity, &mut EnemyLaser)>,
) {
    let dt = time.delta_secs();
    for (entity, mut laser) in &mut query {
        laser.lifetime -= dt;
        if laser.lifetime <= 0.0 {
            commands.entity(entity).despawn();
        }
    }
}

fn enemy_laser_asteroid_collision(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    laser_query: Query<(Entity, &Transform, &EnemyLaser)>,
    asteroid_query: Query<(Entity, &Transform, &Asteroid)>,
    mut owner_query: Query<(&mut EnemyScore, &mut Trajectory), With<EnemyShip>>,
) {
    for (laser_entity, laser_tf, enemy_laser) in &laser_query {
        let lpos = laser_tf.translation.truncate();
        for (ast_entity, ast_tf, asteroid) in &asteroid_query {
            let apos = ast_tf.translation.truncate();
            if lpos.distance(apos) < asteroid.radius {
                commands.entity(laser_entity).despawn();
                let pos = ast_tf.translation.truncate();
                let vel_base = random_velocity(1.0);
                let points = match asteroid.size {
                    AsteroidSize::Large => {
                        commands.entity(ast_entity).despawn();
                        for i in 0..2 {
                            let angle = (i as f32) * std::f32::consts::PI;
                            let v = rotate_vec2(vel_base, angle) * ASTEROID_MEDIUM_SPEED;
                            spawn_asteroid(&mut commands, &mut meshes, &mut materials,
                                AsteroidSize::Medium, pos, v);
                        }
                        ASTEROID_LARGE_POINTS
                    }
                    AsteroidSize::Medium => {
                        commands.entity(ast_entity).despawn();
                        for i in 0..3 {
                            let angle = (i as f32 / 3.0) * std::f32::consts::TAU;
                            let v = rotate_vec2(vel_base, angle) * ASTEROID_SMALL_SPEED;
                            spawn_asteroid(&mut commands, &mut meshes, &mut materials,
                                AsteroidSize::Small, pos, v);
                        }
                        ASTEROID_MEDIUM_POINTS
                    }
                    AsteroidSize::Small => {
                        commands.entity(ast_entity).despawn();
                        ASTEROID_SMALL_POINTS
                    }
                };
                if let Ok((mut score, mut traj)) = owner_query.get_mut(enemy_laser.owner) {
                    score.0 += points;
                    // Retroactively credit the step when the laser was fired.
                    // If the owner was destroyed before this hit, get_mut returns Err
                    // and we correctly skip the attribution.
                    let step = enemy_laser.fired_at_step;
                    if step < traj.rewards.len() {
                        traj.rewards[step] += points as i32;
                    }
                }
                break;
            }
        }
    }
}

fn enemy_laser_player_ship_collision(
    mut commands: Commands,
    state: Res<State<GameState>>,
    mut next_state: ResMut<NextState<GameState>>,
    mut lives: ResMut<Lives>,
    mut respawn_timer: ResMut<RespawnTimer>,
    laser_query: Query<(Entity, &Transform, &EnemyLaser)>,
    ship_query: Query<(Entity, &Transform), (With<Ship>, Without<NeedsShipMesh>)>,
    mut owner_query: Query<(&mut EnemyScore, &mut Trajectory), With<EnemyShip>>,
) {
    if *state.get() != GameState::Playing { return; }
    let Ok((ship_entity, ship_tf)) = ship_query.get_single() else { return };
    let spos = ship_tf.translation.truncate();
    for (laser_entity, laser_tf, enemy_laser) in &laser_query {
        let lpos = laser_tf.translation.truncate();
        if lpos.distance(spos) < 10.0 {
            commands.entity(laser_entity).despawn();
            if let Ok((mut score, mut traj)) = owner_query.get_mut(enemy_laser.owner) {
                score.0 += ENEMY_SHIP_POINTS;
                let step = enemy_laser.fired_at_step;
                if step < traj.rewards.len() {
                    traj.rewards[step] += ENEMY_SHIP_POINTS as i32;
                }
            }
            commands.entity(ship_entity).despawn();
            if lives.0 > 0 {
                lives.0 -= 1;
                respawn_timer.0.reset();
                next_state.set(GameState::Dead);
            } else {
                next_state.set(GameState::GameOver);
            }
            return;
        }
    }
}

fn record_trajectories(
    rl: Res<RLResource>,
    // ParamSet resolves the conflict between reading all enemy ships (for the objects list)
    // and mutating each enemy ship's Trajectory in the same system.
    //   p0 – mutable Trajectory access (write-only target; all other fields are &)
    //   p1 – pure read of the same archetype for the world-snapshot
    mut param_set: ParamSet<(
        Query<(Entity, &Transform, &Velocity, &mut Trajectory), With<EnemyShip>>,
        Query<(Entity, &Transform, &Velocity), With<EnemyShip>>,
    )>,
    // Both of these are immutable reads; no game-world component is written here.
    player_query: Query<(&Transform, &Velocity), With<Ship>>,
    asteroid_query: Query<(&Transform, &Velocity), With<Asteroid>>,
) {
    let mut rng = rand::thread_rng();
    // Create a gradient-free inference copy of the network for this frame.
    let inference_net = {
        let guard = rl.policy_net.lock().unwrap();
        guard.as_ref().unwrap().valid()
    };

    // --- Immutable world snapshot (p1) ---
    // Collected into plain Vecs so there is no live borrow when we switch to p0.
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

    // --- Per-ship trajectory step (p0) ---
    for (entity, tf, vel_comp, mut traj) in param_set.p0().iter_mut() {
        let ship_pos = tf.translation.truncate();
        let ship_vel = vel_comp.0;

        let ship_dir = tf.rotation * Vec3::Y;

        // Build rotation R: maps ship_dir direction onto the +X axis.
        // angle = -atan2(vy, vx) rotates (vx, vy) onto (|v|, 0).
        // If the ship is stationary use the identity rotation.
        let angle = -ship_dir.y.atan2(ship_dir.x);
        let (sin_a, cos_a) = angle.sin_cos();

        // Pure rotation helper — no side effects.
        let rotate_r = |v: Vec2| Vec2::new(
            v.x * cos_a - v.y * sin_a,
            v.x * sin_a + v.y * cos_a,
        );

        // Relative position: subtract ship origin, wrap into the play field, then rotate.
        // Creates a fresh Vec2 from copied scalars; does not touch any ECS component.
        let hw = WINDOW_WIDTH  / 2.0;
        let hh = WINDOW_HEIGHT / 2.0;
        let relative_pos = |obj_pos: Vec2| -> Vec2 {
            let mut rel = obj_pos - ship_pos;
            if rel.x >  hw { rel.x -= WINDOW_WIDTH;  }
            if rel.x < -hw { rel.x += WINDOW_WIDTH;  }
            if rel.y >  hh { rel.y -= WINDOW_HEIGHT; }
            if rel.y < -hh { rel.y += WINDOW_HEIGHT; }
            rotate_r(rel)
        };

        // Build the objects list from the pre-collected snapshot.
        // Each SpaceObject is a freshly allocated struct; nothing in the world is modified.
        let mut objects: Vec<SpaceObject> = Vec::new();

        for &(e, epos, evel) in &enemy_ships {
            if e == entity { continue; }  // exclude self
            objects.push(SpaceObject { pos: relative_pos(epos), vel: rotate_r(evel), kind: SpaceObjectKind::Ship });
        }

        if let Some((ppos, pvel)) = player {
            objects.push(SpaceObject { pos: relative_pos(ppos), vel: rotate_r(pvel), kind: SpaceObjectKind::Ship });
        }

        for &(apos, avel) in &asteroids {
            objects.push(SpaceObject { pos: relative_pos(apos), vel: rotate_r(avel), kind: SpaceObjectKind::Asteroid });
        }

        // Fresh, immutable value built entirely from copies of world data.
        let state = ShipState { vel: ship_vel.length(), objects };

        // Create an input tensor from this state for the network.  No references to world data, so no live borrow.
        let flat_state = state_to_flat_vector(&state);

        // Reward starts at 0 each frame; retroactively incremented by collision
        // systems when a laser fired at this step later destroys something.
        let reward = 0i32;

        // --- Network inference ---
        // Input: (1, 1) tensor containing this ship's speed.
        let input = Tensor::<AiBackend, 3>::from_data(TensorData::new(flat_state, vec![1, NET_NUM_OBJECTS, NET_INPUT_DIM]), &rl.device);
        let logits_tensor = inference_net.forward(input);
        // logits shape: (1, 7) → flatten to Vec<f32> of length 7.
        // Slices: [0..3] turn, [3..5] thrust, [5..7] laser.
        let logits: Vec<f32> = logits_tensor.into_data().into_vec().expect("logit extraction failed");

        let turn_idx   = softmax_sample(&logits[0..3], &mut rng);
        let thrust_idx = softmax_sample(&logits[3..5], &mut rng);
        let laser_idx  = softmax_sample(&logits[5..7], &mut rng);

        let action = Action {
            turn:   match turn_idx   { 0 => TurnAction::Left, 1 => TurnAction::Right, _ => TurnAction::None },
            thrust: if thrust_idx == 0 { ThrustAction::On } else { ThrustAction::Off },
            laser:  if laser_idx  == 0 { LaserAction::Fire } else { LaserAction::None },
        };

        // Sole mutations in this system: appending to the trajectory buffer and
        // advancing the score baseline.  No simulation component is touched.
        traj.states.push(state);
        traj.actions.push(action);
        traj.rewards.push(reward);
    }
}

fn train_policy_frame(mut rl: ResMut<RLResource>) {
    train_network_steps(&mut *rl, FRAME_SGD_STEPS);
}

fn laser_enemy_ship_collision(
    mut commands: Commands,
    mut score: ResMut<Score>,
    mut rl_resource: ResMut<RLResource>,
    laser_query: Query<(Entity, &Transform), With<Laser>>,
    enemy_query: Query<(Entity, &Transform, &Trajectory), With<EnemyShip>>,
) {
    for (laser_entity, laser_tf) in &laser_query {
        let lpos = laser_tf.translation.truncate();
        for (enemy_entity, enemy_tf, trajectory) in &enemy_query {
            let epos = enemy_tf.translation.truncate();
            if lpos.distance(epos) < ENEMY_SHIP_RADIUS {
                commands.entity(laser_entity).despawn();
                validate_trajectory(trajectory, &mut *rl_resource);
                commands.entity(enemy_entity).despawn();
                score.0 += ENEMY_SHIP_POINTS;
                break;
            }
        }
    }
}

fn enemy_ship_asteroid_collision(
    mut commands: Commands,
    mut rl_resource: ResMut<RLResource>,
    enemy_query: Query<(Entity, &Transform, &Trajectory), With<EnemyShip>>,
    asteroid_query: Query<(&Transform, &Asteroid)>,
) {
    for (enemy_entity, enemy_tf, trajectory) in &enemy_query {
        let epos = enemy_tf.translation.truncate();
        for (ast_tf, asteroid) in &asteroid_query {
            let apos = ast_tf.translation.truncate();
            if epos.distance(apos) < asteroid.radius + ENEMY_SHIP_RADIUS {
                validate_trajectory(trajectory, &mut *rl_resource);
                commands.entity(enemy_entity).despawn();
                break;
            }
        }
    }
}

fn ship_enemy_ship_collision(
    mut commands: Commands,
    state: Res<State<GameState>>,
    mut next_state: ResMut<NextState<GameState>>,
    mut lives: ResMut<Lives>,
    mut respawn_timer: ResMut<RespawnTimer>,
    ship_query: Query<(Entity, &Transform), (With<Ship>, Without<NeedsShipMesh>)>,
    enemy_query: Query<&Transform, With<EnemyShip>>,
) {
    if *state.get() != GameState::Playing { return; }
    let Ok((ship_entity, ship_tf)) = ship_query.get_single() else { return };
    let spos = ship_tf.translation.truncate();
    for enemy_tf in &enemy_query {
        let epos = enemy_tf.translation.truncate();
        if spos.distance(epos) < ENEMY_SHIP_RADIUS + 10.0 {
            commands.entity(ship_entity).despawn();
            if lives.0 > 0 {
                lives.0 -= 1;
                respawn_timer.0.reset();
                next_state.set(GameState::Dead);
            } else {
                next_state.set(GameState::GameOver);
            }
            return;
        }
    }
}

// --- Collision: Laser vs Asteroid ---

fn laser_asteroid_collision(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut score: ResMut<Score>,
    laser_query: Query<(Entity, &Transform), With<Laser>>,
    asteroid_query: Query<(Entity, &Transform, &Asteroid)>,
) {
    for (laser_entity, laser_tf) in &laser_query {
        let lpos = laser_tf.translation.truncate();
        for (ast_entity, ast_tf, asteroid) in &asteroid_query {
            let apos = ast_tf.translation.truncate();
            if lpos.distance(apos) < asteroid.radius {
                // Destroy laser
                commands.entity(laser_entity).despawn();
                // Destroy asteroid and spawn children
                let pos = ast_tf.translation.truncate();
                let vel_base = random_velocity(1.0);
                match asteroid.size {
                    AsteroidSize::Large => {
                        score.0 += ASTEROID_LARGE_POINTS;
                        commands.entity(ast_entity).despawn();
                        for i in 0..2 {
                            let angle = (i as f32) * std::f32::consts::PI;
                            let v = rotate_vec2(vel_base, angle) * ASTEROID_MEDIUM_SPEED;
                            spawn_asteroid(&mut commands, &mut meshes, &mut materials,
                                AsteroidSize::Medium, pos, v);
                        }
                    }
                    AsteroidSize::Medium => {
                        score.0 += ASTEROID_MEDIUM_POINTS;
                        commands.entity(ast_entity).despawn();
                        for i in 0..3 {
                            let angle = (i as f32 / 3.0) * std::f32::consts::TAU;
                            let v = rotate_vec2(vel_base, angle) * ASTEROID_SMALL_SPEED;
                            spawn_asteroid(&mut commands, &mut meshes, &mut materials,
                                AsteroidSize::Small, pos, v);
                        }
                    }
                    AsteroidSize::Small => {
                        score.0 += ASTEROID_SMALL_POINTS;
                        commands.entity(ast_entity).despawn();
                    }
                }
                break;
            }
        }
    }
}

fn rotate_vec2(v: Vec2, angle: f32) -> Vec2 {
    let (s, c) = angle.sin_cos();
    Vec2::new(v.x * c - v.y * s, v.x * s + v.y * c)
}

// --- Collision: Ship vs Asteroid ---

fn ship_asteroid_collision(
    mut commands: Commands,
    state: Res<State<GameState>>,
    mut next_state: ResMut<NextState<GameState>>,
    mut lives: ResMut<Lives>,
    mut respawn_timer: ResMut<RespawnTimer>,
    ship_query: Query<(Entity, &Transform), (With<Ship>, Without<NeedsShipMesh>)>,
    asteroid_query: Query<(&Transform, &Asteroid)>,
) {
    if *state.get() != GameState::Playing { return; }
    let Ok((ship_entity, ship_tf)) = ship_query.get_single() else { return };
    let spos = ship_tf.translation.truncate();
    for (ast_tf, asteroid) in &asteroid_query {
        let apos = ast_tf.translation.truncate();
        if spos.distance(apos) < asteroid.radius + 10.0 {
            commands.entity(ship_entity).despawn();
            if lives.0 > 0 {
                lives.0 -= 1;
                respawn_timer.0.reset();
                next_state.set(GameState::Dead);
            } else {
                next_state.set(GameState::GameOver);
            }
            return;
        }
    }
}

// --- Death / Respawn ---

fn on_player_death(_commands: Commands) {
    // Ship already despawned in collision
}

fn respawn_player(
    mut commands: Commands,
    state: Res<State<GameState>>,
    mut next_state: ResMut<NextState<GameState>>,
    time: Res<Time>,
    mut respawn_timer: ResMut<RespawnTimer>,
) {
    if *state.get() != GameState::Dead { return; }
    respawn_timer.0.tick(time.delta());
    if respawn_timer.0.just_finished() {
        spawn_ship(&mut commands);
        next_state.set(GameState::Playing);
    }
}

// --- Game Over ---

fn on_game_over(mut commands: Commands, score: Res<Score>) {
    commands.spawn((
        Text::new(format!("GAME OVER\nScore: {}\nPress R to restart", score.0)),
        TextFont {
            font_size: 48.0,
            ..default()
        },
        TextColor(Color::srgb(1.0, 0.3, 0.3)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Percent(35.0),
            left: Val::Percent(25.0),
            ..default()
        },
        GameOverText,
    ));
}

fn game_over_input(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut next_state: ResMut<NextState<GameState>>,
    mut commands: Commands,
    mut score: ResMut<Score>,
    mut lives: ResMut<Lives>,
    mut wave: ResMut<WaveCount>,
    asteroids: Query<Entity, With<Asteroid>>,
    lasers: Query<Entity, With<Laser>>,
    enemy_ships: Query<Entity, With<EnemyShip>>,
    enemy_lasers: Query<Entity, With<EnemyLaser>>,
    game_over_text: Query<Entity, With<GameOverText>>,
) {
    if keyboard.just_pressed(KeyCode::KeyR) {
        for e in &asteroids { commands.entity(e).despawn(); }
        for e in &lasers { commands.entity(e).despawn(); }
        for e in &enemy_ships { commands.entity(e).despawn(); }
        for e in &enemy_lasers { commands.entity(e).despawn(); }
        for e in &game_over_text { commands.entity(e).despawn(); }
        score.0 = 0;
        lives.0 = 5;
        wave.0 = 0;
        spawn_ship(&mut commands);  // uses NeedsShipMesh, materialized next frame
        next_state.set(GameState::Playing);
    }
}

// --- Wave Clear ---

fn check_wave_clear(
    state: Res<State<GameState>>,
    mut next_state: ResMut<NextState<GameState>>,
    mut wave: ResMut<WaveCount>,
    asteroids: Query<Entity, With<Asteroid>>,
    // We need to be Playing (not Dead) to trigger next wave
) {
    if *state.get() != GameState::Playing { return; }
    if asteroids.is_empty() {
        wave.0 += 1;
        next_state.set(GameState::Playing);
    }
}

// --- UI Update ---

fn update_score_ui(score: Res<Score>, mut query: Query<&mut Text, With<ScoreText>>) {
    if score.is_changed() {
        for mut text in &mut query {
            **text = format!("Score: {}", score.0);
        }
    }
}

fn update_lives_ui(lives: Res<Lives>, mut query: Query<&mut Text, With<LivesText>>) {
    if lives.is_changed() {
        for mut text in &mut query {
            **text = format!("Lives: {}", lives.0);
        }
    }
}
