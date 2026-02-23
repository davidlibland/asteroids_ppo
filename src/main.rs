use bevy::prelude::*;
use rand::Rng;
use serde::Serialize;
use burn::{prelude::*, nn::{Linear, LinearConfig, Relu}, backend::NdArray};
use std::sync::{Arc, Mutex};

const WINDOW_WIDTH: f32 = 900.0;
const WINDOW_HEIGHT: f32 = 700.0;
const SHIP_ROTATION_SPEED: f32 = 3.0;
const SHIP_THRUST: f32 = 200.0;
const SHIP_DRAG: f32 = 0.98;
const SHIP_MAX_SPEED: f32 = 400.0;
const LASER_SPEED: f32 = 500.0;
const LASER_LIFETIME: f32 = 1.2;
const LASER_COOLDOWN: f32 = 0.25;
const RESPAWN_DELAY: f32 = 2.0;

// Asteroid sizes
const ASTEROID_LARGE_RADIUS: f32 = 45.0;
const ASTEROID_MEDIUM_RADIUS: f32 = 22.0;
const ASTEROID_SMALL_RADIUS: f32 = 10.0;
const ASTEROID_LARGE_SPEED: f32 = 60.0;
const ASTEROID_MEDIUM_SPEED: f32 = 110.0;
const ASTEROID_SMALL_SPEED: f32 = 170.0;
const ASTEROID_LARGE_POINTS: u32 = 100;
const ASTEROID_MEDIUM_POINTS: u32 = 25;
const ASTEROID_SMALL_POINTS: u32 = 5;
const INITIAL_ASTEROIDS: u32 = 4;
const INITIAL_ENEMY_SHIPS: u32 = 2;
const ENEMY_SHIP_POINTS: u32 = 200;
const ENEMY_SHIP_SPEED: f32 = 120.0;
const ENEMY_SHIP_RADIUS: f32 = 15.0;
const ENEMY_FIRE_COOLDOWN_MIN: f32 = 1.5;
const ENEMY_FIRE_COOLDOWN_MAX: f32 = 3.0;

// Policy network architecture dimensions
const POLICY_INPUT_DIM: usize = 1;   // ship speed (scalar); expand later
const POLICY_HIDDEN_DIM: usize = 32;
const POLICY_OUTPUT_DIM: usize = 7;  // 3 (turn) + 2 (thrust) + 2 (laser)

fn main() {
    let ai_device: <AiBackend as Backend>::Device = Default::default();
    let policy_resource = PolicyResource {
        net: Arc::new(Mutex::new(PolicyNet::<AiBackend>::new(&ai_device))),
        device: ai_device,
    };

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
        .insert_resource(Lives(5))
        .insert_resource(WaveCount(0))
        .insert_resource(RespawnTimer(Timer::from_seconds(RESPAWN_DELAY, TimerMode::Once)))
        .insert_resource(LaserCooldown(Timer::from_seconds(LASER_COOLDOWN, TimerMode::Once)))
        .insert_resource(policy_resource)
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
                game_over_input,
            )
                .run_if(in_state(GameState::Playing).or(in_state(GameState::Dead))),
        )
        .add_systems(
            Update,
            record_trajectories
                .after(enemy_laser_asteroid_collision)
                .after(enemy_laser_player_ship_collision)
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
#[derive(Clone, Copy, Serialize)]
enum SpaceObjectKind {
    Ship,
    Asteroid,
}

#[allow(dead_code)]
#[derive(Clone, Serialize)]
struct ShipState {
 vel: f32, // The absolute velocity
 objects: Vec<SpaceObject>
}

#[allow(dead_code)]
#[derive(Clone, Copy, Serialize)]
struct SpaceObject {
  pos: Vec2,
  vel: Vec2,
  kind: SpaceObjectKind
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Serialize)]
enum TurnAction { Left, Right, None }

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Serialize)]
enum ThrustAction { On, Off }

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Serialize)]
enum LaserAction { Fire, None }

#[allow(dead_code)]
#[derive(Clone, Serialize)]
struct Action {
    turn: TurnAction,
    thrust: ThrustAction,
    laser: LaserAction,
}

#[derive(Component, Serialize)]
struct Trajectory {
    states: Vec<ShipState>,
    actions: Vec<Action>,
    rewards: Vec<i32>,
    /// Internal baseline; not part of the serialized trajectory.
    #[serde(skip)]
    prev_score: u32,
}

impl Trajectory {
    fn new() -> Self {
        Self {
            states: Vec::new(),
            actions: Vec::new(),
            rewards: Vec::new(),
            prev_score: 0,
        }
    }
}

// --- Policy Network ---

/// The NdArray CPU backend used for all policy inference.
type AiBackend = NdArray;

/// Dummy two-layer policy network.  All AI ships share one instance.
/// Input  : ship speed (1 scalar); output: 7 logits (3 turn + 2 thrust + 2 laser).
#[derive(Module, Debug)]
struct PolicyNet<B: Backend> {
    fc1: Linear<B>,
    activation: Relu,
    fc2: Linear<B>,
}

impl<B: Backend> PolicyNet<B> {
    fn new(device: &B::Device) -> Self {
        Self {
            fc1: LinearConfig::new(POLICY_INPUT_DIM, POLICY_HIDDEN_DIM).init(device),
            activation: Relu::new(),
            fc2: LinearConfig::new(POLICY_HIDDEN_DIM, POLICY_OUTPUT_DIM).init(device),
        }
    }

    fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let x = self.fc1.forward(x);
        let x = self.activation.forward(x);
        self.fc2.forward(x)
    }
}

/// Bevy resource holding the shared policy network.
/// `Arc<Mutex<>>` lets both inference (`record_trajectories`) and future
/// training (`validate_trajectory`) access it safely from any system.
#[derive(Resource)]
struct PolicyResource {
    net: Arc<Mutex<PolicyNet<AiBackend>>>,
    device: <AiBackend as Backend>::Device,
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
fn validate_trajectory(traj: &Trajectory, _policy: &PolicyResource) {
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

    // Serialize the trajectory to YAML and append it as a new list item.
    // The file is a YAML sequence: each entry is one trajectory (one ship lifetime).
    let raw = serde_yaml::to_string(traj).expect("trajectory serialization failed");

    // Convert the YAML mapping into a YAML list item:
    //   first line  → "- <line>"
    //   other lines → "  <line>"
    // This produces a valid block-sequence entry that can be appended directly.
    let list_item: String = raw
        .lines()
        .enumerate()
        .map(|(i, line)| {
            if i == 0 { format!("- {line}\n") } else { format!("  {line}\n") }
        })
        .collect();

    use std::fs::OpenOptions;
    use std::io::Write as IoWrite;
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open("trajectories.yaml")
        .expect("could not open trajectories.yaml for appending");
    file.write_all(list_item.as_bytes())
        .expect("could not write trajectory to trajectories.yaml");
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
    for e in &existing_enemies {
        commands.entity(e).despawn();
    }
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
    for _ in 0..INITIAL_ENEMY_SHIPS {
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
            commands.spawn((
                EnemyLaser { lifetime: LASER_LIFETIME, owner: enemy_entity },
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
    mut score_query: Query<&mut EnemyScore>,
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
                if let Ok(mut score) = score_query.get_mut(enemy_laser.owner) {
                    score.0 += points;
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
    ship_query: Query<(Entity, &Transform), With<Ship>>,
    mut score_query: Query<&mut EnemyScore>,
) {
    if *state.get() != GameState::Playing { return; }
    let Ok((ship_entity, ship_tf)) = ship_query.get_single() else { return };
    let spos = ship_tf.translation.truncate();
    for (laser_entity, laser_tf, enemy_laser) in &laser_query {
        let lpos = laser_tf.translation.truncate();
        if lpos.distance(spos) < 10.0 {
            commands.entity(laser_entity).despawn();
            if let Ok(mut score) = score_query.get_mut(enemy_laser.owner) {
                score.0 += ENEMY_SHIP_POINTS; // 200 pts for killing a ship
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
    policy: Res<PolicyResource>,
    // ParamSet resolves the conflict between reading all enemy ships (for the objects list)
    // and mutating each enemy ship's Trajectory in the same system.
    //   p0 – mutable Trajectory access (write-only target; all other fields are &)
    //   p1 – pure read of the same archetype for the world-snapshot
    mut param_set: ParamSet<(
        Query<(Entity, &Transform, &Velocity, &EnemyScore, &mut Trajectory), With<EnemyShip>>,
        Query<(Entity, &Transform, &Velocity), With<EnemyShip>>,
    )>,
    // Both of these are immutable reads; no game-world component is written here.
    player_query: Query<(&Transform, &Velocity), With<Ship>>,
    asteroid_query: Query<(&Transform, &Velocity), With<Asteroid>>,
) {
    let mut rng = rand::thread_rng();
    // Lock the shared network once for the whole frame; released at end of function.
    let net = policy.net.lock().unwrap();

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
    for (entity, tf, vel_comp, score, mut traj) in param_set.p0().iter_mut() {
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

        // Reward delta: difference in this ship's cumulative score since last frame.
        let reward = score.0 as i32 - traj.prev_score as i32;

        // --- Network inference ---
        // Input: (1, 1) tensor containing this ship's speed.
        let input = Tensor::<AiBackend, 2>::from_data([[state.vel]], &policy.device);
        let logits_tensor = net.forward(input);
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
        traj.prev_score = score.0;
    }
}

fn laser_enemy_ship_collision(
    mut commands: Commands,
    mut score: ResMut<Score>,
    policy: Res<PolicyResource>,
    laser_query: Query<(Entity, &Transform), With<Laser>>,
    enemy_query: Query<(Entity, &Transform, &Trajectory), With<EnemyShip>>,
) {
    for (laser_entity, laser_tf) in &laser_query {
        let lpos = laser_tf.translation.truncate();
        for (enemy_entity, enemy_tf, trajectory) in &enemy_query {
            let epos = enemy_tf.translation.truncate();
            if lpos.distance(epos) < ENEMY_SHIP_RADIUS {
                commands.entity(laser_entity).despawn();
                validate_trajectory(trajectory, &policy);
                commands.entity(enemy_entity).despawn();
                score.0 += ENEMY_SHIP_POINTS;
                break;
            }
        }
    }
}

fn enemy_ship_asteroid_collision(
    mut commands: Commands,
    policy: Res<PolicyResource>,
    enemy_query: Query<(Entity, &Transform, &Trajectory), With<EnemyShip>>,
    asteroid_query: Query<(&Transform, &Asteroid)>,
) {
    for (enemy_entity, enemy_tf, trajectory) in &enemy_query {
        let epos = enemy_tf.translation.truncate();
        for (ast_tf, asteroid) in &asteroid_query {
            let apos = ast_tf.translation.truncate();
            if epos.distance(apos) < asteroid.radius + ENEMY_SHIP_RADIUS {
                validate_trajectory(trajectory, &policy);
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
    ship_query: Query<(Entity, &Transform), With<Ship>>,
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
    ship_query: Query<(Entity, &Transform), With<Ship>>,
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
    state: Res<State<GameState>>,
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
    if *state.get() != GameState::GameOver { return; }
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
