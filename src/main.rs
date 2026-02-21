use bevy::prelude::*;
use rand::Rng;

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

fn main() {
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
                laser_asteroid_collision,
                ship_asteroid_collision,
                respawn_player,
                update_score_ui,
                update_lives_ui,
                check_wave_clear,
                game_over_input,
            )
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
) {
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
    game_over_text: Query<Entity, With<GameOverText>>,
) {
    if *state.get() != GameState::GameOver { return; }
    if keyboard.just_pressed(KeyCode::KeyR) {
        for e in &asteroids { commands.entity(e).despawn(); }
        for e in &lasers { commands.entity(e).despawn(); }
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
