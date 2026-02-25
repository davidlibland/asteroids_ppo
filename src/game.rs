use bevy::prelude::*;
use crate::constants::*;
use crate::components::*;
use crate::utils::{random_edge_position, random_velocity};
use crate::ship::{spawn_ship, spawn_ship_with_mesh};
use crate::asteroid::spawn_asteroid;
use crate::enemy::spawn_enemy_ship;
use crate::ui::spawn_hud;

pub fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    config: Res<SimConfig>,
) {
    // In headless mode skip rendering entities: camera, player ship, and HUD.
    // All game-logic systems handle empty player queries safely.
    if !config.headless {
        commands.spawn(Camera2d::default());
        spawn_ship_with_mesh(&mut commands, &mut meshes, &mut materials);
        spawn_hud(&mut commands);
    }
}

pub fn spawn_wave(
    mut commands: Commands,
    wave: Res<WaveCount>,
    config: Res<SimConfig>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    existing_enemies: Query<Entity, With<EnemyShip>>,
    existing_asteroids: Query<Entity, With<Asteroid>>,
) {
    let target_asteroids = (INITIAL_ASTEROIDS + wave.0) as usize;
    // Clip count to avoid overwhelming the system with too many asteroids in later waves
    let count = std::cmp::min(MAX_ASTEROIDS.saturating_sub(existing_asteroids.iter().count()), target_asteroids);
    for _ in 0..count {
        spawn_asteroid(
            &mut commands,
            &mut meshes,
            &mut materials,
            AsteroidSize::Large,
            random_edge_position(config.world_w, config.world_h),
            random_velocity(ASTEROID_LARGE_SPEED),
        );
    }
    let enemy_count = (config.n_ships as usize).saturating_sub(existing_enemies.iter().count());
    for _ in 0..enemy_count {
        spawn_enemy_ship(
            &mut commands,
            &mut meshes,
            &mut materials,
            random_edge_position(config.world_w, config.world_h),
            random_velocity(ENEMY_SHIP_SPEED),
        );
    }
}

pub fn on_player_death(_commands: Commands) {
    // Ship entity is already despawned in the collision system.
}

pub fn respawn_player(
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

pub fn check_wave_clear(
    state: Res<State<GameState>>,
    mut next_state: ResMut<NextState<GameState>>,
    mut wave: ResMut<WaveCount>,
    asteroids: Query<Entity, With<Asteroid>>,
) {
    if *state.get() != GameState::Playing { return; }
    if asteroids.is_empty() {
        wave.0 += 1;
        next_state.set(GameState::Playing);
    }
}

pub fn game_over_input(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut next_state: ResMut<NextState<GameState>>,
    mut commands: Commands,
    mut score: ResMut<Score>,
    mut lives: ResMut<Lives>,
    mut wave: ResMut<WaveCount>,
    asteroids: Query<Entity, With<Asteroid>>,
    lasers: Query<Entity, With<Laser>>,
    enemy_ships: Query<Entity, With<EnemyShip>>,
    game_over_text: Query<Entity, With<GameOverText>>,
) {
    if keyboard.just_pressed(KeyCode::KeyR) {
        for e in &asteroids    { commands.entity(e).despawn(); }
        for e in &lasers       { commands.entity(e).despawn(); }
        for e in &enemy_ships  { commands.entity(e).despawn(); }
        for e in &game_over_text { commands.entity(e).despawn(); }
        score.0 = 0;
        lives.0 = 5;
        wave.0 = 0;
        spawn_ship(&mut commands);
        next_state.set(GameState::Playing);
    }
}
