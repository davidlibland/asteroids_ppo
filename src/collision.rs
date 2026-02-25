use bevy::prelude::*;
use crate::constants::*;
use crate::components::*;
use crate::utils::{random_edge_position, random_velocity};
use crate::rl::{RLResource, Trajectory, validate_trajectory};
use crate::asteroid::spawn_asteroid;
use crate::pickup::maybe_spawn_pickup;

fn rotate_vec2(v: Vec2, angle: f32) -> Vec2 {
    let (s, c) = angle.sin_cos();
    Vec2::new(v.x * c - v.y * s, v.x * s + v.y * c)
}

/// Handles hits from both player and enemy lasers on asteroids.
pub fn laser_asteroid_collision(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut score: ResMut<Score>,
    mut tot_enemy_score: ResMut<TotalEnemyScore>,
    laser_query: Query<(Entity, &Transform, &Laser)>,
    asteroid_query: Query<(Entity, &Transform, &Asteroid)>,
    mut owner_query: Query<(&mut EnemyScore, &mut Trajectory), With<EnemyShip>>,
) {
    let n_asteroids = asteroid_query.iter().count();
    for (laser_entity, laser_tf, laser) in &laser_query {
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
                        // Spawn 2 medium asteroids with diverging velocities
                        // If we don't have more than MAX_ASTEROIDS capacity, otherwise just 
                        // despawn without splitting to avoid overwhelming the system.
                        if n_asteroids + 1 < MAX_ASTEROIDS {
                            for i in 0..2 {
                                let angle = (i as f32) * std::f32::consts::PI;
                                let v = rotate_vec2(vel_base, angle) * ASTEROID_MEDIUM_SPEED;
                                spawn_asteroid(&mut commands, &mut meshes, &mut materials,
                                    AsteroidSize::Medium, pos, v);
                            }
                        }
                        ASTEROID_LARGE_POINTS
                    }
                    AsteroidSize::Medium => {
                        commands.entity(ast_entity).despawn();
                        // Spawn 3 small asteroids with diverging velocities
                        // If we don't have more than MAX_ASTEROIDS capacity, otherwise just 
                        // despawn without splitting to avoid overwhelming the system.
                        if n_asteroids + 2 < MAX_ASTEROIDS {
                            for i in 0..3 {
                                let angle = (i as f32 / 3.0) * std::f32::consts::TAU;
                                let v = rotate_vec2(vel_base, angle) * ASTEROID_SMALL_SPEED;
                                spawn_asteroid(&mut commands, &mut meshes, &mut materials,
                                    AsteroidSize::Small, pos, v);
                            }
                        }
                        ASTEROID_MEDIUM_POINTS
                    }
                    AsteroidSize::Small => {
                        commands.entity(ast_entity).despawn();
                        maybe_spawn_pickup(&mut commands, &mut meshes, &mut materials, pos, vel_base * 15.0);
                        // If we're already under the minimum asteroid count, spawn a new one to maintain challenge
                        let count = MIN_ASTEROIDS.saturating_sub(n_asteroids - 1); // +1 because we've already despawned one asteroid
                        for _ in 0..count {
                            spawn_asteroid(&mut commands, &mut meshes, &mut materials,
                                AsteroidSize::Large, random_edge_position(), random_velocity(ASTEROID_LARGE_SPEED));
                        }
                        ASTEROID_SMALL_POINTS
                    }
                };
                match laser.owner {
                    None => {
                        // Player laser: credit global score
                        score.0 += points;
                    }
                    Some((owner_entity, fired_at_step)) => {
                        // Enemy laser: credit the firing ship's score and trajectory
                        if let Ok((mut escore, mut traj)) = owner_query.get_mut(owner_entity) {
                            escore.0 += points;
                            tot_enemy_score.0 += points;
                            if fired_at_step < traj.rewards.len() {
                                traj.rewards[fired_at_step] += points as i32;
                            }
                        }
                    }
                }
                break;
            }
        }
    }
}

/// Player lasers (owner == None) hitting enemy ships.
pub fn laser_enemy_ship_collision(
    mut commands: Commands,
    mut score: ResMut<Score>,
    rl_resource: Res<RLResource>,
    laser_query: Query<(Entity, &Transform, &Laser)>,
    enemy_query: Query<(Entity, &Transform, &Trajectory), With<EnemyShip>>,
) {
    for (laser_entity, laser_tf, laser) in &laser_query {
        if laser.owner.is_some() { continue; }
        let lpos = laser_tf.translation.truncate();
        for (enemy_entity, enemy_tf, trajectory) in &enemy_query {
            let epos = enemy_tf.translation.truncate();
            if lpos.distance(epos) < ENEMY_SHIP_RADIUS {
                commands.entity(laser_entity).despawn();
                validate_trajectory(trajectory, &rl_resource);
                commands.entity(enemy_entity).despawn();
                score.0 += ENEMY_SHIP_POINTS;
                break;
            }
        }
    }
}

/// Enemy lasers (owner == Some) hitting the player ship.
pub fn laser_player_ship_collision(
    mut commands: Commands,
    state: Res<State<GameState>>,
    mut tot_enemy_score: ResMut<TotalEnemyScore>,
    mut next_state: ResMut<NextState<GameState>>,
    mut lives: ResMut<Lives>,
    mut respawn_timer: ResMut<RespawnTimer>,
    laser_query: Query<(Entity, &Transform, &Laser)>,
    ship_query: Query<(Entity, &Transform), (With<PlayerShip>, Without<NeedsShipMesh>)>,
    mut owner_query: Query<(&mut EnemyScore, &mut Trajectory), With<EnemyShip>>,
) {
    if *state.get() != GameState::Playing { return; }
    let Ok((ship_entity, ship_tf)) = ship_query.get_single() else { return };
    let spos = ship_tf.translation.truncate();
    for (laser_entity, laser_tf, laser) in &laser_query {
        if laser.owner.is_none() { continue; }
        let lpos = laser_tf.translation.truncate();
        if lpos.distance(spos) < 10.0 {
            commands.entity(laser_entity).despawn();
            let (owner_entity, fired_at_step) = laser.owner.unwrap();
            if let Ok((mut escore, mut traj)) = owner_query.get_mut(owner_entity) {
                escore.0 += ENEMY_SHIP_POINTS;
                tot_enemy_score.0 += ENEMY_SHIP_POINTS;
                if fired_at_step < traj.rewards.len() {
                    traj.rewards[fired_at_step] += ENEMY_SHIP_POINTS as i32;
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

/// Any ship (player or enemy) colliding with an asteroid.
pub fn ship_asteroid_collision(
    mut commands: Commands,
    state: Res<State<GameState>>,
    mut next_state: ResMut<NextState<GameState>>,
    mut lives: ResMut<Lives>,
    mut respawn_timer: ResMut<RespawnTimer>,
    rl_resource: Res<RLResource>,
    ship_query: Query<(Entity, &Transform, Option<&PlayerShip>, Option<&Trajectory>), (With<Ship>, Without<NeedsShipMesh>)>,
    asteroid_query: Query<(&Transform, &Asteroid)>,
) {
    for (entity, ship_tf, player_ship, traj) in &ship_query {
        if player_ship.is_some() && *state.get() != GameState::Playing { continue; }
        let spos = ship_tf.translation.truncate();
        for (ast_tf, asteroid) in &asteroid_query {
            let apos = ast_tf.translation.truncate();
            if spos.distance(apos) < asteroid.radius + 10.0 {
                if player_ship.is_some() {
                    commands.entity(entity).despawn();
                    if lives.0 > 0 {
                        lives.0 -= 1;
                        respawn_timer.0.reset();
                        next_state.set(GameState::Dead);
                    } else {
                        next_state.set(GameState::GameOver);
                    }
                    return;
                } else {
                    if let Some(traj) = traj {
                        validate_trajectory(traj, &rl_resource);
                    }
                    commands.entity(entity).despawn();
                    break;
                }
            }
        }
    }
}

/// Player ship colliding with an enemy ship.
pub fn ship_enemy_ship_collision(
    mut commands: Commands,
    state: Res<State<GameState>>,
    mut next_state: ResMut<NextState<GameState>>,
    mut lives: ResMut<Lives>,
    mut respawn_timer: ResMut<RespawnTimer>,
    ship_query: Query<(Entity, &Transform), (With<PlayerShip>, Without<NeedsShipMesh>)>,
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
