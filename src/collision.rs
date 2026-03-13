use crate::asteroid::spawn_asteroid;
use crate::components::*;
use crate::constants::*;
use crate::pickup::{maybe_spawn_pickup, spawn_gold_drops};
use crate::rl::{RLResource, Trajectory, validate_trajectory};
use crate::utils::{random_edge_position, random_velocity};
use bevy::prelude::*;
use std::collections::{HashMap, HashSet};

fn rotate_vec2(v: Vec2, angle: f32) -> Vec2 {
    let (s, c) = angle.sin_cos();
    Vec2::new(v.x * c - v.y * s, v.x * s + v.y * c)
}

// ---------------------------------------------------------------------------
// Spatial grid
// ---------------------------------------------------------------------------

/// Cell size chosen so that even the largest asteroid (radius 45) is fully
/// contained in a 3×3 neighbourhood of cells around a query point.
const GRID_CELL: f32 = 80.0;

/// One entry stored per asteroid in the grid.
#[derive(Clone)]
pub struct AsteroidEntry {
    pub entity: Entity,
    pub pos: Vec2,
    pub radius: f32,
    pub size: AsteroidSize,
}

/// Uniform-grid spatial index rebuilt from scratch each frame.
///
/// Stores asteroids and enemy ships separately so that each collision system
/// only pays for the entities it cares about.
#[derive(Resource, Default)]
pub struct SpatialGrid {
    asteroids: HashMap<(i32, i32), Vec<AsteroidEntry>>,
    enemy_ships: HashMap<(i32, i32), Vec<(Entity, Vec2)>>,
    /// Total number of asteroids this frame (used for the MAX_ASTEROIDS guard).
    pub asteroid_count: usize,
}

impl SpatialGrid {
    fn cell(pos: Vec2) -> (i32, i32) {
        (
            (pos.x / GRID_CELL).floor() as i32,
            (pos.y / GRID_CELL).floor() as i32,
        )
    }

    /// Iterate over all asteroid entries whose cell is within 1 cell of `pos`.
    fn nearby_asteroids(&self, pos: Vec2) -> impl Iterator<Item = &AsteroidEntry> {
        let (cx, cy) = Self::cell(pos);
        // 3×3 neighbourhood — safe even near wrapping boundaries since any
        // missed wrap-edge collisions are a pre-existing limitation.
        [
            (cx - 1, cy - 1),
            (cx, cy - 1),
            (cx + 1, cy - 1),
            (cx - 1, cy),
            (cx, cy),
            (cx + 1, cy),
            (cx - 1, cy + 1),
            (cx, cy + 1),
            (cx + 1, cy + 1),
        ]
        .into_iter()
        .flat_map(|key| self.asteroids.get(&key).into_iter().flatten())
    }

    /// Iterate over all enemy-ship entries within 1 cell of `pos`.
    fn nearby_ships(&self, pos: Vec2) -> impl Iterator<Item = (Entity, Vec2)> + '_ {
        let (cx, cy) = Self::cell(pos);
        [
            (cx - 1, cy - 1),
            (cx, cy - 1),
            (cx + 1, cy - 1),
            (cx - 1, cy),
            (cx, cy),
            (cx + 1, cy),
            (cx - 1, cy + 1),
            (cx, cy + 1),
            (cx + 1, cy + 1),
        ]
        .into_iter()
        .flat_map(|key| self.enemy_ships.get(&key).into_iter().flatten().copied())
    }
}

/// Rebuild the spatial grid from current entity positions.  Must run before
/// any collision system each frame (enforced by `.after(build_spatial_grid)`
/// in `main.rs`).
pub fn build_spatial_grid(
    mut grid: ResMut<SpatialGrid>,
    asteroid_query: Query<(Entity, &Transform, &Asteroid)>,
    ship_query: Query<(Entity, &Transform), With<EnemyShip>>,
) {
    grid.asteroids.clear();
    grid.enemy_ships.clear();

    let mut count = 0usize;
    for (entity, tf, asteroid) in &asteroid_query {
        let pos = tf.translation.truncate();
        grid.asteroids
            .entry(SpatialGrid::cell(pos))
            .or_default()
            .push(AsteroidEntry {
                entity,
                pos,
                radius: asteroid.radius,
                size: asteroid.size,
            });
        count += 1;
    }
    grid.asteroid_count = count;

    for (entity, tf) in &ship_query {
        let pos = tf.translation.truncate();
        grid.enemy_ships
            .entry(SpatialGrid::cell(pos))
            .or_default()
            .push((entity, pos));
    }
}

// ---------------------------------------------------------------------------
// Collision systems
// ---------------------------------------------------------------------------

/// Handles hits from both player and enemy lasers on asteroids.
pub fn laser_asteroid_collision(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut score: ResMut<Score>,
    mut tot_enemy_score: ResMut<TotalEnemyScore>,
    config: Res<SimConfig>,
    grid: Res<SpatialGrid>,
    laser_query: Query<(Entity, &Transform, &Laser)>,
    mut owner_query: Query<(&mut EnemyScore, &mut Trajectory), With<EnemyShip>>,
) {
    let n_asteroids = grid.asteroid_count;
    let mut hit_lasers: HashSet<Entity> = HashSet::new();
    let mut hit_asteroids: HashSet<Entity> = HashSet::new();
    for (laser_entity, laser_tf, laser) in &laser_query {
        if hit_lasers.contains(&laser_entity) {
            continue;
        }
        let lpos = laser_tf.translation.truncate();
        for entry in grid.nearby_asteroids(lpos) {
            if hit_asteroids.contains(&entry.entity) {
                continue;
            }
            if lpos.distance(entry.pos) < entry.radius + LASER_RADIUS {
                hit_lasers.insert(laser_entity);
                hit_asteroids.insert(entry.entity);
                commands.entity(laser_entity).despawn();
                let pos = entry.pos;
                let vel_base = random_velocity(1.0);
                let points = match entry.size {
                    AsteroidSize::Large => {
                        commands.entity(entry.entity).despawn();
                        if n_asteroids + 1 < config.max_asteroids {
                            for i in 0..2 {
                                let angle = (i as f32) * std::f32::consts::PI;
                                let v = rotate_vec2(vel_base, angle) * ASTEROID_MEDIUM_SPEED;
                                spawn_asteroid(
                                    &mut commands,
                                    &mut meshes,
                                    &mut materials,
                                    AsteroidSize::Medium,
                                    pos,
                                    v,
                                );
                            }
                        }
                        ASTEROID_LARGE_POINTS
                    }
                    AsteroidSize::Medium => {
                        commands.entity(entry.entity).despawn();
                        if n_asteroids + 2 < config.max_asteroids {
                            for i in 0..3 {
                                let angle = (i as f32 / 3.0) * std::f32::consts::TAU;
                                let v = rotate_vec2(vel_base, angle) * ASTEROID_SMALL_SPEED;
                                spawn_asteroid(
                                    &mut commands,
                                    &mut meshes,
                                    &mut materials,
                                    AsteroidSize::Small,
                                    pos,
                                    v,
                                );
                            }
                        }
                        ASTEROID_MEDIUM_POINTS
                    }
                    AsteroidSize::Small => {
                        commands.entity(entry.entity).despawn();
                        maybe_spawn_pickup(
                            &mut commands,
                            &mut meshes,
                            &mut materials,
                            pos,
                            vel_base * 15.0,
                        );
                        let count = config.min_asteroids.saturating_sub(n_asteroids - 1);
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
                        ASTEROID_SMALL_POINTS
                    }
                };
                match laser.owner {
                    None => {
                        score.0 += points;
                    }
                    Some((owner_entity, fired_at_step)) => {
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
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut score: ResMut<Score>,
    mut tot_enemy_score: ResMut<TotalEnemyScore>,
    rl_resource: Res<RLResource>,
    grid: Res<SpatialGrid>,
    laser_query: Query<(Entity, &Transform, &Laser)>,
    mut traj_query: Query<(&mut EnemyScore, &mut Trajectory), With<EnemyShip>>,
    // mut owner_query: Query<(&mut EnemyScore, &mut Trajectory), With<EnemyShip>>,
) {
    let mut hit_lasers: HashSet<Entity> = HashSet::new();
    let mut hit_enemies: HashSet<Entity> = HashSet::new();
    for (laser_entity, laser_tf, laser) in &laser_query {
        if hit_lasers.contains(&laser_entity) {
            continue;
        }
        let lpos = laser_tf.translation.truncate();
        for (enemy_entity, epos) in grid.nearby_ships(lpos) {
            if hit_enemies.contains(&enemy_entity) {
                continue;
            }
            if lpos.distance(epos) < ENEMY_SHIP_RADIUS + LASER_RADIUS {
                hit_lasers.insert(laser_entity);
                hit_enemies.insert(enemy_entity);
                if let Some(mut ecmds) = commands.get_entity(laser_entity) {
                    ecmds.despawn();
                }
                // Guard against enemy already despawned by a sibling system
                // (e.g. ship_asteroid_collision) whose deferred commands were
                // applied before this system ran.
                if commands.get_entity(enemy_entity).is_some() {
                    // Read enemy score before despawn for gold drops.
                    let enemy_score_val = traj_query
                        .get(enemy_entity)
                        .map(|(es, _)| es.0)
                        .unwrap_or(0);
                    if let Ok((_, mut trajectory)) = traj_query.get_mut(enemy_entity) {
                        trajectory.penalized_death = false;
                        validate_trajectory(&trajectory, &rl_resource);
                    }
                    commands.entity(enemy_entity).despawn();
                    let dropped = spawn_gold_drops(
                        &mut commands,
                        &mut meshes,
                        &mut materials,
                        epos,
                        enemy_score_val,
                    );
                    tot_enemy_score.0 = tot_enemy_score.0.saturating_sub(dropped * GOLD_POINTS);

                    // Credit the player with points for destroying the enemy ship, but only if
                    // the laser was theirs (owner == None).
                    match laser.owner {
                        None => {
                            score.0 += ENEMY_SHIP_POINTS;
                        }
                        Some((owner_entity, fired_at_step)) => {
                            if let Ok((mut escore, mut traj)) = traj_query.get_mut(owner_entity) {
                                escore.0 += ENEMY_SHIP_POINTS;
                                tot_enemy_score.0 += ENEMY_SHIP_POINTS;
                                if fired_at_step < traj.rewards.len() {
                                    traj.rewards[fired_at_step] += ENEMY_SHIP_POINTS as i32;
                                }
                            }
                        }
                    }
                }
                break;
            }
        }
    }
}

/// Enemy lasers (owner == Some) hitting the player ship.
pub fn laser_player_ship_collision(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    state: Res<State<GameState>>,
    mut score: ResMut<Score>,
    mut tot_enemy_score: ResMut<TotalEnemyScore>,
    mut next_state: ResMut<NextState<GameState>>,
    mut lives: ResMut<Lives>,
    mut respawn_timer: ResMut<RespawnTimer>,
    laser_query: Query<(Entity, &Transform, &Laser)>,
    ship_query: Query<(Entity, &Transform), (With<PlayerShip>, Without<NeedsShipMesh>)>,
    mut owner_query: Query<(&mut EnemyScore, &mut Trajectory), With<EnemyShip>>,
) {
    if *state.get() != GameState::Playing {
        return;
    }
    let Ok((ship_entity, ship_tf)) = ship_query.get_single() else {
        return;
    };
    let spos = ship_tf.translation.truncate();
    for (laser_entity, laser_tf, laser) in &laser_query {
        if laser.owner.is_none() {
            continue;
        }
        let lpos = laser_tf.translation.truncate();
        if lpos.distance(spos) < ENEMY_SHIP_RADIUS + LASER_RADIUS {
            commands.entity(laser_entity).despawn();
            let (owner_entity, fired_at_step) = laser.owner.unwrap();
            if let Ok((mut escore, mut traj)) = owner_query.get_mut(owner_entity) {
                escore.0 += ENEMY_SHIP_POINTS;
                tot_enemy_score.0 += ENEMY_SHIP_POINTS;
                if fired_at_step < traj.rewards.len() {
                    traj.rewards[fired_at_step] += ENEMY_SHIP_POINTS as i32;
                }
            }
            // Drop gold from the player and deduct from score.
            let dropped =
                spawn_gold_drops(&mut commands, &mut meshes, &mut materials, spos, score.0);
            score.0 = score.0.saturating_sub(dropped * GOLD_POINTS);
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
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    state: Res<State<GameState>>,
    mut tot_enemy_score: ResMut<TotalEnemyScore>,
    mut score: ResMut<Score>,
    mut next_state: ResMut<NextState<GameState>>,
    mut lives: ResMut<Lives>,
    mut respawn_timer: ResMut<RespawnTimer>,
    rl_resource: Res<RLResource>,
    grid: Res<SpatialGrid>,
    mut ship_query: Query<
        (
            Entity,
            &Transform,
            Option<&PlayerShip>,
            Option<&mut Trajectory>,
            Option<&EnemyScore>,
        ),
        (With<Ship>, Without<NeedsShipMesh>),
    >,
) {
    for (entity, ship_tf, player_ship, traj, enemy_score) in ship_query.iter_mut() {
        if player_ship.is_some() && *state.get() != GameState::Playing {
            continue;
        }
        let spos = ship_tf.translation.truncate();
        for entry in grid.nearby_asteroids(spos) {
            if spos.distance(entry.pos) < entry.radius + ENEMY_SHIP_RADIUS {
                if player_ship.is_some() {
                    let dropped =
                        spawn_gold_drops(&mut commands, &mut meshes, &mut materials, spos, score.0);
                    score.0 = score.0.saturating_sub(dropped * GOLD_POINTS);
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
                    let ship_score = enemy_score.map(|es| es.0).unwrap_or(0);
                    let dropped = spawn_gold_drops(
                        &mut commands,
                        &mut meshes,
                        &mut materials,
                        spos,
                        ship_score,
                    );
                    tot_enemy_score.0 = tot_enemy_score.0.saturating_sub(dropped * GOLD_POINTS);
                    if let Some(mut traj) = traj {
                        traj.penalized_death = true;
                        validate_trajectory(&traj, &rl_resource);
                    }
                    commands.entity(entity).despawn();
                    break;
                }
            }
        }
    }
}

// /// Player ship colliding with an enemy ship.
// pub fn ship_enemy_ship_collision(
//     mut commands: Commands,
//     mut meshes: ResMut<Assets<Mesh>>,
//     mut materials: ResMut<Assets<ColorMaterial>>,
//     state: Res<State<GameState>>,
//     mut score: ResMut<Score>,
//     mut next_state: ResMut<NextState<GameState>>,
//     mut lives: ResMut<Lives>,
//     mut respawn_timer: ResMut<RespawnTimer>,
//     grid: Res<SpatialGrid>,
//     ship_query: Query<(Entity, &Transform), (With<PlayerShip>, Without<NeedsShipMesh>)>,
// ) {
//     if *state.get() != GameState::Playing { return; }
//     let Ok((ship_entity, ship_tf)) = ship_query.get_single() else { return };
//     let spos = ship_tf.translation.truncate();
//     for (_, epos) in grid.nearby_ships(spos) {
//         if spos.distance(epos) < ENEMY_SHIP_RADIUS + 10.0 {
//             let dropped = spawn_gold_drops(&mut commands, &mut meshes, &mut materials, spos, score.0);
//             score.0 = score.0.saturating_sub(dropped * GOLD_POINTS);
//             commands.entity(ship_entity).despawn();
//             if lives.0 > 0 {
//                 lives.0 -= 1;
//                 respawn_timer.0.reset();
//                 next_state.set(GameState::Dead);
//             } else {
//                 next_state.set(GameState::GameOver);
//             }
//             return;
//         }
//     }
// }
