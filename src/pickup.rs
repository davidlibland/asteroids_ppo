use bevy::prelude::*;
use rand::Rng;
use std::collections::HashSet;
use crate::constants::*;
use crate::components::*;
use crate::utils::wrap_position;

// --- Spawn helpers ---

pub fn spawn_gold(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<ColorMaterial>>,
    pos: Vec2,
    vel: Vec2,
) {
    commands.spawn((
        Gold,
        Velocity(vel),
        Mesh2d(meshes.add(Circle::new(7.0))),
        MeshMaterial2d(materials.add(ColorMaterial::from(Color::linear_rgb(1.0, 0.85, 0.0)))),
        Transform::from_translation(pos.extend(0.5)),
    ));
}

pub fn spawn_powerup(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<ColorMaterial>>,
    pos: Vec2,
    vel: Vec2,
    kind: PowerupType,
) {
    commands.spawn((
        Powerup { kind },
        Velocity(vel),
        Mesh2d(meshes.add(Rectangle::new(14.0, 14.0))),
        MeshMaterial2d(materials.add(ColorMaterial::from(Color::linear_rgb(0.1, 0.5, 1.0)))),
        Transform::from_translation(pos.extend(0.5)),
    ));
}

// --- Systems ---

/// Slowly drifts and wraps all pickups so they stay on screen.
pub fn pickup_move(
    time: Res<Time>,
    mut query: Query<(&mut Transform, &Velocity), Or<(With<Gold>, With<Powerup>)>>,
) {
    let dt = time.delta_secs();
    for (mut transform, vel) in &mut query {
        transform.translation.x += vel.0.x * dt;
        transform.translation.y += vel.0.y * dt;
        wrap_position(&mut transform.translation);
    }
}

/// Rotates powerup squares for visual flair.
pub fn pickup_rotate(time: Res<Time>, mut query: Query<&mut Transform, With<Powerup>>) {
    let dt = time.delta_secs();
    for mut transform in &mut query {
        transform.rotate_z(2.5 * dt);
    }
}

/// Ticks down the player's rapid-fire timer.
pub fn player_rapid_fire_tick(time: Res<Time>, mut rapid_fire: ResMut<PlayerRapidFire>) {
    if rapid_fire.0 > 0.0 {
        rapid_fire.0 = (rapid_fire.0 - time.delta_secs()).max(0.0);
    }
}

/// Player ship collects gold and powerups.
pub fn player_pickup_collision(
    mut commands: Commands,
    mut score: ResMut<Score>,
    mut rapid_fire: ResMut<PlayerRapidFire>,
    mut laser_cooldown: ResMut<LaserCooldown>,
    gold_query: Query<(Entity, &Transform), With<Gold>>,
    powerup_query: Query<(Entity, &Transform, &Powerup)>,
    ship_query: Query<&Transform, (With<PlayerShip>, Without<NeedsShipMesh>)>,
) {
    let Ok(ship_tf) = ship_query.get_single() else { return };
    let spos = ship_tf.translation.truncate();

    for (gold_entity, gold_tf) in &gold_query {
        if spos.distance(gold_tf.translation.truncate()) < PICKUP_RADIUS {
            score.0 += GOLD_POINTS;
            commands.entity(gold_entity).despawn();
        }
    }

    for (powerup_entity, powerup_tf, powerup) in &powerup_query {
        if spos.distance(powerup_tf.translation.truncate()) < PICKUP_RADIUS {
            match powerup.kind {
                PowerupType::RapidFire => {
                    rapid_fire.0 = RAPID_FIRE_DURATION;
                    laser_cooldown.0.reset();
                }
            }
            commands.entity(powerup_entity).despawn();
        }
    }
}

/// Enemy ships collect gold and powerups. Each pickup is claimed by at most one ship per frame.
pub fn enemy_pickup_collision(
    mut commands: Commands,
    mut tot_enemy_score: ResMut<TotalEnemyScore>,
    gold_query: Query<(Entity, &Transform), With<Gold>>,
    powerup_query: Query<(Entity, &Transform, &Powerup)>,
    mut enemy_query: Query<(Entity, &Transform, &mut EnemyScore, &mut EnemyFireCooldown), With<EnemyShip>>,
) {
    let mut claimed_gold: HashSet<Entity> = HashSet::new();
    let mut claimed_powerups: HashSet<Entity> = HashSet::new();

    for (enemy_entity, enemy_tf, mut enemy_score, mut fire_cooldown) in &mut enemy_query {
        let epos = enemy_tf.translation.truncate();

        for (gold_entity, gold_tf) in &gold_query {
            if claimed_gold.contains(&gold_entity) { continue; }
            if epos.distance(gold_tf.translation.truncate()) < PICKUP_RADIUS {
                claimed_gold.insert(gold_entity);
                enemy_score.0 += GOLD_POINTS;
                tot_enemy_score.0 += GOLD_POINTS;
                commands.entity(gold_entity).despawn();
            }
        }

        for (powerup_entity, powerup_tf, powerup) in &powerup_query {
            if claimed_powerups.contains(&powerup_entity) { continue; }
            if epos.distance(powerup_tf.translation.truncate()) < PICKUP_RADIUS {
                claimed_powerups.insert(powerup_entity);
                match powerup.kind {
                    PowerupType::RapidFire => {
                        *fire_cooldown = EnemyFireCooldown(
                            Timer::from_seconds(RAPID_FIRE_COOLDOWN, TimerMode::Repeating),
                        );
                        commands.entity(enemy_entity).insert(EnemyRapidFire(RAPID_FIRE_DURATION));
                    }
                }
                commands.entity(powerup_entity).despawn();
            }
        }
    }
}

/// Called when a small asteroid is destroyed; randomly drops gold or a powerup.
pub fn maybe_spawn_pickup(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<ColorMaterial>>,
    pos: Vec2,
    vel: Vec2,
) {
    let mut rng = rand::thread_rng();
    if rng.gen_range(0.0..1.0_f32) >= SMALL_ASTEROID_PICKUP_CHANCE {
        return;
    }
    if rng.gen_range(0.0..1.0_f32) < 0.5 {
        spawn_gold(commands, meshes, materials, pos, vel);
    } else {
        spawn_powerup(commands, meshes, materials, pos, vel, PowerupType::RapidFire);
    }
}
