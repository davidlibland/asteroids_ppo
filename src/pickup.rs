use crate::components::*;
use crate::constants::*;
use crate::rl::Trajectory;
use crate::utils::wrap_position;
use bevy::prelude::*;
use rand::Rng;
use std::collections::HashSet;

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

/// Spawn 0..=min(MAX_GOLD_FROM_SHIP, ship_score/GOLD_POINTS) gold pieces at `pos`.
/// Returns the number of gold pieces spawned (for score deduction on the player).
pub fn spawn_gold_drops(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<ColorMaterial>>,
    pos: Vec2,
    ship_score: u32,
) -> u32 {
    let max_drops = (ship_score / GOLD_POINTS).min(MAX_GOLD_FROM_SHIP);
    if max_drops == 0 {
        return 0;
    }
    let mut rng = rand::thread_rng();
    let count = rng.gen_range(0..=max_drops);
    for _ in 0..count {
        let angle = rng.gen_range(0.0..std::f32::consts::TAU);
        let speed = rng.gen_range(20.0..60.0_f32);
        let vel = Vec2::new(angle.cos(), angle.sin()) * speed;
        spawn_gold(commands, meshes, materials, pos, vel);
    }
    count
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
        Powerup {
            kind,
            lifetime: POWER_UP_LIFETIME,
        },
        Velocity(vel),
        Mesh2d(meshes.add(Rectangle::new(14.0, 14.0))),
        MeshMaterial2d(materials.add(ColorMaterial::from(Color::linear_rgb(0.1, 0.5, 1.0)))),
        Transform::from_translation(pos.extend(0.5)),
        Visibility::Visible,
    ));
}

// --- Systems ---

/// Slowly drifts and wraps all pickups so they stay on screen.
pub fn pickup_move(
    time: Res<Time>,
    config: Res<SimConfig>,
    mut query: Query<(&mut Transform, &Velocity), Or<(With<Gold>, With<Powerup>)>>,
) {
    let dt = time.delta_secs();
    for (mut transform, vel) in &mut query {
        transform.translation.x += vel.0.x * dt;
        transform.translation.y += vel.0.y * dt;
        wrap_position(&mut transform.translation, config.world_w, config.world_h);
    }
}

/// Rotates powerup squares for visual flair.
pub fn pickup_rotate(time: Res<Time>, mut query: Query<&mut Transform, With<Powerup>>) {
    let dt = time.delta_secs();
    for mut transform in &mut query {
        transform.rotate_z(2.5 * dt);
    }
}

/// Counts down each floating powerup's lifetime; blinks it during the final 1.5 s and
/// despawns it when the timer expires.
pub fn powerup_lifetime_tick(
    time: Res<Time>,
    mut commands: Commands,
    mut query: Query<(Entity, &mut Powerup, &mut Visibility)>,
) {
    let dt = time.delta_secs();
    for (entity, mut powerup, mut vis) in &mut query {
        powerup.lifetime -= dt;
        if powerup.lifetime <= 0.0 {
            commands.entity(entity).despawn();
        } else if powerup.lifetime < POWER_UP_BLINK_START {
            // 8 Hz blink: alternate every 0.125 s based on remaining lifetime
            let blink_on = (powerup.lifetime * 8.0) as u32 % 2 == 0;
            *vis = if blink_on {
                Visibility::Visible
            } else {
                Visibility::Hidden
            };
        } else {
            *vis = Visibility::Visible;
        }
    }
}

/// Ticks all active powerup timers on every ship; clears bits whose timers reach zero.
///
/// This is the single place where powerup *expiry* side-effects are handled.  The
/// generic part (decrement → clear) runs for all bits automatically.  Powerup-specific
/// cleanup lives in the named blocks below (currently just rapid-fire cooldown reset).
///
/// When adding a new powerup, add a corresponding `let foo_expired = …` block here
/// and apply whatever cleanup the powerup needs on expiry.  See the [`ActivePowerups`]
/// doc block in `components.rs` for the full checklist.
pub fn ship_powerup_tick(
    time: Res<Time>,
    mut query: Query<(&mut ActivePowerups, Option<&mut EnemyFireCooldown>)>,
) {
    let dt = time.delta_secs();
    let mut rng = rand::thread_rng();
    for (mut powerups, maybe_cooldown) in &mut query {
        let prev_flags = powerups.flags;
        for bit in 0..8u8 {
            if powerups.flags & (1 << bit) != 0 {
                powerups.timers[bit as usize] -= dt;
                if powerups.timers[bit as usize] <= 0.0 {
                    powerups.timers[bit as usize] = 0.0;
                    powerups.flags &= !(1 << bit);
                }
            }
        }
        // Side-effect: restore enemy fire-cooldown when rapid fire expires.
        let rapid_expired = (prev_flags & POWERUP_BIT_RAPID_FIRE) != 0
            && (powerups.flags & POWERUP_BIT_RAPID_FIRE) == 0;
        if rapid_expired {
            if let Some(mut cooldown) = maybe_cooldown {
                let normal_secs = rng.gen_range(ENEMY_FIRE_COOLDOWN_MIN..ENEMY_FIRE_COOLDOWN_MAX);
                *cooldown =
                    EnemyFireCooldown(Timer::from_seconds(normal_secs, TimerMode::Repeating));
            }
        }
    }
}

/// Player ship collects gold and powerups.
pub fn player_pickup_collision(
    mut commands: Commands,
    mut score: ResMut<Score>,
    mut laser_cooldown: ResMut<LaserCooldown>,
    gold_query: Query<(Entity, &Transform), With<Gold>>,
    powerup_query: Query<(Entity, &Transform, &Powerup)>,
    mut ship_query: Query<
        (&Transform, &mut ActivePowerups),
        (With<PlayerShip>, Without<NeedsShipMesh>),
    >,
) {
    let Ok((ship_tf, mut ship_powerups)) = ship_query.get_single_mut() else {
        return;
    };
    let spos = ship_tf.translation.truncate();

    for (gold_entity, gold_tf) in &gold_query {
        if spos.distance(gold_tf.translation.truncate()) < PICKUP_RADIUS + ENEMY_SHIP_RADIUS {
            score.0 += GOLD_POINTS;
            commands.entity(gold_entity).despawn();
        }
    }

    for (powerup_entity, powerup_tf, powerup) in &powerup_query {
        if spos.distance(powerup_tf.translation.truncate()) < PICKUP_RADIUS + ENEMY_SHIP_RADIUS {
            match powerup.kind {
                PowerupType::RapidFire => {
                    let bit = POWERUP_BIT_RAPID_FIRE.trailing_zeros() as usize;
                    ship_powerups.flags |= POWERUP_BIT_RAPID_FIRE;
                    ship_powerups.timers[bit] = RAPID_FIRE_DURATION;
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
    mut enemy_query: Query<
        (
            &Transform,
            &mut EnemyScore,
            &mut EnemyFireCooldown,
            &mut ActivePowerups,
            &mut Trajectory,
        ),
        With<EnemyShip>,
    >,
) {
    let mut claimed_gold: HashSet<Entity> = HashSet::new();
    let mut claimed_powerups: HashSet<Entity> = HashSet::new();

    for (enemy_tf, mut enemy_score, mut fire_cooldown, mut enemy_powerups, mut traj) in
        &mut enemy_query
    {
        let epos = enemy_tf.translation.truncate();

        for (gold_entity, gold_tf) in &gold_query {
            if claimed_gold.contains(&gold_entity) {
                continue;
            }
            if epos.distance(gold_tf.translation.truncate()) < PICKUP_RADIUS + ENEMY_SHIP_RADIUS {
                claimed_gold.insert(gold_entity);
                enemy_score.0 += GOLD_POINTS;
                tot_enemy_score.0 += GOLD_POINTS;
                commands.entity(gold_entity).despawn();
                // Credit the reward to the step that moved into the pickup.
                if let Some(r) = traj.rewards.last_mut() {
                    *r += GOLD_POINTS as i32;
                }
            }
        }

        for (powerup_entity, powerup_tf, powerup) in &powerup_query {
            if claimed_powerups.contains(&powerup_entity) {
                continue;
            }
            if epos.distance(powerup_tf.translation.truncate()) < PICKUP_RADIUS + ENEMY_SHIP_RADIUS
            {
                claimed_powerups.insert(powerup_entity);
                match powerup.kind {
                    PowerupType::RapidFire => {
                        let bit = POWERUP_BIT_RAPID_FIRE.trailing_zeros() as usize;
                        enemy_powerups.flags |= POWERUP_BIT_RAPID_FIRE;
                        enemy_powerups.timers[bit] = RAPID_FIRE_DURATION;
                        *fire_cooldown = EnemyFireCooldown(Timer::from_seconds(
                            RAPID_FIRE_COOLDOWN,
                            TimerMode::Repeating,
                        ));
                    }
                }
                commands.entity(powerup_entity).despawn();
                // Credit a fixed reward for collecting a powerup.
                if let Some(r) = traj.rewards.last_mut() {
                    *r += POWERUP_REWARD;
                }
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
        spawn_powerup(
            commands,
            meshes,
            materials,
            pos,
            vel,
            PowerupType::RapidFire,
        );
    }
}
