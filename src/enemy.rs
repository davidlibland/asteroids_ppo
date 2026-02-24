use bevy::prelude::*;
use rand::Rng;
use crate::constants::*;
use crate::components::*;
use crate::utils::{random_edge_position, random_velocity};
use crate::ship::build_ship_mesh;
use crate::rl::{Action, LaserAction, Trajectory, ThrustAction, TurnAction};

pub fn spawn_enemy_ship(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<ColorMaterial>>,
    pos: Vec2,
    vel: Vec2,
) {
    let ship_mesh = build_ship_mesh();
    // Rotate ship to face its direction of travel (mesh forward = +Y)
    let angle = f32::atan2(-vel.x, vel.y);
    let mut rng = rand::thread_rng();
    let cooldown_secs = rng.gen_range(ENEMY_FIRE_COOLDOWN_MIN..ENEMY_FIRE_COOLDOWN_MAX);
    commands.spawn((
        Ship,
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

/// Ticks down rapid-fire duration on enemies; restores normal cooldown when it expires.
pub fn enemy_rapid_fire_tick(
    mut commands: Commands,
    time: Res<Time>,
    mut query: Query<(Entity, &mut EnemyRapidFire, &mut EnemyFireCooldown)>,
) {
    let dt = time.delta_secs();
    let mut rng = rand::thread_rng();
    for (entity, mut rf, mut cooldown) in &mut query {
        rf.0 -= dt;
        if rf.0 <= 0.0 {
            let normal_secs = rng.gen_range(ENEMY_FIRE_COOLDOWN_MIN..ENEMY_FIRE_COOLDOWN_MAX);
            *cooldown = EnemyFireCooldown(Timer::from_seconds(normal_secs, TimerMode::Repeating));
            commands.entity(entity).remove::<EnemyRapidFire>();
        }
    }
}

pub fn spawn_enemies(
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

pub fn enemy_ai_control(
    time: Res<Time>,
    state: Res<State<GameState>>,
    mut query: Query<(Entity, &mut Transform, &mut Velocity, &Trajectory), With<EnemyAI>>,
) {
    if *state.get() != GameState::Playing { return; }
    for (_enemy_entity, mut transform, mut vel, trajectory) in &mut query {
        let current_action: Option<&Action> = trajectory.actions.last();
        let dt = time.delta_secs();

        if let Some(a) = current_action {
            match a.turn {
                TurnAction::Left  => transform.rotate_z(SHIP_ROTATION_SPEED * dt),
                TurnAction::Right => transform.rotate_z(-SHIP_ROTATION_SPEED * dt),
                TurnAction::None  => {}
            }
            match a.thrust {
                ThrustAction::On => {
                    let forward = transform.rotation * Vec3::Y;
                    vel.0 += forward.truncate() * SHIP_THRUST * dt;
                }
                ThrustAction::Off => {}
            }
            vel.0 *= SHIP_DRAG.powf(dt * 60.0);
            if vel.0.length() > SHIP_MAX_SPEED {
                vel.0 = vel.0.normalize() * SHIP_MAX_SPEED;
            }
        }
    }
}

pub fn enemy_ship_fire(
    mut commands: Commands,
    time: Res<Time>,
    state: Res<State<GameState>>,
    mut query: Query<(Entity, &Transform, &mut EnemyFireCooldown, &Trajectory), With<EnemyShip>>,
) {
    if *state.get() != GameState::Playing { return; }
    for (enemy_entity, transform, mut cooldown, trajectory) in &mut query {
        cooldown.0.tick(time.delta());
        let should_fire = trajectory.actions.last().map_or(false, |a| match a.laser {
            LaserAction::Fire => true,
            LaserAction::None => false,
        });
        if cooldown.0.just_finished() && should_fire {
            let forward = transform.rotation * Vec3::Y;
            let tip = transform.translation + forward * 20.0;
            let vel = forward.truncate() * LASER_SPEED;
            // actions.last() is Some here (checked above), so len() >= 1.
            let fired_at_step = trajectory.actions.len() - 1;
            commands.spawn((
                Laser { lifetime: LASER_LIFETIME, owner: Some((enemy_entity, fired_at_step)) },
                Velocity(vel),
                Transform::from_translation(tip).with_rotation(transform.rotation),
                Sprite {
                    color: Color::srgb(0.3, 1.0, 0.3), // Green, distinct from player yellow
                    custom_size: Some(Vec2::new(3.0, 12.0)),
                    ..default()
                },
            ));
        }
    }
}
