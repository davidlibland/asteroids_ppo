use bevy::prelude::*;
use crate::constants::*;
use crate::components::*;
use crate::utils::wrap_position;

pub fn laser_fire(
    mut commands: Commands,
    keyboard: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut cooldown: ResMut<LaserCooldown>,
    ship_query: Query<(&Transform, &ActivePowerups), With<PlayerShip>>,
    state: Res<State<GameState>>,
) {
    cooldown.0.tick(time.delta());
    if *state.get() != GameState::Playing { return; }
    let Ok((ship_transform, powerups)) = ship_query.get_single() else { return };
    let has_rapid_fire = (powerups.flags & POWERUP_BIT_RAPID_FIRE) != 0;
    let can_fire = if has_rapid_fire {
        cooldown.0.elapsed_secs() >= RAPID_FIRE_COOLDOWN
    } else {
        cooldown.0.finished()
    };
    if keyboard.pressed(KeyCode::Space) && can_fire {
        cooldown.0.reset();
        let forward = ship_transform.rotation * Vec3::Y;
        let tip = ship_transform.translation + forward * 20.0;
        let vel = forward.truncate() * LASER_SPEED;
        commands.spawn((
            Laser { lifetime: LASER_LIFETIME, owner: None },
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

pub fn laser_move(time: Res<Time>, config: Res<SimConfig>, mut query: Query<(&mut Transform, &Velocity), With<Laser>>) {
    let dt = time.delta_secs();
    for (mut transform, vel) in &mut query {
        transform.translation.x += vel.0.x * dt;
        transform.translation.y += vel.0.y * dt;
        wrap_position(&mut transform.translation, config.world_w, config.world_h);
    }
}

pub fn laser_lifetime(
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
