use bevy::prelude::*;
use crate::constants::*;
use crate::components::*;
use crate::utils::wrap_position;

pub fn build_ship_mesh() -> Mesh {
    use bevy::render::mesh::{Indices, PrimitiveTopology};
    use bevy::render::render_asset::RenderAssetUsages;
    // Nose up, two wings back
    let verts: Vec<[f32; 3]> = vec![
        [0.0, 18.0, 0.0],    // tip
        [-12.0, -12.0, 0.0], // left wing
        [0.0, -6.0, 0.0],    // tail indent
        [12.0, -12.0, 0.0],  // right wing
    ];
    let indices = vec![0u32, 1, 2, 0, 2, 3];
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD);
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, verts);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

/// Spawn a player ship placeholder; `materialize_ships` will add the mesh next frame.
pub fn spawn_ship(commands: &mut Commands) {
    commands.spawn((
        Ship,
        PlayerShip,
        ActivePowerups::default(),
        Velocity(Vec2::ZERO),
        NeedsShipMesh,
        ShipColor(Color::linear_rgb(0.2, 0.2, 1.0)),
        Transform::from_translation(Vec3::ZERO),
        Visibility::default(),
    ));
}

pub fn spawn_ship_with_mesh(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<ColorMaterial>>,
) {
    let ship_mesh = build_ship_mesh();
    commands.spawn((
        Ship,
        PlayerShip,
        ActivePowerups::default(),
        Velocity(Vec2::ZERO),
        Mesh2d(meshes.add(ship_mesh)),
        MeshMaterial2d(materials.add(ColorMaterial::from(Color::linear_rgb(0.2, 0.2, 1.0)))),
        Transform::from_translation(Vec3::ZERO),
    ));
}

/// Each frame, give any `NeedsShipMesh` entity a real mesh and remove the placeholder.
pub fn materialize_ships(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    query: Query<(Entity, &ShipColor), With<NeedsShipMesh>>,
) {
    for (entity, ship_color) in &query {
        let ship_mesh = build_ship_mesh();
        commands.entity(entity)
            .remove::<NeedsShipMesh>()
            .insert(Mesh2d(meshes.add(ship_mesh)))
            .insert(MeshMaterial2d(materials.add(ColorMaterial::from(ship_color.0))));
    }
}

pub fn ship_rotation(
    keyboard: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut query: Query<&mut Transform, With<PlayerShip>>,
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

pub fn ship_thrust(
    keyboard: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut query: Query<(&Transform, &mut Velocity), With<PlayerShip>>,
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
}

/// Applies velocity and screen-wrapping for every ship (player and enemy).
pub fn ship_move(
    time: Res<Time>,
    config: Res<SimConfig>,
    mut query: Query<(&mut Transform, &Velocity), With<Ship>>,
) {
    let dt = time.delta_secs();
    for (mut transform, vel) in &mut query {
        transform.translation.x += vel.0.x * dt;
        transform.translation.y += vel.0.y * dt;
        wrap_position(&mut transform.translation, config.world_w, config.world_h);
    }
}
