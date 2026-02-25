use bevy::prelude::*;
use rand::Rng;
use crate::constants::*;
use crate::components::*;
use crate::utils::wrap_position;

pub fn polygon_mesh(verts: &[Vec2]) -> Mesh {
    use bevy::render::mesh::{Indices, PrimitiveTopology};
    use bevy::render::render_asset::RenderAssetUsages;

    let positions: Vec<[f32; 3]> = verts.iter().map(|v| [v.x, v.y, 0.0]).collect();
    let n = verts.len();
    // Fan triangulation from vertex 0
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

pub fn spawn_asteroid(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<ColorMaterial>>,
    size: AsteroidSize,
    pos: Vec2,
    vel: Vec2,
) {
    let radius = match size {
        AsteroidSize::Large  => ASTEROID_LARGE_RADIUS,
        AsteroidSize::Medium => ASTEROID_MEDIUM_RADIUS,
        AsteroidSize::Small  => ASTEROID_SMALL_RADIUS,
    };

    let mut rng = rand::thread_rng();
    let segments = match size {
        AsteroidSize::Large  => 10,
        AsteroidSize::Medium => 8,
        AsteroidSize::Small  => 6,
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

pub fn asteroid_move(time: Res<Time>, mut query: Query<(&mut Transform, &Velocity), With<Asteroid>>) {
    let dt = time.delta_secs();
    for (mut transform, vel) in &mut query {
        transform.translation.x += vel.0.x * dt;
        transform.translation.y += vel.0.y * dt;
    }
}

pub fn asteroid_wrap(config: Res<SimConfig>, mut query: Query<&mut Transform, With<Asteroid>>) {
    for mut transform in &mut query {
        wrap_position(&mut transform.translation, config.world_w, config.world_h);
    }
}
