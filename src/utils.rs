use bevy::prelude::*;
use rand::Rng;

pub fn wrap_position(pos: &mut Vec3, w: f32, h: f32) {
    let hw = w / 2.0;
    let hh = h / 2.0;
    if pos.x >  hw { pos.x -= w; }
    if pos.x < -hw { pos.x += w; }
    if pos.y >  hh { pos.y -= h; }
    if pos.y < -hh { pos.y += h; }
}

pub fn random_edge_position(w: f32, h: f32) -> Vec2 {
    let mut rng = rand::thread_rng();
    let side = rng.gen_range(0..4);
    let hw = w / 2.0;
    let hh = h / 2.0;
    match side {
        0 => Vec2::new(rng.gen_range(-hw..hw),  hh),
        1 => Vec2::new(rng.gen_range(-hw..hw), -hh),
        2 => Vec2::new(-hw, rng.gen_range(-hh..hh)),
        _ => Vec2::new( hw, rng.gen_range(-hh..hh)),
    }
}

pub fn random_velocity(speed: f32) -> Vec2 {
    let mut rng = rand::thread_rng();
    let angle = rng.gen_range(0.0_f32..std::f32::consts::TAU);
    Vec2::new(angle.cos(), angle.sin()) * speed
}
