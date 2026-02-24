use bevy::prelude::*;

// --- States ---

#[derive(States, Debug, Clone, PartialEq, Eq, Hash, Default)]
pub enum GameState {
    #[default]
    Playing,
    Dead,
    GameOver,
}

// --- Resources ---

#[derive(Resource)]
pub struct Score(pub u32);

#[derive(Resource)]
pub struct TotalEnemyScore(pub u32);

#[derive(Resource)]
pub struct Lives(pub u32);

#[derive(Resource)]
pub struct WaveCount(pub u32);

#[derive(Resource)]
pub struct RespawnTimer(pub Timer);

#[derive(Resource)]
pub struct LaserCooldown(pub Timer);

// --- Components ---

/// Base marker on every ship (player and enemy).
#[derive(Component)]
pub struct Ship;

/// Marks the human player's ship specifically.
#[derive(Component)]
pub struct PlayerShip;

/// Marks an AI-controlled enemy ship.
#[derive(Component)]
pub struct EnemyShip;

#[derive(Component)]
pub struct EnemyAI;

#[derive(Component)]
pub struct EnemyScore(pub u32);

#[derive(Component)]
pub struct EnemyFireCooldown(pub Timer);

/// Color used when a ship entity is materialised from a `NeedsShipMesh` placeholder.
#[derive(Component)]
pub struct ShipColor(pub Color);

/// A laser bolt fired by any ship.
///
/// `owner` is `None` for player lasers, or `Some((owner_entity, fired_at_step))` for
/// enemy lasers so that hits can be credited to the correct trajectory.
#[derive(Component)]
pub struct Laser {
    pub lifetime: f32,
    pub owner: Option<(Entity, usize)>,
}

#[derive(Component)]
pub struct Velocity(pub Vec2);

#[derive(Component, Clone, Copy, PartialEq)]
pub enum AsteroidSize {
    Large,
    Medium,
    Small,
}

#[derive(Component)]
pub struct Asteroid {
    pub size: AsteroidSize,
    pub radius: f32,
}

#[derive(Component)]
pub struct ScoreText;

#[derive(Component)]
pub struct TotalEnemyScoreText;

#[derive(Component)]
pub struct LivesText;

#[derive(Component)]
pub struct GameOverText;

/// Placeholder marker: ship exists but mesh hasn't been inserted yet.
/// `materialize_ships` replaces this with a real mesh each frame.
#[derive(Component)]
pub struct NeedsShipMesh;

// --- Pickups ---

#[derive(Component)]
pub struct Gold;

#[derive(Component, Clone, Copy, Debug)]
pub enum PowerupType {
    RapidFire,
}

#[derive(Component)]
pub struct Powerup {
    pub kind: PowerupType,
}

/// Remaining rapid-fire time (seconds) on an enemy ship.
#[derive(Component)]
pub struct EnemyRapidFire(pub f32);

/// Remaining rapid-fire time (seconds) for the player.
#[derive(Resource, Default)]
pub struct PlayerRapidFire(pub f32);
