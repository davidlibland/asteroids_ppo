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

/// Runtime simulation configuration, parsed from CLI args.
///
/// `world_w / world_h` are the wrap boundaries for the game world and scale
/// with `n_ships` to maintain constant ship density.  `max_asteroids` and
/// `min_asteroids` scale proportionally to ship count for the same reason.
#[derive(Resource, Clone)]
pub struct SimConfig {
    /// Number of AI enemy ships kept alive at all times.
    pub n_ships: u32,
    /// When true the game window is hidden and the loop runs uncapped.
    pub headless: bool,
    /// World wrap width  (= WINDOW_WIDTH  × sqrt(n_ships / default_ships)).
    pub world_w: f32,
    /// World wrap height (= WINDOW_HEIGHT × sqrt(n_ships / default_ships)).
    pub world_h: f32,
    /// Scaled asteroid cap (= MAX_ASTEROIDS × n_ships / default_ships).
    pub max_asteroids: usize,
    /// Scaled asteroid floor (= MIN_ASTEROIDS × n_ships / default_ships).
    pub min_asteroids: usize,
}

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

/// Identifies the kind of powerup carried by a [`Powerup`] world entity (the pickup
/// that floats around the arena, not the active effect on a ship).
///
/// **Adding a new powerup kind** — see [`ActivePowerups`] for the full checklist.
#[derive(Component, Clone, Copy, Debug)]
pub enum PowerupType {
    RapidFire,
}

/// A floating pickup entity.  When a ship overlaps it the appropriate bit is set on
/// that ship's [`ActivePowerups`] component and the entity is despawned.
#[derive(Component)]
pub struct Powerup {
    pub kind: PowerupType,
    pub lifetime: f32,
}

// ---------------------------------------------------------------------------
// Powerup system
// ---------------------------------------------------------------------------
//
// ## Design
//
// Every ship entity — player and enemy alike — carries an [`ActivePowerups`]
// component.  It contains:
//   • `flags: u8`       — a bitfield indicating which powerups are currently active.
//   • `timers: [f32; 8]` — remaining seconds for the powerup at each bit position.
//
// The `POWERUP_BIT_*` constants below define which bit corresponds to which powerup.
// Bit N is active when `flags & (1 << N) != 0`; its timer lives at `timers[N]`.
//
// Each frame, `pickup::ship_powerup_tick` decrements all active timers and clears
// bits whose timers reach zero.  Powerup-specific side-effects on expiry (e.g.
// resetting an enemy's fire cooldown) are also handled there.
//
// ## Adding a new powerup — checklist
//
// 1. **`PowerupType` variant** (`components.rs`)
//    Add `Foo` to the `PowerupType` enum.
//
// 2. **Bit constant** (`components.rs`)
//    Add `pub const POWERUP_BIT_FOO: u8 = 1 << N;` choosing the next free bit N.
//    Remove or rename `POWERUP_BIT_RESERVED` if you are filling that slot.
//
// 3. **Pickup spawn** (`pickup.rs` → `maybe_spawn_pickup`)
//    Spawn a `Powerup { kind: PowerupType::Foo }` with whatever probability/logic
//    you want.
//
// 4. **Collision handlers** (`pickup.rs`)
//    In both `player_pickup_collision` and `enemy_pickup_collision`, add a match arm:
//    ```rust
//    PowerupType::Foo => {
//        let bit = POWERUP_BIT_FOO.trailing_zeros() as usize;
//        powerups.flags |= POWERUP_BIT_FOO;
//        powerups.timers[bit] = FOO_DURATION; // constant from constants.rs
//        // any immediate effect (reset cooldown, etc.)
//    }
//    ```
//
// 5. **Expiry side-effects** (`pickup.rs` → `ship_powerup_tick`)
//    After the generic timer loop, add a block that detects the bit flipping off and
//    applies any cleanup (e.g. restoring a slower fire-rate timer for enemies):
//    ```rust
//    let foo_expired = (prev_flags & POWERUP_BIT_FOO) != 0
//        && (powerups.flags & POWERUP_BIT_FOO) == 0;
//    if foo_expired { /* cleanup */ }
//    ```
//
// 6. **RL observation** (`rl.rs` + `constants.rs`)
//    The policy network sees each powerup as a separate float (0.0 or 1.0) in the
//    per-object feature vector inside `state_to_flat_vector`.  You must:
//      a. Bump `NET_INPUT_DIM` in `constants.rs` by 1 (update the comment too).
//      b. Extract the new bit in `state_to_flat_vector` and append it to the array
//         literal, keeping the layout comment in sync.
//    ⚠  Changing `NET_INPUT_DIM` invalidates any saved model weights; delete
//       `trajectory_data.yaml` and restart training from scratch.

/// Bit N is set in `flags` when the powerup represented by `POWERUP_BIT_* = 1 << N`
/// is currently active; `timers[N]` holds the remaining seconds.
pub const POWERUP_BIT_RAPID_FIRE: u8 = 1 << 0;
#[allow(unused_variables)]
pub const POWERUP_BIT_RESERVED: u8   = 1 << 1; // placeholder for the next powerup

/// Tracks which powerups are active on a ship entity and how much time each has left.
///
/// Carried by every ship (player **and** enemy).  See the module-level comment block
/// above for the full design and the step-by-step guide to adding new powerups.
#[derive(Component, Default, Clone, Copy)]
pub struct ActivePowerups {
    pub flags:  u8,
    pub timers: [f32; 8],
}
