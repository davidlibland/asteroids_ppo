pub const WINDOW_WIDTH: f32 = 1200.0;
pub const WINDOW_HEIGHT: f32 = 800.0;
pub const SHIP_ROTATION_SPEED: f32 = 3.0;
pub const SHIP_THRUST: f32 = 200.0;
pub const SHIP_DRAG: f32 = 0.98;
pub const SHIP_MAX_SPEED: f32 = 400.0;
pub const LASER_SPEED: f32 = 500.0;
pub const LASER_LIFETIME: f32 = 1.2;
pub const LASER_COOLDOWN: f32 = 0.25;
pub const RESPAWN_DELAY: f32 = 2.0;
pub const NUM_LIVES: u32 = 10000;

// Asteroid sizes
pub const ASTEROID_LARGE_RADIUS: f32 = 45.0;
pub const ASTEROID_MEDIUM_RADIUS: f32 = 22.0;
pub const ASTEROID_SMALL_RADIUS: f32 = 10.0;
pub const ASTEROID_LARGE_SPEED: f32 = 0.0;
pub const ASTEROID_MEDIUM_SPEED: f32 = 5.0;
pub const ASTEROID_SMALL_SPEED: f32 = 10.0;
pub const ASTEROID_LARGE_POINTS: u32 = 20;
pub const ASTEROID_MEDIUM_POINTS: u32 = 10;
pub const ASTEROID_SMALL_POINTS: u32 = 5;
pub const INITIAL_ASTEROIDS: u32 = 4;
pub const MAX_ASTEROIDS: usize = 50;
pub const MIN_ASTEROIDS: usize = 5;
pub const INITIAL_ENEMY_SHIPS: u32 = 4;
pub const ENEMY_SHIP_POINTS: u32 = 5;
pub const ENEMY_SHIP_SPEED: f32 = 120.0;
pub const ENEMY_SHIP_RADIUS: f32 = 10.0;
pub const ENEMY_FIRE_COOLDOWN_MIN: f32 = 1.5;
pub const ENEMY_FIRE_COOLDOWN_MAX: f32 = 3.0;
pub const LASER_RADIUS: f32 = 1.0;

// Pickups
pub const GOLD_POINTS: u32 = 200;
pub const MAX_GOLD_FROM_SHIP: u32 = 5;
pub const PICKUP_RADIUS: f32 = 7.0;
pub const POWER_UP_LIFETIME: f32 = 5.0;
pub const POWER_UP_BLINK_START: f32 = 1.5;
pub const SMALL_ASTEROID_PICKUP_CHANCE: f32 = 0.3;
pub const RAPID_FIRE_DURATION: f32 = 8.0;
pub const RAPID_FIRE_COOLDOWN: f32 = 0.08;
pub const POWERUP_REWARD: i32 = 50;

// Per-stream input dims for the split-encoder architecture.
// Object stream: relative pos(2) + relative vel(2) + one-hot kind(4).
// Self stream:   own speed(1) + laser cooldown(1) + powerup bits(2).
// These must sum to NET_INPUT_DIM when object rows are packed as:
//   [pos(0-1), vel(2-3), self_feats(4-7), kind(8-11)]
pub const OBJECT_INPUT_DIM: usize = 14; // pos(2) + vel(2) + inv_dist(1) + aim(2), laser_focus(1) + ship_focus(1) + kind(5)
pub const SELF_INPUT_DIM: usize = 5; // vel(2) + laser_cd(1) + powerup(2)

// Policy network fixed dimensions (determined by game state encoding and action space;
// not tuneable without changing the input/output format).
pub const NET_INPUT_DIM: usize = OBJECT_INPUT_DIM + SELF_INPUT_DIM; // 2 (pos) + 2 (vel) + 1 (own speed) + 1 (laser cooldown) + 2 (powerup bits) + 5 (one-hot kind)
pub const POLICY_OUTPUT_DIM: usize = 7; // 3 (turn) + 2 (thrust) + 2 (laser)
