mod asteroid;
mod collision;
mod components;
mod constants;
mod enemy;
mod experiment;
mod game;
mod laser;
mod pickup;
mod rl;
mod ship;
mod ui;
mod utils;

use bevy::prelude::*;
use burn::tensor::backend::Backend;
use burn::module::AutodiffModule;
use burn::optim::AdamConfig;
use std::sync::atomic::AtomicUsize;

use constants::*;
use components::*;
use rl::{AiBackend, RLInner, RLNet, RLOptim, RLResource, TrainBackend};

fn main() {
    let device: <AiBackend as Backend>::Device = Default::default();
    let policy_net = RLNet::<TrainBackend>::new(&device, POLICY_OUTPUT_DIM);
    let value_net  = RLNet::<TrainBackend>::new(&device, 1);
    let policy_optimizer: RLOptim = AdamConfig::new().init();
    let value_optimizer:  RLOptim = AdamConfig::new().init();

    let mut inner = RLInner {
        policy_net: Some(policy_net),
        value_net:  Some(value_net),
        policy_optim: policy_optimizer,
        value_optim:  value_optimizer,
    };

    // Parse --fresh flag: forces a brand-new run ignoring any prior saved state.
    let fresh = std::env::args().any(|a| a == "--fresh");

    // Locate (or create) the run directory and optionally resume saved state.
    let setup = experiment::setup_run(fresh, &mut inner);

    // Shared inference weights: seeded from whatever policy is now in inner
    // (freshly initialised or loaded from disk).
    let initial_inference = inner.policy_net.as_ref().unwrap().valid();
    let inference_policy: std::sync::Arc<std::sync::Mutex<RLNet<AiBackend>>> =
        std::sync::Arc::new(std::sync::Mutex::new(initial_inference));
    let net_generation = std::sync::Arc::new(AtomicUsize::new(0));

    // Bounded channel: game thread sends trajectories, training thread processes them.
    // Capacity of 64 means at most 64 unprocessed deaths queued before we start dropping.
    let (traj_tx, traj_rx) = std::sync::mpsc::sync_channel::<rl::Trajectory>(64);

    rl::spawn_training_thread(
        inner,
        setup.data_buffer,
        traj_rx,
        std::sync::Arc::clone(&inference_policy),
        std::sync::Arc::clone(&net_generation),
        setup.run_dir,
        setup.initial_step,
    );

    let rl_resource = RLResource {
        inference_policy,
        net_generation,
        traj_tx,
        device,
    };

    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Asteroids".into(),
                resolution: (WINDOW_WIDTH, WINDOW_HEIGHT).into(),
                resizable: false,
                ..default()
            }),
            ..default()
        }))
        .init_state::<GameState>()
        .insert_resource(Score(0))
        .insert_resource(TotalEnemyScore(0))
        .insert_resource(Lives(NUM_LIVES))
        .insert_resource(WaveCount(0))
        .insert_resource(RespawnTimer(Timer::from_seconds(RESPAWN_DELAY, TimerMode::Once)))
        .insert_resource(LaserCooldown(Timer::from_seconds(LASER_COOLDOWN, TimerMode::Once)))
        .insert_resource(rl_resource)
        .add_systems(Startup, game::setup)
        .add_systems(OnEnter(GameState::Playing), game::spawn_wave)
        .add_systems(OnEnter(GameState::Dead), game::on_player_death)
        .add_systems(OnEnter(GameState::GameOver), ui::on_game_over)
        .add_systems(
            Update,
            (
                ship::materialize_ships,
                ship::ship_rotation,
                ship::ship_thrust,
                laser::laser_fire,
                laser::laser_move,
                laser::laser_lifetime,
                asteroid::asteroid_move,
                asteroid::asteroid_wrap,
                enemy::enemy_ai_control,
                ship::ship_move,
                enemy::enemy_ship_fire,
                enemy::spawn_enemies,
                pickup::pickup_move,
                pickup::pickup_rotate,
                pickup::powerup_lifetime_tick,
                pickup::ship_powerup_tick,
            )
                .run_if(in_state(GameState::Playing).or(in_state(GameState::Dead))),
        )
        .add_systems(
            Update,
            (
                collision::laser_asteroid_collision,
                collision::laser_enemy_ship_collision,
                collision::ship_asteroid_collision,
                collision::ship_enemy_ship_collision,
                collision::laser_player_ship_collision,
                game::respawn_player,
                ui::update_score_ui,
                ui::update_escore_ui,
                ui::update_lives_ui,
                game::check_wave_clear,
                pickup::player_pickup_collision,
                pickup::enemy_pickup_collision,
            )
                .after(laser::laser_lifetime)
                .run_if(in_state(GameState::Playing).or(in_state(GameState::Dead))),
        )
        .add_systems(
            Update,
            game::game_over_input.run_if(in_state(GameState::GameOver)),
        )
        .add_systems(
            Update,
            rl::record_trajectories
                .after(collision::laser_asteroid_collision)
                .after(collision::laser_player_ship_collision)
                .run_if(in_state(GameState::Playing).or(in_state(GameState::Dead))),
        )
        .run();
}
