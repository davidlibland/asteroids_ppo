mod asteroid;
mod collision;
mod components;
mod constants;
mod enemy;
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
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::fs;

use constants::*;
use components::*;
use rl::{AiBackend, RLInner, RLNet, RLOptim, RLResource, StateActionReward, TrainBackend};

fn main() {
    let device: <AiBackend as Backend>::Device = Default::default();
    let policy_net = RLNet::<TrainBackend>::new(&device, POLICY_OUTPUT_DIM);
    let value_net  = RLNet::<TrainBackend>::new(&device, 1);
    let policy_optimizer: RLOptim = AdamConfig::new().init();
    let value_optimizer:  RLOptim = AdamConfig::new().init();

    fs::create_dir_all(RUN_DIR).ok();
    let log_dir = rl::next_run_dir(RUN_DIR);

    // Pre-load any saved trajectory data so training resumes with prior experience.
    let mut data_buffer: VecDeque<StateActionReward> = VecDeque::with_capacity(MAX_TRAJECTORY_LENGTH);
    if let Ok(raw) = fs::read_to_string("trajectory_data.yaml") {
        if let Ok(traj_list) = serde_yaml::from_str::<Vec<StateActionReward>>(&raw) {
            data_buffer.extend(traj_list);
            if data_buffer.len() > MAX_TRAJECTORY_LENGTH {
                let drain_len = data_buffer.len() - MAX_TRAJECTORY_LENGTH;
                data_buffer.drain(..drain_len);
            }
        }
    }

    // Build RLInner with fresh nets, then try to overwrite them with saved weights.
    let mut inner = RLInner {
        policy_net: Some(policy_net),
        value_net:  Some(value_net),
        policy_optim: policy_optimizer,
        value_optim:  value_optimizer,
    };
    rl::try_load_rlinner(&mut inner);

    // Shared inference weights: seed from whatever policy is now in inner
    // (freshly initialised or just loaded from disk).
    let initial_inference = inner.policy_net.as_ref().unwrap().valid();
    let inference_policy: Arc<Mutex<RLNet<AiBackend>>> = Arc::new(Mutex::new(initial_inference));

    // Bounded channel: game thread sends trajectories, training thread processes them.
    // Capacity of 64 means at most 64 unprocessed deaths queued before we start dropping.
    let (traj_tx, traj_rx) = std::sync::mpsc::sync_channel::<rl::Trajectory>(64);

    rl::spawn_training_thread(inner, data_buffer, traj_rx, Arc::clone(&inference_policy), log_dir);

    let rl_resource = RLResource {
        inference_policy,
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
