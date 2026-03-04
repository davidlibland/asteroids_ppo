mod asteroid;
mod collision;
mod components;
mod config;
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
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::module::AutodiffModule;
use burn::optim::AdamConfig;
use burn::optim::decay::WeightDecayConfig;
use clap::Parser;
use std::sync::atomic::AtomicUsize;

use config::{Cli, DeviceChoice, load_config};
use constants::*;
use components::*;
use rl::{
    CpuInferBackend, CpuTrainBackend, GpuInferBackend, GpuTrainBackend,
    InferenceNet, RLInner, RLNet, RLResource,
};

fn main() {
    let cli = Cli::parse();
    let hp = load_config(&cli);

    println!("Running with hparams{hp}");

    // ── Inference-only mode ────────────────────────────────────────────────
    if cli.infer {
        let n_ships: u32 = cli.ships.unwrap_or(INITIAL_ENEMY_SHIPS);
        let run_dir = experiment::find_latest_run_dir();
        if let Some(ref dir) = run_dir {
            println!("[infer] Loading latest model from {dir}");
        } else {
            println!("[infer] No saved run found; using random weights.");
        }
        let infer_net = match hp.infer_device {
            DeviceChoice::Cpu => {
                let net = run_dir
                    .as_deref()
                    .and_then(|d| rl::load_policy_net_from_dir_cpu(d, hp.net_hidden_dim))
                    .unwrap_or_else(|| {
                        let device: <CpuInferBackend as burn::tensor::backend::Backend>::Device = Default::default();
                        RLNet::<CpuInferBackend>::new(&device, hp.net_hidden_dim, POLICY_OUTPUT_DIM)
                    });
                InferenceNet::Cpu(net)
            }
            DeviceChoice::Gpu => {
                let net = run_dir
                    .as_deref()
                    .and_then(|d| rl::load_policy_net_from_dir_gpu(d, hp.net_hidden_dim))
                    .unwrap_or_else(|| {
                        let device: <GpuInferBackend as burn::tensor::backend::Backend>::Device = Default::default();
                        RLNet::<GpuInferBackend>::new(&device, hp.net_hidden_dim, POLICY_OUTPUT_DIM)
                    });
                InferenceNet::Gpu(net)
            }
        };
        launch_infer_app(infer_net, n_ships, hp);
        return;
    }

    // ── Training mode ─────────────────────────────────────────────────────
    let headless = cli.headless;
    let fresh    = cli.fresh;
    let n_ships: u32 = cli.ships.unwrap_or(if headless { 32 } else { INITIAL_ENEMY_SHIPS });

    match (hp.train_device, hp.infer_device) {
        (DeviceChoice::Gpu, DeviceChoice::Gpu) => {
            let device: <GpuTrainBackend as Backend>::Device = Default::default();
            let policy_net = RLNet::<GpuTrainBackend>::new(&device, hp.net_hidden_dim, POLICY_OUTPUT_DIM);
            let value_net  = RLNet::<GpuTrainBackend>::new(&device, hp.net_hidden_dim, 1);
            let wd = WeightDecayConfig::new(hp.weight_decay as f32);
            let inner: RLInner<GpuTrainBackend> = RLInner {
                policy_net: Some(policy_net),
                value_net:  Some(value_net),
                policy_optim: AdamConfig::new().with_weight_decay(Some(wd.clone())).init(),
                value_optim:  AdamConfig::new().with_weight_decay(Some(wd)).init(),
            };
            let infer_net = InferenceNet::Gpu(inner.policy_net.as_ref().unwrap().valid());
            launch_app(inner, infer_net, headless, fresh, n_ships, hp);
        }
        (DeviceChoice::Gpu, DeviceChoice::Cpu) => {
            let device: <GpuTrainBackend as Backend>::Device = Default::default();
            let policy_net = RLNet::<GpuTrainBackend>::new(&device, hp.net_hidden_dim, POLICY_OUTPUT_DIM);
            let value_net  = RLNet::<GpuTrainBackend>::new(&device, hp.net_hidden_dim, 1);
            let wd = WeightDecayConfig::new(hp.weight_decay as f32);
            let inner: RLInner<GpuTrainBackend> = RLInner {
                policy_net: Some(policy_net),
                value_net:  Some(value_net),
                policy_optim: AdamConfig::new().with_weight_decay(Some(wd.clone())).init(),
                value_optim:  AdamConfig::new().with_weight_decay(Some(wd)).init(),
            };
            let bytes = rl::net_to_bytes(inner.policy_net.as_ref().unwrap().valid());
            let infer_net = InferenceNet::Cpu(rl::net_from_bytes_cpu(bytes, hp.net_hidden_dim));
            launch_app(inner, infer_net, headless, fresh, n_ships, hp);
        }
        (DeviceChoice::Cpu, DeviceChoice::Gpu) => {
            let device: <CpuTrainBackend as Backend>::Device = Default::default();
            let policy_net = RLNet::<CpuTrainBackend>::new(&device, hp.net_hidden_dim, POLICY_OUTPUT_DIM);
            let value_net  = RLNet::<CpuTrainBackend>::new(&device, hp.net_hidden_dim, 1);
            let wd = WeightDecayConfig::new(hp.weight_decay as f32);
            let inner: RLInner<CpuTrainBackend> = RLInner {
                policy_net: Some(policy_net),
                value_net:  Some(value_net),
                policy_optim: AdamConfig::new().with_weight_decay(Some(wd.clone())).init(),
                value_optim:  AdamConfig::new().with_weight_decay(Some(wd)).init(),
            };
            let bytes = rl::net_to_bytes(inner.policy_net.as_ref().unwrap().valid());
            let infer_net = InferenceNet::Gpu(rl::net_from_bytes_gpu(bytes, hp.net_hidden_dim));
            launch_app(inner, infer_net, headless, fresh, n_ships, hp);
        }
        (DeviceChoice::Cpu, DeviceChoice::Cpu) => {
            let device: <CpuTrainBackend as Backend>::Device = Default::default();
            let policy_net = RLNet::<CpuTrainBackend>::new(&device, hp.net_hidden_dim, POLICY_OUTPUT_DIM);
            let value_net  = RLNet::<CpuTrainBackend>::new(&device, hp.net_hidden_dim, 1);
            let wd = WeightDecayConfig::new(hp.weight_decay as f32);
            let inner: RLInner<CpuTrainBackend> = RLInner {
                policy_net: Some(policy_net),
                value_net:  Some(value_net),
                policy_optim: AdamConfig::new().with_weight_decay(Some(wd.clone())).init(),
                value_optim:  AdamConfig::new().with_weight_decay(Some(wd)).init(),
            };
            let infer_net = InferenceNet::Cpu(inner.policy_net.as_ref().unwrap().valid());
            launch_app(inner, infer_net, headless, fresh, n_ships, hp);
        }
    }
}

fn launch_app<B>(
    mut inner: RLInner<B>,
    initial_infer_net: InferenceNet,
    headless: bool,
    fresh: bool,
    n_ships: u32,
    hp: config::HyperParams,
) where
    B: AutodiffBackend + Send + 'static,
    <B as Backend>::Device: Default + Send + Sync,
    B::InnerBackend: Backend + Send + Sync + 'static,
    <B::InnerBackend as Backend>::Device: Default + Send + Sync,
{
    let setup = experiment::setup_run(fresh, &mut inner, &hp);

    let inference_policy = std::sync::Arc::new(std::sync::Mutex::new(initial_infer_net));
    let net_generation = std::sync::Arc::new(AtomicUsize::new(0));
    let (traj_tx, traj_rx) = std::sync::mpsc::sync_channel::<rl::Trajectory>(64);

    rl::spawn_training_thread(
        inner,
        setup.data_buffer,
        traj_rx,
        std::sync::Arc::clone(&inference_policy),
        std::sync::Arc::clone(&net_generation),
        setup.run_dir,
        setup.initial_step,
        hp.clone(),
    );

    let rl_resource = RLResource { inference_policy, net_generation, traj_tx };
    build_and_run_app(rl_resource, headless, n_ships, hp, true);
}

fn launch_infer_app(infer_net: InferenceNet, n_ships: u32, hp: config::HyperParams) {
    let inference_policy = std::sync::Arc::new(std::sync::Mutex::new(infer_net));
    let net_generation = std::sync::Arc::new(AtomicUsize::new(0));
    // Dummy channel — sends silently fail (try_send returns Full; .ok() drops it).
    // _traj_rx must stay alive for the duration of the app so the sender isn't disconnected.
    let (traj_tx, _traj_rx) = std::sync::mpsc::sync_channel::<rl::Trajectory>(0);
    let rl_resource = RLResource { inference_policy, net_generation, traj_tx };
    build_and_run_app(rl_resource, false, n_ships, hp, true);
}

/// Shared Bevy app builder.  Both training and inference-only modes call this.
///
/// `headless`             — invisible window + uncapped framerate (training only).
/// `record_trajectories`  — always `true`; kept as a param in case we ever want
///                          to disable it.  In infer mode, sends are silently dropped.
fn build_and_run_app(
    rl_resource: RLResource,
    headless: bool,
    n_ships: u32,
    hp: config::HyperParams,
    record_trajectories: bool,
) {
    let r = n_ships as f32 / INITIAL_ENEMY_SHIPS as f32;
    let world_w = WINDOW_WIDTH * r.sqrt();
    let world_h = WINDOW_HEIGHT * r.sqrt();
    let sim_config = SimConfig {
        n_ships,
        headless,
        world_w,
        world_h,
        max_asteroids: (MAX_ASTEROIDS as f32 * r).max(1.0) as usize,
        min_asteroids: (MIN_ASTEROIDS as f32 * r).max(1.0) as usize,
    };

    let title = if headless { "Asteroids (headless)" }
                else if !record_trajectories { "Asteroids (infer)" }
                else { "Asteroids" };

    // In headless mode the window is invisible and PresentMode::Immediate removes
    // vsync, so the simulation loop runs as fast as the CPU allows.
    let mut app = App::new();
    if headless {
        app.add_plugins(
            DefaultPlugins.set(WindowPlugin {
                primary_window: Some(Window {
                    visible: false,
                    present_mode: bevy::window::PresentMode::Immediate,
                    resolution: (world_w, world_h).into(),
                    title: title.into(),
                    ..default()
                }),
                ..default()
            })
        )
        .insert_resource(bevy::winit::WinitSettings {
            focused_mode:   bevy::winit::UpdateMode::Continuous,
            unfocused_mode: bevy::winit::UpdateMode::Continuous,
        });
    } else {
        app.add_plugins(
            DefaultPlugins.set(WindowPlugin {
                primary_window: Some(Window {
                    title: title.into(),
                    resolution: (world_w, world_h).into(),
                    resizable: false,
                    ..default()
                }),
                ..default()
            })
        );
    }

    app
        .init_state::<GameState>()
        .insert_resource(Score(0))
        .insert_resource(TotalEnemyScore(0))
        .insert_resource(Lives(NUM_LIVES))
        .insert_resource(WaveCount(0))
        .insert_resource(RespawnTimer(Timer::from_seconds(RESPAWN_DELAY, TimerMode::Once)))
        .insert_resource(LaserCooldown(Timer::from_seconds(LASER_COOLDOWN, TimerMode::Once)))
        .insert_resource(rl_resource)
        .insert_resource(sim_config)
        .insert_resource(hp)
        .init_resource::<collision::SpatialGrid>()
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
        // Rebuild the spatial grid once per frame, before any collision checks.
        .add_systems(
            Update,
            collision::build_spatial_grid
                .after(laser::laser_lifetime)
                .run_if(in_state(GameState::Playing).or(in_state(GameState::Dead))),
        )
        .add_systems(
            Update,
            (
                collision::laser_asteroid_collision,
                collision::laser_enemy_ship_collision,
                collision::ship_asteroid_collision,
                // collision::ship_enemy_ship_collision,
                collision::laser_player_ship_collision,
                game::respawn_player,
                ui::update_score_ui,
                ui::update_escore_ui,
                ui::update_lives_ui,
                game::check_wave_clear,
                pickup::player_pickup_collision,
                pickup::enemy_pickup_collision,
            )
                .after(collision::build_spatial_grid)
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
    );

    app.run();
}
