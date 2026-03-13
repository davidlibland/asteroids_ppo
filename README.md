# Asteroids RL

An Asteroids game where AI ships learn to play via Proximal Policy Optimization (PPO), built with [Bevy](https://bevyengine.org/) and [Burn](https://burn.dev/).

## Overview

Ships learn a policy end-to-end using PPO. The neural network uses a self-attention mechanism to reason over a variable number of nearby objects (asteroids, enemies, lasers), with a separate stream for the ship's own state. Training and inference can run on CPU or GPU independently.

![Game image](game.png "GamePlay")

## Architecture

- **Policy network**: Object embedding → ResNet blocks → scaled dot-product attention (self as query, objects as key/value) → merged self+attention encoding → ResNet decoder → action logits
- **Training**: PPO with GAE advantage estimation, AdamW optimizer with weight decay
- **Backend**: [Burn 0.20](https://burn.dev/) with WGPU (GPU) or NdArray (CPU) backends

## Usage

```bash
# Run with defaults
cargo run --release

# With a config file
cargo run --release -- --config config.yaml

# Override specific hyperparameters
cargo run --release -- --lr 3e-4 --hidden-dim 128

# Choose training/inference devices
cargo run --release -- --train-device gpu --infer-device cpu
```

See `config.yaml` for all available hyperparameters.

### Training:
You may want to run in headless mode for training, and increase the number of ships to generate larger batches of data.

```bash
# Run with defaults
cargo run --release -- --headless --ships 50
```

### Inference Only:
To play against the AI, run in inference mode (skips training):

```bash
# Run with defaults
cargo run --release -- --infer --infer-temp 0.5
```

## Hyperparameter Config

Configuration is layered: built-in defaults → `config.yaml` → `--config <path>` → individual CLI flags. Each run writes its hyperparameters to `experiments/<run>/hparams.yaml` and logs them to TensorBoard.

## License

Apache 2.0 — see [LICENSE](LICENSE).
