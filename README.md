# OFDP-T: Hierarchical Reinforcement Learning for Food Delivery with Transfer

This repository implements a hierarchical reinforcement learning framework for the **Online Food Delivery Problem with Transfer (OFDP-T)**, where couriers can consolidate orders at intermediate transfer stations to improve delivery efficiency.

## Overview

The system combines a two-level hierarchical RL agent with a Gurobi-based route-set partitioning solver:

- **Upper Agent (Double DQN)**: Selects which delivery option a courier should execute next.
- **Lower Agents (PPO)**: Three specialized policies corresponding to the three option types:
  - `pickup-transfer` (PT): Pick up orders and deliver them to a transfer station.
  - `transfer-delivery` (TD): Collect orders from a transfer station and deliver to customers.
  - `pickup-delivery` (PD): Direct pickup-to-delivery without transfer.
- **RTV Solver**: A Gurobi-based route-set partitioning model handles residual orders not assigned by RL agents.
- **OGAP-LP**: An ILP guidance signal (Jaccard similarity) shapes upper-level rewards by comparing RL routes to the optimal LP solution.

## Requirements

- Python 3.9+
- [Gurobi](https://www.gurobi.com/) with a valid license (academic license available at no cost)
- PyTorch (CUDA optional but recommended)

Install Python dependencies:

```bash
pip install torch numpy scipy networkx scikit-learn pandas pyyaml tqdm gurobipy
```

## Dataset

This project uses the **Meituan INFORMS TSL Research Challenge** dataset.

Please download the dataset from the official repository:
[https://github.com/meituan/Meituan-INFORMS-TSL-Research-Challenge](https://github.com/meituan/Meituan-INFORMS-TSL-Research-Challenge)

After downloading, place the file `all_waybill_info_meituan_0322.csv` in the following directory:

```
RL_food_delivery/simulator/tsl_data/all_waybill_info_meituan_0322.csv
```

## Training

Run the training script from the project root:

```bash
python3 -m RL_food_delivery.main
```

Training runs for `GAME_EPOCH` (default: 2000) episodes. Trained models and metrics are saved to `RL_food_delivery/temp/`.

To evaluate a pre-trained model, set `FOR_TEST: True` in `RL_food_delivery/conf/conf.yaml` and place model files (`upper_policy.pth`, `pickup-transfer.pth`, `transfer-delivery.pth`, `pickup-delivery.pth`) in `RL_food_delivery/res/`.

## Configuration

All hyperparameters are defined in `RL_food_delivery/conf/conf.yaml`:

| Parameter | Default | Description |
|---|---|---|
| `GAME_EPOCH` | 2000 | Training episodes |
| `MAX_GROUP_SIZE` | 5 | Courier capacity |
| `TRANSFER_BUFFER` | 10 | Time buffer (min) at transfer stations |
| `COURIER_SPD` | 1.5 | Courier speed (km/min) |
| `ORDER_REV` | 10 | Revenue per delivered order |
| `MU` | 1.0 | Transfer cost weight |
| `LAMBDA_START` | 1.0 | Initial ILP guidance weight |
| `LAMBDA_DECAY` | 0.995 | Decay rate for ILP guidance |
| `GAMMA` | 1.0 | Discount factor |
| `A_LR` | 1e-3 | Actor learning rate (PPO) |
| `C_LR` | 5e-3 | Critic learning rate (PPO) |
| `DQN_LR` | 1e-4 | DQN learning rate |
| `FOR_TEST` | False | Set to True for evaluation mode |

## Project Structure

```
RL_food_delivery/
├── agents/
│   ├── actor_critic.py     # PPO actor-critic network
│   ├── buffer.py           # Rollout buffer
│   ├── double_dqn.py       # Double DQN network and replay buffer
│   ├── lower_agent.py      # PPO-based lower-level agents (PT/TD/PD)
│   └── upper_agent.py      # DQN-based upper-level agent
├── conf/
│   └── conf.yaml           # Hyperparameter configuration
├── simulator/
│   ├── bpc_solver.py       # Branch-price-and-cut solver (optional)
│   ├── env.py              # Hierarchical RL environment
│   └── rtv_solver.py       # Route-set partitioning solver (Gurobi)
├── utils/
│   ├── hyper_graph.py      # Feasible route group generation
│   ├── ogap_lp.py          # OGAP-LP for ILP guidance (Gurobi)
│   ├── order_pre.py        # Data preprocessing
│   ├── rtv.py              # RTV graph construction
│   └── util_funs.py        # Haversine distance, Christofides TSP, utilities
└── main.py                 # Main training loop
```

## Citation

If you use this code, please cite the associated paper.

## License

See [LICENSE](LICENSE) for details.
