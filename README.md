# RLID-NET

RLID-NET uses a deep Q-network (DQN) and EPA SWMM to search for low impact
development (LID) layouts. For a chosen subcatchment, the agent changes the
installed area of different LID types and evaluates each layout against two
goals: reducing simulated runoff and lowering modeled life-cycle cost.

## Run the public example

Run these commands from the repository root in an activated Python virtual
environment:

```sh
python -m pip install -r requirements.txt
python main.py --quick-test
python test_system.py
```

The public workflow was checked with Python 3.12, PyTorch 2.7, and PySWMM 2.0.1.
The quick test checks the simulation and reporting workflow. It may finish
before the replay buffer contains enough transitions for an optimizer update.

The default input is [Example1.inp](example_inp/Example1.inp). To choose an input,
output directory, and seed explicitly:

```sh
python main.py --inp-file example_inp/Example1.inp --episodes 800 --seed 0 --output-dir results/example1
```

The [batch runner](run_batch_training.py) runs the Example1 case with equal
runoff and cost weights by default. Use `--all-weights` to compare weight
combinations and repeat `--seed` to run each combination with multiple seeds.

```sh
python run_batch_training.py --all-weights --seed 0 --seed 1
```

## Example1 catchment

![SWMM map of the eight Example1 subcatchments and their drainage network](example_inp/Example1.png)

Example1 contains eight subcatchments. The model selects subcatchment **5**
for LID placement because it contributes the most runoff in the baseline.
Total runoff across the catchment before adding LID is about **676.20 m³**.
Run `python main.py --validate-only` to check this baseline without training.

## Project structure

```text
rlid-net/
├── main.py                  # Single experiment, evaluation, and reporting
├── run_batch_training.py    # Batch experiments across weights and seeds
├── test_system.py           # Lightweight system checks
├── requirements.txt         # Python dependencies
├── src/
│   ├── core/
│   │   ├── swmm_simulator.py # SWMM execution and runoff extraction
│   │   └── lid_manager.py    # LID constraints and model input generation
│   ├── rl/
│   │   ├── environment.py   # Observations, feasible actions, and rewards
│   │   └── agent.py         # DQN training, evaluation, and checkpoints
│   └── utils/
│       ├── config.py        # Costs, actions, and training settings
│       └── visualization.py # PNG plots and Excel reports
├── example_inp/             # Public SWMM example and catchment image
└── example_results/         # Historical examples of generated outputs
```

## How an experiment works

1. **Establish a baseline.** [main.py](main.py) validates the input and calls
   [swmm_simulator.py](src/core/swmm_simulator.py) to run the starting SWMM
   model. The simulator extracts runoff and area data for each subcatchment
   and identifies the target with the highest baseline runoff for Example1.
2. **Try an LID layout.** [environment.py](src/rl/environment.py) exposes
   feasible actions that add or remove area across eight LID types.
   [lid_manager.py](src/core/lid_manager.py) checks available area and budget,
   writes the candidate SWMM input, and keeps the previous layout if the
   candidate cannot be saved or simulated.
3. **Learn from the result.** The environment scores the simulated layout
   using runoff reduction and cost savings. [agent.py](src/rl/agent.py)
   stores the resulting transitions in a replay buffer and trains the DQN
   using a separate target network. [config.py](src/utils/config.py) defines
   unit costs, the action grid, and the learning settings.
4. **Evaluate and export.** The agent evaluates the trained policy without
   exploration and saves the evaluated layouts. The agent selects a layout;
   the main script reruns its SWMM input and calls
   [visualization.py](src/utils/visualization.py) to generate the plots and
   Excel summaries.

[run_batch_training.py](run_batch_training.py) launches the same experiment
workflow for each requested weight and seed. [test_system.py](test_system.py)
checks imports, configuration, SWMM baseline analysis, valid action selection,
and report setup.

## State and actions

The agent observes 10 values: installed area in m² for each of the eight LID
types, the fraction of budget used, and the runoff reduction ratio derived
from the latest SWMM simulation. Its 48 possible actions combine the eight
LID types with six area adjustments: −2%, −1%, +0.5%, +1%, +2%, and +3% of the
target subcatchment's total area. The environment filters out actions that
violate the available area or budget constraints.

## Output files

By default, a run writes to `results/`. The most useful files to inspect are:

- `reward_trend.png` and `loss_trend.png` for learning behavior across episodes.
- `training_metrics.xlsx` for per-episode reward, loss, cost, and runoff reduction.
- `lid_placement_summary.xlsx` and `baseline_comparison.png` for the selected
  layout, its modeled cost, and its runoff relative to the baseline.
- `evaluations/`, `final_design.inp`, and `evaluation_summary.json` for the
  candidate inputs, the selected layout, and its SWMM replay result.
- `checkpoints/` for resuming training with the same model and settings.

[example_results/](example_results/) contains earlier output examples. Generate
a fresh run to inspect results from the current implementation.
