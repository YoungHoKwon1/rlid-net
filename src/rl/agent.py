#!/usr/bin/env python3
"""
RLID-NET DQN Agent Implementation
Deep Q-Network agent for LID placement optimization
"""

import os
from pickle import UnpicklingError
import random
import logging
import numpy as np
from collections import deque
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import asdict, dataclass
from hashlib import sha256
import shutil
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from .environment import RLIDEnvironment
from ..utils.config import RLConfig, NEURAL_NETWORK_CONFIG


@dataclass
class TrainingMetrics:
    """Container for training metrics and progress tracking"""
    episode_rewards: List[float]
    episode_losses: List[float]
    episode_costs: List[float]
    episode_runoff_reductions: List[float]
    epsilon_values: List[float]
    
    def __post_init__(self):
        """Initialize empty lists if not provided"""
        for attr in ['episode_rewards', 'episode_losses', 'episode_costs', 
                    'episode_runoff_reductions', 'epsilon_values']:
            if getattr(self, attr) is None:
                setattr(self, attr, [])


class DQN(nn.Module):
    """
    Deep Q-Network for RLID-NET
    
    Implements the proposed compact neural network architecture
    """
    
    def __init__(self, input_size: int, hidden_sizes: List[int], output_size: int, dropout_rate: float = 0.1):
        """
        Initialize DQN
        
        Args:
            input_size: State space size (10 dimensions)
            hidden_sizes: List of hidden layer sizes [64, 32, 16]
            output_size: Action space size (48 actions)
            dropout_rate: Dropout rate for regularization
        """
        super(DQN, self).__init__()
        
        # Build network layers
        layers = []
        current_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(current_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            current_size = hidden_size
        
        # Output layer (no activation for Q-values)
        layers.append(nn.Linear(current_size, output_size))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights using Xavier uniform initialization"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0.01)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network"""
        return self.network(x)


class ReplayMemory:
    """Experience replay memory for DQN training"""
    
    def __init__(self, capacity: int):
        """
        Initialize replay memory
        
        Args:
            capacity: Maximum number of experiences to store
        """
        self.memory = deque(maxlen=capacity)
    
    def push(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool, next_valid_mask: np.ndarray):
        """Store experience in memory"""
        self.memory.append((state, action, reward, next_state, done, next_valid_mask))
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """Sample random batch from memory"""
        batch = random.sample(self.memory, batch_size)
        
        states = torch.from_numpy(np.stack([e[0] for e in batch])).float()
        actions = torch.LongTensor([e[1] for e in batch])
        rewards = torch.FloatTensor([e[2] for e in batch])
        next_states = torch.from_numpy(np.stack([e[3] for e in batch])).float()
        dones = torch.BoolTensor([e[4] for e in batch])
        
        next_valid_masks = torch.from_numpy(np.stack([e[5] for e in batch]))
        return states, actions, rewards, next_states, dones, next_valid_masks
    
    def __len__(self) -> int:
        """Get current memory size"""
        return len(self.memory)


class RLIDAgent:
    """
    DQN Agent for RLID-NET LID Placement Optimization
    
    Implements Deep Q-Network with experience replay and target network
    """
    
    def __init__(self, 
                 environment: RLIDEnvironment,
                 config: RLConfig,
                 logger: Optional[logging.Logger] = None,
                 device: Optional[torch.device] = None):
        """
        Initialize RLID Agent
        
        Args:
            environment: RLID environment instance
            config: RL configuration parameters
            logger: Logger instance
            device: PyTorch device (CPU/GPU)
        """
        self.env = environment
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        if config.seed is not None:
            random.seed(config.seed)
            np.random.seed(config.seed)
            torch.manual_seed(config.seed)

        # Network configuration
        self.state_size = environment.state_space_size
        self.action_size = environment.action_space_size
        
        # Initialize networks
        self.q_network = DQN(
            input_size=self.state_size,
            hidden_sizes=NEURAL_NETWORK_CONFIG['hidden_layers'],
            output_size=self.action_size,
            dropout_rate=NEURAL_NETWORK_CONFIG['dropout_rate']
        ).to(self.device)
        
        self.target_network = DQN(
            input_size=self.state_size,
            hidden_sizes=NEURAL_NETWORK_CONFIG['hidden_layers'],
            output_size=self.action_size,
            dropout_rate=NEURAL_NETWORK_CONFIG['dropout_rate']
        ).to(self.device)
        
        # Initialize target network with same weights
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()  # Always in eval mode
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.q_network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay,
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=config.lr_plateau_factor,
            patience=config.lr_plateau_patience,
        )
        
        # Experience replay
        self.memory = ReplayMemory(config.memory_size)
        
        # Exploration parameters
        self.epsilon = config.epsilon_start
        self.epsilon_end = config.epsilon_end
        self.epsilon_decay = config.epsilon_decay
        
        # Training tracking
        self.training_metrics = TrainingMetrics([], [], [], [], [])
        self.step_count = 0
        self.completed_episodes = 0
        self.target_update_count = 0
        
        self.logger.info("RLID Agent initialized successfully")
        self.logger.info(f"   Device: {self.device}")
        self.logger.info(f"   State size: {self.state_size}")
        self.logger.info(f"   Action size: {self.action_size}")
        self.logger.info(f"   Network architecture: {NEURAL_NETWORK_CONFIG['hidden_layers']}")
    
    def select_action(self, state: np.ndarray, valid_actions: Optional[List[int]] = None) -> int:
        """
        Select action using epsilon-greedy policy
        
        Args:
            state: Current state vector
            valid_actions: List of valid actions (constraint enforcement)
            
        Returns:
            Selected action index
        """
        # Get valid actions if not provided
        if valid_actions is None:
            valid_actions = self.env.get_valid_actions()
        
        if not valid_actions:
            raise RuntimeError("No feasible LID action for the current design")

        # Epsilon-greedy exploration
        if self.epsilon == 0 or random.random() > self.epsilon:
            # Exploit: choose best action among valid actions
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.q_network(state_tensor)
                
                # Mask invalid actions with very negative values
                masked_q_values = q_values.clone()
                for i in range(self.action_size):
                    if i not in valid_actions:
                        masked_q_values[0, i] = float('-inf')
                
                action = masked_q_values.argmax().item()
        else:
            # Explore: choose random valid action
            action = random.choice(valid_actions)
        
        return action
    
    def store_experience(
        self, state: np.ndarray, action: int, reward: float,
        next_state: np.ndarray, done: bool, next_valid_actions: List[int],
    ):
        """Store the feasible next actions alongside each transition."""
        next_valid_mask = np.zeros(self.action_size, dtype=bool)
        next_valid_mask[next_valid_actions] = True
        self.memory.push(state, action, reward, next_state, done, next_valid_mask)

    def train_step(self) -> float:
        """
        Perform one training step
        
        Returns:
            Training loss value
        """
        if len(self.memory) < self.config.batch_size:
            return 0.0
        
        # Sample batch from memory
        states, actions, rewards, next_states, dones, next_valid_masks = self.memory.sample(self.config.batch_size)
        
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        next_valid_masks = next_valid_masks.to(self.device)

        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            valid_q_values = self.target_network(next_states).masked_fill(~next_valid_masks, -torch.inf)
            next_q_values = valid_q_values.max(dim=1).values
            next_q_values = next_q_values.masked_fill(dones | ~next_valid_masks.any(dim=1), 0.0)
            target_q_values = rewards + self.config.discount_factor * next_q_values

        loss = F.smooth_l1_loss(current_q_values, target_q_values)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping for stability (increased from 1.0 to 2.0)
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=self.config.gradient_clip_norm)
        
        self.optimizer.step()
        
        # Update target network
        self.step_count += 1
        if self.step_count % self.config.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
            self.target_update_count += 1
            self.logger.debug(f"Target network updated (#{self.target_update_count})")
        
        return loss.item()
    
    def train(self, num_episodes: int, save_freq: int = 25) -> TrainingMetrics:
        """
        Train the agent
        
        Args:
            num_episodes: Number of training episodes
            save_freq: Frequency to save model checkpoints
            
        Returns:
            Training metrics
        """
        self.logger.info(f"Starting DQN training for {num_episodes} episodes")
        self.logger.info("-" * 60)
        self.q_network.train()
        for episode in range(self.completed_episodes, num_episodes):
            # Reset environment
            state = self.env.reset()
            episode_reward = 0.0
            episode_loss = 0.0
            episode_steps = 0
            optimizer_updates = 0
            
            # Episode loop
            while True:
                # Get valid actions and select action
                valid_actions = self.env.get_valid_actions()
                action = self.select_action(state, valid_actions)
                
                # Get action preview for logging
                action_preview = self.env.get_next_action_preview(action)
                
                # Take action first
                next_state, reward, done, info = self.env.step(action)
                
                # Log current state and next action with actual results
                self._log_step_details_with_result(episode, episode_steps, action_preview, info)
                
                if info["action_success"]:
                    next_valid_actions = self.env.get_valid_actions() if not done else []
                    self.store_experience(state, action, reward, next_state, done, next_valid_actions)
                    if len(self.memory) >= self.config.batch_size:
                        episode_loss += self.train_step()
                        optimizer_updates += 1

                # Update state and metrics
                state = next_state
                episode_reward += reward
                episode_steps += 1
                
                # Log step result
                self._log_step_result(info, reward, episode_loss / max(1, optimizer_updates))
                
                if done:
                    break
            
            # Update exploration
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
            
            if optimizer_updates:
                self.scheduler.step(episode_loss / optimizer_updates)
            self.completed_episodes = episode + 1

            # Store episode metrics
            self.training_metrics.episode_rewards.append(episode_reward)
            self.training_metrics.episode_losses.append(episode_loss / max(1, optimizer_updates))
            self.training_metrics.episode_costs.append(info.get('total_cost', 0.0))
            self.training_metrics.episode_runoff_reductions.append(info.get('runoff_reduction_m3', 0.0))
            self.training_metrics.epsilon_values.append(self.epsilon)
            
            # Show episode progress
            self._show_episode_progress(episode, num_episodes, episode_reward, info)
            
            # Save checkpoint
            if (episode + 1) % save_freq == 0 or episode + 1 == num_episodes:
                self._save_checkpoint(episode + 1)
        
        self.logger.info("\nTraining completed!")
        
        return self.training_metrics
    
    def _log_step_details(self, episode: int, step: int, action_preview: Dict[str, Any]):
        """Log detailed step information (deprecated - use _log_step_details_with_result)"""
        self._log_step_details_with_result(episode, step, action_preview, {})
    
    def _log_step_details_with_result(self, episode: int, step: int, action_preview: Dict[str, Any], result_info: Dict[str, Any]):
        """Log detailed step information with actual results after action execution"""
        state_info = self.env.get_state_info()
        
        self.logger.info(f"\n--- Episode {episode+1}, Step {step+1} ---")
        
        # Current state
        self.logger.info("Current State:")
        if state_info['lid_placements']:
            for placement in state_info['lid_placements']:
                self.logger.info(
                    f"  Subcatchment {self.env.target_subcatchment.id}: "
                    f"{placement['lid_type']} {placement['area_m2']:.1f}m² "
                    f"({placement['area_percentage']:.1f}%, {placement['cost_krw']/1000:.1f}k KRW)"
                )
        else:
            self.logger.info(f"  Subcatchment {self.env.target_subcatchment.id}: No LID placements")
        
        # Current totals with actual results
        actual_reduction = result_info.get('runoff_reduction_m3', state_info.get('runoff_reduction_m3', 0.0))
        actual_cost = result_info.get('total_cost', state_info['total_cost_krw'])
        actual_area_util = result_info.get('area_utilization', state_info['area_utilization'])
        
        self.logger.info(
            f"  Total Runoff Reduction: {actual_reduction:.1f}m³ "
            f"| Total Cost: {actual_cost/1000000:.2f}M KRW "
            f"| Area Utilization: {actual_area_util*100:.1f}%"
        )
        
        # Next action
        self.logger.info("Next Action:")
        if action_preview['can_apply']:
            action_type = "Adding" if action_preview['area_percentage'] > 0 else "Removing"
            area_change = abs(action_preview.get('area_change_m2', 0.0))
            cost_change = action_preview.get('cost_change_krw', 0.0)
            
            self.logger.info(
                f"  {action_type} {action_preview['lid_type']} "
                f"{area_change:.1f}m² ({action_preview['area_percentage']}%) "
                f"to Subcatchment {self.env.target_subcatchment.id} "
                f"(Cost change: {cost_change/1000:.1f}k KRW)"
            )
        else:
            self.logger.info(f"  Action blocked: {action_preview['reason']}")
    
    def _log_step_result(self, info: Dict[str, Any], reward: float, avg_loss: float):
        """Log step execution result"""
        if info['action_success']:
            runoff_reduction = info.get('runoff_reduction_m3', 0.0)
            runoff_percentage = (runoff_reduction / info['baseline_runoff']) * 100 if info['baseline_runoff'] > 0 else 0.0
            
            self.logger.info(
                f"  Result: Reward={reward:.2f} | Loss={avg_loss:.4f} | "
                f"Runoff Reduction: {runoff_reduction:.1f}m³ ({runoff_percentage:.1f}%)"
            )
        else:
            self.logger.info(f"  Result: Action failed - {info['message']}")
    
    def _show_episode_progress(self, episode: int, total_episodes: int, 
                              episode_reward: float, info: Dict[str, Any]):
        """Show episode progress with progress bar"""
        progress = (episode + 1) / total_episodes
        bar_length = 50
        filled_length = int(bar_length * progress)
        bar = '#' * filled_length + '-' * (bar_length - filled_length)
        
        total_cost = info.get('total_cost', 0.0) / 1000000  # Convert to millions
        runoff_reduction = info.get('runoff_reduction_m3', 0.0)
        
        print(f'\rEpisode [{episode+1:3d}/{total_episodes}] '
              f'[{bar}] {progress:.1%} | '
              f'Reward: {episode_reward:6.1f} | '
              f'Cost: {total_cost:.2f}M KRW | '
              f'Reduction: {runoff_reduction:.1f}m³ | '
              f'Epsilon: {self.epsilon:.3f}')
        
        if episode == total_episodes - 1:
            print()  # New line at the end
    
    def _checkpoint_settings(self) -> Dict[str, Any]:
        settings = asdict(self.config)
        for name in ("num_episodes", "save_freq", "eval_episodes", "seed"):
            settings.pop(name)
        return {
            "scenario": self.env.scenario,
            "area_cap": self.env.lid_manager.max_area_ratio,
            "input_sha256": sha256(Path(self.env.base_inp_file).read_bytes()).hexdigest(),
            "training": settings,
        }

    def _save_checkpoint(self, episode: int):
        """Save the state needed to resume at the next episode."""
        directory = Path(self.env.exp_config.output_dir) / "checkpoints"
        directory.mkdir(parents=True, exist_ok=True)
        replay = self.memory.memory
        replay_columns = [torch.as_tensor(np.stack(col)) for col in zip(*replay)] if replay else []
        generator, keys, position, cached, gaussian = np.random.get_state()
        checkpoint = {
            "format_version": 2,
            "settings": self._checkpoint_settings(),
            "episode": episode,
            "q_network_state_dict": self.q_network.state_dict(),
            "target_network_state_dict": self.target_network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "training_metrics": asdict(self.training_metrics),
            "epsilon": self.epsilon,
            "step_count": self.step_count,
            "replay_columns": replay_columns,
            "python_rng": random.getstate(),
            "numpy_rng": (generator, keys.tolist(), position, cached, gaussian),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else [],
        }
        path = directory / f"rlid_agent_episode_{episode}.pth"
        candidate = path.with_suffix(".tmp")
        try:
            torch.save(checkpoint, candidate)
            candidate.replace(path)
        finally:
            candidate.unlink(missing_ok=True)
        self.logger.info("Checkpoint saved: %s", path)

    def load_checkpoint(self, checkpoint_path: str):
        """Resume a checkpoint with the same observation space, input and settings."""
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        except UnpicklingError as exc:
            raise ValueError("Cannot resume an old checkpoint with the manuscript model settings") from exc
        if checkpoint.get("format_version") != 2 or checkpoint["settings"] != self._checkpoint_settings():
            raise ValueError("Checkpoint scenario, input or model settings differ from this experiment")
        self.q_network.load_state_dict(checkpoint["q_network_state_dict"])
        self.target_network.load_state_dict(checkpoint["target_network_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.training_metrics = TrainingMetrics(**checkpoint["training_metrics"])
        self.epsilon = checkpoint["epsilon"]
        self.step_count = checkpoint["step_count"]
        self.target_update_count = self.step_count // self.config.target_update_freq
        self.completed_episodes = checkpoint["episode"]
        self.memory.memory.clear()
        for state, action, reward, next_state, done, mask in zip(*checkpoint["replay_columns"]):
            self.memory.push(state.numpy().copy(), action.item(), reward.item(),
                             next_state.numpy().copy(), done.item(), mask.numpy().copy())
        random.setstate(checkpoint["python_rng"])
        generator, keys, position, cached, gaussian = checkpoint["numpy_rng"]
        np.random.set_state((generator, np.array(keys, dtype=np.uint32), position, cached, gaussian))
        torch.set_rng_state(checkpoint["torch_rng"])
        if self.device.type == "cuda" and checkpoint["cuda_rng"]:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        self.logger.info("Resumed from episode %d", self.completed_episodes)

    def evaluate(self, num_episodes: int = 5) -> Dict[str, Any]:
        """
        Evaluate trained agent
        
        Args:
            num_episodes: Number of evaluation episodes
            
        Returns:
            Evaluation results
        """
        self.logger.info(f"Evaluating agent for {num_episodes} episodes")
        
        if num_episodes < 1:
            raise ValueError("At least one evaluation episode is required")
        evaluation_dir = Path(self.env.exp_config.output_dir) / "evaluations"
        evaluation_dir.mkdir(parents=True, exist_ok=True)
        designs = []
        eval_rewards = []
        eval_costs = []
        eval_runoff_reductions = []
        
        # Save current epsilon and set to 0 (no exploration)
        original_epsilon = self.epsilon
        self.epsilon = 0.0
        was_training = self.q_network.training
        self.q_network.eval()
        
        try:
            for episode in range(num_episodes):
                state = self.env.reset()
                episode_reward = 0.0
                
                while True:
                    valid_actions = self.env.get_valid_actions()
                    action = self.select_action(state, valid_actions)
                    
                    next_state, reward, done, info = self.env.step(action)
                    
                    state = next_state
                    episode_reward += reward
                    
                    if done:
                        break
                
                design = self.env.get_design_result()
                inp_path = evaluation_dir / f"evaluation_{episode + 1:02d}.inp"
                shutil.copyfile(self.env.lid_manager.get_current_inp_file(), inp_path)
                design.update(episode=episode + 1, inp_file=str(inp_path),
                              reward=episode_reward, successful=info["action_success"])
                designs.append(design)
                eval_rewards.append(episode_reward)
                eval_costs.append(info.get('total_cost', 0.0))
                eval_runoff_reductions.append(info.get('runoff_reduction_m3', 0.0))
                
                self.logger.info(
                    f"Eval Episode {episode+1}: Reward={episode_reward:.2f}, "
                    f"Cost={info.get('total_cost', 0.0)/1000:.1f}k KRW, "
                    f"Reduction={info.get('runoff_reduction_m3', 0.0):.1f}m³"
                )
        
        finally:
            # Restore original epsilon
            self.epsilon = original_epsilon
            self.q_network.train(was_training)

        candidates = [design for design in designs if design["successful"]]
        if not candidates:
            raise RuntimeError("No evaluation completed without an action or simulation failure")
        maximum_reduction = max(d["runoff_reduction_m3"] for d in candidates)
        minimum_cost = min(d["total_cost_krw"] for d in candidates)
        jointly_best = next((
            d for d in candidates
            if np.isclose(d["runoff_reduction_m3"], maximum_reduction, rtol=0, atol=1e-8)
            and np.isclose(d["total_cost_krw"], minimum_cost, rtol=0, atol=1e-4)
        ), None)
        if jointly_best is None:
            # The manuscript's chosen design satisfied both criteria. If they
            # conflict in a new run, use the stated terminal design objective.
            def terminal_score(design):
                return (self.config.reward_runoff_weight * self.env.runoff_factor
                        * design["runoff_reduction_m3"] / self.env.baseline_runoff
                        + self.config.reward_cost_weight
                        * (1 - design["total_cost_krw"] / self.env.max_cost))
            selected = max(candidates, key=terminal_score)
            selection_rule = "maximum weighted terminal objective"
        else:
            selected = jointly_best
            selection_rule = "highest runoff reduction and lowest life-cycle cost"
        self.logger.info("Selected evaluation %d (%s)", selected["episode"], selection_rule)

        evaluation_results = {
            'mean_reward': np.mean(eval_rewards),
            'std_reward': np.std(eval_rewards),
            'mean_cost': np.mean(eval_costs),
            'mean_runoff_reduction': np.mean(eval_runoff_reductions),
            'all_rewards': eval_rewards,
            'all_costs': eval_costs,
            'all_runoff_reductions': eval_runoff_reductions,
            'final_design': selected,
            'selection_rule': selection_rule,
            'evaluation_designs': designs,
        }
        
        self.logger.info("Evaluation Results:")
        self.logger.info(f"   Mean Reward: {evaluation_results['mean_reward']:.2f} ± {evaluation_results['std_reward']:.2f}")
        self.logger.info(f"   Mean Cost: {evaluation_results['mean_cost']/1000:.1f}k KRW")
        self.logger.info(f"   Mean Runoff Reduction: {evaluation_results['mean_runoff_reduction']:.1f}m³")
        
        return evaluation_results


if __name__ == "__main__":
    # Test the agent
    import sys
    sys.path.append('.')
    
    from src.rl.environment import RLIDEnvironment
    from src.utils.config import RLConfig, ExperimentConfig
    
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # Create test configuration
    rl_config = RLConfig()
    rl_config.num_episodes = 5  # Short test
    exp_config = ExperimentConfig()
    
    try:
        # Initialize environment and agent
        env = RLIDEnvironment("example_inp/Example1.inp", rl_config, exp_config)
        agent = RLIDAgent(env, rl_config)
        
        print("Testing RLID Agent:")
        print(f"   Network architecture: {NEURAL_NETWORK_CONFIG['hidden_layers']}")
        
        # Test action selection
        state = env.reset()
        valid_actions = env.get_valid_actions()
        action = agent.select_action(state, valid_actions)
        
        print(f"   Selected action: {action} (from {len(valid_actions)} valid)")
        
        # Test short training
        print("   Running short training test...")
        metrics = agent.train(num_episodes=3)
        
        print(f"   Training completed! Final reward: {metrics.episode_rewards[-1]:.2f}")
        
        print("Agent test completed!")
        
    except Exception as e:
        print(f"Agent test failed: {str(e)}")
        raise
    
    finally:
        if 'env' in locals():
            env.cleanup() 