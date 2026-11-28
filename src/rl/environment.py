#!/usr/bin/env python3
"""
RLID-NET Reinforcement Learning Environment
Handles state representation, action space, and reward calculation for LID optimization
"""

import os
import logging
import numpy as np
from typing import List, Tuple, Dict, Optional, Any
from dataclasses import dataclass
from pathlib import Path

from ..core.swmm_simulator import SWMMSimulator, SimulationResults, SubcatchmentData
from ..core.lid_manager import LIDManager, LIDPlacement
from ..utils.config import (
    LID_TYPES, AREA_PERCENTAGES, CURRENT_STATE_SIZE, LID_COSTS,
    RLConfig, ExperimentConfig
)


@dataclass
class EnvironmentState:
    """Current environment state representation"""
    lid_areas: List[float]  # 8 dimensions - area for each LID type (Rain Garden, Green Roof, Permeable Pavement, Infiltration Trench, Bio-Retention Cell, Rain Barrel, Vegetative Swale, Rooftop Disconnection)
    total_cost_normalized: float  # 0-1 normalized total cost
    runoff_reduction_rate: float  # SWMM runoff reduction ratio bounded to [0, 1]
    
    def to_vector(self) -> np.ndarray:
        """Convert state to numpy vector for RL agent"""
        return np.array(self.lid_areas + [self.total_cost_normalized, self.runoff_reduction_rate], 
                       dtype=np.float32)


@dataclass
class ActionResult:
    """Result of applying an action in the environment"""
    success: bool
    reward: float
    next_state: EnvironmentState
    simulation_results: Optional[SimulationResults]
    placement_info: Optional[Dict]
    message: str


class RLIDEnvironment:
    """
    RLID-NET Reinforcement Learning Environment
    
    Manages the RL interaction between agent and SWMM simulation environment
    """
    
    def __init__(self, 
                 base_inp_file: str,
                 rl_config: RLConfig,
                 exp_config: ExperimentConfig,
                 baseline_results: Optional[SimulationResults] = None,
                 logger: Optional[logging.Logger] = None):
        """
        Initialize RLID Environment
        
        Args:
            base_inp_file: Path to base SWMM INP file
            rl_config: RL configuration
            exp_config: Experiment configuration
            baseline_results: Pre-computed baseline results (optional)
            logger: Logger instance
        """
        self.logger = logger or logging.getLogger(__name__)
        self.base_inp_file = base_inp_file
        self.rl_config = rl_config
        self.exp_config = exp_config
        
        # Initialize SWMM simulator
        self.simulator = SWMMSimulator(base_inp_file, self.logger)
        
        # Setup working directory
        self.work_dir = Path(exp_config.output_dir) / "temp_simulation"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.simulator.setup_working_directory()
        
        # Get baseline performance and target subcatchment
        if baseline_results is not None:
            # Use provided baseline results
            self.logger.info("[Using provided baseline results]")
            self.baseline_results = baseline_results
        else:
            # Run baseline simulation if not provided
            self.logger.info("[Analyzing baseline performance]")
            self.baseline_results = self.simulator.get_baseline_performance()
        
        if not self.baseline_results.simulation_successful:
            raise RuntimeError("Failed to establish baseline performance")
        
        self.scenario = exp_config.scenario
        if self.scenario == "seocho":
            self.target_subcatchment = next(
                (item for item in self.baseline_results.subcatchments if item.id == "S4"), None,
            )
            if self.target_subcatchment is None:
                raise ValueError("The Seocho scenario requires subcatchment S4")
            self.runoff_factor = 3.3737
        elif self.scenario == "testbed":
            self.target_subcatchment = self.simulator.find_highest_runoff_subcatchment(self.baseline_results)
            self.runoff_factor = 1.0
        else:
            raise ValueError(f"Unknown manuscript scenario: {self.scenario}")
        weights = (rl_config.reward_runoff_weight, rl_config.reward_cost_weight)
        if not all(0 <= w <= 1 for w in weights) or not np.isclose(sum(weights), 1.0):
            raise ValueError("Runoff and cost weights must sum to one and be in [0, 1]")
        if self.scenario == "seocho" and weights != (0.5, 0.5):
            raise ValueError("The manuscript Seocho scenario uses equal objective weights")

        max_unit_cost = max(LID_COSTS.values())
        impervious_area = self.target_subcatchment.impervious_area_m2
        self.max_cost = impervious_area * max_unit_cost * 0.5
        self.baseline_runoff = self._runoff_volume(self.baseline_results)
        if self.max_cost <= 0 or self.baseline_runoff <= 0:
            raise ValueError("The allocation domain needs positive impervious area and baseline runoff")
        self.lid_manager = LIDManager(
            base_inp_file, self.target_subcatchment, self.logger,
            max_area_ratio=exp_config.max_lid_area_ratio, max_cost_krw=self.max_cost,
        )
        self.lid_manager.setup_working_directory(self.work_dir)
        self.action_space_size = len(LID_TYPES) * len(AREA_PERCENTAGES)
        self.state_space_size = CURRENT_STATE_SIZE

        self.logger.info(f"Dynamic max budget calculated: {self.max_cost/1000000:.2f}M KRW")
        self.logger.info(f"  - Impervious area: {impervious_area:.1f} m²")
        self.logger.info(f"  - Max unit cost: {max_unit_cost:.0f} KRW/m²")
        self.logger.info(f"  - Coverage factor: 0.5 (50%)")
        
        # Current state
        self.current_simulation = self.baseline_results
        self.current_state = self._get_initial_state()
        
        self.logger.info(f"Environment initialized with {len(LID_TYPES)} LID types: {LID_TYPES}")
        self.logger.info(f"Action space: {self.action_space_size} actions")
        self.logger.info(f"State space: {self.state_space_size} dimensions")
        self.episode_step = 0
        self.max_steps_per_episode = rl_config.max_steps_per_episode
        if self.max_steps_per_episode < 1:
            raise ValueError("max_steps_per_episode must be positive")
        
        self.logger.info("[RLID Environment initialized successfully]")
        self.logger.info(f"   Action space size: {self.action_space_size}")
        self.logger.info(f"   State space size: {self.state_space_size}")
        self.logger.info(f"   Target subcatchment: {self.target_subcatchment.id}")
        self.logger.info(f"   Baseline runoff: {self.baseline_runoff:.2f} m³")
    
    def reset(self) -> np.ndarray:
        """
        Reset environment to initial state
        
        Returns:
            Initial state vector
        """
        # Reset LID manager
        self.lid_manager.reset_all_lids()
        
        # Reset episode tracking
        self.episode_step = 0
        
        # Get initial state
        self.current_simulation = self.baseline_results
        self.current_state = self._get_initial_state()
        
        self.logger.debug("Environment reset to initial state")
        
        return self.current_state.to_vector()
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Execute one environment step
        
        Args:
            action: Action index (0-47)
            
        Returns:
            (next_state, reward, done, info) tuple
        """
        self.episode_step += 1
        
        # Decode action
        lid_type, area_percentage = self._decode_action(action)
        
        # Check if episode is done before action
        done = self.episode_step >= self.max_steps_per_episode
        
        # Apply action
        action_result = self._apply_action(lid_type, area_percentage)
        
        # Update current state
        self.current_state = action_result.next_state
        
        # Prepare info dictionary
        info = {
            'action_success': action_result.success,
            'message': action_result.message,
            'placement_info': action_result.placement_info,
            'episode_step': self.episode_step,
            'lid_type': lid_type,
            'area_percentage': area_percentage,
            'total_cost': self.lid_manager.current_state.total_cost_krw,
            'baseline_runoff': self.baseline_runoff
        }
        
        info.update(
            current_runoff_m3=self._runoff_volume(self.current_simulation),
            runoff_reduction_m3=self.baseline_runoff - self._runoff_volume(self.current_simulation),
        )
        done = done or not action_result.success or not self.get_valid_actions()

        return (self.current_state.to_vector(), 
                action_result.reward, 
                done, 
                info)
    
    def _decode_action(self, action: int) -> Tuple[str, float]:
        """
        Decode action index to LID type and area percentage
        
        Args:
            action: Action index (0-47)
            
        Returns:
            (lid_type, area_percentage) tuple
        """
        if not 0 <= action < self.action_space_size:
            raise ValueError(f"Invalid action: {action}. Must be in range [0, {self.action_space_size})")
        
        lid_index = action // len(AREA_PERCENTAGES)
        area_index = action % len(AREA_PERCENTAGES)
        
        lid_type = LID_TYPES[lid_index]
        area_percentage = AREA_PERCENTAGES[area_index]
        
        return lid_type, area_percentage
    
    def _encode_action(self, lid_type: str, area_percentage: float) -> int:
        """
        Encode LID type and area percentage to action index
        
        Args:
            lid_type: LID type name
            area_percentage: Area percentage
            
        Returns:
            Action index
        """
        lid_index = LID_TYPES.index(lid_type)
        area_index = AREA_PERCENTAGES.index(area_percentage)
        
        return lid_index * len(AREA_PERCENTAGES) + area_index
    
    def get_valid_actions(self) -> List[int]:
        """
        Get list of valid actions based on current state constraints
        
        Returns:
            List of valid action indices
        """
        valid_actions = []
        
        for action in range(self.action_space_size):
            lid_type, area_percentage = self._decode_action(action)
            can_apply, _ = self.lid_manager.can_apply_action(lid_type, area_percentage)
            
            if can_apply:
                valid_actions.append(action)
        
        return valid_actions
    
    def _apply_action(self, lid_type: str, area_percentage: float) -> ActionResult:
        """
        Apply LID action and calculate reward
        
        Args:
            lid_type: LID type to apply
            area_percentage: Area percentage (negative for removal)
            
        Returns:
            ActionResult with reward and next state
        """
        sim_results = None

        def validate_candidate(candidate: Path) -> None:
            nonlocal sim_results
            self.simulator.update_inp_file_path(str(candidate))
            try:
                sim_results = self.simulator.run_simulation(
                    show_progress=False, quiet_logger=True,
                    description=f"Step {self.episode_step}",
                )
            finally:
                self.simulator.update_inp_file_path(str(self.lid_manager.get_current_inp_file()))
            if not sim_results.simulation_successful:
                raise RuntimeError(sim_results.error_message or "SWMM simulation failed")

        success, message, placement = self.lid_manager.apply_lid_action(
            lid_type, area_percentage, validate_inp=validate_candidate,
        )
        if not success:
            return ActionResult(False, -1.0, self.current_state, None, None, message)

        self.current_simulation = sim_results
        # Calculate reward
        reward = self._calculate_reward(sim_results)
        
        # Get next state
        next_state = self._get_current_state()
        
        # Prepare placement info
        placement_info = None
        if placement:
            placement_info = {
                'lid_type': placement.lid_type,
                'area_m2': placement.area_m2,
                'area_percentage': placement.area_percentage,
                'cost_krw': placement.cost_krw
            }
        
        return ActionResult(
            success=True,
            reward=reward,
            next_state=next_state,
            simulation_results=sim_results,
            placement_info=placement_info,
            message=message
        )
    
    def _runoff_volume(self, simulation: SimulationResults) -> float:
        """Use test-bed catchment totals and Seocho S4 runoff as in the manuscript."""
        if self.scenario == "seocho":
            return next(item.runoff_m3 for item in simulation.subcatchments if item.id == "S4")
        return simulation.total_runoff_m3

    def _calculate_reward(self, sim_results: SimulationResults) -> float:
        runoff_reduction = (self.baseline_runoff - self._runoff_volume(sim_results)) / self.baseline_runoff
        cost_saving = 1 - self.lid_manager.current_state.total_cost_krw / self.max_cost
        return (self.rl_config.reward_runoff_weight * self.runoff_factor * runoff_reduction
                + self.rl_config.reward_cost_weight * cost_saving)

    def _get_initial_state(self) -> EnvironmentState:
        return EnvironmentState([0.0] * len(LID_TYPES), 0.0, 0.0)

    def _get_current_state(self) -> EnvironmentState:
        reduction = 1 - self._runoff_volume(self.current_simulation) / self.baseline_runoff
        return EnvironmentState(
            lid_areas=self.lid_manager.get_current_state_vector(),
            total_cost_normalized=min(1.0, self.lid_manager.current_state.total_cost_krw / self.max_cost),
            runoff_reduction_rate=float(np.clip(reduction, 0.0, 1.0)),
        )

    def get_state_info(self) -> Dict[str, Any]:
        """Get detailed information about current state"""
        lid_summary = self.lid_manager.get_current_state_summary()
        
        return {
            'current_state_vector': self.current_state.to_vector().tolist(),
            'episode_step': self.episode_step,
            'max_steps': self.max_steps_per_episode,
            'lid_placements': lid_summary['placements'],
            'total_cost_krw': lid_summary['total_cost_krw'],
            'total_area_m2': lid_summary['total_area_m2'],
            'area_utilization': lid_summary['area_utilization_ratio'],
            'valid_actions': len(self.get_valid_actions()),
            'baseline_runoff_m3': self.baseline_runoff
        }
    
    def get_next_action_preview(self, action: int) -> Dict[str, Any]:
        """
        Get preview of what the next action would do (without executing it)
        
        Args:
            action: Action index to preview
            
        Returns:
            Dictionary with action preview information
        """
        lid_type, area_percentage = self._decode_action(action)
        can_apply, reason = self.lid_manager.can_apply_action(lid_type, area_percentage)
        
        preview_info = {
            'action_index': action,
            'lid_type': lid_type,
            'area_percentage': area_percentage,
            'can_apply': can_apply,
            'reason': reason
        }
        
        if can_apply:
            # Calculate what would happen
            area_m2 = abs(self.target_subcatchment.area_m2 * area_percentage / 100)
            if area_percentage < 0:
                area_m2 = min(area_m2, self.lid_manager.current_placements[lid_type].area_m2)
            cost_change = area_m2 * LID_COSTS[lid_type]
            
            if area_percentage < 0:
                cost_change = -cost_change  # Cost reduction for removal
            
            preview_info.update({
                'area_change_m2': area_m2 if area_percentage > 0 else -area_m2,
                'cost_change_krw': cost_change,
                'action_type': 'add' if area_percentage > 0 else 'remove'
            })
        
        return preview_info
    
    def cleanup(self):
        """Clean up temporary files and resources"""
        if hasattr(self, 'simulator'):
            self.simulator.cleanup()
        
        self.logger.info("Environment cleanup completed")

    def get_design_result(self) -> Dict[str, Any]:
        """Return placement and simulation metrics from the same committed design."""
        summary = self.lid_manager.get_current_state_summary()
        return {
            "subcatchment_id": self.target_subcatchment.id,
            "placements": summary["placements"],
            "total_cost_krw": summary["total_cost_krw"],
            "baseline_runoff_m3": self.baseline_runoff,
            "runoff_m3": self._runoff_volume(self.current_simulation),
            "runoff_reduction_m3": self.baseline_runoff - self._runoff_volume(self.current_simulation),
        }


def test_environment():
    """Test the RLID Environment"""
    import sys
    sys.path.append('.')
    
    from src.utils.config import RLConfig, ExperimentConfig
    
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # Create test configuration
    rl_config = RLConfig()
    exp_config = ExperimentConfig()
    
    try:
        # Initialize environment
        env = RLIDEnvironment(
            base_inp_file="example_inp/Example1.inp",
            rl_config=rl_config,
            exp_config=exp_config
        )
        
        print("Testing RLID Environment:")
        print(f"   Action space size: {env.action_space_size}")
        print(f"   State space size: {env.state_space_size}")
        
        # Test reset
        initial_state = env.reset()
        print(f"   Initial state shape: {initial_state.shape}")
        
        # Test valid actions
        valid_actions = env.get_valid_actions()
        print(f"   Valid actions: {len(valid_actions)}/{env.action_space_size}")
        
        # Test action preview
        if valid_actions:
            preview = env.get_next_action_preview(valid_actions[0])
            print(f"   First valid action: {preview['lid_type']} ({preview['area_percentage']}%)")
        
        # Test step
        if valid_actions:
            next_state, reward, done, info = env.step(valid_actions[0])
            print(f"   Step result: reward={reward:.2f}, done={done}")
            print(f"   Action: {info['lid_type']} ({info['area_percentage']}%)")
        
        print("Environment test completed!")
        
    except Exception as e:
        print(f"Environment test failed: {str(e)}")
        raise
    
    finally:
        if 'env' in locals():
            env.cleanup()


if __name__ == "__main__":
    test_environment() 