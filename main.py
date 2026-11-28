#!/usr/bin/env python3
"""
RLID-NET Main Execution Script
Enhanced urban flood reduction through optimal LID placement using reinforcement learning
"""

import os
import shutil
import csv
import json
import math
import tempfile
import sys
import logging
import argparse
import traceback
from datetime import datetime
from pathlib import Path

# Add src to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.utils.config import DEFAULT_INP_FILE, create_default_config, validate_action_space
from src.core.swmm_simulator import SWMMSimulator, analyze_example_inp
from src.rl.environment import RLIDEnvironment
from src.rl.agent import RLIDAgent
from src.utils.visualization import RLIDVisualizer


def setup_logging(output_dir: str, log_level: str = "INFO") -> logging.Logger:
    """
    Setup comprehensive logging system
    
    Args:
        output_dir: Directory for log files
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        
    Returns:
        Configured logger
    """
    # Create output directory
    log_dir = Path(output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Create log filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"rlid_net_{timestamp}.log"
    
    # Configure logging
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Setup file and console handlers
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logger = logging.getLogger('RLID-NET')
    
    print("=" * 40)
    print("RLID-NET System Starting")
    print("=" * 40)

    logger.info("[RLID-NET System Starting]")
    logger.info(f"Log file: {log_file}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Log level: {log_level}")
    print()
    
    return logger


def validate_system_requirements(logger: logging.Logger, inp_file: str) -> bool:
    """
    Validate system requirements and dependencies
    
    Args:
        logger: Logger instance
        inp_file: Path to the input SWMM file
        
    Returns:
        True if all requirements are met
    """
    logger.info("=" * 40)
    logger.info("Validating system requirements")
    logger.info("=" * 40)
    
    try:
        # Check required libraries
        required_imports = [
            ('torch', 'PyTorch'),
            ('pyswmm', 'PySWMM'),
            ('numpy', 'NumPy'),
            ('pandas', 'Pandas'),
            ('matplotlib', 'Matplotlib'),
            ('openpyxl', 'OpenPyXL')
        ]
        
        for module, name in required_imports:
            try:
                __import__(module)
                logger.info(f"{name} available")
            except ImportError:
                logger.error(f"{name} not found - install with: pip install {module}")
                return False
        print()
        # Validate action space configuration
        validate_action_space()
        logger.info("Action space configuration valid")
        
        # Check if INP file exists
        if not os.path.exists(inp_file):
            logger.error(f"{inp_file} not found.")
            return False
        
        logger.info(f"INP file found at: {inp_file}")
        logger.info("All system requirements validated successfully")
        logger.info("=" * 40)
        print()
        return True
        
    except Exception as e:
        logger.error(f"System validation failed: {str(e)}")
        return False


def analyze_input_data(logger: logging.Logger, inp_file: str) -> dict:
    """
    Analyze input SWMM model and return baseline results
    
    Args:
        logger: Logger instance
        inp_file: Path to the input SWMM file
        
    Returns:
        Dictionary with analysis results including baseline data
    """
    logger.info("=" * 40)
    logger.info(f"Analyzing input SWMM model: {inp_file}")
    logger.info("=" * 40)
    
    try:
        analysis = analyze_example_inp(inp_file)
        
        if "error" in analysis:
            logger.error(f"INP analysis failed: {analysis['error']}")
            return {}
        
        logger.info("[SWMM Model Analysis Results]")
        logger.info(f"   Total Subcatchments: {analysis['total_subcatchments']}")
        logger.info(f"   Total Baseline Runoff: {analysis['total_runoff_m3']:.2f} m³")
        
        target = analysis['target_subcatchment']
        logger.info(f"Target Subcatchment Selected: {target['id']}")
        logger.info(f"   Total Area: {target['area_m2']:.1f} m²")
        logger.info(f"   Impervious Area: {target['impervious_area_m2']:.1f} m²")
        logger.info(f"   Impervious Percentage: {target['percent_impervious']:.1f}%")
        logger.info(f"   Baseline Runoff: {target['runoff_m3']:.2f} m³")
        
        logger.info("Input data analysis completed successfully")
        logger.info("=" * 40)
        print()
        return analysis
        
    except Exception as e:
        logger.error(f"Input data analysis failed: {str(e)}")
        logger.error(traceback.format_exc())
        return {}


def run_training_session(config, analysis_results: dict, logger: logging.Logger, inp_file: str, *, resume=None) -> tuple:
    """
    Execute complete RLID-NET training session
    
    Args:
        config: RLID configuration object
        analysis_results: Pre-computed analysis results including baseline data
        logger: Logger instance
        inp_file: Path to the input SWMM file
        
    Returns:
        (agent, training_metrics, evaluation_results, visualizer) tuple
    """
    logger.info("=" * 40)
    logger.info("Starting RLID-NET training session")
    logger.info("=" * 40)
    
    # Create baseline results from analysis
    baseline_results = None
    if analysis_results and "baseline_results" in analysis_results:
        baseline_results = analysis_results["baseline_results"]
        logger.info("[Using pre-computed baseline results]")
    
    # Initialize environment
    logger.info("[Initializing RL environment]")
    env = RLIDEnvironment(
        base_inp_file=inp_file,
        rl_config=config.rl,
        exp_config=config.experiment,
        baseline_results=baseline_results,
        logger=logger
    )
    print()
    # Initialize agent
    logger.info("[Initializing DQN agent]")
    agent = RLIDAgent(
        environment=env,
        config=config.rl,
        logger=logger
    )
    print()
    # Initialize visualizer
    logger.info("[Initializing visualization system]")
    visualizer = RLIDVisualizer(
        output_dir=config.experiment.output_dir,
        logger=logger
    )
    print()
    try:
        if resume:
            agent.load_checkpoint(resume)
            if config.rl.num_episodes <= agent.completed_episodes:
                raise ValueError("--episodes must exceed the completed episode count when resuming")
        # Run training
        logger.info("=" * 40)
        logger.info("Starting training")
        logger.info("=" * 40)
        
        logger.info(f"[Starting training: {config.rl.num_episodes} episodes]")
        training_metrics = agent.train(
            num_episodes=config.rl.num_episodes,
            save_freq=config.rl.save_freq
        )
        
        logger.info("Training completed successfully!")
        
        # Run evaluation
        logger.info("[Running final evaluation]")
        evaluation_results = agent.evaluate(num_episodes=config.rl.eval_episodes)
        logger.info("Evaluation completed!")
        
        return agent, training_metrics, evaluation_results, visualizer, env
        
    except Exception as e:
        logger.error(f"Training session failed: {str(e)}")
        logger.error(traceback.format_exc())
        raise
    
    finally:
        # Cleanup environment
        env.cleanup()


def verify_selected_design(env, final_design, final_inp: Path, output_dir: Path, logger):
    """Rerun the selected design and export Seocho runoff at hourly report times."""
    with tempfile.TemporaryDirectory(prefix="rlid_design_") as directory:
        work = Path(directory)
        selected = work / "selected.inp"
        shutil.copyfile(final_inp, selected)
        simulator = SWMMSimulator(str(selected), logger)
        replay = simulator.run_simulation(show_progress=False, quiet_logger=True)
        if not replay.simulation_successful:
            raise RuntimeError(f"Selected design replay failed: {replay.error_message}")
        replay_runoff = env._runoff_volume(replay)
        if not math.isclose(replay_runoff, final_design["runoff_m3"], rel_tol=1e-8, abs_tol=1e-6):
            raise RuntimeError("Selected design replay disagrees with its evaluation runoff")
        verification = {"replay_runoff_m3": replay_runoff}
        if env.scenario != "seocho":
            return verification

        from pyswmm import Output, SubcatchSeries

        baseline = work / "baseline.inp"
        shutil.copyfile(env.base_inp_file, baseline)
        simulator.update_inp_file_path(str(baseline))
        baseline_run = simulator.run_simulation(show_progress=False, quiet_logger=True)
        if not baseline_run.simulation_successful:
            raise RuntimeError(f"Baseline replay failed: {baseline_run.error_message}")
        if baseline_run.flow_units != "CMS" or replay.flow_units != "CMS":
            raise ValueError("The Seocho hourly comparison requires CMS flow units")

        with Output(str(baseline.with_suffix(".out"))) as out:
            before = SubcatchSeries(out)["S4"].runoff_rate
        with Output(str(selected.with_suffix(".out"))) as out:
            after = SubcatchSeries(out)["S4"].runoff_rate
        times = sorted(before)
        if len(times) < 2 or before.keys() != after.keys() or any(
            (right - left).total_seconds() != 3600 for left, right in zip(times, times[1:])
        ):
            raise ValueError("The Seocho case study requires matching hourly SWMM reports")
        base_peak = max(times, key=before.__getitem__)
        final_peak = max(times, key=after.__getitem__)
        path = output_dir / "seocho_hourly_runoff.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("timestamp", "baseline_m3_s", "selected_m3_s"))
            writer.writerows((t.isoformat(), before[t], after[t]) for t in times)
        verification.update(
            baseline_peak_m3_s=before[base_peak], selected_peak_m3_s=after[final_peak],
            baseline_peak_time=base_peak.isoformat(), selected_peak_time=final_peak.isoformat(),
            peak_reduction_pct=100 * (1 - after[final_peak] / before[base_peak]) if before[base_peak] else None,
            peak_delay_hours=(final_peak - base_peak).total_seconds() / 3600,
            hourly_runoff_file=path.name,
        )
        return verification


def generate_final_reports(agent, training_metrics, evaluation_results, 
                         visualizer, env, logger: logging.Logger):
    """
    Generate comprehensive final reports and visualizations
    
    Args:
        agent: Trained DQN agent
        training_metrics: Training metrics
        evaluation_results: Evaluation results
        visualizer: Visualization system
        env: RL environment
        logger: Logger instance
    """
    logger.info("=" * 40)
    logger.info("Generating final reports and visualizations")
    logger.info("=" * 40)
    
    try:
        final_design = evaluation_results["final_design"]
        final_placements = final_design["placements"]
        final_inp = visualizer.output_dir / "final_design.inp"
        shutil.copyfile(final_design["inp_file"], final_inp)
        verification = verify_selected_design(env, final_design, final_inp, visualizer.output_dir, logger)
        evaluation_file = visualizer.output_dir / "evaluation_summary.json"
        evaluation_file.write_text(json.dumps({
            "scenario": env.scenario,
            "selection_rule": evaluation_results["selection_rule"],
            "selected_episode": final_design["episode"],
            "evaluations": evaluation_results["evaluation_designs"],
            "verification": verification,
        }, indent=2), encoding="utf-8")
        generated_files = visualizer.generate_all_reports(
            training_metrics=training_metrics,
            final_design=final_design,
        )
        generated_files.update(final_design=str(final_inp), evaluation_summary=str(evaluation_file))
        logger.info("Evaluated design runoff reduction: %.3f m3", final_design["runoff_reduction_m3"])

        # Log results summary
        logger.info("Final Results Summary:")
        logger.info("=" * 40)
        
        # Training results
        final_reward = training_metrics.episode_rewards[-1]
        best_reward = max(training_metrics.episode_rewards)
        final_cost = training_metrics.episode_costs[-1] if training_metrics.episode_costs else 0
        final_reduction = training_metrics.episode_runoff_reductions[-1] if training_metrics.episode_runoff_reductions else 0
        
        logger.info(f"Training Performance:")
        logger.info(f"   Final Reward: {final_reward:.2f}")
        logger.info(f"   Best Reward: {best_reward:.2f}")
        logger.info(f"   Final Episode Cost: {final_cost/1000000:.2f} M KRW")
        logger.info(f"   Final Runoff Reduction: {final_reduction:.1f} m³")
        
        # LID placement results
        logger.info(f"LID Placement Results:")
        if final_placements:
            total_area = sum(p['area_m2'] for p in final_placements)
            total_cost = sum(p['cost_krw'] for p in final_placements)
            
            logger.info(f"   Total LID Types Used: {len(final_placements)}")
            logger.info(f"   Total LID Area: {total_area:.1f} m²")
            logger.info(f"   Total LID Cost: {total_cost/1000000:.2f} M KRW")
            
            for placement in final_placements:
                logger.info(f"   - {placement['lid_type']}: {placement['area_m2']:.1f}m² "
                          f"({placement['area_percentage']:.1f}%, {placement['cost_krw']/1000:.1f}k KRW)")
        else:
            logger.info("   No LID placements in final configuration")
        
        # Evaluation results
        if evaluation_results:
            logger.info(f"Evaluation Performance:")
            logger.info(f"   Mean Evaluation Reward: {evaluation_results['mean_reward']:.2f} ± {evaluation_results['std_reward']:.2f}")
            logger.info(f"   Mean Cost: {evaluation_results['mean_cost']/1000:.1f}k KRW")
            logger.info(f"   Mean Runoff Reduction: {evaluation_results['mean_runoff_reduction']:.1f} m³")
        
        # Generated files
        logger.info(f"Generated Report Files:")
        for file_type, file_path in generated_files.items():
            logger.info(f"   {file_type}: {Path(file_path).name}")
        
        logger.info("Final reports generated successfully!")
        
    except Exception as e:
        logger.error(f"Report generation failed: {str(e)}")
        logger.error(traceback.format_exc())
        raise


def main():
    """Main execution function"""
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='RLID-NET: Reinforcement Learning for LID Placement Optimization',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--episodes', type=int, default=800,
                       help='Number of training episodes')
    parser.add_argument('--seed', type=int, default=0, help='Training random seed')
    parser.add_argument('--output-dir', type=str, default='./results',
                       help='Output directory for results')
    parser.add_argument('--log-level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    parser.add_argument('--validate-only', action='store_true',
                       help='Only validate system requirements and analyze input data')
    parser.add_argument('--quick-test', action='store_true',
                       help='Run quick test with minimal episodes (5 episodes)')

    parser.add_argument('--scenario', choices=['testbed', 'seocho'], default='testbed',
                       help='Manuscript setting for the initial test-bed or Seocho application')
    parser.add_argument('--resume', help='Checkpoint for the same input and experiment settings')
    parser.add_argument('--inp-file', '--inp_file', dest='inp_file', type=str,
                       help='Input SWMM INP file')
    
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    if args.scenario == 'seocho' and not args.inp_file:
        parser.error('--scenario seocho requires --inp-file with the authorized site model')
    if args.resume and args.quick_test:
        parser.error('--resume cannot be combined with --quick-test')
    if args.inp_file is None:
        args.inp_file = DEFAULT_INP_FILE
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be between 0 and 4294967295')
    
    # Setup logging
    logger = setup_logging(args.output_dir, args.log_level)
    
    try:
        # Validate system requirements
        if not validate_system_requirements(logger, args.inp_file):
            logger.error("System validation failed. Please check requirements.")
            sys.exit(1)
        
        # Analyze input data
        analysis = analyze_input_data(logger, args.inp_file)
        if not analysis:
            logger.error("Input data analysis failed. Cannot proceed.")
            sys.exit(1)
        
        # If validation-only mode, exit here
        if args.validate_only:
            logger.info("Validation completed successfully. Exiting.")
            return
        
        config = create_default_config(
            logger, inp_file=args.inp_file, output_dir=args.output_dir, scenario=args.scenario,
        )
        config.rl.seed = args.seed
        config.rl.num_episodes = args.episodes

        # Quick test mode
        if args.quick_test:
            logger.info("****Running in quick test mode****")
            config.rl.num_episodes = 5
            config.rl.max_steps_per_episode = 10
            config.rl.save_freq = 5
        
        # Log final configuration
        logger.info("=" * 40)
        logger.info("Final Configuration")
        logger.info("=" * 40)
        logger.info(f"   Input INP file: {config.experiment.base_inp_file}")
        logger.info("   Manuscript scenario: %s", args.scenario)
        logger.info("   Objective weights: runoff=%s, cost=%s", config.rl.reward_runoff_weight,
                    config.rl.reward_cost_weight)
        logger.info(f"   Episodes: {config.rl.num_episodes}")
        logger.info(f"   Random seed: {config.rl.seed}")
        logger.info(f"   Max steps per episode: {config.rl.max_steps_per_episode}")
        logger.info(f"   Learning rate: {config.rl.learning_rate}")
        logger.info(f"   Batch size: {config.rl.batch_size}")
        logger.info(f"   Output directory: {config.experiment.output_dir}")
        logger.info("=" * 40)
        
        # Run training session
        agent, training_metrics, evaluation_results, visualizer, env = run_training_session(
            config, analysis, logger, args.inp_file, resume=args.resume,
        )
        
        # Generate final reports
        generate_final_reports(agent, training_metrics, evaluation_results, visualizer, env, logger)
        
        # Success message
        logger.info("=" * 40)
        logger.info("RLID-NET execution completed successfully!")
        logger.info(f"Results saved to: {config.experiment.output_dir}")
        logger.info("=" * 40)
        
    except KeyboardInterrupt:
        logger.warning("Execution interrupted by user")
        sys.exit(1)
        
    except Exception as e:
        logger.error("Fatal error during execution:")
        logger.error(f"   Error: {str(e)}")
        logger.error("   Traceback:")
        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main() 