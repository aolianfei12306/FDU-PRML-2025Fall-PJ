"""
Main Test Script: Evaluate ARC Strategies on Validation Set

This script implements the evaluation framework described in the paper:
- Loads validation set from val.jsonl
- Evaluates all 16 strategy combinations (2^4 factors)
- Reports accuracy per strategy and provides detailed statistics

The $2 \times 2^3 = 16$ combinations are:
    F_CoT × F_Spatial × F_MultiTurn × F_Augment

Configuration:
- Model: DeepSeek-V3.2 via API
- Temperature: 1.0
- Max tokens: 8192
- Evaluation metric: Exact Match (EM) accuracy

Usage:
    python test_prompts.py [options]

Options:
    --api-key KEY          DeepSeek API key (or set DEEPSEEK_API_KEY env var)
    --validate-on VAL_FILE Validation file path (default: val.jsonl)
    --output-dir DIR       Output directory for results (default: results/)
    --strategy STRAT       Run single strategy: e.g., "cot" (default: all)
    --num-tasks N          Evaluate on first N tasks (default: all)
    --verbose              Print detailed per-task results
    --skip-completed       Skip already completed tasks

Example outputs (from paper Table 1):
    - Baseline (F_CoT=0, F_Spa=0, F_MT=0, F_Aug=0): 6/30 (20.0%)
    - Full system (F_CoT=1, F_Spa=1, F_MT=1, F_Aug=1): 19/30 (63.3%)
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
import time

# Import custom modules
from template import get_prompt_template
from output_parser import parse_output, grids_equal
from api_client import APIClient, APIConfig


# ============================================================================
# Configuration and Helpers
# ============================================================================

class StrategyConfig:
    """Represents one strategy combination (ablation study row)."""
    
    def __init__(
        self,
        use_cot: bool,
        use_spatial: bool,
        use_multi_turn: bool,
        use_augment: bool,
    ):
        self.use_cot = use_cot
        self.use_spatial = use_spatial
        self.use_multi_turn = use_multi_turn
        self.use_augment = use_augment
    
    @property
    def name(self) -> str:
        """Generate configuration name."""
        return (
            f"cot={'Y' if self.use_cot else 'N'}_"
            f"spa={'Y' if self.use_spatial else 'N'}_"
            f"mt={'Y' if self.use_multi_turn else 'N'}_"
            f"aug={'Y' if self.use_augment else 'N'}"
        )
    
    @property
    def id(self) -> int:
        """Generate config ID (1-16)."""
        return (
            1 * int(self.use_cot) +
            2 * int(self.use_spatial) +
            4 * int(self.use_multi_turn) +
            8 * int(self.use_augment)
        )
    
    def to_dict(self) -> Dict:
        """Convert to dict for logging."""
        return {
            "id": self.id,
            "cot": self.use_cot,
            "spatial": self.use_spatial,
            "multi_turn": self.use_multi_turn,
            "augment": self.use_augment,
            "name": self.name,
        }
    
    def __repr__(self) -> str:
        return f"StrategyConfig({self.name}, id={self.id})"


def get_all_strategy_configs() -> List[StrategyConfig]:
    """Generate all 16 strategy combinations (2^4 ablation)."""
    configs = []
    for cot in [False, True]:
        for spa in [False, True]:
            for mt in [False, True]:
                for aug in [False, True]:
                    configs.append(StrategyConfig(cot, spa, mt, aug))
    return sorted(configs, key=lambda c: c.id)


def load_validation_data(filepath: str) -> List[Dict]:
    """Load validation set from JSONL file."""
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"Warning: Failed to parse line: {e}")
    return data


def get_task_dict(raw_task: Dict) -> Dict:
    """Convert raw JSONL task to standardized format."""
    return {
        "train": raw_task.get("train", []),
        "test_input": raw_task.get("test", [{}])[0].get("input"),
        "ground_truth": raw_task.get("test", [{}])[0].get("output"),
    }


# ============================================================================
# Evaluation Functions
# ============================================================================

def select_prompt_template(config: StrategyConfig) -> str:
    """Select prompt template based on strategy flags."""
    # Priority: multi_turn > spatial > cot > baseline
    if config.use_multi_turn:
        return "iterative"
    elif config.use_spatial:
        return "spatial"
    elif config.use_cot:
        return "cot"
    else:
        return "verbose"  # Default to verbose instead of baseline for consistency


def evaluate_task(
    task: Dict,
    config: StrategyConfig,
    api_client: APIClient,
    verbose: bool = False,
) -> Dict:
    """
    Evaluate single task with given strategy.
    
    Returns:
        {
            "task_id": int,
            "strategy": str,
            "config_id": int,
            "prediction": List[List[int]] or None,
            "ground_truth": List[List[int]],
            "correct": bool,
            "raw_output": str,
            "error": str or None,
        }
    """
    result = {
        "task_id": task.get("task_id", -1),
        "strategy": select_prompt_template(config),
        "config": config.to_dict(),
        "prediction": None,
        "ground_truth": task.get("ground_truth"),
        "correct": False,
        "raw_output": None,
        "error": None,
    }
    
    try:
        # Get prompt template
        template = get_prompt_template(result["strategy"])
        
        # Build messages
        messages = template.construct_prompt(task)
        
        # API call
        response_text = api_client.chat_complete(messages)
        result["raw_output"] = response_text
        
        # Parse output
        prediction = parse_output(response_text)
        result["prediction"] = prediction
        
        # Check correctness
        ground_truth = task.get("ground_truth")
        if prediction is not None and ground_truth is not None:
            result["correct"] = prediction == ground_truth
        
        if verbose:
            status = "✓" if result["correct"] else "✗"
            print(f"  Task {result['task_id']}: {status} ({result['strategy']})")
    
    except Exception as e:
        result["error"] = str(e)
        if verbose:
            print(f"  Task {result['task_id']}: ERROR - {e}")
    
    return result


def evaluate_all_tasks(
    tasks: List[Dict],
    config: StrategyConfig,
    api_client: APIClient,
    verbose: bool = False,
    delay_between_calls: float = 0.1,
) -> List[Dict]:
    """Evaluate all tasks with single strategy configuration."""
    results = []
    
    for i, task in enumerate(tasks):
        # 总是显示进度（无论verbose与否）
        if i % 5 == 0 or i == 0:
            print(f"  Processing task {i+1}/{len(tasks)}...", flush=True)
        
        result = evaluate_task(task, config, api_client, verbose=verbose)
        results.append(result)
        
        # 显示简单进度点
        if not verbose and i > 0 and i % 10 == 0:
            correct_so_far = sum(1 for r in results if r.get("correct", False))
            print(f"  Progress: {correct_so_far}/{i+1} correct so far", flush=True)
        
        # Rate limiting
        if i < len(tasks) - 1:
            time.sleep(delay_between_calls)
    
    return results


def compute_accuracy(results: List[Dict]) -> Dict:
    """Compute accuracy statistics from results."""
    if not results:
        return {"accuracy": 0.0, "correct": 0, "total": 0}
    
    correct = sum(1 for r in results if r.get("correct", False))
    total = len(results)
    
    return {
        "accuracy": correct / total if total > 0 else 0.0,
        "correct": correct,
        "total": total,
        "percentage": f"{100 * correct / total:.1f}%" if total > 0 else "N/A",
    }


# ============================================================================
# Results Management
# ============================================================================

def save_results(
    results: List[Dict],
    output_file: str,
    append: bool = True,
) -> None:
    """Save evaluation results to JSONL file."""
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    
    mode = "a" if append else "w"
    with open(output_file, mode, encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")


def print_summary_table(
    all_results: Dict[int, List[Dict]],
    configs: List[StrategyConfig],
) -> None:
    """Print ablation study results as formatted table."""
    print("\n" + "=" * 80)
    print("ABLATION STUDY RESULTS")
    print("=" * 80)
    print(
        f"{'ID':<4} {'CoT':<5} {'Spatial':<8} {'MultiTurn':<10} {'Augment':<8} "
        f"{'Accuracy':<12} {'Correct/Total':<15}"
    )
    print("-" * 80)
    
    for config in configs:
        config_id = config.id
        if config_id not in all_results:
            print(f"{config_id:<4} - - - - (No results)")
            continue
        
        results = all_results[config_id]
        stats = compute_accuracy(results)
        
        print(
            f"{config_id:<4} "
            f"{'✓' if config.use_cot else '-':<5} "
            f"{'✓' if config.use_spatial else '-':<8} "
            f"{'✓' if config.use_multi_turn else '-':<10} "
            f"{'✓' if config.use_augment else '-':<8} "
            f"{stats['percentage']:<12} "
            f"{stats['correct']}/{stats['total']:<13}"
        )
    
    print("=" * 80)


def print_detailed_results(
    results: List[Dict],
    config: StrategyConfig,
) -> None:
    """Print detailed per-task results."""
    print(f"\nDetailed Results for {config.name}:")
    print("-" * 60)
    
    for r in results:
        status = "✓" if r["correct"] else "✗"
        error = f" (Error: {r['error'][:40]})" if r["error"] else ""
        print(f"  Task {r['task_id']:2d}: {status}{error}")


# ============================================================================
# Main Evaluation Loop
# ============================================================================

def main():
    """Main evaluation script."""
    parser = argparse.ArgumentParser(
        description="Evaluate ARC strategies on validation set"
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("DEEPSEEK_API_KEY", ""),
        help="DeepSeek API key",
    )
    parser.add_argument(
        "--validate-on",
        default="val.jsonl",
        help="Validation file path",
    )
    parser.add_argument(
        "--output-dir",
        default="results_interactive",
        help="Output directory for results",
    )
    parser.add_argument(
        "--strategy",
        default=None,
        help="Run single strategy (e.g., 'cot')",
    )
    parser.add_argument(
        "--num-tasks",
        type=int,
        default=None,
        help="Evaluate on first N tasks",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed results",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be run without making API calls",
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    if not args.api_key:
        print("Error: DEEPSEEK_API_KEY not set and --api-key not provided")
        sys.exit(1)
    
    if not os.path.exists(args.validate_on):
        print(f"Error: Validation file not found: {args.validate_on}")
        sys.exit(1)
    
    # Load validation data
    print(f"Loading validation data from {args.validate_on}...")
    raw_tasks = load_validation_data(args.validate_on)
    
    # Add task IDs
    for i, task in enumerate(raw_tasks):
        task["task_id"] = i
    
    # Limit number of tasks if requested
    if args.num_tasks:
        raw_tasks = raw_tasks[:args.num_tasks]
    
    # Convert to standardized format
    tasks = [get_task_dict(t) for t in raw_tasks]
    print(f"Loaded {len(tasks)} tasks\n")
    
    if args.dry_run:
        print("DRY RUN MODE - Showing what would be evaluated:")
        configs = get_all_strategy_configs()
        for config in configs:
            print(f"  {config}")
        return
    
    # Initialize API client
    config = APIConfig(api_key=args.api_key)
    api_client = APIClient(config)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Run evaluation
    all_results = defaultdict(list)
    
    if args.strategy:
        # Run single strategy
        template = get_prompt_template(args.strategy)
        print(f"Evaluating strategy: {args.strategy}")
        # Find matching config
        config_found = None
        for cfg in get_all_strategy_configs():
            if select_prompt_template(cfg) == args.strategy:
                config_found = cfg
                break
        
        if config_found is None:
            print(f"Error: Strategy '{args.strategy}' not found in ablation configs")
            sys.exit(1)
        
        results = evaluate_all_tasks(
            tasks,
            config_found,
            api_client,
            verbose=args.verbose,
        )
        
        stats = compute_accuracy(results)
        print(f"\nResults: {stats['correct']}/{stats['total']} ({stats['percentage']})")
        
        if args.verbose:
            print_detailed_results(results, config_found)
        
        # Save results
        output_file = os.path.join(args.output_dir, f"results_{args.strategy}.jsonl")
        save_results(results, output_file, append=False)
        print(f"Saved results to {output_file}")
    
    else:
        # Run all 16 configurations
        configs = get_all_strategy_configs()
        print(f"Evaluating all {len(configs)} strategy combinations...")
        print(f"Estimated time: ~{len(configs) * len(tasks) * 0.2:.0f} minutes\n", flush=True)
        
        for i, config in enumerate(configs):
            print(f"\n[{i+1}/{len(configs)}] Evaluating {config.name}...", flush=True)
            
            results = evaluate_all_tasks(
                tasks,
                config,
                api_client,
                verbose=args.verbose,
                delay_between_calls=0.1,
            )
            
            all_results[config.id] = results
            stats = compute_accuracy(results)
            print(f"  ✓ Completed! Accuracy: {stats['percentage']} ({stats['correct']}/{stats['total']})\n", flush=True)
            
            # Save intermediate results
            output_file = os.path.join(args.output_dir, f"results_{config.name}.jsonl")
            save_results(results, output_file, append=False)
        
        # Print summary table
        print_summary_table(all_results, configs)
        
        # Save summary
        summary_file = os.path.join(args.output_dir, "ablation_summary.json")
        summary = {}
        for config in configs:
            if config.id in all_results:
                results = all_results[config.id]
                stats = compute_accuracy(results)
                summary[config.name] = {
                    "config": config.to_dict(),
                    "accuracy": stats["accuracy"],
                    "accuracy_str": stats["percentage"],
                    "correct": stats["correct"],
                    "total": stats["total"],
                }
        
        with open(summary_file, "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"\nSummary saved to {summary_file}")


if __name__ == "__main__":
    main()
