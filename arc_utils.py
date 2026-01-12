"""
ARC Utility Module: Data loading, error caching, visualization.

Provides utilities for:
- Loading validation data from JSONL
- Managing wrong case examples (for Method 3: Learning from Failure)
- Visualization of tasks and predictions
- Accuracy computation
"""

import json
import os
from typing import List, Dict, Optional
import matplotlib.pyplot as plt


# ============================================================================
# Data Loading
# ============================================================================

def load_jsonl(path: str) -> List[Dict]:
    """
    Load JSONL file.
    
    Args:
        path: Path to JSONL file
    
    Returns:
        List of parsed JSON objects
    """
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"Warning: Failed to parse JSON line: {e}")
    return data


def get_task(task_data: Dict, idx: Optional[int] = None) -> Dict:
    """
    Extract task with standardized keys.
    
    Args:
        task_data: Single task dict from JSONL or list of tasks
        idx: Task index (only if task_data is a list)
    
    Returns:
        Dict with keys: raw, train, test_input, ground_truth
    """
    # Handle both single task and list of tasks
    if isinstance(task_data, list):
        d = task_data[idx]
    else:
        d = task_data
    
    train = d.get("train", [])
    test = d.get("test", [{}])
    test_input = test[0].get("input")
    gt_output = test[0].get("output")
    return {
        "raw": d,
        "train": train,
        "test_input": test_input,
        "ground_truth": gt_output,
    }


# ============================================================================
# Error Management (Wrong Cases) - Method 3: Learning from Failure
# ============================================================================

def load_wrong_cases(path: str, max_examples: int = 5) -> List[Dict]:
    """
    Load recent wrong cases from JSONL.
    
    Used for Method 3 (Learning from Failure): Contrastive learning via
    negative exemplars injected into prompts.
    
    Args:
        path: Path to wrong cases file
        max_examples: Maximum number of examples to load
    
    Returns:
        List of wrong case examples (most recent up to max_examples)
    """
    if not path or not os.path.exists(path):
        return []
    
    examples = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    examples.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except Exception as e:
        print(f"Warning: Failed to load wrong cases: {e}")
    
    return examples[-max_examples:] if examples else []


def save_wrong_case(path: str, record: Dict) -> None:
    """
    Append wrong case to JSONL file.
    
    Used during evaluation to record failures for later learning.
    
    Args:
        path: Path to wrong cases file
        record: Dict with keys: test_input, prediction, ground_truth, error_note
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_completed_tasks(results_file: str) -> Dict[int, Dict]:
    """
    Load tasks that are already correctly solved.
    
    Useful for resuming evaluation without re-running completed tasks.
    
    Args:
        results_file: Path to results JSONL file
    
    Returns:
        Dict mapping task_id -> result record for correct predictions
    """
    completed = {}
    if not os.path.exists(results_file):
        return completed
    
    try:
        with open(results_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    task_id = record.get("task_id")
                    is_correct = record.get("correct", False)
                    if task_id is not None and is_correct:
                        completed[task_id] = record
                except json.JSONDecodeError:
                    continue
    except Exception as e:
        print(f"Warning: Failed to load completed tasks: {e}")
    
    return completed


def save_result(results_file: str, record: Dict) -> None:
    """
    Append evaluation result to JSONL file.
    
    Args:
        results_file: Path to results file
        record: Result record dict
    """
    os.makedirs(os.path.dirname(results_file) or ".", exist_ok=True)
    with open(results_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ============================================================================
# Visualization
# ============================================================================

def _plot_grid(ax, grid: List[List[int]], title: str, cmap: str = "tab20"):
    """
    Plot a single grid on matplotlib axis.
    
    Args:
        ax: Matplotlib axis
        grid: 2D grid to plot
        title: Plot title
        cmap: Colormap name
    """
    if grid is None:
        ax.text(0.5, 0.5, "None", ha="center", va="center")
        ax.set_title(title)
        return

    img = plt.imshow(grid, cmap=cmap, interpolation="nearest")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    # Add grid lines
    for i in range(len(grid)):
        ax.axhline(i - 0.5, color="gray", linewidth=0.5)
    for j in range(len(grid[0])):
        ax.axvline(j - 0.5, color="gray", linewidth=0.5)


def visualize_task(task: Dict, predictions: Optional[Dict[str, List[List[int]]]] = None):
    """
    Visualize a task with training examples, test input, ground truth, and predictions.
    
    Args:
        task: Task dict with train, test_input, ground_truth
        predictions: Dict mapping strategy_name -> grid
    
    Returns:
        (figure, axes) tuple
    """
    train = task.get("train", [])
    test_input = task.get("test_input")
    ground_truth = task.get("ground_truth")

    n_train = len(train)
    n_pred = len(predictions) if predictions else 0

    # Figure: train examples + test/gt + predictions
    n_rows = max(n_train, 1)
    n_cols = 2 + n_pred + 1

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = axes.reshape(1, 1)
    elif n_rows == 1:
        axes = axes.reshape(1, -1)

    col = 0

    # Training examples
    for i, ex in enumerate(train):
        _plot_grid(axes[i, col], ex["input"], f"Train {i+1} Input")
    col += 1
    
    for i, ex in enumerate(train):
        _plot_grid(axes[i, col], ex["output"], f"Train {i+1} Output")
    col += 1

    # Test input and ground truth
    if n_pred == 0:
        for i in range(n_train):
            if i == 0:
                _plot_grid(axes[i, col], test_input, "Test Input")
        col += 1
        for i in range(n_train):
            if i == 0:
                _plot_grid(axes[i, col], ground_truth, "Ground Truth")
    else:
        for strategy_name, pred_grid in predictions.items():
            for i in range(n_train):
                if i == 0:
                    _plot_grid(axes[i, col], pred_grid, f"Pred: {strategy_name}")
            col += 1
        for i in range(n_train):
            if i == 0:
                _plot_grid(axes[i, col], ground_truth, "Ground Truth")

    plt.tight_layout()
    return fig, axes


def visualize_single_strategy(
    task: Dict,
    prediction: List[List[int]],
    strategy: str,
):
    """Visualize a single strategy result."""
    train = task.get("train", [])
    test_input = task.get("test_input")
    ground_truth = task.get("ground_truth")
    correct = prediction == ground_truth

    n_train = len(train)
    fig, axes = plt.subplots(n_train + 1, 3, figsize=(12, 4 * (n_train + 1)))
    if n_train + 1 == 1:
        axes = axes.reshape(1, -1)

    # Training examples
    for i, ex in enumerate(train):
        _plot_grid(axes[i, 0], ex["input"], f"Train {i+1} Input")
        _plot_grid(axes[i, 1], ex["output"], f"Train {i+1} Output")
        axes[i, 2].axis("off")

    # Test row
    test_row = n_train
    _plot_grid(axes[test_row, 0], test_input, "Test Input")
    _plot_grid(axes[test_row, 1], prediction, f"{strategy} Prediction")
    _plot_grid(axes[test_row, 2], ground_truth, "Ground Truth")

    # Color prediction border
    color = "green" if correct else "red"
    for spine in axes[test_row, 1].spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(3)

    fig.suptitle(
        f"Strategy: {strategy} | Correct: {correct}",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    return fig


# ============================================================================
# Accuracy Computation
# ============================================================================

def compute_accuracy(
    predictions: List[Optional[List[List[int]]]],
    ground_truths: List[List[List[int]]],
) -> float:
    """
    Compute exact match accuracy.
    
    Args:
        predictions: List of predicted grids
        ground_truths: List of ground truth grids
    
    Returns:
        Accuracy as float in [0, 1]
    """
    assert len(predictions) == len(ground_truths)
    correct = sum(1 for p, g in zip(predictions, ground_truths) if p == g)
    return correct / len(predictions) if predictions else 0.0


def compute_accuracy_per_strategy(
    results: List[Dict],
) -> float:
    """
    Compute accuracy from results list.
    
    Args:
        results: List of result dicts with 'correct' key
    
    Returns:
        Accuracy as float in [0, 1]
    """
    if not results:
        return 0.0
    correct = sum(1 for r in results if r.get("correct", False))
    return correct / len(results)
