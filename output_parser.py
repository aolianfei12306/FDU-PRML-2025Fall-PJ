"""
Robust Output Parsing Module for ARC predictions.

Implements the multi-stage parsing pipeline described in paper Section 3.1:

STAGE 1: Code Block Removal
  - Normalize input by removing markdown code block markers (```python ... ```)

STAGE 2: Pattern Matching
  - Extract all potential 2D integer list candidates using regex
  - Flexible whitespace formatting support

STAGE 3: Validation and Selection
  - Validate candidates against strict criteria (JSON, type, rectangularity)
  - Prefer last occurrence (greedy backward search strategy)
  - Return first valid match from end

This parser is robust to:
- Interspersed reasoning text, code, and multiple candidate solutions
- Markdown formatting issues
- Flexible whitespace in array notation
"""

import json
import re
from typing import List, Optional, Tuple


def parse_output(text: str) -> Optional[List[List[int]]]:
    """
    Parse model output to extract predicted grid.
    
    Robust multi-stage parsing:
    1. Remove markdown code blocks
    2. Find all 2D integer array candidates
    3. Validate (JSON, rectangularity, type)
    4. Prefer last occurrence
    
    Args:
        text: Free-form model output (may contain reasoning, code, etc.)
    
    Returns:
        Parsed grid as List[List[int]] or None if no valid grid found
    
    Validation criteria:
        - Valid JSON syntax
        - Type correctness: List[List[int]]
        - Non-empty: height > 0, width > 0
        - Rectangular: all rows have identical width
    """
    if text is None:
        return None

    # STAGE 1: Remove code block markers
    # Handles: ```python ... ```, ```json ... ```, etc.
    text_clean = re.sub(r"```(?:\w+)?\s*([\s\S]*?)\s*```", r"\1", text)

    # STAGE 2: Pattern matching - find all 2D integer lists
    # Matches flexible whitespace:
    # - [[1,2,3],[4,5,6]] - compact
    # - [[ 1 , 2 , 3 ],[ 4 , 5 , 6 ]] - with spaces
    # - [[1, 2, 3], [4, 5, 6]] - standard formatting
    pattern = r"\[\s*\[(?:\s*\d+\s*,?\s*)*\]\s*(?:,\s*\[(?:\s*\d+\s*,?\s*)*\]\s*)*\]"
    matches = re.findall(pattern, text_clean)

    if not matches:
        return None

    # STAGE 3: Validation and selection
    # Try from last match backwards (greedy backward search - prefer final answer)
    for candidate in reversed(matches):
        try:
            grid = json.loads(candidate)
        except json.JSONDecodeError:
            continue

        # Validate structure
        if not isinstance(grid, list):
            continue
        
        # Must contain lists
        if not grid:
            continue
        
        if not all(isinstance(row, list) for row in grid):
            continue

        # All elements must be integers
        if not all(all(isinstance(x, int) for x in row) for row in grid):
            continue

        # Must be rectangular (all rows same length)
        row_lengths = {len(row) for row in grid}
        if len(row_lengths) != 1:
            continue

        # Valid grid found
        return grid

    return None


def parse_output_with_reasoning(text: str) -> Tuple[str, Optional[List[List[int]]]]:
    """
    Extract reasoning text and final grid from model output.
    
    Useful for CoT and Iterative strategies where we want to preserve
    the full reasoning for debugging/analysis while also extracting the grid.
    
    Args:
        text: Model output with reasoning and grid
    
    Returns:
        Tuple of (reasoning_text, parsed_grid)
        - reasoning_text: Full original output
        - parsed_grid: Extracted grid or None
    """
    if text is None:
        return None, None

    grid = parse_output(text)
    return text, grid


def validate_grid(grid: Optional[List[List[int]]]) -> bool:
    """
    Validate a grid meets structural requirements.
    
    Args:
        grid: Grid to validate
    
    Returns:
        True if grid is valid, False otherwise
    """
    if grid is None:
        return False
    
    if not isinstance(grid, list):
        return False
    
    if not grid:
        return False
    
    if not all(isinstance(row, list) for row in grid):
        return False
    
    if not all(all(isinstance(x, int) for x in row) for row in grid):
        return False
    
    row_lengths = {len(row) for row in grid}
    if len(row_lengths) != 1:
        return False
    
    return True


def grid_to_string(grid: List[List[int]]) -> str:
    """Convert grid to compact JSON string format."""
    return json.dumps(grid)


def string_to_grid(s: str) -> Optional[List[List[int]]]:
    """Parse grid from JSON string."""
    try:
        grid = json.loads(s)
        if validate_grid(grid):
            return grid
    except json.JSONDecodeError:
        pass
    return None


def grids_equal(grid1: Optional[List[List[int]]], grid2: Optional[List[List[int]]]) -> bool:
    """
    Check if two grids are exactly equal.
    
    Element-wise comparison including dimensions.
    """
    if grid1 is None or grid2 is None:
        return grid1 == grid2
    
    if len(grid1) != len(grid2):
        return False
    
    for row1, row2 in zip(grid1, grid2):
        if row1 != row2:
            return False
    
    return True


# ============================================================================
# Parsing Statistics and Debugging
# ============================================================================

def parse_output_with_fallback(text: str, fallback_value: Optional[List[List[int]]] = None) -> Optional[List[List[int]]]:
    """
    Parse with optional fallback value if parsing fails.
    
    Useful for benchmarking where failure might use a default prediction.
    """
    result = parse_output(text)
    return result if result is not None else fallback_value


def extract_all_candidates(text: str) -> List[Optional[List[List[int]]]]:
    """
    Extract ALL 2D integer arrays found in text.
    
    Useful for debugging and understanding parser behavior.
    Returns list of grids (validated) in order found.
    """
    if text is None:
        return []

    # Remove code blocks
    text_clean = re.sub(r"```(?:\w+)?\s*([\s\S]*?)\s*```", r"\1", text)

    # Find all candidates
    pattern = r"\[\s*\[(?:\s*\d+\s*,?\s*)*\]\s*(?:,\s*\[(?:\s*\d+\s*,?\s*)*\]\s*)*\]"
    matches = re.findall(pattern, text_clean)

    results = []
    for candidate in matches:
        try:
            grid = json.loads(candidate)
            if validate_grid(grid):
                results.append(grid)
            else:
                results.append(None)
        except json.JSONDecodeError:
            results.append(None)

    return results
