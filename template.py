"""
Unified Prompt Template System for ARC Tasks.

Implements the modular prompt engineering architecture described in the paper:
- PromptTemplate (abstract base class): Standardizes prompt construction
- construct_prompt(): Build complete message list for API calls
- parse_output(): Extract structured grid predictions from free-form text

Four main strategies:
1. BaselinePromptTemplate: Simple few-shot prediction without reasoning
2. VerbosePromptTemplate: Explicit constraints without intermediate output
3. CoTPromptTemplate: Chain-of-thought with structured reasoning steps
4. SpatialPromptTemplate: Enhanced with spatial object information
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Optional


# ============================================================================
# Grid Formatting Helper (shared across all strategies)
# ============================================================================

def _format_grid(grid: List[List[int]]) -> str:
    """
    Format a 2D grid for display in prompts.
    
    Displays grid with height/width, row/column indices for spatial clarity.
    Format:
        Grid (height=h, width=w)
        c0 c1 c2 ... c(w-1)
        r0: ...
        r1: ...
    """
    if grid is None:
        return "None (no grid provided)"
    if not grid:
        return "Empty grid"
    
    h = len(grid)
    w = len(grid[0]) if grid[0] else 0
    
    lines = []
    lines.append(f"Grid (height={h}, width={w})")
    
    # Column header
    header = "    " + " ".join([f"c{j}" for j in range(w)])
    lines.append(header)
    
    # Rows with row index
    for i, row in enumerate(grid):
        row_str = " ".join(str(x) for x in row)
        lines.append(f"r{i}:  {row_str}")
    
    return "\n".join(lines)


# ============================================================================
# Abstract Base Class
# ============================================================================

class PromptTemplate(ABC):
    """
    Abstract base class for all prompt strategies.
    
    Standardizes the interface for:
    - system(): System message content
    - user(): User message content for each round
    - construct_prompt(): Build complete message list for API
    """

    @abstractmethod
    def system(self) -> str:
        """Return the system message content."""
        pass

    @abstractmethod
    def user(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
        round_index: int = 0,
        previous_output_text: Optional[str] = None,
        wrong_case_examples: Optional[List[Dict]] = None,
        spatial_info: Optional[Dict] = None,
    ) -> str:
        """
        Return the user message content for this round.
        
        Args:
            train_examples: List of training examples with 'input' and 'output' keys
            test_input: Test grid to solve
            round_index: Current round (for multi-round strategies)
            previous_output_text: Model output from previous round (if iterating)
            wrong_case_examples: Failed examples for learning-from-failure (Method 3)
            spatial_info: Extracted spatial features from Method 1
        """
        pass

    def construct_prompt(
        self,
        task_raw: Dict,
        round_index: int = 0,
        previous_output_text: Optional[str] = None,
        wrong_case_examples: Optional[List[Dict]] = None,
        spatial_info: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        Build complete prompt message list for API call.
        
        Returns list of role-content dicts: [{"role": "system", "content": ...}, ...]
        """
        train_examples = task_raw.get("train", [])
        
        # Handle both 'test_input' (new format) and 'test' (legacy format)
        test_input = task_raw.get("test_input")
        if test_input is None:
            test = task_raw.get("test", [])
            test_input = test[0].get("input") if test else None
        
        if test_input is None:
            raise ValueError("task_raw must contain 'test_input' field with grid data")
        
        return [
            {"role": "system", "content": self.system()},
            {
                "role": "user",
                "content": self.user(
                    train_examples,
                    test_input,
                    round_index,
                    previous_output_text,
                    wrong_case_examples,
                    spatial_info,
                ),
            },
        ]


# ============================================================================
# Strategy 1: Baseline (No reasoning output required)
# ============================================================================

class BaselinePromptTemplate(PromptTemplate):
    """
    Baseline strategy: Simple few-shot prediction.
    
    Displays training examples and test input, asks for direct grid prediction.
    No intermediate reasoning output required.
    """

    def system(self) -> str:
        return (
            "You are an expert at solving ARC (Abstraction and Reasoning Corpus) tasks. "
            "ARC tasks involve discovering a transformation rule from examples of "
            "input-output grids and applying it to a new input grid."
        )

    def user(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
        round_index: int = 0,
        previous_output_text: Optional[str] = None,
        wrong_case_examples: Optional[List[Dict]] = None,
        spatial_info: Optional[Dict] = None,
    ) -> str:
        lines = ["Here are the training examples.\n"]
        
        # Display training examples
        for idx, ex in enumerate(train_examples):
            lines.append(f"Training Example {idx+1}:")
            lines.append("Input grid:")
            lines.append(_format_grid(ex["input"]))
            lines.append("Output grid:")
            lines.append(_format_grid(ex["output"]))
            lines.append("")

        # Test input
        lines.append("Now solve the test example.")
        lines.append("Test input grid:")
        lines.append(_format_grid(test_input))
        lines.append("")
        
        # Format instructions
        lines.append(
            "Return ONLY the output grid as a Python 2D list of integers.\n"
            "Do NOT include any explanation, text, or code block markers.\n"
            "The format must be like: [[0,1,2],[3,4,5]]"
        )
        
        return "\n".join(lines)


# ============================================================================
# Strategy 1: Verbose (Explicit constraints, no reasoning output)
# ============================================================================

class VerbosePromptTemplate(PromptTemplate):
    """
    Verbose strategy: Explicit task framing and constraints.
    
    Provides rich guidance without requesting intermediate reasoning.
    Key insight: "verbose" refers to instructions, not output.
    """

    def system(self) -> str:
        return (
            "You are solving ARC (Abstraction and Reasoning Corpus) tasks. "
            "Each task follows a single, consistent transformation rule that "
            "maps input grids to output grids. "
            "The same rule must explain ALL training examples and be applied "
            "unchanged to the test input."
        )

    def user(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
        round_index: int = 0,
        previous_output_text: Optional[str] = None,
        wrong_case_examples: Optional[List[Dict]] = None,
        spatial_info: Optional[Dict] = None,
    ) -> str:
        lines = [
            "ARC TASK",
            "=" * 50,
            "You are given several training examples.\n"
            "Each example shows how an INPUT grid is transformed into an OUTPUT grid.\n"
            "Your job is to infer the ONE transformation rule that explains ALL examples.",
            "\nIMPORTANT CONSTRAINTS:",
            "- The rule must be consistent across all training examples",
            "- The rule should involve grid structure, objects, colors, or spatial relationships",
            "- The test output must follow the SAME rule exactly",
            "- Output grid size and colors must be logically consistent with the rule",
            "\nTRAINING EXAMPLES",
            "-" * 50,
        ]
        
        # Training examples with enhanced formatting
        for idx, ex in enumerate(train_examples):
            lines.append(f"\nExample {idx+1}")
            lines.append("Input:")
            lines.append(_format_grid(ex["input"]))
            lines.append("Output:")
            lines.append(_format_grid(ex["output"]))

        # Reasoning guidance (internal, not output)
        lines.extend([
            "\nREASONING INSTRUCTIONS (Internal - Do NOT output this)",
            "- Identify invariant properties across training examples",
            "- Describe the transformation in precise, operational terms",
            "- Ensure the rule explains every input-output pair",
            "\nTEST INPUT",
            "-" * 50,
            _format_grid(test_input),
            "\nFINAL TASK",
            "Apply the inferred transformation rule to the test input.\n"
            "Return ONLY the resulting output grid as a valid Python 2D list of integers.\n"
            "Do NOT include explanations, markdown, or extra text.\n"
            "Correct format example: [[0,1,2],[3,4,5]]"
        ])
        
        return "\n".join(lines)


# ============================================================================
# Strategy 2: Chain-of-Thought (Explicit reasoning steps)
# ============================================================================

class CoTPromptTemplate(PromptTemplate):
    """
    Chain-of-Thought strategy: Explicit intermediate reasoning.
    
    Structures output into:
    1. Observations: Key features per example
    2. Rule Hypothesis: Single concise rule
    3. Validation: Verification against training pairs
    4. Test Application: Derivation of final grid
    
    Enforces separation of reasoning from final grid output.
    """

    def system(self) -> str:
        return (
            "You are an expert solver for ARC (Abstraction and Reasoning Corpus) tasks.\n"
            "Your task is to discover a single consistent transformation rule that explains ALL training examples.\n"
            "The same rule must be applied unchanged to the test input to generate the final output.\n"
            "Provide structured step-by-step reasoning before delivering your final answer."
        )

    def user(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
        round_index: int = 0,
        previous_output_text: Optional[str] = None,
        wrong_case_examples: Optional[List[Dict]] = None,
        spatial_info: Optional[Dict] = None,
    ) -> str:
        lines = [
            "ARC REASONING TASK",
            "=" * 70,
            "You are given several training examples, each with an INPUT grid and OUTPUT grid.\n"
            "Your goal is to infer the single underlying transformation rule that explains all examples.\n"
            "Then apply this same rule to the test input to produce the final output.",
            "\nMETHODOLOGY",
            "-" * 70,
            "Follow this systematic approach, each phase building on the previous:\n"
            "PHASE 1: PATTERN DISCOVERY\n"
            "- Examine each input-output pair individually\n"
            "- Identify what changes and what remains invariant\n"
            "- Note color mappings, element movements, structural changes\n"
            "- Consider distinct regions or objects for analysis\n"
            "- Record dimensional changes if present\n"
            "\nPHASE 2: RULE INDUCTION\n"
            "- Formulate hypotheses that explain all examples\n"
            "- Test each hypothesis thoroughly against every example\n"
            "- Reject hypotheses that require special cases or fail any example\n"
            "- Look for edge cases that reveal the rule's boundaries\n"
            "\nPHASE 3: RULE APPLICATION\n"
            "- Apply the confirmed rule to the test input\n"
            "- Check for edge cases and boundary conditions\n"
            "- Verify output dimensions match expected pattern",
            "\nCOMMON TRANSFORMATION TYPES",
            "-" * 70,
            "1. OBJECT MANIPULATION: moving, rotating, flipping, scaling objects\n"
            "2. COLOR OPERATIONS: mapping, filtering, pattern-based recoloring\n"
            "3. SPATIAL OPERATIONS: cropping, padding, aligning, centering\n"
            "4. SET OPERATIONS: union, intersection, difference of colored regions\n"
            "5. PATTERN COMPLETION: extending sequences, filling missing parts\n"
            "6. GRID TRANSFORMATIONS: splitting, merging, tiling, mirroring",
            "\nTRAINING EXAMPLES",
            "-" * 70,
        ]
        
        # Training examples
        for idx, ex in enumerate(train_examples):
            lines.append(f"\nExample {idx + 1}")
            h_in = len(ex["input"])
            w_in = len(ex["input"][0]) if ex["input"] else 0
            h_out = len(ex["output"])
            w_out = len(ex["output"][0]) if ex["output"] else 0
            lines.append(f"Input (dimensions: {h_in}x{w_in}):")
            lines.append(_format_grid(ex["input"]))
            lines.append(f"Output (dimensions: {h_out}x{w_out}):")
            lines.append(_format_grid(ex["output"]))

        # Test input
        h_test = len(test_input)
        w_test = len(test_input[0]) if test_input else 0
        lines.extend([
            "\nTEST INPUT",
            "-" * 70,
            f"Dimensions: {h_test}x{w_test}",
            _format_grid(test_input),
            "\nREASONING STRUCTURE",
            "-" * 70,
            "Provide your reasoning in this structured format:\n"
            "STEP 1: OBSERVATIONS\n"
            "- List key observations from each training example\n"
            "- Note patterns that repeat across examples\n"
            "\nSTEP 2: RULE HYPOTHESIS\n"
            "- Formulate a clear transformation rule\n"
            "- State the rule in one concise sentence\n"
            "- Specify any conditions or parameters\n"
            "\nSTEP 3: VALIDATION\n"
            "- Verify the rule works for ALL training examples\n"
            "- Explain how each example confirms the rule\n"
            "- Address any apparent contradictions\n"
            "\nSTEP 4: TEST APPLICATION\n"
            "- Apply the rule to the test input\n"
            "- Describe the step-by-step transformation\n"
            "- Double-check for boundary conditions",
            "\nOUTPUT REQUIREMENTS",
            "-" * 70,
            "After completing your reasoning, output ONLY the predicted grid in valid Python 2D list format.\n"
            "Format example: [[0,1,2],[3,4,5]]\n"
            "Do NOT include any additional text, explanations, or markdown after the grid."
        ])
        
        return "\n".join(lines)


# ============================================================================
# Strategy 2+Method1: Spatial Information Enhanced
# ============================================================================

class SpatialPromptTemplate(PromptTemplate):
    """
    Spatial Information Enhanced strategy (Method 1 from paper).
    
    Augments CoT with extracted object-centric features:
    - Connected component objects (color, bounds, centroid, area)
    - Object tracking / movement vectors between examples
    - Explicit spatial relationships and dynamics
    """

    def system(self) -> str:
        return (
            "You are an expert ARC solver with spatial reasoning capabilities.\n"
            "Leverage object-centric information (centroids, movements, shapes) to discover rules.\n"
            "A single consistent transformation rule explains all training examples."
        )

    def user(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
        round_index: int = 0,
        previous_output_text: Optional[str] = None,
        wrong_case_examples: Optional[List[Dict]] = None,
        spatial_info: Optional[Dict] = None,
    ) -> str:
        lines = [
            "ARC TASK WITH SPATIAL ANALYSIS",
            "=" * 70,
            "You are given training examples with detailed spatial information.",
            "\nTRAINING EXAMPLES WITH SPATIAL FEATURES",
            "-" * 70,
        ]
        
        # Training examples with spatial information
        for idx, ex in enumerate(train_examples):
            lines.append(f"\nExample {idx + 1}")
            lines.append("Input:")
            lines.append(_format_grid(ex["input"]))
            lines.append("Output:")
            lines.append(_format_grid(ex["output"]))
            
            # Add spatial info if available
            if spatial_info and idx < len(spatial_info.get("per_example", [])):
                analysis = spatial_info["per_example"][idx]
                if analysis.get("dynamic_features"):
                    lines.append("\nSpatial Dynamics:")
                    for feature in analysis["dynamic_features"]:
                        lines.append(f"  • {feature}")
        
        # Add aggregated summary if available
        if spatial_info and spatial_info.get("summary"):
            lines.extend([
                "\nAGGREGATED SPATIAL PATTERNS",
                "-" * 70,
            ])
            lines.extend(spatial_info["summary"])
        
        # Test input
        lines.extend([
            "\nTEST INPUT",
            "-" * 70,
            _format_grid(test_input),
            "\nREASONING INSTRUCTIONS",
            "-" * 70,
            "1. Analyze spatial features (objects, movements, relationships)",
            "2. Formulate transformation rule based on spatial patterns",
            "3. Validate against ALL examples",
            "4. Apply to test input",
            "\nOUTPUT REQUIREMENTS",
            "-" * 70,
            "Provide reasoning then output ONLY the predicted grid.\n"
            "Format: [[0,1,2],[3,4,5]]"
        ])
        
        return "\n".join(lines)


# ============================================================================
# Strategy 2+Method2: Iterative Refinement (Multi-turn)
# ============================================================================

class IterativePromptTemplate(PromptTemplate):
    """
    Iterative Refinement strategy (Method 2 from paper).
    
    For use in multi-turn dialogue:
    - Incorporates previous round output as context
    - Guides iterative hypothesis refinement
    - Enables self-correction through conversation history
    """

    def system(self) -> str:
        return (
            "You are an expert ARC solver using iterative reasoning.\n"
            "Use the conversation history to refine and verify your hypothesis.\n"
            "Be systematic: propose → validate → refine → apply."
        )

    def user(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
        round_index: int = 0,
        previous_output_text: Optional[str] = None,
        wrong_case_examples: Optional[List[Dict]] = None,
        spatial_info: Optional[Dict] = None,
    ) -> str:
        lines = [
            "ARC ITERATIVE REFINEMENT",
            "=" * 70,
        ]
        
        # Include previous output if iterating
        if round_index > 0 and previous_output_text:
            lines.extend([
                "ROUND " + str(round_index + 1),
                "-" * 70,
                "Review your previous reasoning and refine if needed:",
                "<PREVIOUS OUTPUT>",
                previous_output_text,
                "</PREVIOUS OUTPUT>",
                "",
                "Based on this, can you verify and refine your hypothesis?",
                ""
            ])
        
        # Training examples
        lines.extend([
            "TRAINING EXAMPLES",
            "-" * 70,
        ])
        
        for idx, ex in enumerate(train_examples):
            lines.append(f"\nExample {idx + 1}")
            lines.append("Input:")
            lines.append(_format_grid(ex["input"]))
            lines.append("Output:")
            lines.append(_format_grid(ex["output"]))
        
        # Learning from failure (Method 3)
        if wrong_case_examples:
            lines.extend([
                "\nLEARNING FROM MISTAKES",
                "-" * 70,
                "These are previous failures. Avoid these errors:",
            ])
            for k, wc in enumerate(wrong_case_examples[:3]):
                lines.append(f"\nMistake {k + 1}:")
                lines.append("Test Input:")
                lines.append(_format_grid(wc.get("test_input", [])))
                if wc.get("prediction"):
                    lines.append("Wrong Prediction:")
                    lines.append(_format_grid(wc["prediction"]))
                if wc.get("ground_truth"):
                    lines.append("Correct Output:")
                    lines.append(_format_grid(wc["ground_truth"]))
                lines.append("Lesson: " + wc.get("error_note", "Verify rule against ALL examples"))
        
        # Test input
        lines.extend([
            "\nTEST INPUT",
            "-" * 70,
            "Apply the inferred rule to this test case:",
            _format_grid(test_input),
            "\nREASONING PROCESS",
            "-" * 70,
            "• Hypothesis: State your transformation rule clearly",
            "• Validation: Verify against each training example",
            "• Refinement: Adjust if needed based on findings",
            "• Application: Apply step-by-step to test input",
            "",
            "OUTPUT:",
            "Provide the predicted grid in format: [[0,1,2],[3,4,5]]"
        ])
        
        return "\n".join(lines)


# ============================================================================
# Strategy Registry
# ============================================================================

PROMPT_REGISTRY = {
    "baseline": BaselinePromptTemplate(),
    "verbose": VerbosePromptTemplate(),
    "cot": CoTPromptTemplate(),
    "spatial": SpatialPromptTemplate(),
    "iterative": IterativePromptTemplate(),
}


def get_prompt_template(name: str) -> PromptTemplate:
    """
    Get a prompt template by name.
    
    Args:
        name: Strategy name (baseline, verbose, cot, spatial, iterative)
    
    Returns:
        PromptTemplate instance
    
    Raises:
        ValueError: If strategy name not found
    """
    name = (name or "baseline").lower()
    if name not in PROMPT_REGISTRY:
        raise ValueError(
            f"Unknown prompt strategy: {name}. "
            f"Available: {list(PROMPT_REGISTRY.keys())}"
        )
    return PROMPT_REGISTRY[name]
