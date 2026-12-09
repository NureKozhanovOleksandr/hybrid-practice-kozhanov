"""HYBRID (neuro-symbolic) pipeline:

    problem text --(LLM formalizer)--> IR --(validation)--> Z3 solver --(presentation)--> answer
"""
import ast
import json
import re
from typing import Any, Optional

from pydantic import BaseModel, Field

import ir_solver
import llm
from answer import Answer


class HybridError(Exception):
    """The hybrid pipeline could not produce an answer (recorded by run.py as an error, not as status "none")."""


class IRModel(BaseModel):
    """JSON schema the formalizer must follow. Keep it in sync with docs/ir.md."""
    variables: dict[str, Any]
    all_different: list[list[str]] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    objective: Optional[dict[str, str]] = None


IR_SPEC = """IR format (JSON):
{
  "variables": {"<name>": [lo, hi]  or  {"values": [v1, v2, ...]}},     integer variables and their domains
  "all_different": [["<name>", ...], ...],                                 groups whose values must all differ
  "constraints": ["<expression>", ...],                                    every expression must be true
  "objective": {"maximize": "<expression>"}  or  {"minimize": "<expression>"}   ONLY for optimisation problems
}
Expressions may use: integer numbers, variable names, + - * // %, == != < <= > >=, and, or, not, abs(), parentheses.
Inside arithmetic a comparison counts as 1 (true) or 0 (false), e.g. "(A == 1) + (B == 1) == 1".
Variable names must be identifiers: letters, digits and underscores only, no spaces."""

SYSTEM = "You translate logic puzzles into a formal constraint representation. Output compact valid JSON only."

FORMALIZER_PROMPT = """Translate the puzzle below into the IR format. Do not solve the puzzle yourself; encode every rule as exact mathematical constraints.

{ir_spec}

CRITICAL RULES:
1. Declare EVERY entity and attribute value mentioned in the puzzle inside "variables". Never reference an undeclared variable.
2. Domain syntax:
   - Use [lo, hi] (two integers: min and max) for a contiguous range, e.g. [1, 5].
   - Use {{"values": [v1, v2, v3]}} (an object with key "values") for a discrete list of specific integers, e.g. {{"values": [10, 20, 30]}}.
3. Never mix variables from different categories in the same "all_different" list! If N people have N tasks and N items, create THREE separate "all_different" lists of length N (one for people, one for tasks, one for items).
4. Exact translation of positional and ordering relations (where 1 = first / front / leftmost / Monday / youngest / lightest):
   - "A is to the left of B" / "A is earlier than B" / "A is in front of B" / "A is younger than B": "A < B"
   - "A is behind B" / "A is after B" / "A is older than B" / "A is heavier than B": "A > B"
   - "A is directly in front of B" / "A is immediately before B" / "A is immediately to the left of B": "A + 1 == B" (A has a smaller number than B!)
   - "A is directly behind B" / "A is immediately after B": "A == B + 1"
   - "A and B are next to each other" / "adjacent" / "consecutive": "abs(A - B) == 1"
   - "X is the heaviest / oldest / largest": write "X > Y" for every other variable Y.
5. Keep JSON compact without extra whitespace or comments.

WORKED EXAMPLE 1 (discrete values):
Puzzle: "Three parcels P, Q, R weigh 2, 5, and 8 kg in some order. P is heavier than Q. R is not the lightest."
IR:
{{
  "variables": {{"P": {{"values": [2, 5, 8]}}, "Q": {{"values": [2, 5, 8]}}, "R": {{"values": [2, 5, 8]}}}},
  "all_different": [["P", "Q", "R"]],
  "constraints": ["P > Q", "R > 2"]
}}

WORKED EXAMPLE 2 (multi-attribute schedule):
Puzzle: "Three friends — Anna, Bohdan, Marta — each bought one fruit (apple, pear, plum) on Monday, Tuesday, or Wednesday, one per day. Anna bought earlier than Bohdan. Pear was on Tuesday. Marta bought plum."
IR:
{{
  "variables": {{"Anna": [1, 3], "Bohdan": [1, 3], "Marta": [1, 3], "apple": [1, 3], "pear": [1, 3], "plum": [1, 3]}},
  "all_different": [["Anna", "Bohdan", "Marta"], ["apple", "pear", "plum"]],
  "constraints": ["Anna < Bohdan", "pear == 2", "Marta == plum"]
}}

Puzzle:
{text}
{feedback}"""

IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _domain_values(domain: Any) -> set[int]:
    if isinstance(domain, list) and len(domain) == 2:
        return set(range(domain[0], domain[1] + 1))
    if isinstance(domain, dict) and "values" in domain:
        return set(domain["values"])
    return set()


def normalize_ir(ir: dict) -> dict:
    """Fix common structural quirks from small LLMs (e.g. list of >2 ints used instead of {'values': [...]})."""
    variables = ir.get("variables")
    if isinstance(variables, dict):
        fixed_vars: dict[str, Any] = {}
        for name, domain in variables.items():
            if isinstance(domain, list) and len(domain) != 2 and all(
                isinstance(x, int) and not isinstance(x, bool) for x in domain
            ):
                fixed_vars[name] = {"values": domain}
            else:
                fixed_vars[name] = domain
        ir["variables"] = fixed_vars
    return ir


def formalize(problem: dict, feedback: Optional[str] = None) -> dict:
    """Ask the model for an IR encoding of the problem. `feedback` = error messages from a previous attempt."""
    fb = f"\nYour previous encoding was rejected:\n{feedback}\nFix these problems.\n" if feedback else ""
    prompt = FORMALIZER_PROMPT.format(ir_spec=IR_SPEC, text=problem["text"], feedback=fb)
    parsed, _raw = llm.ask_json(prompt, IRModel, system=SYSTEM)
    return normalize_ir(parsed.model_dump(exclude_none=True))


def validate_ir(ir: dict) -> list[str]:
    """Return a list of human-readable error messages; an empty list means the IR is valid."""
    errors: list[str] = []

    variables = ir.get("variables")
    if not isinstance(variables, dict) or not variables:
        return ["'variables' must be a non-empty dictionary mapping variable names to domains."]

    for name, domain in variables.items():
        if not isinstance(name, str) or not IDENT_RE.match(name):
            errors.append(f"Invalid variable name '{name}': must match ^[A-Za-z_][A-Za-z0-9_]*$.")
        if isinstance(domain, list):
            if len(domain) != 2 or not all(isinstance(x, int) and not isinstance(x, bool) for x in domain):
                errors.append(f"Domain for '{name}' must be [lo, hi] of two integers, got {domain}.")
            elif domain[0] > domain[1]:
                errors.append(f"Domain for '{name}' has lo > hi: {domain[0]} > {domain[1]}.")
        elif isinstance(domain, dict) and "values" in domain:
            vals = domain["values"]
            if not isinstance(vals, list) or not vals or not all(
                isinstance(x, int) and not isinstance(x, bool) for x in vals
            ):
                errors.append(f"Domain 'values' for '{name}' must be a non-empty list of integers.")
        else:
            errors.append(
                f"Invalid domain for '{name}': expected [lo, hi] or {{'values': [...]}}, got {domain}."
            )

    all_diff = ir.get("all_different", [])
    if not isinstance(all_diff, list):
        errors.append("'all_different' must be a list of variable name lists.")
    else:
        for group in all_diff:
            if not isinstance(group, list):
                errors.append(f"Each entry in 'all_different' must be a list, got {group}.")
                continue
            unknown = [v for v in group if v not in variables]
            for var in unknown:
                errors.append(
                    f"Unknown variable '{var}' in 'all_different'. Declare '{var}' in 'variables'."
                )
            if not unknown and not errors:
                union_vals: set[int] = set()
                for var in group:
                    union_vals |= _domain_values(variables[var])
                if len(group) > len(union_vals):
                    errors.append(
                        f"all_different group {group} has {len(group)} variables but only {len(union_vals)} possible values; separate different categories into distinct all_different lists."
                    )

    constraints = ir.get("constraints", [])
    if isinstance(constraints, list):
        for expr in constraints:
            if isinstance(expr, str):
                try:
                    tree = ast.parse(expr, mode="eval")
                    names = [n.id for n in ast.walk(tree) if isinstance(n, ast.Name)]
                    if len(names) >= 2 and len(set(names)) == 1:
                        errors.append(
                            f"Constraint '{expr}' compares variable '{names[0]}' to itself; check variable names."
                        )
                except SyntaxError:
                    pass

    if errors:
        return errors

    try:
        ir_solver.build(ir)
    except ValueError as exc:
        errors.append(f"{exc}. Every variable used in constraints must be declared in 'variables'.")

    return errors


def run_solver(ir: dict) -> dict:
    """Run Z3 on the IR with limit=2 so 'unique' and 'multiple' solutions can be distinguished."""
    return ir_solver.solve(ir, limit=2)


PRESENT_PROMPT = """A puzzle has been solved by a constraint solver. Rewrite the solver's result in the required
answer format. Do NOT solve the puzzle again - only translate the solver's assignment.

Rules:
- Map each variable assignment directly into the requested JSON keys and values.
- If variables represent positions or days (e.g., Monday=1..Friday=5, or rooms 1..5), group all attributes that share the same numeric value into that room/day object.
- Use the exact spelling and casing specified in the answer format.

Puzzle:
{text}

Encoding used by the solver:
{ir}

Solver assignment (variable -> value):
{assignment}

{answer_format}"""


def present(problem: dict, ir: dict, result: dict) -> dict:
    """Turn the solver result into the required answer format."""
    status = result["status"]
    if status == "none":
        return Answer(status="none").model_dump()
    prompt = PRESENT_PROMPT.format(
        text=problem["text"],
        ir=json.dumps(ir, ensure_ascii=False),
        assignment=json.dumps(result["solutions"][0], ensure_ascii=False),
        answer_format=problem["answer_format"],
    )
    parsed, _raw = llm.ask_json(prompt, Answer)
    return Answer(status=status, solution=parsed.solution, objective=result.get("objective")).model_dump()


def solve(problem: dict) -> dict:
    """Returns {"answer": <Answer as dict>, "trace": {...}}. Raise HybridError if no answer can be produced."""
    trace: dict[str, Any] = {"attempts": []}

    ir = formalize(problem)
    errors = validate_ir(ir)
    trace["attempts"].append({"ir": ir, "errors": errors})

    if errors:
        ir = formalize(problem, feedback="\n".join(errors))
        errors = validate_ir(ir)
        trace["attempts"].append({"ir": ir, "errors": errors})

    if errors:
        raise HybridError("invalid IR: " + "; ".join(errors))

    try:
        result = run_solver(ir)
    except ValueError as e:
        raise HybridError(f"solver rejected the IR: {e}") from e

    trace["solver"] = {
        "status": result["status"],
        "n_solutions": len(result["solutions"]),
        "objective": result.get("objective"),
        "first_solution": result["solutions"][0] if result["solutions"] else None,
    }

    answer = present(problem, ir, result)
    return {"answer": answer, "trace": trace}
