"""
c/intelligence/skills.py — Self-Developing & Versioned Skills Engine
====================================================================

Implements the Q2 pillar of the Qwanto Autonomous Intelligence Engine.
Each Skill is a self-contained, testable, and versioned capability unit:
- Identity & Domain Scope (e.g. coding, data analysis, math reasoning, project management).
- Professional System Prompt & Operational Constraints.
- Permitted Tools & Sandboxed Execution Boundary.
- Positive (few-shot) and Negative (counter-examples) cases.
- Automated Quality Tests (Unit/Regression Test Fixtures).
- Semantic Versioning (SemVer) with safe Rollback.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class SkillTest:
    prompt: str
    expected_substrings: List[str] = field(default_factory=list)
    forbidden_substrings: List[str] = field(default_factory=list)
    requires_tool: Optional[str] = None


@dataclass
class SkillVersion:
    version: str
    updated_at: float
    change_reason: str
    instructions: str


@dataclass
class Skill:
    name: str
    domain: str
    description: str
    instructions: str
    allowed_tools: List[str] = field(default_factory=list)
    positive_examples: List[Dict[str, str]] = field(default_factory=list)
    negative_examples: List[Dict[str, str]] = field(default_factory=list)
    tests: List[SkillTest] = field(default_factory=list)
    version: str = "1.0.0"
    version_history: List[SkillVersion] = field(default_factory=list)
    enabled: bool = True

    def update_instructions(self, new_instructions: str, reason: str, bump_type: str = "minor") -> None:
        """Saves current state to history and updates instructions with version bump."""
        self.version_history.append(SkillVersion(
            version=self.version,
            updated_at=time.time(),
            change_reason=reason,
            instructions=self.instructions,
        ))
        major, minor, patch = map(int, self.version.split("."))
        if bump_type == "major":
            major += 1; minor = 0; patch = 0
        elif bump_type == "minor":
            minor += 1; patch = 0
        else:
            patch += 1
        self.version = f"{major}.{minor}.{patch}"
        self.instructions = new_instructions

    def rollback(self) -> bool:
        """Rolls back to the previous version if available."""
        if not self.version_history:
            return False
        prev = self.version_history.pop()
        self.version = prev.version
        self.instructions = prev.instructions
        return True

    def validate_output(self, prompt: str, output: str) -> Tuple[bool, List[str]]:
        """Runs quality assertion tests against output."""
        failures = []
        for t in self.tests:
            if t.prompt.strip() == prompt.strip():
                for exp in t.expected_substrings:
                    if exp.lower() not in output.lower():
                        failures.append(f"Missing expected text: {exp}")
                for forb in t.forbidden_substrings:
                    if forb.lower() in output.lower():
                        failures.append(f"Contains forbidden text: {forb}")
        return len(failures) == 0, failures


class SkillRegistry:
    """Registry managing dynamic skill discovery, execution, testing, and persistence."""

    def __init__(self, storage_dir: Optional[Path] = None):
        if storage_dir is None:
            storage_dir = Path(__file__).resolve().parent.parent.parent / "data" / "intelligence" / "skills"
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.skills: Dict[str, Skill] = {}
        self._load_builtins()
        self._load_custom()

    def _load_builtins(self) -> None:
        """Registers default professional skills."""
        # 1. Coding & System Architecture
        self.register(Skill(
            name="coding_engineer",
            domain="software_engineering",
            description="Production-grade programming, architecture design, and precise debugging.",
            instructions=(
                "Act as an elite software engineer. Write idiomatic, robust, and mathematically sound code. "
                "Adhere to strict boundary constraints, preserve APIs, and test thoroughly before suggesting changes."
            ),
            allowed_tools=["read_file", "edit_file", "run_command"],
            tests=[
                SkillTest(
                    prompt="Write a binary search function in Python.",
                    expected_substrings=["def binary_search", "left", "right"],
                    forbidden_substrings=["eval("],
                )
            ],
            version="1.0.0",
        ))

        # 2. Mathematical & Logical Reasoning
        self.register(Skill(
            name="math_reasoning",
            domain="mathematics",
            description="Rigorous mathematical derivations, proofs, and numerical verification.",
            instructions=(
                "Execute rigorous step-by-step mathematical reasoning. State all equations, verify intermediate values, "
                "and ensure dimensional consistency. Provide precise numerical results without ungrounded approximations."
            ),
            allowed_tools=[],
            tests=[
                SkillTest(
                    prompt="Calculate cross-entropy loss for uniform distribution over 4 classes.",
                    expected_substrings=["1.386", "ln(4)"],
                    forbidden_substrings=[],
                )
            ],
            version="1.0.0",
        ))

        # 3. Scientific Research & Synthesis
        self.register(Skill(
            name="scientific_research",
            domain="research",
            description="Academic synthesis, paper review, hypothesis evaluation, and empirical benchmarking.",
            instructions=(
                "Synthesize scientific literature objectively. Contrast hypotheses against empirical data. "
                "Report empirical metrics (PPL, NLL, FLOPs, Latency) accurately and refuse speculative claims."
            ),
            allowed_tools=["search_web", "read_file"],
            tests=[
                SkillTest(
                    prompt="Compare AWQ and GPTQ quantization principles.",
                    expected_substrings=["AWQ", "salient", "Hessian"],
                    forbidden_substrings=[],
                )
            ],
            version="1.0.0",
        ))

        # 4. Data Analysis & Optimization
        self.register(Skill(
            name="data_profiler",
            domain="performance_analysis",
            description="Layer-by-layer runtime profiling, memory residency analysis, and bottleneck detection.",
            instructions=(
                "Analyze runtime telemetry, memory allocations, and kernel latencies. Pinpoint roofline bottlenecks "
                "between compute-bound and memory-bound regimes and prescribe minimal, effective optimizations."
            ),
            allowed_tools=["run_command"],
            tests=[
                SkillTest(
                    prompt="Evaluate memory overhead of Paged KV Cache vs linear cache.",
                    expected_substrings=["Paged KV", "fragmentation"],
                    forbidden_substrings=[],
                )
            ],
            version="1.0.0",
        ))

    def _load_custom(self) -> None:
        """Loads custom skills persisted as JSON files."""
        for p in self.storage_dir.glob("*.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                tests = [SkillTest(**t) for t in data.pop("tests", [])]
                history = [SkillVersion(**v) for v in data.pop("version_history", [])]
                skill = Skill(**data, tests=tests, version_history=history)
                self.skills[skill.name] = skill
            except Exception:
                continue

    def save(self, skill_name: str) -> bool:
        skill = self.skills.get(skill_name)
        if not skill:
            return False
        p = self.storage_dir / f"{skill.name}.json"
        data = asdict(skill)
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return True

    def register(self, skill: Skill) -> None:
        self.skills[skill.name] = skill

    def get(self, name: str) -> Optional[Skill]:
        return self.skills.get(name)

    def route_skill(self, query: str) -> Optional[Skill]:
        """Simple keyword/intent routing to best matching skill."""
        q = query.lower()
        if any(k in q for k in ["code", "bug", "python", "compile", "function", "c++", "class", "fix"]):
            return self.skills.get("coding_engineer")
        if any(k in q for k in ["math", "formula", "equation", "loss", "perplexity", "nll", "entropy"]):
            return self.skills.get("math_reasoning")
        if any(k in q for k in ["profile", "benchmark", "latency", "memory", "vram", "speed", "ttft"]):
            return self.skills.get("data_profiler")
        if any(k in q for k in ["paper", "research", "compare", "awq", "gptq", "study"]):
            return self.skills.get("scientific_research")
        return None

    def list_skills(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": s.name,
                "domain": s.domain,
                "description": s.description,
                "version": s.version,
                "allowed_tools": s.allowed_tools,
                "enabled": s.enabled,
                "test_count": len(s.tests),
            }
            for s in self.skills.values()
        ]

