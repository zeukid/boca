from __future__ import annotations

import argparse
import ast
import asyncio
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agents.architect_agent import run_architect_agent
from app.agents.ba_agent import run_ba_agent
from app.agents.dev_agent import run_dev_agent
from app.llm.config import load as load_config


REQUIREMENTS = [
    "A simple todo app with user auth",
    "Inventory management for a small warehouse",
    "A REST API for a blog with comments",
    "A booking system for a barbershop",
    "A dashboard showing real-time sales metrics",
]


@dataclass
class AgentResult:
    output: str = ""
    error: str | None = None


@dataclass
class BenchmarkResult:
    model: str
    requirement: str
    ba_score: int
    architect_score: int
    dev_score: int

    @property
    def total(self) -> int:
        return self.ba_score + self.architect_score + self.dev_score


async def collect(stream: AsyncIterator[str]) -> str:
    return "".join([chunk async for chunk in stream])


def parse_json(output: str) -> Any | None:
    try:
        return json.loads(output)
    except (json.JSONDecodeError, TypeError):
        return None


def score_ba(output: str) -> int:
    data = parse_json(output)
    if data is None:
        return 0

    score = 1
    stories = data.get("user_stories", []) if isinstance(data, dict) else []
    if isinstance(stories, list) and len(stories) >= 3:
        score += 1
    if stories and all(
        isinstance(story, dict)
        and isinstance(story.get("acceptance_criteria"), list)
        and bool(story["acceptance_criteria"])
        for story in stories
    ):
        score += 1
    return score


def score_architect(output: str) -> int:
    data = parse_json(output)
    if data is None:
        return 0

    score = 1
    if isinstance(data, dict):
        endpoints = data.get("api_endpoints")
        if isinstance(endpoints, list) and endpoints:
            score += 1

        diagram = data.get("architecture_diagram")
        if isinstance(diagram, str) and any(
            marker in diagram.lower() for marker in ("graph ", "flowchart ")
        ):
            score += 1
    return score


def get_generated_files(data: Any) -> dict[str, str]:
    if not isinstance(data, dict) or not isinstance(data.get("files"), list):
        return {}

    files: dict[str, str] = {}
    for item in data["files"]:
        if (
            isinstance(item, dict)
            and isinstance(item.get("path"), str)
            and isinstance(item.get("content"), str)
        ):
            files[item["path"].replace("\\", "/")] = item["content"]
    return files


def imports_resolve(source: str, generated_files: dict[str, str]) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False

    generated_modules = {
        path.removesuffix(".py").replace("/", ".")
        for path in generated_files
        if path.endswith(".py")
    }
    generated_roots = {module.split(".", 1)[0] for module in generated_modules}

    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                continue
            if node.module:
                imported_roots.add(node.module.split(".", 1)[0])

    for module in imported_roots:
        if module in generated_roots or module in sys.builtin_module_names:
            continue
        if module in getattr(sys, "stdlib_module_names", set()):
            continue
        try:
            if importlib.util.find_spec(module) is None:
                return False
        except (ImportError, ModuleNotFoundError, ValueError):
            return False
    return True


def score_dev(output: str) -> int:
    data = parse_json(output)
    if data is None:
        return 0

    score = 1
    files = get_generated_files(data)
    main_source = files.get("main.py")
    if main_source is None:
        return score

    try:
        ast.parse(main_source)
        score += 1
    except SyntaxError:
        return score

    if imports_resolve(main_source, files):
        score += 1
    return score


async def run_agent(stream: AsyncIterator[str]) -> AgentResult:
    try:
        return AgentResult(output=await collect(stream))
    except Exception as exc:
        return AgentResult(error=f"{type(exc).__name__}: {exc}")


async def run_requirement(model: str, requirement: str) -> BenchmarkResult:
    ba = await run_agent(run_ba_agent(requirement))
    if ba.error:
        print(f"[{model}] BA failed: {ba.error}", file=sys.stderr)

    architect = await run_agent(run_architect_agent(ba.output))
    if architect.error:
        print(f"[{model}] Architect failed: {architect.error}", file=sys.stderr)

    dev = await run_agent(run_dev_agent(requirement, architect.output, ba.output))
    if dev.error:
        print(f"[{model}] Dev failed: {dev.error}", file=sys.stderr)

    return BenchmarkResult(
        model=model,
        requirement=requirement,
        ba_score=score_ba(ba.output),
        architect_score=score_architect(architect.output),
        dev_score=score_dev(dev.output),
    )


async def benchmark(models: list[str], base_url: str | None) -> list[BenchmarkResult]:
    results: list[BenchmarkResult] = []
    original_config = load_config()

    for model in models:
        config = {
            **original_config,
            "backend": "ollama",
            "ollama_model": model,
            "ba_model": model,
            "architect_model": model,
            "dev_model": model,
        }
        if base_url:
            config["ollama_base_url"] = base_url

        with patch("app.llm.client.load_cfg", return_value=config):
            for index, requirement in enumerate(REQUIREMENTS, start=1):
                print(
                    f"[{model}] Running requirement {index}/{len(REQUIREMENTS)}",
                    file=sys.stderr,
                )
                results.append(await run_requirement(model, requirement))

    return results


def markdown_table(models: list[str], results: list[BenchmarkResult]) -> str:
    lookup = {(result.model, result.requirement): result for result in results}
    headers = ["Model"] + [f"R{index}" for index in range(1, len(REQUIREMENTS) + 1)]
    separator = ["---"] * len(headers)
    rows = [
        [model]
        + [
            f"{lookup[(model, requirement)].total}/9"
            for requirement in REQUIREMENTS
        ]
        for model in models
    ]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    lines.append("")
    lines.extend(
        f"- R{index}: {requirement}"
        for index, requirement in enumerate(REQUIREMENTS, start=1)
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark the BA, Architect, and Dev pipeline with Ollama models."
    )
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Ollama model to benchmark; repeat for multiple models.",
    )
    parser.add_argument(
        "--base-url",
        help="Override the configured Ollama base URL.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = asyncio.run(benchmark(args.model, args.base_url))
    print(markdown_table(args.model, results))


if __name__ == "__main__":
    main()
