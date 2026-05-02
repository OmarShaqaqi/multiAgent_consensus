"""Simple multi-agent average consensus simulation.

Each agent starts with a scalar value. At every step, an agent updates its
value by averaging its current value with the values of its neighbors. If the
communication graph is connected, all agents converge to the same consensus
value.
"""

from __future__ import annotations

import argparse
import random
from typing import Iterable


def build_graph(agent_count: int, topology: str) -> list[list[int]]:
    """Return an undirected neighbor list for the requested topology."""
    if agent_count < 2:
        raise ValueError("agent_count must be at least 2")

    neighbors: list[set[int]] = [set() for _ in range(agent_count)]

    def connect(left: int, right: int) -> None:
        neighbors[left].add(right)
        neighbors[right].add(left)

    if topology == "line":
        for agent in range(agent_count - 1):
            connect(agent, agent + 1)
    elif topology == "ring":
        for agent in range(agent_count):
            connect(agent, (agent + 1) % agent_count)
    elif topology == "complete":
        for agent in range(agent_count):
            for other in range(agent + 1, agent_count):
                connect(agent, other)
    else:
        raise ValueError(f"unknown topology: {topology}")

    return [sorted(agent_neighbors) for agent_neighbors in neighbors]


def consensus_step(values: list[float], neighbors: list[list[int]]) -> list[float]:
    """Perform one synchronous average-consensus update."""
    next_values: list[float] = []

    for agent, agent_neighbors in enumerate(neighbors):
        local_group = [agent, *agent_neighbors]
        next_values.append(sum(values[i] for i in local_group) / len(local_group))

    return next_values


def disagreement(values: Iterable[float]) -> float:
    """Return max-min spread across all agents."""
    values = list(values)
    return max(values) - min(values)


def run_consensus(
    initial_values: list[float],
    neighbors: list[list[int]],
    tolerance: float,
    max_steps: int,
) -> list[list[float]]:
    """Run consensus until values are close enough or max_steps is reached."""
    history = [initial_values]

    for _ in range(max_steps):
        current = history[-1]
        if disagreement(current) <= tolerance:
            break
        history.append(consensus_step(current, neighbors))

    return history


def format_values(values: Iterable[float]) -> str:
    return "  ".join(f"{value:8.4f}" for value in values)


def parse_initial_values(raw_values: str | None, agent_count: int) -> list[float]:
    if raw_values is None:
        random.seed(7)
        return [round(random.uniform(0, 100), 2) for _ in range(agent_count)]

    values = [float(value.strip()) for value in raw_values.split(",")]
    if len(values) != agent_count:
        raise ValueError(
            f"expected {agent_count} initial values, received {len(values)}"
        )
    return values


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a simple multi-agent average consensus algorithm."
    )
    parser.add_argument("-n", "--agents", type=int, default=5, help="number of agents")
    parser.add_argument(
        "-t",
        "--topology",
        choices=["line", "ring", "complete"],
        default="ring",
        help="communication graph topology",
    )
    parser.add_argument(
        "--initial",
        help="comma-separated initial values, for example: 10,40,25,90,5",
    )
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--max-steps", type=int, default=100)
    args = parser.parse_args()

    initial_values = parse_initial_values(args.initial, args.agents)
    neighbors = build_graph(args.agents, args.topology)
    history = run_consensus(
        initial_values=initial_values,
        neighbors=neighbors,
        tolerance=args.tolerance,
        max_steps=args.max_steps,
    )

    print(f"Topology: {args.topology}")
    print(f"Neighbors: {neighbors}")
    print()
    print("Step     Agent values")
    print(f"{0:>4}     {format_values(history[0])}")

    for step, values in enumerate(history[1:], start=1):
        print(f"{step:>4}     {format_values(values)}")

    final_values = history[-1]
    print()
    print(f"Finished in {len(history) - 1} steps")
    print(f"Final disagreement: {disagreement(final_values):.6f}")
    print(f"Consensus value: {sum(final_values) / len(final_values):.4f}")


if __name__ == "__main__":
    main()
