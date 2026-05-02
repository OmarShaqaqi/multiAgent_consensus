"""Streamlit dashboard for the multi-agent consensus simulation."""

from __future__ import annotations

import math
import time
from typing import Iterable

import pandas as pd
import streamlit as st

from consensus import build_graph, disagreement, parse_initial_values, run_consensus


DEFAULT_VALUES = "10,40,25,90,5"


def history_to_frame(history: list[list[float]]) -> pd.DataFrame:
    rows = []
    for step, values in enumerate(history):
        for agent, value in enumerate(values):
            rows.append({"Step": step, "Agent": f"Agent {agent}", "Value": value})
    return pd.DataFrame(rows)


def spread_to_frame(history: list[list[float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Step": list(range(len(history))),
            "Disagreement": [disagreement(values) for values in history],
        }
    )


def graphviz_source(neighbors: list[list[int]], values: Iterable[float]) -> str:
    values = list(values)
    minimum = min(values)
    maximum = max(values)
    value_range = maximum - minimum or 1.0

    lines = [
        "graph consensus {",
        "  graph [layout=neato, overlap=false, splines=true, bgcolor=\"transparent\"];",
        "  node [shape=circle, style=filled, fontname=\"Helvetica\", width=0.78, height=0.78];",
        "  edge [color=\"#94a3b8\", penwidth=1.8];",
    ]

    for agent, value in enumerate(values):
        intensity = (value - minimum) / value_range
        red = int(44 + intensity * 185)
        green = int(123 + (1 - intensity) * 76)
        blue = int(182 - intensity * 90)
        color = f"#{red:02x}{green:02x}{blue:02x}"
        label = f"A{agent}\\n{value:.2f}"
        lines.append(f'  {agent} [label="{label}", fillcolor="{color}", color="#0f172a"];')

    seen: set[tuple[int, int]] = set()
    for agent, agent_neighbors in enumerate(neighbors):
        for neighbor in agent_neighbors:
            edge = tuple(sorted((agent, neighbor)))
            if edge not in seen:
                seen.add(edge)
                lines.append(f"  {edge[0]} -- {edge[1]};")

    lines.append("}")
    return "\n".join(lines)


def parse_values_for_agent_count(raw_values: str, agent_count: int) -> list[float]:
    values = parse_initial_values(raw_values, agent_count)
    if any(math.isnan(value) or math.isinf(value) for value in values):
        raise ValueError("initial values must be finite numbers")
    return values


def main() -> None:
    st.set_page_config(
        page_title="Multi-Agent Consensus",
        page_icon=".",
        layout="wide",
    )

    if "selected_step" not in st.session_state:
        st.session_state.selected_step = 0

    st.title("Multi-Agent Consensus Dashboard")

    with st.sidebar:
        st.header("Simulation")
        agent_count = st.slider("Agents", min_value=2, max_value=12, value=5)
        topology = st.selectbox("Topology", ["line", "ring", "complete"], index=1)
        initial_raw = st.text_input("Initial values", value=DEFAULT_VALUES)
        tolerance = st.number_input(
            "Tolerance",
            min_value=0.000001,
            max_value=1.0,
            value=0.001,
            format="%.6f",
        )
        max_steps = st.slider("Max steps", min_value=1, max_value=200, value=60)
        autoplay = st.toggle("Auto-play", value=False)
        speed = st.slider("Playback speed", min_value=0.1, max_value=2.0, value=0.5)

    try:
        initial_values = parse_values_for_agent_count(initial_raw, agent_count)
    except ValueError as error:
        st.error(str(error))
        st.stop()

    neighbors = build_graph(agent_count, topology)
    history = run_consensus(initial_values, neighbors, tolerance, max_steps)

    st.session_state.selected_step = min(st.session_state.selected_step, len(history) - 1)

    selected_step = st.slider(
        "Step",
        min_value=0,
        max_value=len(history) - 1,
        key="selected_step",
        help="Move this slider or turn on Auto-play in the sidebar.",
    )

    current_values = history[selected_step]
    final_values = history[-1]
    average_value = sum(final_values) / len(final_values)

    metric_cols = st.columns(4)
    metric_cols[0].metric("Current step", selected_step)
    metric_cols[1].metric("Total steps", len(history) - 1)
    metric_cols[2].metric("Disagreement", f"{disagreement(current_values):.6f}")
    metric_cols[3].metric("Consensus value", f"{average_value:.4f}")

    left, right = st.columns([1.05, 1.2])

    with left:
        st.subheader("Communication graph")
        st.graphviz_chart(graphviz_source(neighbors, current_values), use_container_width=True)

        st.subheader("Agent values at selected step")
        st.dataframe(
            pd.DataFrame(
                {
                    "Agent": [f"Agent {agent}" for agent in range(agent_count)],
                    "Neighbors": [", ".join(map(str, item)) for item in neighbors],
                    "Value": [round(value, 6) for value in current_values],
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    with right:
        st.subheader("Value convergence")
        value_frame = history_to_frame(history)
        st.line_chart(value_frame, x="Step", y="Value", color="Agent")

        st.subheader("Disagreement over time")
        st.area_chart(spread_to_frame(history), x="Step", y="Disagreement")

    st.subheader("Update rule")
    st.code(
        "x_i(k + 1) = average(x_i(k), x_j(k) for every neighbor j of i)",
        language="text",
    )

    if autoplay:
        time.sleep(speed)
        st.session_state.selected_step = (
            st.session_state.selected_step + 1
        ) % len(history)
        st.rerun()


if __name__ == "__main__":
    main()
