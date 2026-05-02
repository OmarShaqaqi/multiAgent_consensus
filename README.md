# Simple Multi-Agent Consensus

This project demonstrates a basic average consensus algorithm for a group of
agents connected by a communication graph.

Each agent has one scalar value. At every iteration, each agent replaces its
value with the average of:

- its own current value
- the current values of its neighbors

For a connected graph, the agents gradually converge toward the same value.

## Run

```bash
python3 consensus.py
```

Example with custom values:

```bash
python3 consensus.py --agents 5 --topology ring --initial 10,40,25,90,5
```

Available topologies:

- `line`
- `ring`
- `complete`

## Algorithm

For each agent `i`:

```text
x_i(k + 1) = average(x_i(k), x_j(k) for every neighbor j of i)
```

The script stops when the difference between the largest and smallest agent
value is less than `--tolerance`, or when `--max-steps` is reached.

## Dashboard

Install the dashboard dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Then run:

```bash
streamlit run app.py
```

The dashboard lets you change the topology, initial values, tolerance, and max
steps. It shows the communication graph, the selected simulation step, each
agent's value, and convergence charts.
# multiAgent_consensus
