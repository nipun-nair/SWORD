# SWORD: Self-Optimizing Workflow Discovery

SWORD jointly optimizes a multi-agent LLM workflow's **topology** (the DAG structure connecting agents) and each agent's **system prompt**, using textual gradients derived from task-specific evaluation feedback — all within a single online optimization loop.

## How it works

- **Topology search** (`core/topology.py`) — agents are nodes in a directed acyclic graph; the graph structure is searched and mutated to find better message-passing arrangements.
- **Prompt optimization** (`core/prompt_optimizer.py`) — "textual gradients": prompt updates derived from evaluation feedback, analogous to gradient descent in parameter space.
- **Joint loop** (`core/sword.py`) — topology search and prompt optimization run interleaved, each informed by the same task evaluator (`core/evaluator.py`).
- **Agents** (`core/agents.py`) are general-purpose and task-independent, parameterized entirely by their system prompt and role (e.g. analyzer, planner, generator, critic, synthesizer, executor), so they can be wired into any topology.

## Tasks

| Task | File | Metric | Description |
|---|---|---|---|
| **Agent Society** | `tasks/agent_society.py` | MAE (avg. across platforms) | Predicts 1–5 star ratings for user–item pairs on Amazon, Goodreads, and Yelp. |
| **Mask Adoption** | `tasks/mask_adoption.py` | RMSE | Predicts the daily mask-wearing adoption rate in a calibrated agent-based social network simulation (1000 agents, family/work/community layers). Trained on days 0–29, evaluated on days 30–39. |

Both tasks implement the shared `SWORDTask` interface (`tasks/base.py`): training/test data, a `TaskEvaluator`, and metadata.

## Methods compared

`experiments/runner.py` benchmarks four methods per task:

1. **SWORD** — joint topology + prompt optimization
2. **Prompt-Only** (`baselines/prompt_only.py`) — fixed topology, prompts optimized
3. **Topology-Only** (`baselines/no_prompt_opt.py`) — topology optimized, prompts frozen at their initial values
4. **SWORD-Staged** (`baselines/sword_staged.py`) — topology search first (frozen), then prompt optimization second, on the same total iteration budget as SWORD — tests whether joint optimization beats a staged approach

## Project structure

```
sword/
├── core/                    # Optimization engine
│   ├── sword.py             # Main SWORD loop (SWORDConfig, OptimizationState)
│   ├── agents.py            # General-purpose agent + AgentFactory
│   ├── topology.py          # DAG topology representation & search
│   ├── prompt_optimizer.py  # Textual-gradient prompt optimization
│   └── evaluator.py         # Abstract TaskEvaluator interface
├── tasks/
│   ├── base.py               # Abstract SWORDTask interface
│   ├── agent_society.py      # Rating prediction task
│   ├── mask_adoption.py      # Mask adoption task
│   ├── data_loading.py       # Data loaders for both tasks
│   └── evaluation_metrics.py # MAE / RMSE / scoring helpers
├── baselines/
│   ├── prompt_only.py
│   ├── no_prompt_opt.py
│   └── sword_staged.py
├── experiments/
│   ├── runner.py             # Orchestrates all methods × all tasks
│   └── results_presenter.py  # Comparison tables, plots, CSV export
├── data_fitting/
│   ├── agent_society/        # Amazon / Goodreads / Yelp sample data
│   ├── mask_adoption_data/   # Simulated network, time series, calibrator outputs
│   ├── data_synthesis.py     # Generates mask_adoption_data/
│   └── README.md             # Data-generation details
├── utils/llm.py                # LLM client wrapper (OpenAI)
├── main.py                     # CLI entry point for real experiments
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

Requires `openai`, `networkx`, `numpy`, `matplotlib`.

## Usage

### Real experiments

Requires an OpenAI API key (`--api-key` or `OPENAI_API_KEY` env var). Run from the **parent directory** of this repo, since `main.py` imports itself as the `sword` package:

```bash
export OPENAI_API_KEY=your_key
cd ..
python sword/main.py --task agent_society --data-dir sword/data_fitting
python sword/main.py --task mask_adoption --data-dir sword/data_fitting
```

Key flags (see `python main.py --help` for the full list): `--model`, `--n-train`, `--n-test`, `--n-repeats`, `--iterations`, `--temperature`, `--output-dir`.

### Running the full experiment

`--task all_real` runs **both** tasks in this repo (`agent_society` and `mask_adoption`) back to back, each benchmarked across all four methods (SWORD, SWORD-Staged, Prompt-Only, Topology-Only):

```bash
export OPENAI_API_KEY=your_key

python main.py \
  --task all_real \
  --data-dir ./data_fitting \
  --n-train 30 \
  --n-test 100 \
  --iterations 5 \
  --n-repeats 3 \
  --model gpt-5.4-mini-2026-03-17
```

| Flag | Meaning |
|---|---|
| `--task all_real` | Run every real task included in this repo (`agent_society` + `mask_adoption`) |
| `--data-dir` | Path to the `data_fitting/` directory |
| `--n-train` | Number of training examples per task used during optimization |
| `--n-test` | Number of held-out examples per task used for final evaluation |
| `--iterations` | Number of SWORD optimization iterations |
| `--n-repeats` | Number of repeated runs per method, for variance estimation across seeds |
| `--model` | OpenAI model used by all agents |

For a long-running job, wrap this command in your own job scheduler (e.g. Slurm) script — this repo doesn't include one, since job scripts tend to carry cluster-account and credential details that shouldn't be committed.

### Output

Each run writes to `--output-dir` (default `./results`):

- `results.json` — per-method scores and full optimization history
- `report.txt` — human-readable summary
- `results_summary.csv` — spreadsheet table
- `*_results.png` — optimization curves and comparison bar charts
