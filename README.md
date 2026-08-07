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
├── stat_test.py                 # Ablation table + significance tests from a results/ dir
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

Requires `openai`, `networkx`, `numpy`, `matplotlib`, `scipy`.

## Usage

### Real experiments

Requires an OpenAI API key (`--api-key` or `OPENAI_API_KEY` env var). Run from the **parent directory** of this repo, since `main.py` imports itself as the `sword` package:

```bash
export OPENAI_API_KEY=your_key
cd ..
python sword/main.py --task agent_society --data-dir sword/data_fitting
python sword/main.py --task mask_adoption --data-dir sword/data_fitting
```

Key flags (see `python main.py --help` for the full list): `--method`, `--model`, `--n-train`, `--n-test`, `--n-repeats`, `--iterations`, `--temperature`, `--output-dir`.

### Running a single method

Use `--method` to run just one method instead of all four — no need to comment anything out:

```bash
python main.py --task mask_adoption --data-dir ./data_fitting --method sword
python main.py --task mask_adoption --data-dir ./data_fitting --method sword_staged
python main.py --task mask_adoption --data-dir ./data_fitting --method prompt_only
python main.py --task mask_adoption --data-dir ./data_fitting --method topology_only
```

### Running the full experiment

`--task all_real` runs **both** tasks in this repo (`agent_society` and `mask_adoption`) back to back, each benchmarked across all four methods (SWORD, SWORD-Staged, Prompt-Only, Topology-Only):

```bash
export OPENAI_API_KEY=your_key

python main.py \
  --task all_real \
  --method all \
  --data-dir ./data_fitting \
  --n-train 30 \
  --n-test 100 \
  --iterations 5 \
  --n-repeats 10 \
  --model gpt-5.4-mini-2026-03-17
```

| Flag | Meaning |
|---|---|
| `--task all_real` | Run every real task included in this repo (`agent_society` + `mask_adoption`) |
| `--method` | `all` (default) or one of `sword` / `sword_staged` / `prompt_only` / `topology_only` |
| `--data-dir` | Path to the `data_fitting/` directory |
| `--n-train` | Training examples per task (default 30). For `mask_adoption` this is capped at 30 — only 30 train days (0–29) exist |
| `--n-test` | Test examples per task (default 100). For `mask_adoption` this is capped at 10 — only 10 test days (30–39) exist |
| `--iterations` | Number of SWORD optimization iterations |
| `--n-repeats` | Number of repeated runs per method (default 10), for variance estimation across seeds |
| `--model` | OpenAI model used by all agents |
| `--job-id` | Namespaces every output filename as `..._job<id>`, so concurrent runs writing to the same `--output-dir` never collide (default: `$SLURM_JOB_ID` under sbatch, else a timestamp) |

For a long-running job, wrap this command in your own job scheduler (e.g. Slurm) script — this repo doesn't include one, since job scripts tend to carry cluster-account and credential details that shouldn't be committed.

### Output

Each run writes to `--output-dir` (default `./results`), one folder per method per repeat: `<task>/<method>/run_<N>/`. This folder layout never changes between runs — instead, every filename inside is suffixed with `_job<id>` (the SLURM job ID, or a timestamp when run outside SLURM), so that two separate `sbatch` submissions writing to the same `--output-dir` never overwrite each other's files. Each run folder contains `run_config_job<id>.json`, `history_job<id>.json`, `test_metrics_job<id>.json`, and (where applicable) `topology_job<id>.json`/`prompts_job<id>.json`. A `results/README.md` documenting the exact schema is written automatically the first time you run anything. After all tasks finish, combined files are written too, with the same `_job<id>` suffix: `results_job<id>.json`, `report_job<id>.txt`, `results_summary_job<id>.csv`, and `stats_summary_job<id>.txt` (a paper-style mean ± std ablation table with paired significance tests vs SWORD, computed from the real per-run results).

To regenerate that ablation table later, or point it at a different results folder:

```bash
python stat_test.py --results-dir ./results
python stat_test.py --results-dir ./results --task mask_adoption
```
