#!/usr/bin/env python3
"""
SWORD: Self-Optimizing Workflow Discovery
=========================================
Entry point for all experiments.

Tasks (require --data-dir and OPENAI_API_KEY):
  python sword/main.py --task all_real      --data-dir ./data_fitting
  python sword/main.py --task agent_society --data-dir ./data_fitting
  python sword/main.py --task mask_adoption --data-dir ./data_fitting

Note: run from the PARENT directory of sword/:
  cd /path/to/parent && python sword/main.py --task ...
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sword.utils.llm import LLMClient, LLMConfig
from sword.experiments.runner import SWORDExperimentRunner


def main():
    p = argparse.ArgumentParser(
        description="SWORD: Self-Optimizing Workflow Discovery",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--task", default="all_real",
        choices=[
            "all_real",       # both tasks below, run together
            "agent_society",  # Amazon / Goodreads / Yelp rating prediction
            "mask_adoption",  # 1000-agent ABM mask-wearing simulation
        ],
        help="Which task(s) to run  (default: all_real)",
    )
    p.add_argument(
        "--method", default="all",
        choices=["all", "sword", "sword_staged", "prompt_only", "topology_only"],
        help="Which method(s) to run  (default: all four)",
    )
    p.add_argument("--api-key",    default=None,
                   help="OpenAI API key (or set OPENAI_API_KEY env var)")
    p.add_argument("--model",      default="gpt-5.4-mini-2026-03-17",
                   help="LLM model name  (default: gpt-5.4-mini-2026-03-17)")
    p.add_argument("--data-dir",   default="./data_fitting",
                   help="Path to data_fitting/ directory  (default: ./data_fitting)")
    p.add_argument("--output-dir", default="./results",
                   help="Where to write results, plots, CSV  (default: ./results)")
    p.add_argument("--n-train",    type=int, default=30,
                   help="Training examples per task for optimisation  (default: 30). "
                        "For mask_adoption this is capped at 30 (only 30 train days exist).")
    p.add_argument("--n-test",     type=int, default=100,
                   help="Test examples per task for final evaluation  (default: 100). "
                        "For mask_adoption this is capped at 10 (only 10 test days exist).")
    p.add_argument("--n-repeats",  type=int, default=10,
                   help="Repeat runs per method for variance estimation  (default: 10)")
    p.add_argument("--iterations", type=int, default=5,
                   help="SWORD optimisation iterations  (default: 5)")
    p.add_argument("--temperature",type=float, default=1.0,
                   help="LLM sampling temperature  (default: 1.0)")
    p.add_argument("--job-id",     default=None,
                   help="Namespaces every output filename as '..._job<id>' so "
                        "concurrent runs writing to the same --output-dir never "
                        "collide  (default: $SLURM_JOB_ID under sbatch, else a timestamp)")
    args = p.parse_args()

    # ── API key ───────────────────────────────────────────────────────────────
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Error: OpenAI API key required.\n"
              "  Use --api-key YOUR_KEY  or  export OPENAI_API_KEY=YOUR_KEY")
        sys.exit(1)

    llm = LLMClient(LLMConfig(
        provider="openai", model=args.model, api_key=api_key,
        temperature=args.temperature,
    ))

    print("  SWORD: Self-Optimizing Workflow Discovery")
    print("=" * 70)
    print(f"  model       : {args.model}")
    print(f"  task(s)     : {args.task}")
    print(f"  data-dir    : {args.data_dir}")
    print(f"  output-dir  : {args.output_dir}")
    print(f"  iterations  : {args.iterations}")
    print(f"  n_train/test: {args.n_train} / {args.n_test}")
    print(f"  n_repeats   : {args.n_repeats}")
    print(f"  method(s)   : {args.method}")

    # --task all_real runs both tasks below; each branch is independent.
    RUN_AS = args.task in ("all_real", "agent_society")
    RUN_MA = args.task in ("all_real", "mask_adoption")

    methods = None if args.method == "all" else [args.method]

    tasks = []

    if RUN_AS:
        from sword.tasks.agent_society import AgentSocietyTask
        tasks.append(AgentSocietyTask(
            llm, data_dir=args.data_dir,
            n_train=args.n_train, n_test=args.n_test,
        ))

    if RUN_MA:
        from sword.tasks.mask_adoption import MaskAdoptionTask
        tasks.append(MaskAdoptionTask(
            llm, data_dir=args.data_dir,
            # Only 30 train days (0-29) and 10 test days (30-39) exist for
            # this task — cap regardless of what was requested.
            n_train=min(args.n_train, 30), n_test=min(args.n_test, 10),
        ))

    # Sanity-check: confirm what will actually run
    print(f"\nTasks scheduled ({len(tasks)}):")
    for t in tasks:
        print(f"  • {t.name} — {t.description}")
    print()

    if not tasks:
        print(f"Error: no tasks matched --task '{args.task}'. This should not happen.")
        sys.exit(1)

    # ── run all tasks in parallel, all methods within each task in parallel ──
    runner = SWORDExperimentRunner(llm, output_dir=args.output_dir, job_id=args.job_id)
    print(f"  job-id      : {runner.job_id}")
    from concurrent.futures import ThreadPoolExecutor, as_completed as _ac

    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futs = {
            pool.submit(
                runner.run_task_experiments,
                task,
                n_repeats=args.n_repeats,
                sword_iterations=args.iterations,
                methods=methods,
            ): task.name
            for task in tasks
        }
        for fut in _ac(futs):
            task_name = futs[fut]
            try:
                fut.result()
                print(f"\n✓ Task '{task_name}' complete")
            except Exception as exc:
                print(f"\n✗ Task '{task_name}' failed: {exc}")

    # ── final report ──────────────────────────────────────────────────────────
    print("\n" + runner.generate_report())
    runner.save_results()
    print("\n✅  SWORD experiments complete!")
if __name__ == "__main__":
    main()
