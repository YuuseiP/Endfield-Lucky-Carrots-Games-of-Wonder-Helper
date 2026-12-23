"""PPO training of the shop policy. Can be stopped at any time and continued with --resume.

    .venv\\Scripts\\python.exe scripts\\train.py --out runs\\ppo5             # start
    .venv\\Scripts\\python.exe scripts\\train.py --out runs\\ppo5 --resume    # continue after Ctrl+C, a crash or a reboot

Files in --out: checkpoint.pt (everything needed to continue, rewritten after every iteration), best.pt (weights with
the highest evaluation so far), log.jsonl (one line per iteration).

Every game takes its randomness from (seed, iteration, game number), so the result does not depend on the number of
workers, and a resumed run repeats exactly what an uninterrupted one would have done.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":  # worker processes import this file again: torch must not load there
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    from wb.ppo import main
    main()
