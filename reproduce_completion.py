"""Reproduce the locked PDE study using the original release command.

Implementation: https://github.com/tianmuliangfeng/neural-energy-error-bounds/blob/main/replication/completion/code/reproduce_completion.py
"""
import runpy
from tools.prepare_replication import ensure_workspace


def main():
    runpy.run_path(str(ensure_workspace() / "reproduce_completion.py"), run_name="__main__")


if __name__ == "__main__":
    main()
