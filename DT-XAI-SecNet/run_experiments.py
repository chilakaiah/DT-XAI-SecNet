"""Convenience wrapper for the study suite. Pass --quick for a short CPU check."""

import sys
from main import main

if __name__ == "__main__":
    sys.argv += ["--baselines", "--ablation", "--robustness", "--latency"]
    main()
