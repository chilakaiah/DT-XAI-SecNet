import sys
from main import main

if __name__ == "__main__":
    sys.argv += ["--baselines", "--ablation", "--robustness", "--latency"]
    main()
