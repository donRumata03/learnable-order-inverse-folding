import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from order_learning.scripts.analyze_order_stats import main

if __name__ == "__main__":
    main()
