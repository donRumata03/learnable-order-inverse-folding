import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from order_learning.scripts.run_diffusion_oracle_order_rollout import main


if __name__ == "__main__":
    main()
