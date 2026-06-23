import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from order_learning.scripts.diagnose_diffusion_order_policy import main


if __name__ == "__main__":
    main()
