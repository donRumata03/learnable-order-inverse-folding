import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from order_learning.scripts.profile_batched_diffusion_pipeline import main


if __name__ == "__main__":
    main()
