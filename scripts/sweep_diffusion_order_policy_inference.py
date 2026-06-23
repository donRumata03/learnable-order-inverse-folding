#!/usr/bin/env python
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from order_learning.scripts.sweep_diffusion_order_policy_inference import main


if __name__ == "__main__":
    main()
