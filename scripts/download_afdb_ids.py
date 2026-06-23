import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from order_learning.scripts.download_afdb_ids import main

if __name__ == "__main__":
    main()
