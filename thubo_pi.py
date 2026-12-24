"""Launch the I35 operator service on the Orange Pi."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'HARDWARE'))

from operator_service import main


if __name__ == '__main__':
    main()
