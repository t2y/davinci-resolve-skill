"""テストから skill の処理を読み込めるようにする。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills" / "davinci-resolve-skill" / "scripts"))
