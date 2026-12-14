import unittest
from pathlib import Path
from unittest.mock import patch

from tools.verify_dataset import verify


class VerifyDatasetTests(unittest.TestCase):
    def test_reject_missing_dataset_root(self):
        with patch.dict(
            "os.environ",
            {"NOE_ROBOTWIN_DATASET_ROOT": "/nonexistent/noe-robotwin-data"},
        ):
            with self.assertRaises(FileNotFoundError):
                verify(Path("configs/spaceaug_global.yaml"))


if __name__ == "__main__":
    unittest.main()
