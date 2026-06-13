import unittest
from pathlib import Path

from app.database import DATABASE_URL
from app.api.projects import PREVIEWS_DIR


class PathRegressionTests(unittest.TestCase):
    """Guards the two-database bug: paths must be absolute, not CWD-relative."""

    def test_database_url_is_absolute(self):
        self.assertTrue(DATABASE_URL.startswith("sqlite:///"))
        raw = DATABASE_URL.replace("sqlite:///", "")
        self.assertTrue(Path(raw).is_absolute())

    def test_database_anchored_to_package(self):
        raw = DATABASE_URL.replace("sqlite:///", "")
        self.assertTrue(raw.replace("\\", "/").endswith("boca/boca.db"))

    def test_previews_dir_is_absolute(self):
        self.assertTrue(PREVIEWS_DIR.is_absolute())
        self.assertEqual(PREVIEWS_DIR.name, "previews")


if __name__ == "__main__":
    unittest.main()
