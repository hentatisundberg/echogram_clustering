import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from al_core import (  # noqa: E402
    Workspace,
    bottom_image_path,
    bottom_line_jump_score,
    score_bottom_jump_candidates,
    select_images,
)


class FakePrediction:
    class_map = np.zeros((4, 4), dtype=np.uint8)
    conf_map = np.ones((4, 4), dtype=np.float32)
    score = 0.1
    mean_conf = 0.9
    low_conf_frac = 0.0


class FakePredictor:
    names = {0: "background"}

    def __call__(self, _image):
        return FakePrediction()


class BottomJumpSelectionTests(unittest.TestCase):
    def test_reads_tab_separated_bottom_ranges_and_scores_largest_jump(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "line_bottom.csv"
            path.write_text(
                "ping_time\tbottom_range_m\n"
                "2025-08-15 13:31:12.831694\t34.651224592\n"
                "2025-08-15 13:31:14.388615\t34.779519264\n"
                "2025-08-15 13:31:15.000000\t40.0\n"
            )

            self.assertAlmostEqual(bottom_line_jump_score(path), 5.220480736)

    def test_treats_missing_bottom_ranges_as_100_metres(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "line_bottom.csv"
            path.write_text(
                "ping_time\tbottom_range_m\n"
                "first\t10\n"
                "second\t\n"
                "third\t20\n"
                "fourth\tNaN\n"
                "fifth\t30\n"
            )

            self.assertEqual(bottom_line_jump_score(path), 90.0)

    def test_maps_bottom_csv_to_raw_clean_image(self):
        line_file = Path("/nas/boundary_lines/SLUAquaSailor-0_bottom.csv")
        images_dir = Path("/nas/images/raw_clean")

        self.assertEqual(
            bottom_image_path(line_file, images_dir),
            images_dir / "SLUAquaSailor-0_raw_clean.png",
        )

    def test_ranks_only_candidates_meeting_threshold(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            lines = root / "boundary_lines"
            images = root / "images" / "raw_clean"
            lines.mkdir()
            images.mkdir(parents=True)
            (images / "small_raw_clean.png").touch()
            (images / "large_raw_clean.png").touch()
            (lines / "small_bottom.csv").write_text(
                "ping_time\tbottom_range_m\nfirst\t10\nsecond\t12\n"
            )
            (lines / "large_bottom.csv").write_text(
                "ping_time\tbottom_range_m\nfirst\t10\nsecond\t18\n"
            )
            (lines / "missing_image_bottom.csv").write_text(
                "ping_time\tbottom_range_m\nfirst\t10\nsecond\t18\n"
            )

            scored = score_bottom_jump_candidates(lines, images, minimum_jump=3)

            self.assertEqual(scored, [(images / "large_raw_clean.png", 8.0)])

    def test_rejects_csv_without_bottom_range_column(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "line_bottom.csv"
            path.write_text("ping_time\tdepth_m\nfirst\t10\nsecond\t12\n")

            with self.assertRaisesRegex(ValueError, "bottom_range_m"):
                bottom_line_jump_score(path)

    def test_select_queues_highest_jump_with_jump_score(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            lines = root / "boundary_lines"
            images = root / "images" / "raw_clean"
            lines.mkdir()
            images.mkdir(parents=True)
            image = images / "sample_raw_clean.png"
            Image.new("RGB", (4, 4)).save(image)
            (lines / "sample_bottom.csv").write_text(
                "ping_time\tbottom_range_m\nfirst\t10\nsecond\t18\n"
            )
            ws = Workspace(root / "workspace", {"classes": {"0": "background"}})
            ws.ensure_dirs()

            with mock.patch("al_core.Predictor", return_value=FakePredictor()):
                queued = select_images(
                    ws,
                    root / "model.pt",
                    n=1,
                    strategy="bottom-jump",
                    bottom_lines_dir=lines,
                    bottom_jump_threshold=5,
                )

            self.assertEqual(len(queued), 1)
            self.assertEqual(queued[0]["score"], "8.00000")
            self.assertEqual(ws.read_queue()[0]["score"], "8.00000")
            self.assertTrue((ws.queue_dir / "pred" / "sample_raw_clean.png").is_file())


if __name__ == "__main__":
    unittest.main()
