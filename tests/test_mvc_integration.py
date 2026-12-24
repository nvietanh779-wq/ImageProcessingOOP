"""Integration tests for MVC Architecture (Controller + Service + PGM I/O)."""

import tempfile
import unittest
from pathlib import Path

from src.controller.processing_controller import ImageProcessingController, ProcessingRequest
from src.service.image_io import ImageIOService


class TestMVCIntegration(unittest.TestCase):
    def test_controller_runs_all_presets(self) -> None:
        controller = ImageProcessingController()
        for preset in controller.available_presets():
            resp = controller.handle_preset_request(
                ProcessingRequest(preset_name=preset, use_sample_if_missing=True)
            )
            self.assertTrue(resp.success, msg=f"Preset {preset} failed: {resp.message}")
            self.assertIsNotNone(resp.pipeline_result)

    def test_controller_invalid_preset_returns_error(self) -> None:
        controller = ImageProcessingController()
        resp = controller.handle_preset_request(ProcessingRequest(preset_name="nonexistent"))
        self.assertFalse(resp.success)

    def test_pgm_roundtrip_via_controller(self) -> None:
        controller = ImageProcessingController()
        with tempfile.TemporaryDirectory() as tmpdir:
            in_file = Path(tmpdir) / "input.pgm"
            out_file = Path(tmpdir) / "output.pgm"
            sample = ImageIOService.create_sample_image(16, 16)
            ImageIOService.save(sample, in_file)

            resp = controller.handle_preset_request(
                ProcessingRequest(
                    preset_name="canny_edges",
                    input_path=str(in_file),
                    output_path=str(out_file),
                    use_sample_if_missing=False,
                )
            )
            self.assertTrue(resp.success)
            self.assertTrue(out_file.exists())
            reloaded = ImageIOService.load(out_file)
            self.assertEqual(reloaded.width, 16)
            self.assertEqual(reloaded.height, 16)

    def test_controller_all_use_cases(self) -> None:
        controller = ImageProcessingController()

        # UC-05: List presets & filters
        catalog = controller.list_available_presets_and_filters()
        self.assertIn("canny_edges", catalog["presets"])
        self.assertIn("laplacian", catalog["filters"])

        # UC-02: Apply single filter
        single_resp = controller.apply_single_filter("laplacian", use_sample_if_missing=True)
        self.assertTrue(single_resp.success)

        # UC-03: Custom pipeline with ROI + Threshold
        custom_resp = controller.run_custom_pipeline(
            filter_names=["gaussian", "sobel"],
            roi=(2, 2, 16, 16),
            threshold=40.0,
            use_sample_if_missing=True,
        )
        self.assertTrue(custom_resp.success)

        # UC-04 & UC-06: Generate sample and inspect its info
        with tempfile.TemporaryDirectory() as tmpdir:
            sample_path = Path(tmpdir) / "gen.pgm"
            gen_resp = controller.generate_sample_image(12, 10, output_path=str(sample_path))
            self.assertTrue(gen_resp.success)
            info_resp = controller.inspect_image_info(str(sample_path))
            self.assertTrue(info_resp.success)
            self.assertEqual(info_resp.width, 12)
            self.assertEqual(info_resp.height, 10)


if __name__ == "__main__":
    unittest.main()
