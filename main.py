"""Application entry point wiring MVC layers."""

from __future__ import annotations

import argparse
import logging

from src.controller.processing_controller import ImageProcessingController, ProcessingRequest
from src.view.console_view import ConsoleView


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description="OOP Digital Image Processing Application")
    parser.add_argument("--demo", action="store_true", help="Run all preset pipelines on a sample image")
    parser.add_argument("--preset", type=str, help="Run a specific preset pipeline")
    parser.add_argument("--input", type=str, help="Input image path (.pgm or .png/.jpg with Pillow)")
    parser.add_argument("--output", type=str, help="Output image path")
    args = parser.parse_args()

    controller = ImageProcessingController()
    view = ConsoleView(controller)

    if args.demo:
        view.run_demo()
    elif args.preset:
        resp = controller.handle_preset_request(
            ProcessingRequest(
                preset_name=args.preset,
                input_path=args.input,
                output_path=args.output,
                use_sample_if_missing=True,
            )
        )
        view.display_response(resp)
    else:
        view.run_interactive()


if __name__ == "__main__":
    main()
