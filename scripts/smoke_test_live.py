"""Smoke test of the live static Space in headless Chromium (P7.7, ADR-017).

Usage: uv run python scripts/smoke_test_live.py [URL] [--gpu]

Opens the page, waits for the model, and checks that:
- the model is requested from the Hub revision pinned in configs/deploy.yaml (FP16 on WebGPU, FP32
  otherwise);
- the page is cross-origin isolated (COOP/COEP from the Space's custom_headers);
- every example thumbnail renders, and running each example yields at least one detection;
- no page error and no failed request occur.
--gpu launches Chromium with Vulkan so it reaches the machine's GPU (WebGPU path); without it the
page runs WASM. Exits non-zero on any failed check.
"""

import argparse
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

from vocdet.config import DeployConfig, load_job_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = "https://nikaata007-vocdet-demo.static.hf.space/index.html"
GPU_FLAGS = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-vulkan=native",
             "--use-angle=vulkan", "--ignore-gpu-blocklist"]  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url", nargs="?", default=DEFAULT_URL)
    parser.add_argument("--gpu", action="store_true", help="Use the machine's GPU (WebGPU path).")
    args = parser.parse_args()
    cfg = load_job_config(REPO_ROOT / "configs" / "deploy.yaml", DeployConfig)

    failures, model_requests = [], []
    with sync_playwright() as p:
        browser = p.chromium.launch(args=GPU_FLAGS if args.gpu else [])
        page = browser.new_page()
        page.on("pageerror", lambda e: failures.append(f"page error: {e}"))
        page.on("requestfailed", lambda r: failures.append(f"request failed: {r.url[:100]}"))
        page.on("request", lambda r: model_requests.append(r.url) if ".onnx" in r.url else None)
        page.goto(args.url)
        page.wait_for_function("window.vocdet && window.vocdet.ready", timeout=300_000)
        backend, precision = page.evaluate("[window.vocdet.backend, window.vocdet.precision]")
        expected_file = cfg.web_model_fp16_file if precision == "fp16" else cfg.web_model_file
        pinned = f"/resolve/{cfg.web_model_revision}/{expected_file}"
        if not any(pinned in url for url in model_requests):
            failures.append(f"model not requested from {pinned}: {model_requests}")
        if not page.evaluate("self.crossOriginIsolated"):
            failures.append("page is not cross-origin isolated")
        page.wait_for_function(
            "[...document.querySelectorAll('#examples img')].every(i => i.complete)"
        )
        widths = page.evaluate(
            "[...document.querySelectorAll('#examples img')].map(i => i.naturalWidth)"
        )
        if not widths or min(widths) == 0:
            failures.append(f"example thumbnails did not render: {widths}")
        counts = page.evaluate(
            """async () => {
                const cfg = await (await fetch('config.json')).json();
                const out = [];
                for (const u of cfg.examples) {
                    out.push((await window.vocdet.detectUrl(u, cfg.threshold)).length);
                }
                return out;
            }"""
        )
        if not counts or min(counts) == 0:
            failures.append(f"an example produced no detection: {counts}")
        browser.close()

    print(f"{args.url}: {backend} {precision}, detections per example {counts}")  # noqa: T201
    for failure in failures:
        print(f"FAIL {failure}")  # noqa: T201
    print("smoke test passed" if not failures else "smoke test FAILED")  # noqa: T201
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
