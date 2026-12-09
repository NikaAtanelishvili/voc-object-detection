"""Gradio demo mounted at /ui (P7.2): upload or pick an example; boxes, table, counts, latency.

It calls the same app.core functions as the API, through the detector the server loaded at startup
(read at call time, because the UI is built before the lifespan loads the model). The FP32/INT8
backend toggle arrives with Phase 6 (reordered plan).
"""

from collections.abc import Callable
from pathlib import Path

import gradio as gr
from PIL import Image

from vocdet.constants import VOC_CLASSES
from vocdet.inference.service import annotate, detect

EXAMPLES = sorted(str(p) for p in (Path(__file__).parent / "examples").glob("*.jpg"))


def build_ui(state: Callable[[], object], default_threshold: float) -> gr.Blocks:
    """`state()` returns app.state, which holds `detector` and `info` once the server has started.

    default_threshold is the operating threshold read from results/ by create_app.
    """

    def run(image: Image.Image | None, conf: float, classes: list[str]):
        if image is None:
            raise gr.Error("Upload an image or pick an example first.")
        s = state()
        keep = {VOC_CLASSES.index(c) for c in classes} if classes else None
        result = detect(s.detector, image.convert("RGB"), conf, keep)
        rows = [[d["label"], d["score"], *d["box_xyxy"]] for d in result.detections]
        latency = f"**{result.inference_ms:.0f} ms** on CPU ({result.backend}), {len(rows)} objects"
        return annotate(image, result), rows, result.counts_per_class, latency

    with gr.Blocks(title="VOC object detection") as demo:
        gr.Markdown(
            "# Pascal VOC object detector\n"
            "YOLO26s fine-tuned on VOC 2012 (20 classes), running on CPU. The default confidence "
            "is the F1-optimal threshold on the validation set. API docs: [/docs](/docs)."
        )
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="Image")
                conf = gr.Slider(
                    0.05, 0.95, value=default_threshold, step=0.01, label="Confidence threshold"
                )
                classes = gr.CheckboxGroup(
                    list(VOC_CLASSES), label="Only these classes (empty: all)"
                )
                button = gr.Button("Detect", variant="primary")
                gr.Examples(EXAMPLES, inputs=image)
            with gr.Column():
                annotated = gr.Image(type="pil", label="Detections")
                latency = gr.Markdown()
                counts = gr.JSON(label="Counts per class")
                table = gr.Dataframe(
                    headers=["label", "score", "x1", "y1", "x2", "y2"], label="Detections"
                )
        button.click(run, [image, conf, classes], [annotated, table, counts, latency])
    return demo
