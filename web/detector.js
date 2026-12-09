// In-browser detector: the JS twin of vocdet/inference/detector.py (letterbox, nms, decode) (ADR-017).
// Every step mirrors the Python code, which mirrors Ultralytics 8.4.191; scripts/web_parity.py checks
// that both give the same boxes on val images. onnxruntime-web is pinned; WebGPU when available, else WASM.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

const PAD_VALUE = 114;
const IOU_THRESHOLD = 0.7;
const CLASS_OFFSET = 7680; // separates classes so one NMS pass is per class
const MODEL_MAX_DET = 300;
const MAX_DETECTIONS = 100;

// Python's round(): halves go to the even neighbour (2.5 -> 2), unlike Math.round.
export function roundHalfEven(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

// Bilinear resize of RGBA pixels with OpenCV's INTER_LINEAR convention (pixel centres at +0.5).
function resizeBilinear(src, w, h, dstW, dstH) {
  const dst = new Uint8ClampedArray(dstW * dstH * 3);
  const sx = w / dstW, sy = h / dstH;
  for (let y = 0; y < dstH; y++) {
    let fy = (y + 0.5) * sy - 0.5;
    fy = Math.min(Math.max(fy, 0), h - 1);
    const y0 = Math.floor(fy), y1 = Math.min(y0 + 1, h - 1), wy = fy - y0;
    for (let x = 0; x < dstW; x++) {
      let fx = (x + 0.5) * sx - 0.5;
      fx = Math.min(Math.max(fx, 0), w - 1);
      const x0 = Math.floor(fx), x1 = Math.min(x0 + 1, w - 1), wx = fx - x0;
      for (let c = 0; c < 3; c++) {
        const a = src[(y0 * w + x0) * 4 + c], b = src[(y0 * w + x1) * 4 + c];
        const d = src[(y1 * w + x0) * 4 + c], e = src[(y1 * w + x1) * 4 + c];
        const top = a + (b - a) * wx, bottom = d + (e - d) * wx;
        dst[(y * dstW + x) * 3 + c] = Math.round(top + (bottom - top) * wy);
      }
    }
  }
  return dst;
}

// RGBA ImageData -> {tensor 1x3xSxS float32 in [0,1], gainX, gainY, padX, padY}. See letterbox() in Python.
export function letterbox(imageData, size) {
  const { width: w, height: h, data } = imageData;
  const r = Math.min(size / h, size / w);
  const newW = Math.max(roundHalfEven(w * r), 1), newH = Math.max(roundHalfEven(h * r), 1);
  let rgb;
  if (newW === w && newH === h) {
    rgb = new Uint8ClampedArray(w * h * 3);
    for (let i = 0; i < w * h; i++) for (let c = 0; c < 3; c++) rgb[i * 3 + c] = data[i * 4 + c];
  } else {
    rgb = resizeBilinear(data, w, h, newW, newH);
  }
  const top = roundHalfEven((size - newH) / 2 - 0.1), left = roundHalfEven((size - newW) / 2 - 0.1);
  const plane = size * size;
  const tensor = new Float32Array(3 * plane).fill(PAD_VALUE / 255);
  for (let y = 0; y < newH; y++) {
    for (let x = 0; x < newW; x++) {
      const src = (y * newW + x) * 3, dst = (y + top) * size + (x + left);
      tensor[dst] = rgb[src] / 255;
      tensor[plane + dst] = rgb[src + 1] / 255;
      tensor[2 * plane + dst] = rgb[src + 2] / 255;
    }
  }
  return { tensor, gainX: newW / w, gainY: newH / h, padX: left, padY: top };
}

function iou(a, b) {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = w * h;
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
}

// Greedy NMS on (box, score) candidates sorted by descending score; returns kept indices.
export function nms(boxes, scores, threshold) {
  let order = scores.map((s, i) => i).sort((i, j) => scores[j] - scores[i] || i - j);
  const keep = [];
  while (order.length) {
    const best = order[0];
    keep.push(best);
    order = order.slice(1).filter((k) => iou(boxes[best], boxes[k]) <= threshold);
  }
  return keep;
}

// Raw output (1, 4+nc, anchors) -> detections in image pixels. See decode() in Python.
export function decode(output, dims, conf, imageW, imageH, lb) {
  const [, channels, anchors] = dims;
  const nc = channels - 4;
  const boxes = [], shifted = [], scores = [], labels = [];
  for (let a = 0; a < anchors; a++) {
    let best = 0, score = output[4 * anchors + a];
    for (let c = 1; c < nc; c++) {
      const s = output[(4 + c) * anchors + a];
      if (s > score) { score = s; best = c; }
    }
    if (!(score > conf)) continue; // strict, as in Ultralytics
    const cx = output[a], cy = output[anchors + a], w = output[2 * anchors + a], h = output[3 * anchors + a];
    const box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2];
    const off = best * CLASS_OFFSET;
    boxes.push(box); shifted.push(box.map((v) => v + off)); scores.push(score); labels.push(best);
  }
  const kept = nms(shifted, scores, IOU_THRESHOLD).slice(0, MODEL_MAX_DET);
  const clip = (v, hi) => Math.min(Math.max(v, 0), hi);
  return kept.map((i) => {
    const [x1, y1, x2, y2] = boxes[i];
    return {
      box: [
        clip((x1 - lb.padX) / lb.gainX, imageW), clip((y1 - lb.padY) / lb.gainY, imageH),
        clip((x2 - lb.padX) / lb.gainX, imageW), clip((y2 - lb.padY) / lb.gainY, imageH),
      ],
      score: scores[i],
      label: labels[i],
    };
  });
}

export class Detector {
  // models: {fp32, fp16?}. WebGPU runs FP16 when the GPU has shader-f16 (half the download, val mAP
  // within 2e-4 of FP32), else FP32; WASM always runs FP32, the exactly evaluated model.
  // force: "webgpu" | "wasm" | null, for the parity test.
  static async create(models, config, force = null) {
    const attempts = [];
    if (force !== "wasm" && navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        ort.env.webgpu.adapter = adapter; // the session uses the adapter we checked
        if (models.fp16 && adapter.features.has("shader-f16")) attempts.push(["webgpu", models.fp16, "fp16"]);
        attempts.push(["webgpu", models.fp32, "fp32"]);
      }
    }
    if (force !== "webgpu") attempts.push(["wasm", models.fp32, "fp32"]);
    for (const [backend, url, precision] of attempts) {
      try {
        const session = await ort.InferenceSession.create(url, { executionProviders: [backend] });
        return new Detector(session, backend, precision, config);
      } catch (err) {
        console.warn(`${backend} ${precision} unavailable:`, err);
      }
    }
    throw new Error(`Could not create an ONNX Runtime session (tried ${attempts.map((a) => a.slice(0, 1).concat(a[2]).join(" ")).join(", ") || "nothing"})`);
  }

  constructor(session, backend, precision, config) {
    this.session = session;
    this.backend = backend;
    this.precision = precision;
    // WASM threads need SharedArrayBuffer, which needs a cross-origin isolated page (COOP + COEP);
    // onnxruntime-web then picks its own default thread count and records it here.
    this.threads = backend === "wasm" ? (self.crossOriginIsolated ? ort.env.wasm.numThreads : 1) : null;
    this.size = config.imgsz;
    this.labels = config.labels; // model class index -> VOC class name
  }

  // imageData: RGBA ImageData at the image's own size. Returns detections sorted by score.
  async detect(imageData, conf) {
    const start = performance.now();
    const lb = letterbox(imageData, this.size);
    const input = new ort.Tensor("float32", lb.tensor, [1, 3, this.size, this.size]);
    const out = (await this.session.run({ [this.session.inputNames[0]]: input }))[this.session.outputNames[0]];
    const data = out.data instanceof Float32Array ? out.data : Float32Array.from(out.data);
    const detections = decode(data, out.dims, conf, imageData.width, imageData.height, lb)
      .slice(0, MAX_DETECTIONS)
      .map((d) => ({ ...d, name: this.labels[d.label] }));
    return { detections, ms: performance.now() - start };
  }
}
