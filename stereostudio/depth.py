"""Monocular depth estimation (Depth Anything V2 Small, ONNX Runtime).

The model is fetched once, on first use, into a cache directory and then runs
entirely offline on the CPU.  Everything degrades gracefully: if the weights
cannot be fetched, `estimator()` returns None and callers fall back to their
own heuristics or to a hand-painted depth map.

Convention used everywhere in this package: **larger value = nearer the
camera** (i.e. these are inverse-depth / disparity-like maps), normalised to
0..1 per image.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import urllib.request
from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)

#: Tried in order.  The first one that downloads and loads wins.
MODEL_SOURCES: Sequence[tuple[str, str]] = (
    ("depth_anything_v2_vits.onnx",
     "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"),
    ("depth_anything_v2_vits.onnx",
     "https://huggingface.co/fabio-sim/Depth-Anything-ONNX/resolve/main/depth_anything_v2_vits.onnx"),
    ("depth_anything_v2_vits.onnx",
     "https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vits.onnx"),
)


def cache_dir() -> str:
    base = os.environ.get("STEREOSTUDIO_MODELS") or os.path.join(
        os.path.expanduser("~"), ".cache", "stereogram-studio", "models")
    os.makedirs(base, exist_ok=True)
    return base


def local_model_path() -> Optional[str]:
    """Path of an already-downloaded model, if there is one."""
    d = cache_dir()
    for name in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if name.endswith(".onnx") and os.path.getsize(os.path.join(d, name)) > 1_000_000:
            return os.path.join(d, name)
    return None


def download_model(progress=None, sources: Sequence[tuple[str, str]] = MODEL_SOURCES) -> str:
    """Fetch the depth model. Returns the local path, or raises the last error."""
    existing = local_model_path()
    if existing:
        return existing

    last: Optional[Exception] = None
    for name, url in sources:
        target = os.path.join(cache_dir(), name)
        try:
            if progress:
                progress(0.0, f"Downloading depth model from {url.split('/')[2]}…")
            req = urllib.request.Request(url, headers={"User-Agent": "stereogram-studio"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                fd, tmp = tempfile.mkstemp(suffix=".part", dir=cache_dir())
                got = 0
                with os.fdopen(fd, "wb") as out:
                    while True:
                        chunk = resp.read(1 << 18)
                        if not chunk:
                            break
                        out.write(chunk)
                        got += len(chunk)
                        if progress and total:
                            progress(got / total, f"Downloading depth model… {got >> 20}/{total >> 20} MB")
            if got < 1_000_000:
                raise OSError(f"suspiciously small download ({got} bytes)")
            shutil.move(tmp, target)
            if progress:
                progress(1.0, "Depth model ready.")
            return target
        except Exception as exc:  # try the next mirror
            last = exc
            try:
                os.unlink(tmp)  # type: ignore[name-defined]
            except Exception:
                pass
    raise RuntimeError(
        "Could not download the depth model from any mirror. "
        "You can also drop a Depth-Anything-V2 .onnx file into "
        f"{cache_dir()} by hand. Last error: {last}")


@dataclass
class DepthModel:
    session: object
    input_name: str
    output_name: str
    size: int = 518

    def infer(self, bgr: np.ndarray) -> np.ndarray:
        """Return a 0..1 nearness map the same size as `bgr`."""
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
        inp = (inp - _IMAGENET_MEAN) / _IMAGENET_STD
        inp = np.transpose(inp, (2, 0, 1))[None].astype(np.float32)

        out = self.session.run([self.output_name], {self.input_name: inp})[0]
        out = np.squeeze(out)
        if out.ndim != 2:
            out = out.reshape(out.shape[-2], out.shape[-1])
        out = cv2.resize(out.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        return normalise(out)


_cached: Optional[DepthModel] = None
_lock = threading.Lock()


def normalise(d: np.ndarray) -> np.ndarray:
    d = d.astype(np.float32)
    lo, hi = float(np.percentile(d, 1)), float(np.percentile(d, 99))
    if hi - lo < 1e-6:
        return np.zeros_like(d)
    return np.clip((d - lo) / (hi - lo), 0.0, 1.0)


def load_model(path: Optional[str] = None) -> Optional[DepthModel]:
    """Load (and cache) the ONNX session. Returns None if unavailable."""
    global _cached
    with _lock:
        if _cached is not None:
            return _cached
        path = path or local_model_path()
        if not path or not os.path.exists(path):
            return None
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)
            sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0]
            size = 518
            shape = inp.shape
            if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
                size = int(shape[2])
            _cached = DepthModel(sess, inp.name, sess.get_outputs()[0].name, size)
            return _cached
        except Exception:
            return None


def estimator(auto_download: bool = False, progress=None):
    """Return a callable bgr -> nearness map, or None if no model is available."""
    model = load_model()
    if model is None and auto_download:
        try:
            download_model(progress=progress)
        except Exception:
            return None
        model = load_model()
    if model is None:
        return None
    return model.infer


def available() -> bool:
    return local_model_path() is not None


# ---------------------------------------------------------------- hand depth

def refine(depth: np.ndarray, bgr: np.ndarray, strength: float = 0.6) -> np.ndarray:
    """Snap depth edges to image edges -- cheap joint bilateral style filter."""
    if strength <= 0:
        return depth
    guide = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    d8 = np.clip(depth * 255, 0, 255).astype(np.uint8)
    try:
        out = cv2.ximgproc.jointBilateralFilter(guide, d8, 9, 32, 9)
    except Exception:
        out = cv2.bilateralFilter(d8, 9, 40, 9)
    out = out.astype(np.float32) / 255.0
    return (1 - strength) * depth + strength * out


def gradient_depth(shape: tuple[int, int], direction: str = "bottom-near") -> np.ndarray:
    """A plain depth ramp -- the no-model fallback and a painting starting point."""
    h, w = shape[:2]
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    if direction == "bottom-near":
        return np.repeat(y, w, axis=1)
    if direction == "top-near":
        return np.repeat(1 - y, w, axis=1)
    if direction == "centre-near":
        return 1 - np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.71
    return np.full((h, w), 0.5, np.float32)
