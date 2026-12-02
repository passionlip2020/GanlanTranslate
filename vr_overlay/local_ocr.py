"""Local OCR with line grouping and stable translation-batch indices."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import sys
from tempfile import gettempdir

import numpy as np

MAX_BATCH_BLOCKS = 64
MAX_BLOCK_CHARS = 2000
MAX_BATCH_CHARS = 16000
MAX_BODY_BYTES = 96 * 1024
_CJK_END = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff]$")
_CJK_START = re.compile(r"^[\u2e80-\u9fff\uf900-\ufaff]")
# Default ONNX models for the RapidOCR version pinned in requirements-vr-spatial.txt.
_BUNDLED_MODELS = {
    "Det": "PP-OCRv6_det_small.onnx",
    "Cls": "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    "Rec": "PP-OCRv6_rec_small.onnx",
}


def _frozen_model_params():
    if not getattr(sys, "frozen", False):
        return {}
    bundled = Path(sys._MEIPASS) / "rapidocr" / "models"
    cache = Path(os.environ.get("LOCALAPPDATA") or gettempdir()) / "GanlanTranslate" / "rapidocr" / "models"
    # Explicit paths let RapidOCR read bundled models directly and download only
    # missing resources into the writable cache.
    return {
        "Global.model_root_dir": str(cache),
        **{
            f"{task}.model_path": str(bundled / name)
            for task, name in _BUNDLED_MODELS.items()
            if (bundled / name).is_file()
        },
    }


@dataclass(frozen=True)
class OcrBox:
    quad: tuple[tuple[float, float], ...]
    text: str
    confidence: float

    @property
    def bounds(self):
        x, y = zip(*self.quad)
        return min(x), min(y), max(x), max(y)


@dataclass(frozen=True)
class OcrMergedBlock(OcrBox):
    members: tuple[OcrBox, ...]


class LocalOcrEngine:
    def __init__(self):
        self._engine = None

    def recognize(self, image) -> list[OcrBox]:
        if self._engine is None:
            from rapidocr import EngineType, RapidOCR

            self._engine = RapidOCR(params={
                "Det.engine_type": EngineType.ONNXRUNTIME,
                "Cls.engine_type": EngineType.ONNXRUNTIME,
                "Rec.engine_type": EngineType.ONNXRUNTIME,
                "EngineConfig.onnxruntime.intra_op_num_threads": 2,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                **_frozen_model_params(),
            })
        result = self._engine(image.convert("RGB"))
        if result.boxes is None or result.txts is None or result.scores is None:
            return []
        boxes = []
        for quad, text, score in zip(result.boxes, result.txts, result.scores, strict=True):
            quad = np.asarray(quad, dtype=float)
            text = text.strip()
            if quad.shape == (4, 2) and np.isfinite(quad).all() and text and math.isfinite(score):
                boxes.append(OcrBox(tuple(map(tuple, quad.tolist())), text, float(score)))
        return boxes


def _join(left, right):
    if _CJK_END.search(left) and _CJK_START.search(right):
        return left + right
    return left + " " + right


def _text_key(text):
    return " ".join(text.split())


def _merge(boxes):
    text = boxes[0].text
    for box in boxes[1:]:
        text = _join(text, box.text)
    members = tuple(member for box in boxes for member in getattr(box, "members", (box,)))
    quad = members[0].quad
    if len(members) > 1:
        coords = np.array([box.quad for box in members])
        top_edges = coords[:, 1] - coords[:, 0]
        axis = max(top_edges, key=np.linalg.norm)
        length = np.linalg.norm(axis)
        axis = axis / length if length else np.array([1.0, 0.0])
        basis = np.array([axis, [-axis[1], axis[0]]])
        u, v = (coords.reshape(-1, 2) @ basis.T).T
        outline = np.array([[u.min(), v.min()], [u.max(), v.min()],
                            [u.max(), v.max()], [u.min(), v.max()]]) @ basis
        quad = tuple(map(tuple, outline.tolist()))
    confidence = sum(box.confidence for box in members) / len(members)
    return OcrMergedBlock(quad, text, confidence, members)


def _same_line(left, right):
    if _text_key(left.text) == _text_key(right.text):
        return False
    x0, y0, x1, y1 = left.bounds
    a0, b0, _, b1 = right.bounds
    height = min(y1 - y0, b1 - b0)
    overlap = min(y1, b1) - max(y0, b0)
    return height > 0 and overlap >= 0.6 * height and -0.25 * height <= a0 - x1 <= 0.85 * height


def _adjacent_line(upper, lower):
    if _text_key(upper.text) == _text_key(lower.text):
        return False
    x0, y0, x1, y1 = upper.bounds
    a0, b0, a1, b1 = lower.bounds
    h1, h2 = y1 - y0, b1 - b0
    height = min(h1, h2)
    width = min(x1 - x0, a1 - a0)
    overlap = min(x1, a1) - max(x0, a0)
    alignment = min(abs(x0 - a0), abs(x1 - a1), abs((x0 + x1 - a0 - a1) / 2))
    return (height > 0 and max(h1, h2) <= 1.35 * height and width > 0
            and b0 > y0 and -0.15 * height <= b0 - y1 <= 0.55 * height
            and overlap >= 0.70 * width and alignment <= 0.65 * height)


def merge_boxes(boxes: list[OcrBox], *, join_paragraphs=True) -> list[OcrMergedBlock]:
    rows: list[list[OcrBox]] = []
    for box in sorted(boxes, key=lambda b: (b.bounds[0], b.bounds[1])):
        matches = [row for row in rows if _same_line(row[-1], box)]
        if matches:
            row = min(matches, key=lambda row: abs(row[-1].bounds[1] - box.bounds[1]))
            row.append(box)
        else:
            rows.append([box])
    paragraphs: list[list[OcrMergedBlock]] = []
    lines = sorted(map(_merge, rows), key=lambda b: (b.bounds[1], b.bounds[0]))
    if not join_paragraphs:
        return lines
    for line in lines:
        matches = [part for part in paragraphs if _adjacent_line(part[-1], line)]
        if matches:
            min(matches, key=lambda part: abs(part[-1].bounds[3] - line.bounds[1])).append(line)
        else:
            paragraphs.append([line])
    return [_merge(part) for part in paragraphs]


def translation_batch(blocks):
    """Return unique request strings and the translation index of every usable block."""
    texts = []
    indexed = []
    seen = {}
    total = 0
    for block in blocks:
        key = _text_key(block.text)
        if key in seen:
            indexed.append((block, seen[key]))
        elif key and len(texts) < MAX_BATCH_BLOCKS and len(key) <= MAX_BLOCK_CHARS and total + len(key) <= MAX_BATCH_CHARS:
            seen[key] = index = len(texts)
            texts.append(key)
            indexed.append((block, index))
            total += len(key)
    return texts, indexed
