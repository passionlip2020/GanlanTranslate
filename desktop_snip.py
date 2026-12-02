"""Desktop region snip translation engine, hotkey parser, and DPI-safe crop helpers.

Reuses the exact same Cloud OCR / Local RapidOCR and SpatialTranslationRuntime
used by VR spatial translation so desktop and VR share identical OCR/translation
settings, providers, and target languages.
"""
from __future__ import annotations

import base64
from io import BytesIO
import threading
import time
from typing import Any, Optional

from PIL import Image

import config
from spatial_translation import (
    SpatialError,
    spatial_ocr_provider,
    spatial_target_language,
)

# Win32 RegisterHotKey modifier bitmasks
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

DEFAULT_SNIP_HOTKEY = "Alt+Shift+Q"
MAX_IMAGE_EDGE = 2048
MAX_JPEG_BYTES = 2 * 1024 * 1024

_MODIFIER_MAP = {
    "alt": MOD_ALT,
    "ctrl": MOD_CONTROL,
    "control": MOD_CONTROL,
    "shift": MOD_SHIFT,
    "win": MOD_WIN,
    "meta": MOD_WIN,
    "super": MOD_WIN,
}

_SPECIAL_VK_MAP = {
    "space": 0x20,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "esc": 0x1B,
    "escape": 0x1B,
    "backspace": 0x08,
    "delete": 0x2E,
    "del": 0x2E,
    "insert": 0x2D,
    "ins": 0x2D,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pgup": 0x21,
    "pagedown": 0x22,
    "pgdn": 0x22,
    "printscreen": 0x2C,
    "prtsc": 0x2C,
    "snapshot": 0x2C,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "`": 0xC0,
    "-": 0xBD,
    "=": 0xBB,
    "[": 0xDB,
    "]": 0xDD,
    "\\": 0xDC,
    ";": 0xBA,
    "'": 0xDE,
    ",": 0xBC,
    ".": 0xBE,
    "/": 0xBF,
}

for _i in range(1, 25):
    _SPECIAL_VK_MAP[f"f{_i}"] = 0x6F + _i


def parse_hotkey(hotkey: Optional[str]) -> Optional[tuple[int, int]]:
    """Parse a hotkey string such as 'Alt+Shift+Q' into Win32 (modifiers, vk)."""
    raw = str(hotkey or "").strip()
    if not raw:
        return None
    parts = [part.strip() for part in raw.split("+") if part.strip()]
    if not parts:
        return None
    modifiers = 0
    key_token = None
    for token in parts:
        lower = token.lower()
        if lower in _MODIFIER_MAP:
            modifiers |= _MODIFIER_MAP[lower]
        elif key_token is None:
            key_token = token
        else:
            return None
    if not key_token:
        return None
    lower_key = key_token.lower()
    if lower_key in _SPECIAL_VK_MAP:
        vk = _SPECIAL_VK_MAP[lower_key]
    elif len(key_token) == 1 and key_token.isascii() and key_token.isalnum():
        vk = ord(key_token.upper())
    else:
        return None
    # Function keys F1-F24 may be bound standalone; regular keys require a modifier.
    is_fn = 0x70 <= vk <= 0x87
    if not modifiers and not is_fn:
        return None
    return (modifiers | MOD_NOREPEAT, vk)


def resolve_hotkey(hotkey: Optional[str]) -> tuple[int, int]:
    """Parse hotkey string, falling back to DEFAULT_SNIP_HOTKEY if invalid."""
    parsed = parse_hotkey(hotkey)
    if parsed is not None:
        return parsed
    fallback = parse_hotkey(DEFAULT_SNIP_HOTKEY)
    assert fallback is not None
    return fallback


def compute_crop_box(
    selection_rect: tuple[int, int, int, int],
    canvas_origin: tuple[int, int],
    scale: float,
    image_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Convert logical selection (x, y, w, h) into clamped physical pixel box (x0, y0, x1, y1)."""
    sx, sy, sw, sh = selection_rect
    ox, oy = canvas_origin
    img_w, img_h = image_size
    factor = max(0.25, float(scale or 1.0))
    x0 = max(0, min(img_w - 1, int(round((sx - ox) * factor))))
    y0 = max(0, min(img_h - 1, int(round((sy - oy) * factor))))
    x1 = max(x0 + 1, min(img_w, int(round((sx - ox + sw) * factor))))
    y1 = max(y0 + 1, min(img_h, int(round((sy - oy + sh) * factor))))
    return (x0, y0, x1, y1)


def encode_snip_jpeg(image: Image.Image) -> tuple[str, int, int]:
    """Resize if needed (<=2048px) and encode RGB image as JPEG (<=2 MiB) base64."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    longest = max(width, height)
    if longest > MAX_IMAGE_EDGE:
        ratio = MAX_IMAGE_EDGE / float(longest)
        width = max(1, int(round(width * ratio)))
        height = max(1, int(round(height * ratio)))
        rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)

    for quality in (88, 78, 66, 54, 42):
        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
        raw = buf.getvalue()
        if len(raw) <= MAX_JPEG_BYTES:
            return base64.b64encode(raw).decode("ascii"), width, height

    # Last-resort scale down if extraordinarily dense image still exceeds 2 MiB
    ratio = 0.7
    width = max(1, int(round(width * ratio)))
    height = max(1, int(round(height * ratio)))
    rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
    buf = BytesIO()
    rgb.save(buf, format="JPEG", quality=55, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii"), width, height


def normalize_block_quad(
    raw_quad: Any,
    width: int,
    height: int,
    *,
    fallback_index: int = 0,
    fallback_count: int = 1,
) -> list[list[float]]:
    """Normalize a 4-point quad to [0.0, 1.0] coordinates relative to crop size."""
    w = max(1.0, float(width))
    h = max(1.0, float(height))
    if isinstance(raw_quad, (list, tuple)) and len(raw_quad) == 4:
        pts: list[list[float]] = []
        valid = True
        for pt in raw_quad:
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                valid = False
                break
            try:
                x, y = float(pt[0]), float(pt[1])
            except (TypeError, ValueError):
                valid = False
                break
            pts.append([x, y])
        if valid:
            # Pixel coordinates if any coordinate > 1.05
            if any(p[0] > 1.05 or p[1] > 1.05 for p in pts):
                pts = [[p[0] / w, p[1] / h] for p in pts]
            return [
                [max(0.0, min(1.0, p[0])), max(0.0, min(1.0, p[1]))]
                for p in pts
            ]

    # Clean vertical card stack fallback when provider returns boxless text
    count = max(1, int(fallback_count))
    slot_h = 0.88 / count
    top = 0.06 + fallback_index * slot_h
    bottom = min(0.96, top + slot_h * 0.86)
    return [[0.04, top], [0.96, top], [0.96, bottom], [0.04, bottom]]


_local_ocr_lock = threading.Lock()
_local_ocr_engine = None


def _get_local_ocr_engine():
    global _local_ocr_engine
    with _local_ocr_lock:
        if _local_ocr_engine is None:
            from vr_overlay.local_ocr import LocalOcrEngine
            _local_ocr_engine = LocalOcrEngine()
        return _local_ocr_engine


def _unpack_runtime_result(raw_result: Any, default_target: str) -> tuple[str, dict]:
    """Unpack SpatialTranslationRuntime.submit().result() -> (target_lang, payload)."""
    if isinstance(raw_result, tuple) and len(raw_result) == 2 and isinstance(raw_result[1], dict):
        return str(raw_result[0] or default_target), raw_result[1]
    if isinstance(raw_result, dict):
        return str(raw_result.get("target_language") or default_target), raw_result
    raise TypeError(f"Unexpected spatial runtime result type: {type(raw_result).__name__}")


def translate_desktop_snip(
    image: Image.Image,
    spatial_runtime,
    *,
    timeout: float = 60.0,
    ocr_engine=None,
) -> dict:
    """Run Cloud or Local OCR + translation on a cropped PIL image.

    Returns:
      {
        "success": True,
        "provider": "cloud" | "local",
        "target_language": "...",
        "width": int,
        "height": int,
        "blocks": [{"quad": [[x,y]x4], "original": str, "translated": str}, ...]
      }
    """
    if image is None or image.width < 2 or image.height < 2:
        return {"success": False, "error_code": "invalid_image", "message": "选区过小，请重新框选"}

    provider = spatial_ocr_provider()
    target_lang = spatial_target_language()
    deadline = time.monotonic() + max(5.0, float(timeout))

    try:
        if provider == "local":
            from vr_overlay.local_ocr import merge_boxes, translation_batch

            engine = ocr_engine or _get_local_ocr_engine()
            raw_boxes = engine.recognize(image)
            merged = merge_boxes(raw_boxes, join_paragraphs=True)
            texts, indexed = translation_batch(merged)
            if not texts:
                return {
                    "success": True,
                    "provider": provider,
                    "target_language": target_lang,
                    "width": image.width,
                    "height": image.height,
                    "blocks": [],
                }
            raw_result = spatial_runtime.submit(blocks=texts, deadline=deadline).result(timeout=timeout + 2.0)
            resolved_target, payload = _unpack_runtime_result(raw_result, target_lang)
            translated_list = payload.get("translations") or []
            blocks = []
            for block, idx in indexed:
                translated = translated_list[idx] if idx < len(translated_list) else ""
                quad = normalize_block_quad(block.quad, image.width, image.height)
                blocks.append({
                    "quad": quad,
                    "original": block.text,
                    "translated": str(translated or "").strip() or block.text,
                })
            return {
                "success": True,
                "provider": provider,
                "target_language": resolved_target,
                "width": image.width,
                "height": image.height,
                "blocks": blocks,
            }

        # Cloud OCR path (identical to VR spatial image path)
        image_b64, enc_w, enc_h = encode_snip_jpeg(image)
        raw_result = spatial_runtime.submit(
            image=(image_b64, enc_w, enc_h),
            deadline=deadline,
        ).result(timeout=timeout + 2.0)
        resolved_target, payload = _unpack_runtime_result(raw_result, target_lang)
        raw_blocks = payload.get("items")
        if raw_blocks is None:
            raw_blocks = payload.get("blocks") or []
        blocks = []
        total = max(1, len(raw_blocks))
        for idx, item in enumerate(raw_blocks):
            if not isinstance(item, dict):
                continue
            original = str(item.get("text") if item.get("text") is not None else (item.get("original") or "")).strip()
            translated = str(
                item.get("translation") if item.get("translation") is not None else (item.get("translated") or "")
            ).strip()
            if not original and not translated:
                continue
            quad = normalize_block_quad(
                item.get("quad"),
                enc_w,
                enc_h,
                fallback_index=idx,
                fallback_count=total,
            )
            blocks.append({
                "quad": quad,
                "original": original,
                "translated": translated or original,
            })
        return {
            "success": True,
            "provider": provider,
            "target_language": resolved_target,
            "width": image.width,
            "height": image.height,
            "blocks": blocks,
        }
    except SpatialError as exc:
        return {
            "success": False,
            "error_code": exc.code,
            "message": _friendly_error(exc.code),
        }
    except Exception as exc:
        return {
            "success": False,
            "error_code": "snip_failed",
            "message": f"截屏翻译失败: {exc}",
        }


def _friendly_error(code: str) -> str:
    return {
        "ocr_not_configured": "未配置云端 OCR（API Key / 地址 / 模型），请在「模型与 API」中配置或切换本地 OCR",
        "ocr_upstream_failed": "云端 OCR 识别服务失败或超时，请检查密钥/网络或切换本地 OCR",
        "translator_not_ready": "翻译引擎未就绪，请在「模型与 API」中检查翻译 API Key 或本地模型",
        "missing_ocr_key": "未配置 OCR API Key，请在「模型与 API」中填写",
        "missing_translation_key": "未配置翻译 API Key，请在「模型与 API」中填写",
        "ocr_auth_failed": "OCR API Key 鉴权失败，请检查密钥",
        "translation_auth_failed": "翻译 API Key 鉴权失败，请检查密钥",
        "deadline_exceeded": "截屏识别翻译超时，请重试",
        "ocr_failed": "OCR 识别服务返回异常，请稍后重试",
        "translation_failed": "翻译服务返回异常，请稍后重试",
    }.get(str(code or ""), f"截屏翻译失败（{code}）")
