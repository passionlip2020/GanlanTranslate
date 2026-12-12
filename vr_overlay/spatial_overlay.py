"""Spatial capture orchestration and world-space result overlays."""

from __future__ import annotations

import base64
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
from dataclasses import dataclass, field
from io import BytesIO
import logging
import math
from queue import Empty, SimpleQueue
import time

import numpy as np
import openvr
from PIL import Image

from . import render, spatial_reading
from .local_ocr import LocalOcrEngine, OcrBox, merge_boxes, translation_batch
from .settings import LIMITS
from .spatial_capture import CapturePlane, CapturedRegion, estimate_depth_plane, polygon_area, ray_hit, to_hmd34
from .spatial_input import HANDS, HeadGestures, InputFrame
from .strings import translator

log = logging.getLogger(__name__)
SIZE_KEYS = ("spatial_width", "spatial_height", "spatial_distance")
OFFSET_KEYS = ("spatial_offset_x", "spatial_offset_y")
WRIST_SNAP = 0.16
DOUBLE_TAP = 0.32
JOB_TIMEOUT = 95.0
MAX_PINNED_RESULTS = 3
_HTTP_ERRORS = {
    "ocr_not_configured", "ocr_upstream_failed", "translator_not_ready", "translation_failed",
    "deadline_exceeded", "invalid_request", "network_error",
}


def _settings_values(settings, keys):
    return tuple(settings.get(key) for key in keys)


def _clamp(key, value):
    lo, hi = LIMITS[key]
    return min(hi, max(lo, value))


def _rotation_delta(start, end):
    relative = start.T @ end
    skew = np.array((relative[2, 1] - relative[1, 2], relative[0, 2] - relative[2, 0],
                     relative[1, 0] - relative[0, 1]))
    sine = np.linalg.norm(skew) / 2
    angle = math.atan2(sine, (np.trace(relative) - 1) / 2)
    if sine > 1e-8:
        axis = skew / (2 * sine)
    elif angle > math.pi / 2:
        index = np.argmax(relative.diagonal())
        axis = relative[:, index].copy()
        axis[index] += 1
        axis /= np.linalg.norm(axis)
    else:
        axis = None
    return angle, axis


def _slerp_delta(axis, angle, weight):
    # SLERP from the identity to the relative rotation quaternion.
    half = angle * weight / 2
    x, y, z = axis * math.sin(half)
    w = math.cos(half)
    return np.array(((1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)),
                     (2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)),
                     (2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y))))


def _world_holds(unified, keyboard):
    holds = dict.fromkeys(keyboard.held_sides, 'keyboard') if keyboard is not None else {}
    if unified is not None and unified.held_side is not None:
        holds[unified.held_side] = 'unified'
    return holds


def arbitrate_world(sample, now, unified, keyboard, *, near=(), reserved=(), result_distances=None,
                    result_holds=()):
    """Route each hand to its held surface, near-field keyboard, or closest visible plane."""
    reserved = set(near) | set(reserved)
    holds = _world_holds(unified, keyboard)
    holds.update(dict.fromkeys(result_holds, 'result'))
    unified_hits = unified.hits(sample, reserved - holds.keys(), {}) if unified is not None else {}
    keyboard_hits = keyboard.hits(sample, reserved - holds.keys()) if keyboard is not None else {}
    result_distances = result_distances or {}
    excluded = reserved.copy()
    for side in HANDS:
        owner = holds.get(side)
        if owner is None and side not in reserved:
            world = unified_hits[side][0] if side in unified_hits else math.inf
            key = keyboard_hits.get(side)
            result = result_distances.get(side, math.inf)
            if key and (key.poke or key.distance + 1e-6 < min(world, result)):
                owner = 'keyboard'
            elif world < math.inf and world <= result + 1e-6:
                owner = 'unified'
            elif result < math.inf:
                owner = 'result'
            elif key:
                owner = 'keyboard'
        if owner != 'unified':
            unified_hits.pop(side, None)
        if owner != 'keyboard':
            keyboard_hits.pop(side, None)
        if owner in ('unified', 'keyboard'):
            excluded.add(side)
        elif owner == 'result' and side in result_holds:
            excluded.discard(side)
    if unified is not None:
        unified.interact(sample, unified_hits)
    if keyboard is not None:
        keyboard.interact(sample, keyboard_hits, now)
    return excluded


class OverlaySurface:
    def __init__(self, overlay, key, sort_order, upload):
        self.overlay = overlay
        self.key = key
        self.sort_order = sort_order
        self.upload = upload or self._upload_raw
        self.handle = None
        self.visible = False
        self._image_key = self._texture_size = self._size = self._transform = None

    def _create(self):
        ov = self.overlay
        handle = ov.createOverlay(self.key, self.key)
        try:
            ov.setOverlaySortOrder(handle, self.sort_order)
            ov.setOverlayInputMethod(handle, openvr.VROverlayInputMethod_None)
            ov.setOverlayFlag(handle, openvr.VROverlayFlags_MakeOverlaysInteractiveIfVisible, False)
        except Exception:
            ov.destroyOverlay(handle)
            raise
        self.handle = handle

    def _upload_raw(self, handle, image):
        pixels = image.tobytes()
        buffer = (ctypes.c_ubyte * len(pixels)).from_buffer_copy(pixels)
        self.overlay.setOverlayRaw(handle, buffer, image.width, image.height, 4)
        return True

    def show(self, plane, image_key, make_image):
        if self.handle is None:
            self._create()
        ov, handle = self.overlay, self.handle
        if image_key != self._image_key:
            image = make_image()
            if not self.upload(handle, image):
                self.hide()
                return False
            self._texture_size = image.size
            self._image_key = image_key
        dims = (plane.width, plane.height, self._texture_size)
        if dims != self._size:
            width, height = self._texture_size
            ov.setOverlayWidthInMeters(handle, plane.width)
            ov.setOverlayTexelAspect(handle, (plane.width / plane.height) * (height / width))
            self._size = dims
        if not np.array_equal(plane.transform, self._transform):
            ov.setOverlayTransformAbsolute(handle, openvr.TrackingUniverseStanding, to_hmd34(plane.transform))
            self._transform = plane.transform.copy()
        if not self.visible:
            ov.showOverlay(handle)
            self.visible = True
        return True

    def hide(self):
        if self.visible:
            self.overlay.hideOverlay(self.handle)
            self.visible = False

    def set_alpha(self, alpha):
        self.overlay.setOverlayAlpha(self.handle, alpha)

    def invalidate_texture(self):
        self._image_key = None

    def close(self):
        if self.handle is not None:
            self.overlay.destroyOverlay(self.handle)
            self.handle = None
            self.visible = False


@dataclass
class PendingCapture:
    capture_id: int
    plane: CapturePlane
    started: float
    frame_index: int | None
    triggered_at: float
    ocr_mode: str = "cloud"
    hide_ticks: int = 0
    phase: str = "hide"
    region: CapturedRegion | None = None
    future: Future | None = None
    indexed_blocks: tuple = ()
    text_count: int = 0
    resolved_plane: CapturePlane | None = None
    scale: tuple[float, float] = (1.0, 1.0)
    http_status: int | None = None
    captured_at: float | None = None
    ocr_done_at: float | None = None
    submitted_at: float | None = None
    translated_at: float | None = None


@dataclass(frozen=True)
class ResultTiming:
    triggered_at: float
    translated_at: float
    ocr_mode: str


@dataclass(eq=False)
class SpatialResult:
    capture_id: int
    plane: CapturePlane
    blocks: tuple
    transform: np.ndarray
    original: bool = False
    detached: bool = False
    wrist: str | None = None
    wrist_local: np.ndarray | None = None
    slot: int | None = None
    timing: ResultTiming | None = None
    boxed_count: int | None = None


@dataclass(frozen=True)
class GripResize:
    side: str
    position: np.ndarray
    dimensions: tuple[float, float, float]


@dataclass(frozen=True)
class PanelDrag:
    side: str
    relative: np.ndarray
    result: SpatialResult


@dataclass(frozen=True)
class ResultHit:
    result: SpatialResult
    plane: CapturePlane
    distance: float
    uv: np.ndarray
    kind: str = "panel"


@dataclass
class ResultPress:
    result: SpatialResult
    started: float
    consumed: bool = False


@dataclass
class ReaderState:
    result: SpatialResult
    pages: tuple = ()
    page: int = 0
    original: bool = False
    language: str = ""
    armed: set = field(default_factory=set)
    cooldown_until: float = 0.

    def paginate(self, language):
        current = self.pages[self.page] if self.pages else ()
        anchor = current[0].block if current else None
        self.pages = render.layout_spatial_reader(self.result.blocks, self.result.boxed_count, self.original, language)
        self.page = next((i for i, page in enumerate(self.pages) if any(line.block == anchor for line in page)), 0)
        self.language = language


@dataclass
class HoverState:
    stable: tuple | None = None
    candidate: tuple | None = None
    since: float = 0.
    enter_since: float | None = None
    shown: tuple | None = None
    fade_since: float | None = None
    transform: np.ndarray | None = None
    offset: float = 0.
    conflict_since: float | None = None


class SpatialOverlayController:
    def __init__(self, settings, input_source, capture, overlay, translate, *,
                 key_prefix="ganlan.vroverlay.spatial", upload=None, ocr=None, executor=None, ocr_provider=None):
        self.settings = settings
        self.input = input_source
        self.capture = capture
        self.translate = translate
        self.ocr = ocr if ocr is not None else LocalOcrEngine()
        self.ocr_provider = ocr_provider if ocr_provider in ("cloud", "local") else ("local" if ocr is not None else "cloud")
        self.executor = executor if executor is not None else ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="vr-spatial-ocr"
        )
        self.gestures = HeadGestures(settings)
        self.frame_surface = OverlaySurface(overlay, key_prefix + ".frame", 21, upload)
        self.result_surface = OverlaySurface(overlay, key_prefix + ".result", 20, upload)
        self.status_surface = OverlaySurface(overlay, key_prefix + ".status", 22, upload)
        self.cursor_surface = OverlaySurface(overlay, key_prefix + ".cursor", 25, upload)
        self.tooltip_surface = OverlaySurface(overlay, key_prefix + ".tooltip", 24, upload)
        self.pinned_surfaces = tuple(OverlaySurface(overlay, f"{key_prefix}.pinned.{slot}", 19, upload)
                                     for slot in range(MAX_PINNED_RESULTS))
        self.enabled = bool(settings.get("spatial_enabled"))
        self.language = "zh-CN"
        self.pending: PendingCapture | None = None
        self.result: SpatialResult | None = None
        self.pinned_results: list[SpatialResult] = []
        self._responses = SimpleQueue()
        self._next_capture_id = 0
        self._shown_frame = self._smoothed_head = None
        self._follow_active = False
        self._frame_feedback_hand = None
        self._hold_feedback_hand = None
        self._hover_block: int | None = None
        self._tooltip_key = self._tooltip_image = None
        self._tooltip_alpha = 1.
        self._hover = HoverState()
        self._reader: ReaderState | None = None
        self._geometry = {}
        self._small = {}
        self._previous_time = None
        self._status, self._status_until = "", 0.0
        self._resize = self._dimensions = self._offset = None
        self._drag = None
        self._last_taps = {}
        self._result_presses = {}
        self._prev_grip = dict.fromkeys(HANDS)
        self._prev_trigger = dict.fromkeys(HANDS)

    def set_enabled(self, enabled, now=None):
        self.settings.set("spatial_enabled", enabled)
        self._apply_enabled(enabled, now)

    def _apply_enabled(self, enabled, now=None):
        if enabled == self.enabled:
            return
        self.enabled = enabled
        self.gestures.reset()
        self._pin_result()
        self._clear_interaction()
        if not enabled:
            self._cancel_capture()
            self._hide_frame()
            self._hide_results()
        when = time.monotonic() if now is None else now
        self._notice("enabled" if enabled else "disabled", when)

    def _notice(self, key, now):
        self._status, self._status_until = key, now + 2.0

    def _cancel_capture(self):
        job, self.pending = self.pending, None
        if job is not None and job.future is not None:
            job.future.cancel()

    def tick(self, *, dashboard=False, language="zh-CN"):
        self.language = language
        sample = InputFrame()
        if not dashboard:
            try:
                sample = self.input.poll()
            except openvr.OpenVRError:
                log.debug("Spatial input polling failed", exc_info=True)
        self.step(sample, time.monotonic(), dashboard=dashboard)

    @property
    def hiding_for_capture(self):
        return self.pending is not None and self.pending.phase == "hide"

    @property
    def surfaces(self):
        return (self.frame_surface, self.result_surface, self.status_surface, self.cursor_surface,
                self.tooltip_surface, *self.pinned_surfaces)

    def _hide_frame(self):
        self.frame_surface.hide()
        self._shown_frame = self._smoothed_head = None
        self._frame_feedback_hand = None
        self._follow_active = False

    def _hide_results(self):
        self.result_surface.hide()
        self.cursor_surface.hide()
        self.tooltip_surface.hide()
        for surface in self.pinned_surfaces:
            surface.hide()

    def step(self, sample, now, *, dashboard=False, unified=None, keyboard=None, screenshot_enabled=True):
        self._apply_enabled(screenshot_enabled and bool(self.settings.get("spatial_enabled")), now)
        elapsed = 0 if self._previous_time is None else max(0, now - self._previous_time)
        dt = min(0.1, elapsed)
        self._previous_time = now
        if dashboard or sample.head is None:
            self.gestures.reset()
            self._pin_result()
            self._clear_interaction()
            if self.hiding_for_capture:
                self._cancel_capture()
            self._hide_frame()
            self._hide_results()
            self.status_surface.hide()
            if unified:
                unified.cancel()
            if keyboard:
                keyboard.cancel()
                keyboard.hide()
            self._advance_capture(now)
            return

        world_holds = _world_holds(unified, keyboard)
        result_holds = {self._drag.side} if self._drag else set(self._result_presses)
        blocked_sides = set(world_holds) | result_holds
        if self._resize is not None:
            blocked_sides.add(self._resize.side)
        gesture = self.gestures.update(
            sample, now, self.enabled, blocked=self.hiding_for_capture or not screenshot_enabled,
            blocked_sides=blocked_sides,
        )
        if gesture.toggle_hand:
            self.input.pulse(gesture.toggle_hand, double=True)
            self.set_enabled(not self.enabled, now)
        elif self.enabled:
            if gesture.capture_hand and self._shown_frame is not None:
                self._begin_capture(self._shown_frame, now, capture_hand=gesture.capture_hand,
                                    unified=unified, keyboard=keyboard)
            if self._resize is not None or gesture.frame_hand not in blocked_sides:
                self._resize_frame(sample, gesture, dt)
        elif gesture.hold_hand is None:
            self._hold_feedback_hand = None
        elif gesture.hold_hand != self._hold_feedback_hand:
            self.input.pulse(gesture.hold_hand)
            self._hold_feedback_hand = gesture.hold_hand
            self._status = ""

        dragging = self._drag is not None
        excluded, hits = self._arbitrate(sample, gesture, now, unified, keyboard, result_holds)

        self._advance_capture(now)
        if self.enabled and not gesture.toggle_hand:
            self._display_frame(sample, gesture, dt)
            self._display_result(sample, excluded, hits, dragging or self._drag is not None, now, elapsed)
        self._display_status(sample, now, gesture)
        for side in HANDS:
            hand = sample.hand(side)
            self._prev_grip[side] = hand.grip if hand.pose is not None else None
            self._prev_trigger[side] = hand.trigger if hand.pose is not None else None

    def _arbitrate(self, sample, gesture, now, unified, keyboard, result_holds):
        near = gesture.near_hands
        if self.hiding_for_capture:
            if unified is not None:
                unified.cancel()
            if keyboard is not None:
                keyboard.cancel()
            return HANDS, {}
        reserved = set(self.gestures.held_sides)
        if gesture.toggle_hand is not None:
            reserved.add(gesture.toggle_hand)
        if self._resize is not None:
            reserved.add(self._resize.side)
        hits = self._result_hits(sample, near | reserved) if self.enabled else {}
        excluded = arbitrate_world(sample, now, unified, keyboard, near=near, reserved=reserved,
                                   result_distances={side: hit.distance for side, hit in hits.items()},
                                   result_holds=result_holds)
        hits = {side: hit for side, hit in hits.items() if side not in excluded}
        if self.enabled and not gesture.toggle_hand:
            self._update_result(sample, excluded, hits, now)
        return excluded, hits

    def _clear_interaction(self):
        self._shown_frame = self._smoothed_head = None
        self._follow_active = False
        self._frame_feedback_hand = None
        self._hold_feedback_hand = None
        self._reset_reading()
        self._save_dimensions()
        self._save_offset()
        self._drag = None
        self._last_taps.clear()
        self._result_presses.clear()
        self._prev_grip = dict.fromkeys(HANDS)
        self._prev_trigger = dict.fromkeys(HANDS)

    def _begin_capture(self, plane, now, *, capture_hand=None, unified=None, keyboard=None):
        triggered_at = time.monotonic()
        if capture_hand is not None:
            self.input.pulse(capture_hand, light=True)
        self._cancel_capture()
        self._pin_result()
        self._next_capture_id += 1
        self.result = None
        self._reset_reading()
        self._drag = None
        self._last_taps.clear()
        self._result_presses.clear()
        self._status = ""
        try:
            self._hide_results()
            self._hide_frame()
            self.status_surface.hide()
            if unified:
                unified.cancel()
                unified.hide()
            if keyboard:
                keyboard.cancel()
                keyboard.hide()
            prepare = getattr(self.capture, "prepare", None)
            if prepare is not None:
                prepare()
            index = self.capture.frame_index()
        except Exception:
            log.info("Spatial capture capture_id=%s ocr_mode=%s error_code=capture_failed",
                     self._next_capture_id, self.ocr_provider)
            self._notice("captureError", now)
            return
        self.pending = PendingCapture(self._next_capture_id, plane, now, index, triggered_at, ocr_mode=self.ocr_provider)

    def _recognize(self, region, plane):
        boxes = self.ocr.recognize(region.image)
        ocr_done_at = time.monotonic()
        merged = merge_boxes([box for box in boxes if box.text.strip() and box.text.strip().casefold() != "afk"])
        return (*translation_batch(merged), self._depth_plane(region, plane, merged), len(merged), ocr_done_at)

    @staticmethod
    def _depth_plane(region, plane, boxes):
        if not boxes:
            return plane
        try:
            return estimate_depth_plane(region, plane, boxes)
        except Exception:
            log.debug("Could not estimate spatial depth")
            return plane

    @staticmethod
    def _image_payload(region):
        image = region.image.convert("RGB")
        image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        image.save(buffer, "JPEG", quality=86)
        return ({
            "image_b64": base64.b64encode(buffer.getvalue()).decode("ascii"),
            "width": image.width, "height": image.height,
        }, (region.image.width / image.width, region.image.height / image.height))

    @staticmethod
    def _log_job(job, event, *, boxed=0, unboxed=0, error_code="-", capture_started_at=None):
        width, height = job.region.image.size if job.region is not None else (0, 0)
        at = job.captured_at if capture_started_at is not None else time.monotonic()
        hide_ms = round((capture_started_at - job.triggered_at) * 1000) if capture_started_at is not None else "-"
        capture_ms = round((at - capture_started_at) * 1000) if capture_started_at is not None else "-"
        ocr_ms = "-"
        if job.ocr_mode == "local" and job.ocr_done_at is not None:
            ocr_ms = round((job.ocr_done_at - job.captured_at) * 1000)
        request_ms = round((job.translated_at - job.submitted_at) * 1000) if job.translated_at is not None else "-"
        log.info(
            "Spatial capture capture_id=%s ocr_mode=%s crop=%sx%s scale=%.4fx%.4f "
            "boxed=%s unboxed=%s elapsed_ms=%s hide_ms=%s capture_ms=%s ocr_ms=%s request_ms=%s "
            "http_status=%s error_code=%s status=%s",
            job.capture_id, job.ocr_mode, width, height, *job.scale, boxed, unboxed,
            round((at - job.triggered_at) * 1000), hide_ms, capture_ms, ocr_ms, request_ms,
            job.http_status or "-", error_code, event,
        )

    def _advance_capture(self, now):
        job = self.pending
        if job is not None:
            if now >= job.started + JOB_TIMEOUT:
                error = {"hide": "captureError", "ocr": "ocrError",
                         "translate": "translateError", "place": "translateError"}[job.phase]
                self._log_job(job, error, error_code="deadline_exceeded")
                self._cancel_capture()
                self._notice(error, now)
            elif job.phase == "hide" and now > job.started:
                self._grab_if_ready(job, now)
            elif job.phase == "ocr" and job.future.done():
                self._submit_translation(job, now)
            elif job.phase == "place" and job.future.done():
                try:
                    plane, placed, boxed, unboxed = job.future.result()
                except Exception:
                    self._fail_translation(job, now)
                else:
                    self._finish_result(job, now, plane, placed, boxed, unboxed)

        while True:
            try:
                expected, ok, response, received_at = self._responses.get_nowait()
            except Empty:
                break
            self._apply_translation(expected, ok, response, now, received_at)

    def _grab_if_ready(self, job, now):
        if now == job.started:
            return
        job.hide_ticks += 1
        try:
            index = self.capture.frame_index()
            if job.frame_index is None or index is None:
                ready = job.hide_ticks >= 3
            else:
                ready = index >= job.frame_index + 3
            if not ready:
                if now - job.started >= 1.0:
                    raise RuntimeError("No compositor refresh after hiding the overlays")
                return
            capture_started_at = time.monotonic()
            job.region = self.capture.capture(job.plane)
            job.captured_at = time.monotonic()
            self._log_job(job, "captured", capture_started_at=capture_started_at)
            if job.ocr_mode == "cloud":
                job.future = self.executor.submit(self._image_payload, job.region)
            else:
                job.future = self.executor.submit(self._recognize, job.region, job.plane)
            job.phase = "ocr"
        except Exception:
            self._log_job(job, "captureError", error_code="capture_failed")
            self._cancel_capture()
            self._notice("captureError", now)

    def _submit_translation(self, job, now):
        block_count = 0
        try:
            if job.ocr_mode == "cloud":
                payload, job.scale = job.future.result()
            else:
                payload, indexed, job.resolved_plane, block_count, job.ocr_done_at = job.future.result()
                job.indexed_blocks = tuple(indexed)
                job.text_count = len(payload)
        except Exception:
            self._log_job(job, "ocrError", error_code="ocr_failed")
            self._cancel_capture()
            self._notice("ocrError", now)
            return
        if not payload:
            self._log_job(job, "empty", boxed=block_count)
            self._cancel_capture()
            self._notice("empty", now)
            return
        job.phase = "translate"
        request_id = job.capture_id
        self._log_job(job, "submitted", boxed=block_count)
        try:
            job.submitted_at = time.monotonic()
            self.translate(request_id, payload,
                           lambda ok, data: self._responses.put((request_id, ok, data, time.monotonic())))
        except Exception:
            self._fail_translation(job, now, "network_error")

    def _fail_translation(self, job, now, error_code="translation_failed"):
        status = "ocrError" if error_code in ("ocr_not_configured", "ocr_upstream_failed") else "translateError"
        self._log_job(job, status, error_code=error_code)
        self._cancel_capture()
        self._notice(status, now)

    def _apply_translation(self, expected, ok, response, now, received_at):
        job = self.pending
        if job is None or job.phase != "translate" or job.capture_id != expected:
            return
        response = response if isinstance(response, dict) else {}
        status = response.get("_http_status")
        job.http_status = status if type(status) is int and 100 <= status <= 599 else None
        if not ok:
            code = response.get("error_code")
            self._fail_translation(job, now, code if isinstance(code, str) and code in _HTTP_ERRORS else "translation_failed")
            return
        if type(response.get("capture_id")) is not int or response["capture_id"] != expected:
            return
        job.translated_at = received_at
        if job.ocr_mode == "cloud":
            # The cloud response contains both stages at the same observable boundary.
            job.ocr_done_at = received_at
            items = response.get("items")
            if not isinstance(items, list):
                self._fail_translation(job, now)
            elif not items:
                self._finish_result(job, now, job.plane, (), 0, 0)
            else:
                job.future = self.executor.submit(self._place_cloud, job.region, job.plane, job.scale, items)
                job.phase = "place"
            return
        translations = response.get("translations")
        if (not isinstance(translations, list) or len(translations) != job.text_count
                or any(not isinstance(text, str) for text in translations)):
            self._fail_translation(job, now)
            return
        plane = job.resolved_plane if job.resolved_plane is not None else job.plane
        placed = []
        for block, index in job.indexed_blocks:
            try:
                quad = job.region.quad_on_plane(block.quad, plane)
            except ValueError:
                continue
            if np.isfinite(quad).all():
                placed.append((quad, block.text, translations[index] or block.text))
        self._finish_result(job, now, plane, placed, len(placed), 0)

    def _place_cloud(self, region, plane, scale, items):
        boxed, unboxed = [], []
        for index, item in enumerate(items[:512]):
            if not isinstance(item, dict):
                continue
            text, translated = item.get("text"), item.get("translation")
            if not isinstance(text, str) or not text.strip() or not isinstance(translated, str):
                continue
            try:
                quad = np.asarray(item.get("quad"), dtype=float) * scale
                if (quad.shape == (4, 2) and np.isfinite(quad).all()
                        and (quad >= 0).all() and (quad <= np.asarray(region.image.size) + 1e-6).all()
                        and polygon_area(quad) > 0):
                    boxed.append((index, OcrBox(tuple(map(tuple, quad)), text, 1.0), translated))
                    continue
            except (TypeError, ValueError, OverflowError):
                pass
            unboxed.append((index, text, translated))
        plane = self._depth_plane(region, plane, [box for _, box, _ in boxed])
        placed = []
        for index, box, translated in boxed:
            try:
                quad = region.quad_on_plane(box.quad, plane)
                if np.isfinite(quad).all():
                    placed.append((quad, box.text, translated))
                    continue
            except ValueError:
                pass
            unboxed.append((index, box.text, translated))
        real_count = len(placed)
        placed.extend(self._stack_unboxed(placed, [(text, tr) for _, text, tr in sorted(unboxed)]))
        return plane, placed, real_count, len(unboxed)

    @staticmethod
    def _stack_unboxed(placed, unboxed):
        if not unboxed:
            return []
        bounds = [(np.min(quad, axis=0), np.max(quad, axis=0)) for quad, _, _ in placed]
        # Try a full-width column and both side columns. Find the tallest empty interval in each.
        candidates = []
        for x0, x1 in ((.06, .94), (.06, .47), (.53, .94)):
            gaps = [(.05, .95)]
            for lo, hi in bounds:
                if hi[0] <= x0 or lo[0] >= x1:
                    continue
                low, high = lo[1] - .025, hi[1] + .025
                gaps = [(a, b) for start, end in gaps
                        for a, b in ((start, min(end, low)), (max(start, high), end)) if b > a]
            candidates.extend((x0, start, x1, end) for start, end in gaps)
        count = len(unboxed)
        best = max(candidates, key=lambda box: (box[2] - box[0]) * min(box[3] - box[1], .13 * count),
                   default=(.53, .05, .94, .95))
        x0, y0, x1, y1 = best
        if y1 - y0 < min(.07 * count, .35):
            x0, y0, x1, y1 = (.53, .05, .94, .95)
        step = min(.16, (y1 - y0) / count)
        cards = []
        for i, (text, translated) in enumerate(unboxed):
            top = y0 + i * step
            bottom = top + step * .84
            quad = np.array(((x0, top), (x1, top), (x1, bottom), (x0, bottom)))
            cards.append((quad, text, translated))
        return cards

    def _finish_result(self, job, now, plane, placed, boxed, unboxed):
        self.pending = None
        if placed:
            self._log_job(job, "placed", boxed=boxed, unboxed=unboxed)
            timing = ResultTiming(job.triggered_at, job.translated_at, job.ocr_mode)
            self._reset_reading()
            self.result = SpatialResult(job.capture_id, plane, tuple(placed), plane.transform.copy(),
                                        timing=timing, boxed_count=boxed)
            self._status = ""
        else:
            self._log_job(job, "empty")
            self._notice("empty", now)

    def _save_dimensions(self):
        if self._dimensions is not None:
            self.settings.set_many(dict(zip(SIZE_KEYS, self._dimensions)))
        self._resize = self._dimensions = None

    def _save_offset(self):
        if self._offset is not None:
            self.settings.set_many(dict(zip(OFFSET_KEYS, self._offset)))
            self._offset = None

    def _resize_frame(self, sample, gesture, dt):
        side = self._resize.side if self._resize is not None else gesture.frame_hand
        hand = sample.hand(side) if side is not None else None
        if sample.head is None or hand is None or hand.pose is None or not hand.grip:
            self._save_dimensions()
            self._save_offset()
            return
        position = (np.linalg.inv(sample.head) @ hand.pose)[:3, 3]
        if self._resize is None:
            if self._shown_frame is None or self._prev_grip[side] is not False:
                return
            self._resize = GripResize(side, position, _settings_values(self.settings, SIZE_KEYS))
        self._preview_dimensions(position)
        if max(map(abs, hand.stick)) >= 0.25:
            current = self._offset or _settings_values(self.settings, OFFSET_KEYS)
            self._offset = tuple(_clamp(key, value + stick * dt * 0.24)
                                 for key, value, stick in zip(OFFSET_KEYS, current, hand.stick))

    def _preview_dimensions(self, position):
        dx, dy, dz = position - self._resize.position
        changes = (2.0 * dx, 2.0 * dy, -2.5 * dz)
        width, height, distance = (_clamp(key, value + delta) for key, value, delta in
                                   zip(SIZE_KEYS, self._resize.dimensions, changes))
        self._dimensions = (min(width, distance * 1.45), min(height, distance * 1.05), distance)

    def _follow_head(self, head, dt):
        if self._smoothed_head is None:
            self._smoothed_head = head.copy()
        smoothed = self._smoothed_head
        if np.array_equal(head, smoothed):
            self._follow_active = False
            return smoothed.copy()
        angle, axis = _rotation_delta(smoothed[:3, :3], head[:3, :3])
        delta = head[:3, 3] - smoothed[:3, 3]
        distance = np.linalg.norm(delta)
        angle_limit, distance_limit = (0.15, 0.002) if self._follow_active else (2.2, 0.018)
        self._follow_active = angle >= math.radians(angle_limit) or distance >= distance_limit
        if self._follow_active:
            weight = -math.expm1(-dt / 0.07)
            if axis is not None:
                smoothed[:3, :3] = smoothed[:3, :3] @ _slerp_delta(axis, angle, weight)
            smoothed[:3, 3] += weight * delta
        return smoothed.copy()

    def _display_frame(self, sample, gesture, dt):
        resizing = self._resize is not None
        side = self._resize.side if resizing else gesture.frame_hand
        if side is None or sample.head is None:
            self._hide_frame()
            return
        if self.pending is not None and self.pending.phase == "hide":
            return
        transform = self._follow_head(sample.head, dt)
        width, height, distance = self._dimensions or _settings_values(self.settings, SIZE_KEYS)
        x, y = self._offset or _settings_values(self.settings, OFFSET_KEYS)
        transform[:3, 3] += transform[:3, :3] @ (x, y, -distance)
        plane = CapturePlane(transform, width, height)
        label = (round(width, 2), round(height, 2), round(distance, 2), round(gesture.progress, 2))
        if self.frame_surface.show(plane, (*label, resizing),
                                   lambda: render.render_spatial_frame(*label, resizing=resizing)):
            self._shown_frame = plane
            if self._frame_feedback_hand != side:
                self.input.pulse(side)
                self._frame_feedback_hand = side
        else:
            self._hide_frame()

    def _result_plane(self, sample, result=None):
        result = self.result if result is None else result
        width, height = result.plane.width, result.plane.height
        if result.wrist is not None:
            pose = sample.hand(result.wrist).pose
            if pose is not None:
                result.transform = pose @ result.wrist_local
            scale = min(1.0, 0.25 / max(width, height))
            width, height = width * scale, height * scale
        return CapturePlane(result.transform.copy(), width, height)

    def _ray_hit(self, plane, hand, *, front_only=False):
        return ray_hit(plane, hand, front_only=front_only,
                       pitch_deg=float(self.settings.get('ray_pitch_offset') or 0.0))

    def _result_entries(self):
        if self.result is not None:
            yield self.result, self.result_surface
        for result in self.pinned_results:
            yield result, self.pinned_surfaces[result.slot]

    @staticmethod
    def _shows_result(result):
        return not result.original or result.detached or result.wrist is not None or result.slot is not None

    def _result_hits(self, sample, excluded, *, visible_only=True):
        hits = {}
        if self._reader is not None and self.tooltip_surface.visible:
            plane = self._reader_plane(sample.head)
            for side in HANDS:
                press = self._result_presses.get(side)
                if side in excluded or (press and press.result is not self._reader.result):
                    continue
                hit = self._ray_hit(plane, sample.hand(side))
                if hit is not None:
                    hits[side] = ResultHit(self._reader.result, plane, *hit, kind="reader")
        for result, surface in self._result_entries():
            if not self._shows_result(result) or (visible_only and not surface.visible):
                continue
            plane = self._result_plane(sample, result)
            for side in HANDS:
                if side in excluded:
                    continue
                press = self._result_presses.get(side)
                if press is not None and press.result is not result:
                    continue
                hit = self._ray_hit(plane, sample.hand(side), front_only=result.wrist is not None)
                previous = hits.get(side)
                if hit is not None and (previous is None or hit[0] < previous.distance):
                    hits[side] = ResultHit(result, plane, *hit)
        return hits

    def _remove_result(self, result):
        self._geometry.pop(result, None)
        self._small.pop(result, None)
        if (self._reader and self._reader.result is result) or any(
                target and target[0] is result for target in
                (self._hover.stable, self._hover.candidate, self._hover.shown)):
            self._reset_reading()
        if result is self.result:
            self.result = None
            self.result_surface.hide()
        else:
            self.pinned_results.remove(result)
            self.pinned_surfaces[result.slot].hide()
            result.slot = None
        for side, press in tuple(self._result_presses.items()):
            if press.result is result:
                del self._result_presses[side]
        for side, (tapped, _) in tuple(self._last_taps.items()):
            if tapped is result:
                del self._last_taps[side]

    def _pin_result(self):
        result = self.result
        if result is None or not (result.detached or result.wrist is not None):
            return
        if len(self.pinned_results) == MAX_PINNED_RESULTS:
            self._remove_result(self.pinned_results[0])
        used = {pinned.slot for pinned in self.pinned_results}
        result.slot = next(slot for slot in range(MAX_PINNED_RESULTS) if slot not in used)
        self.pinned_results.append(result)
        self.result = None
        self.result_surface.hide()

    def _move_result(self, sample, near):
        drag = self._drag
        hand = sample.hand(drag.side)
        if hand.pose is None or not hand.grip or drag.side in near:
            self._drag = None
            if drag.result is self.result:
                self._pin_result()
            return
        result = drag.result
        transform = hand.pose @ drag.relative
        other = "right" if drag.side == "left" else "left"
        wrist = sample.hand(other).pose
        radius = WRIST_SNAP + (0.03 if result.wrist == other else 0)
        if wrist is not None and np.linalg.norm(wrist[:3, 3] - transform[:3, 3]) < radius:
            if result.wrist != other:
                snapped = transform.copy()
                snapped[:3, 3] = wrist[:3, 3] + wrist[:3, :3] @ (0, 0.075, 0)
                if sample.head is not None:
                    snapped[:3, :3] = sample.head[:3, :3]
                result.wrist_local = np.linalg.inv(wrist) @ snapped
            result.wrist = other
        else:
            result.transform = transform
            result.wrist = result.wrist_local = None

    def _update_result(self, sample, excluded, hits, now):
        if self._drag is not None:
            if self._reader:
                self._reader.armed.clear()
            self._move_result(sample, excluded)
            return
        reader = self._reader
        tap_limit = self.settings.get("spatial_trigger_tap")
        for side in HANDS:
            hand = sample.hand(side)
            hit = hits.get(side)
            press = self._result_presses.get(side)
            if press and press.consumed:
                if not hand.trigger or hand.pose is None:
                    self._result_presses.pop(side)
                continue
            # The hidden game-aligned original can be toggled back if no visible surface won the ray.
            if hit is None and side not in excluded and self.result is not None and not self._shows_result(self.result):
                plane = self._result_plane(sample)
                recovery = self._ray_hit(plane, hand)
                if recovery is not None:
                    hit = ResultHit(self.result, plane, *recovery)
            if hit is None or (hit.result is not self.result and hit.result not in self.pinned_results):
                self._result_presses.pop(side, None)
                continue
            result, plane = hit.result, hit.plane
            if hit.kind == "panel" and not self._result_presses and hand.grip and self._prev_grip[side] is False:
                self._reset_reading()
                result.detached = True
                self._drag = PanelDrag(side, np.linalg.inv(hand.pose) @ plane.transform, result)
                self._last_taps.pop(side, None)
                self._move_result(sample, excluded)
                return
            if hand.trigger is None:
                self._result_presses.pop(side, None)
                continue
            if hand.trigger and self._prev_trigger[side] is False:
                self._result_presses[side] = ResultPress(result, now)
            elif (press and press.result is result and now >= press.started + max(.65, tap_limit)
                  and (hit.kind == "reader" or self._shows_result(result))):
                press.consumed = True
                self._last_taps.pop(side, None)
                self.input.pulse(side, light=True)
                close = self._reader is not None and self._reader.result is result
                self._reset_reading()
                if not close:
                    self._reader = ReaderState(result)
                if not hand.trigger:
                    self._result_presses.pop(side)
            elif not hand.trigger and self._prev_trigger[side] is True:
                press = self._result_presses.pop(side, None)
                if press is None or press.result is not result or now >= press.started + tap_limit:
                    continue
                tap = self._last_taps.get(side)
                if tap is not None and tap[0] is result and now <= tap[1] + DOUBLE_TAP:
                    self._remove_result(result)
                    continue
                self._last_taps[side] = (result, now)
                result.original = not result.original
        if reader is not None and reader is self._reader:
            self._reader_stick(reader, sample, hits, now)

    @staticmethod
    def _reader_plane(head):
        transform = head.copy()
        transform[:3, 3] += head[:3, :3] @ (0, -.08, -.80)
        return CapturePlane(transform, .56, .35)

    def _reader_stick(self, reader, sample, hits, now):
        for side in HANDS:
            hit = hits.get(side)
            if hit is None or hit.result is not reader.result:
                reader.armed.discard(side)
                continue
            x, y = sample.hand(side).stick
            main = max(abs(x), abs(y))
            if main <= .25:
                reader.armed.add(side)
            elif side in reader.armed and main >= .65 and abs(abs(x) - abs(y)) >= .15 - 1e-9:
                reader.armed.discard(side)
                if now < reader.cooldown_until:
                    continue
                reader.cooldown_until = now + .30
                if abs(y) > abs(x):
                    reader.page = min(len(reader.pages) - 1, max(0, reader.page + (1 if y < 0 else -1)))
                elif reader.original != (x > 0):
                    reader.original = x > 0
                    reader.paginate(self.language)

    def _reset_reading(self):
        self._reader = None
        self._hover = HoverState()
        self._hover_block = None
        self.tooltip_surface.hide()
        self._set_tooltip_alpha(1.)
        self._tooltip_key = self._tooltip_image = None
        self._geometry.clear()
        self._small.clear()

    def _set_tooltip_alpha(self, alpha):
        if self._tooltip_alpha != alpha and self.tooltip_surface.handle is not None:
            self.tooltip_surface.set_alpha(alpha)
            self._tooltip_alpha = alpha

    def _reading_view(self, result, plane, head, font):
        size = render.spatial_texture_size(result.plane.width, result.plane.height)
        key = (id(result.blocks), result.original, size, font)
        cached = self._geometry.get(result)
        if cached is None or cached[0] != key:
            cards = render.spatial_card_geometry(result.blocks, result.original, size, font)
            self._geometry[result] = key, cards
        else:
            cards = cached[1]
        previous = self._small.get(result)
        if (previous is not None and previous.cards is cards and previous.plane.width == plane.width
                and previous.plane.height == plane.height and np.array_equal(previous.plane.transform, plane.transform)
                and np.array_equal(previous.eye, head[:3, 3])):
            return previous
        small = previous.small if previous is not None and len(previous.small) == len(cards.quads) else False
        view = spatial_reading.ReadingView.measure(cards, plane, head, small, previous.layout if previous else None)
        self._small[result] = view
        return view

    def _hover_index(self, view, uv, result):
        stable = self._hover.stable
        return view.hit(uv, stable[1] if stable and stable[0] is result else None)

    def _track_hover(self, target, views, now):
        state = self._hover
        if any(t and t[0] not in views for t in (state.stable, state.shown)):
            self._hover = state = HoverState()
        if target != state.candidate:
            state.candidate, state.since, state.enter_since = target, now, None
        enter = False
        if target is not None:
            result, i = target
            view = views[result]
            d = view.distance[i]
            enter = d >= .65 and (view.small[i] or view.glyph_angle[i] < .45 or d >= 1.20)
            if enter and state.enter_since is None:
                state.enter_since = now
            elif not enter:
                state.enter_since = None
            if state.stable is None or now >= state.since + .10:
                state.stable = target
        elif now >= state.since + .14:
            state.stable = None

        if enter and target == state.stable:
            delay = .10 if state.shown is not None and target != state.shown else .16
            if now >= state.enter_since + delay:
                state.shown = target
        if state.shown is None or state.shown[0] not in views:
            return 0.
        result, i = state.shown
        view = views[result]
        d = view.distance[i]
        near = d <= .55 or (d <= 1. and view.glyph_angle[i] >= .60 and not view.small[i])
        if near or (target is None and now >= state.since + .14) or (
                state.stable == target and target is not None and state.shown != target):
            if state.fade_since is None:
                state.fade_since = now if near or target is not None else state.since + .14
            alpha = max(0., 1. - (now - state.fade_since) / .10)
            if now >= state.fade_since + .10:
                state.shown = state.transform = state.fade_since = None
                return 0.
            return alpha
        state.fade_since = None
        return 1.

    def _display_result(self, sample, excluded, hits, moved, now, dt):
        if self.hiding_for_capture:
            return
        entries = tuple(self._result_entries())
        visible = {result for result, _ in entries if self._shows_result(result)}
        if moved or any(hit.kind == "panel" and hit.result not in visible for hit in hits.values()) or any(
                surface.visible != (result in visible) for result, surface in entries):
            hits = self._result_hits(sample, excluded, visible_only=False)
        pointers = sorted(hits.values(), key=lambda hit: hit.distance)
        opacity, font = _settings_values(self.settings, ("spatial_alpha", "spatial_font_scale"))
        views = {r: self._reading_view(r, self._result_plane(sample, r), sample.head, font) for r in visible}
        target = None
        if self._reader is None and self._drag is None:
            candidates = []
            for hit in pointers:
                if hit.kind == "panel" and hit.result in views:
                    match = self._hover_index(views[hit.result], hit.uv, hit.result)
                    if match is not None:
                        candidates.append((match[0], hit.distance, match[1:], hit.result, match[-1]))
            if candidates:
                target = min(candidates, key=lambda item: item[:3])[-2:]
        alpha = self._track_hover(target, views, now)
        stable = self._hover.stable
        self._hover_block = stable[1] if stable and stable[0] is self.result else None
        displayed = set()
        for result, surface in entries:
            view = views.get(result)
            if view is None:
                surface.hide()
                continue
            hover = stable[1] if stable and stable[0] is result else None
            if self._show_result(result, surface, view.plane, opacity, font, hover, view.badges):
                displayed.add(result)

        reader = self._reader
        if reader:
            if reader.language != self.language or not reader.pages:
                reader.paginate(self.language)
            key = ('reader', reader.result.capture_id, reader.page, reader.original, self.language)
            self.tooltip_surface.show(self._reader_plane(sample.head), key,
                                      lambda: render.render_spatial_reader_page(reader.pages, reader.page, self.language))
        elif alpha > 0 and self._hover.shown[0] in displayed:
            result, index = self._hover.shown
            self._show_tooltip(result, views[result].plane, index, sample.head, now, dt)
            self._set_tooltip_alpha(alpha)
        else:
            self.tooltip_surface.hide()
            self._set_tooltip_alpha(1.)

        pointer = next((hit for hit in pointers if (hit.kind == "panel" and hit.result in displayed)
                        or (hit.kind == "reader" and reader and reader.result is hit.result)), None)
        if pointer is None:
            self.cursor_surface.hide()
        else:
            transform = pointer.plane.transform.copy()
            transform[:3, 3] = pointer.plane.local_to_world(pointer.uv) + transform[:3, 2] * 0.003
            self.cursor_surface.show(CapturePlane(transform, 0.014, 0.014), True, render.render_cursor_dot)

    def _show_tooltip(self, result, plane, index, head, now, dt):
        quad, source, translation = result.blocks[index]
        key = ('hover', result.capture_id, index, self.language)
        changed = key != self._tooltip_key
        if changed:
            self._tooltip_image = render.render_spatial_bilingual_tooltip(source, translation, self.language)
            self._tooltip_key = key
        image = self._tooltip_image
        width, height = .40, .40 * image.height / image.width
        # Compare the block and the card in head-local perspective at the card depth.
        local = (plane.local_to_world(quad) - head[:3, 3]) @ head[:3, :3]
        xy = local[:, :2] * (.80 / np.maximum(-local[:, 2:], 1e-6))
        margin = .80 * math.tan(math.radians(1))
        lo, hi = xy.min(axis=0) - margin, xy.max(axis=0) + margin

        def overlap(x):
            dx = max(0., min(hi[0], x + width / 2) - max(lo[0], x - width / 2))
            dy = max(0., min(hi[1], -.15 + height / 2) - max(lo[1], -.15 - height / 2))
            return dx * dy
        state = self._hover
        preferred = min((-.22, .22), key=lambda x: (overlap(x), x * xy[:, 0].mean())) if overlap(0.) else 0.
        if changed or state.transform is None:
            state.offset, state.conflict_since = preferred, None
        elif preferred != state.offset:
            if state.conflict_since is None:
                state.conflict_since = now
            elif now >= state.conflict_since + .15:
                state.offset, state.conflict_since = preferred, None
        else:
            state.conflict_since = None
        target = head.copy()
        target[:3, 3] += head[:3, :3] @ (state.offset, -.15, -.80)
        if state.transform is None:
            state.transform = target
        else:
            weight = -math.expm1(-dt / .08)
            transform = state.transform
            angle, axis = _rotation_delta(transform[:3, :3], target[:3, :3])
            if axis is not None:
                transform[:3, :3] = transform[:3, :3] @ _slerp_delta(axis, angle, weight)
            transform[:3, 3] += weight * (target[:3, 3] - transform[:3, 3])
        self.tooltip_surface.show(CapturePlane(state.transform, width, height), key, lambda: image)

    @staticmethod
    def _show_result(result, surface, plane, opacity, font, hover, badges):
        key = (result.capture_id, result.original, opacity, font, hover, badges)

        def image():
            index = 1 if result.original else 2
            return render.render_spatial_result(
                result.plane.width, result.plane.height,
                [(block[0], block[index]) for block in result.blocks], opacity, font,
                hover_index=hover, badges=badges,
            )

        shown = surface.show(plane, key, image)
        if shown and result.timing is not None:
            displayed_at = time.monotonic()
            timing, result.timing = result.timing, None
            log.info("Spatial result displayed capture_id=%s display_ms=%s total_ms=%s ocr_mode=%s placed_blocks=%s",
                     result.capture_id, round((displayed_at - timing.translated_at) * 1000),
                     round((displayed_at - timing.triggered_at) * 1000), timing.ocr_mode, len(result.blocks))
        return shown

    def _display_status(self, sample, now, gesture=None):
        progress = None
        if not self.enabled and gesture is not None and gesture.hold_hand is not None:
            key, progress = "enabling", round(gesture.progress, 2)
        elif self.pending is not None:
            key = {"hide": "", "ocr": "reading", "translate": "translating", "place": "translating"}[self.pending.phase]
        else:
            key = self._status if now < self._status_until else ""
        if not key or sample.head is None:
            self.status_surface.hide()
            return
        message = translator(self.language)("spatial." + key)
        transform = sample.head.copy()
        transform[:3, 3] += transform[:3, :3] @ (0.0, 0.22, -0.75)
        self.status_surface.show(CapturePlane(transform, 0.32, 0.045), (message, progress),
                                 lambda: render.render_spatial_status(message, progress))

    def close(self):
        self._cancel_capture()
        self._clear_interaction()
        self.executor.shutdown(wait=False, cancel_futures=True)
        try:
            for surface in self.surfaces:
                try:
                    surface.close()
                except openvr.OpenVRError:
                    log.warning("Could not destroy %s", surface.key, exc_info=True)
        finally:
            self.capture.close()
