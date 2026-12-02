"""On-demand OCR and translation for VR spatial captures."""

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
import inspect
from io import BytesIO
import json
import logging
import math
import re
import threading
import time
from urllib.parse import urlsplit, urlunsplit
from urllib.request import proxy_bypass_environment

import config
import proxy_detector
from text_processor import canonicalize_output_language, normalize_lang_code

TRANSLATE_CONCURRENCY = 4
REQUEST_TIMEOUT = 85.0
MAX_IMAGE_BODY_BYTES = 3 * 1024 * 1024
MAX_JPEG_BYTES = 2 * 1024 * 1024
OCR_PROBE_TEXT = "GANLAN 2468"
_NATIVE_PATH = "/api/v1/services/aigc/multimodal-generation/generation"
_OCR_PROMPT = (
    'Transcribe visible text in reading order. Return strict JSON only: '
    '{"blocks": [{"text": "...", "bbox_2d": [x1, y1, x2, y2]}]}. '
    'Use coordinates normalized to 0..1000 relative to image width and height. '
    'Use null for any unknown box and an empty blocks array when there is no text.'
)
_worker_context = threading.local()


def _is_public_network_log(_record):
    return not getattr(_worker_context, "private", False)


def _run_private(function, args):
    _worker_context.private = True
    try:
        return function(*args)
    finally:
        _worker_context.private = False


class SpatialError(Exception):
    def __init__(self, code, status, upstream_status=None):
        super().__init__(code)
        self.code, self.status, self.upstream_status = code, status, upstream_status


def spatial_ocr_provider(value=None):
    return "local" if (config.SPATIAL_OCR_PROVIDER if value is None else value) == "local" else "cloud"


def spatial_target_language() -> str:
    return (
        canonicalize_output_language(getattr(config, "SPATIAL_TARGET_LANGUAGE", None))
        or canonicalize_output_language(getattr(config, "SCREEN_TARGET_LANGUAGE", None))
        or "zh-CN"
    )


def spatial_context_prefix(target_lang: str) -> str:
    return (
        "You are translating text from the local user's VR view (signs, menus, chat bubbles, UI). "
        f"Translate into {target_lang} only. Do not use any other output language. "
        "Output ONLY the translation text with no quotes, labels, or explanations."
    )


@dataclass(frozen=True)
class OcrSettings:
    base_url: str
    model: str
    key: str = field(repr=False)
    timeout: float
    native_url: str = ""


def resolve_ocr_settings(*, base_url=None, model=None, key=None, dashscope_key=None, mode=None):
    """Resolve the request endpoint without rewriting a user's stored model."""
    mode = config.API_MODE if mode is None else mode
    base = (config.SCREEN_OCR_BASE_URL if base_url is None else base_url).strip().rstrip("/")
    model = (config.SCREEN_OCR_MODEL if model is None else model).strip()
    key = (config.SCREEN_OCR_API_KEY if key is None else key).strip()
    dashscope_key = config.DASHSCOPE_API_KEY if dashscope_key is None else dashscope_key
    try:
        url = urlsplit(base)
        if (url.scheme not in ("http", "https") or not url.hostname
                or url.username is not None or url.query or url.fragment or url.port == 0):
            base = ""
    except ValueError:
        base = ""
    native_url = ""
    hostname = urlsplit(base).hostname if base else None
    if hostname in ("dashscope.aliyuncs.com", "dashscope-intl.aliyuncs.com"):
        if model.lower() == "qwen-vl-ocr-latest" or (
            hostname == "dashscope-intl.aliyuncs.com" and model.lower() == "qwen3.5-ocr"
        ):
            model = "qwen-vl-ocr"
        if model.lower() == "qwen3.5-ocr" or model.lower().startswith("qwen-vl-ocr"):
            native_url = urlunsplit((url.scheme, url.netloc, _NATIVE_PATH, "", ""))
        if url.path.rstrip("/") in ("", "/api/v1", _NATIVE_PATH):
            base = urlunsplit((url.scheme, url.netloc, "/compatible-mode/v1", "", ""))
        if mode == "bailian" and not key:
            key = (dashscope_key or "").strip()
    return OcrSettings(base, model, key, config.SCREEN_OCR_TIMEOUT, native_url)


def ocr_probe_image():
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (320, 80), "white")
    ImageDraw.Draw(image).text((14, 16), OCR_PROBE_TEXT, fill="black", font=ImageFont.load_default(size=36))
    buf = BytesIO()
    image.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii"), image.width, image.height


@dataclass(frozen=True)
class OcrItem:
    text: str
    quad: tuple | None = None


def _numbers(value, count):
    if not isinstance(value, (list, tuple)) or len(value) != count:
        return None
    try:
        if all(type(n) in (int, float) and math.isfinite(n) for n in value):
            return tuple(float(n) for n in value)
    except (OverflowError, ValueError):
        pass
    return None


def _quad(item, width, height, *, native):
    for name in ("location", "quad", "rotate_rect", "bbox", "bbox_2d"):
        value = item.get(name)
        if name == "rotate_rect":
            rect = _numbers(value, 5)
            if rect is None or min(rect[2:4]) <= 0:
                continue
            cx, cy, w, h, angle = rect
            if native and angle < 0:
                # DashScope also returns the perpendicular side first in its negative-angle form.
                w, h = h, w
            rad = math.radians(angle - 90 if native else angle)
            c, s = math.cos(rad), math.sin(rad)
            points = [(cx + x*c - y*s, cy + x*s + y*c)
                      for x, y in ((-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2))]
        elif name in ("bbox", "bbox_2d"):
            rect = _numbers(value, 4)
            if rect is None or rect[0] >= rect[2] or rect[1] >= rect[3]:
                continue
            x1, y1, x2, y2 = rect
            points = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        else:
            flat = _numbers(value, 8)
            if flat is not None:
                points = list(zip(flat[::2], flat[1::2]))
            elif isinstance(value, (list, tuple)) and len(value) == 4:
                points = [_numbers(p, 2) for p in value]
                if None in points:
                    continue
            else:
                continue
        coords = [n for p in points for n in p]
        if not all(math.isfinite(n) for n in coords):
            continue
        space = item.get("coordinate_space", item.get("unit"))
        maximum = max(coords)
        exceeds_image = any(x > width or y > height for x, y in points)
        if space in ("normalized", "relative", "0..1000") or (not native and space not in ("pixel", "pixels")
                and min(coords) >= 0 and maximum <= 1000
                and (maximum <= 1 or name == "bbox_2d" or exceeds_image)):
            divisor = 1 if maximum <= 1 and space != "0..1000" else 1000
            points = [(x * (width / divisor), y * (height / divisor)) for x, y in points]
        points = [(max(0, min(width, x)), max(0, min(height, y))) for x, y in points]
        if len(set(points)) != 4:
            continue
        cx, cy = (sum(axis) / 4 for axis in zip(*points))
        points.sort(key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
        turns = []
        for i, (x, y) in enumerate(points):
            nx, ny = points[(i + 1) % 4]
            px, py = points[(i - 1) % 4]
            turns.append((nx - x) * (py - y) - (ny - y) * (px - x))
        if min(turns) <= 1e-6:
            continue
        first = min(range(4), key=lambda i: (points[i][0] + points[i][1], points[i][1]))
        return tuple(points[first:] + points[:first])
    return None


def _items(content, width, height, *, native=False, space=None):
    """Return None for an unknown structure and a list for a recognized OCR response."""
    if isinstance(content, str):
        text = content.strip()
        fenced = text.startswith("```")
        if fenced:
            text = re.sub(r"^```[^\n]*\n|\n?```$", "", text).strip()
        try:
            parsed = json.loads(text) if text.startswith(("{", "[")) else None
        except (ValueError, RecursionError):
            if fenced or text.startswith(('{"', '[{')):
                return None
            parsed = None
        if parsed is not None:
            return _items(parsed, width, height, native=native, space=space)
        return [OcrItem(line) for line in map(str.strip, text.splitlines()[:512])
                if line and line.casefold() != "afk"]
    if isinstance(content, dict):
        space = content.get("coordinate_space", content.get("unit", space))
        for name in ("words_info", "ocr_result", "blocks", "items", "content"):
            if name in content:
                result = _items(content[name], width, height, native=native or name == "ocr_result", space=space)
                if result is not None:
                    return result
        if isinstance(content.get("text"), str):
            text = content["text"].strip()
            if native and not any(k in content for k in ("location", "rotate_rect", "quad", "bbox", "bbox_2d")):
                return _items(text, width, height, native=native, space=space)
            quad = _quad({"coordinate_space": space, **content}, width, height, native=native)
            return [OcrItem(text, quad)] if text and text.casefold() != "afk" else []
        return None
    if isinstance(content, list):
        items = []
        recognized = not content
        structured = [part for part in content[:512] if isinstance(part, dict) and "ocr_result" in part]
        if structured:
            for part in structured:
                result = _items(part["ocr_result"], width, height, native=True, space=space)
                if result is not None:
                    recognized = True
                    items.extend(result)
            if items:
                return items[:512]
            recognized = True
        for part in content[:512]:
            if structured and isinstance(part, dict):
                part = {k: v for k, v in part.items() if k != "ocr_result"}
            result = _items(part, width, height, native=native, space=space)
            if result is not None:
                recognized = True
                items.extend(result)
        return items[:512] if recognized else None
    return None


def parse_ocr_response(data, width, height, *, native=False):
    if isinstance(data, dict):
        try:
            output = data.get("output", data)
            if "choices" in output:
                data = output["choices"][0]["message"]["content"]
            elif output is not data:
                data = output
        except (KeyError, IndexError, TypeError):
            return None
    return _items(data, width, height, native=native)


def _proxy_for(url, proxies):
    host = urlsplit(url).hostname or ""
    if host and proxy_bypass_environment(host, proxies):
        return ""
    scheme = urlsplit(url).scheme or "https"
    return proxies.get(scheme) or proxies.get("all") or ""


class CloudOcrClient:
    def __init__(self, settings, proxy):
        if not (settings.base_url and settings.model and settings.key):
            raise SpatialError("ocr_not_configured", 409)
        import httpx

        self.settings = settings
        self.client = httpx.Client(
            headers={"Authorization": f"Bearer {settings.key}"},
            proxy=proxy or None, trust_env=False,
        )

    def close(self):
        self.client.close()

    def recognize(self, image_b64, width, height, deadline):
        data_url = "data:image/jpeg;base64," + image_b64
        settings = self.settings
        expires = min(deadline, time.monotonic() + settings.timeout)

        def post(url, body, native):
            remaining = expires - time.monotonic()
            if remaining <= 0:
                raise SpatialError("ocr_upstream_failed", 502)
            try:
                response = self.client.post(url, json=body, timeout=remaining)
                if response.is_success:
                    try:
                        data = response.json()
                    except ValueError:
                        data = response.text if response.headers.get("content-type", "").startswith("text/plain") else None
                    return response.status_code, parse_ocr_response(data, width, height, native=native)
                return response.status_code, None
            except Exception:
                raise SpatialError("ocr_upstream_failed", 502) from None

        if settings.native_url:
            status, items = post(settings.native_url, {
                "model": settings.model,
                "input": {"messages": [{"role": "user", "content": [{"image": data_url}]}]},
                "parameters": {"ocr_options": {"task": "advanced_recognition"}},
            }, True)
            if items is not None:
                return status, items
            if status not in (200, 400, 404, 422):
                raise SpatialError("ocr_upstream_failed", 502, status)
        status, items = post(settings.base_url + "/chat/completions", {
            "model": settings.model,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": _OCR_PROMPT},
            ]}],
        }, False)
        if items is None:
            raise SpatialError("ocr_upstream_failed", 502, status)
        return status, items


def _detect_lang(detector, text: str) -> str:
    try:
        info = detector.detect(text) or {}
        raw = info.get("language") if isinstance(info, dict) else None
        lang = normalize_lang_code(raw or "und")
        return "und" if lang in ("auto", "") else lang
    except Exception:
        return "und"


def _build_detector(kind):
    if kind == "fasttext":
        from language_detectors.fasttext_detector import FasttextDetector
        return FasttextDetector()
    if kind == "enzh":
        from language_detectors.enzh_detector import EnZhDetector
        return EnZhDetector()
    from language_detectors.cjke_detector import CJKEDetector
    return CJKEDetector()


@dataclass(frozen=True)
class _RuntimeSettings:
    signature: tuple
    translator_config: object = field(repr=False)
    detector_type: str
    ocr: OcrSettings


def _runtime_settings():
    from streaming_translation import config_from_module
    from streaming_translation.pipeline import _primary_config_signature, _secret_fingerprint

    cfg = config_from_module(config)
    cfg = replace(
        cfg, target_language=spatial_target_language(), translation_context_aware=False,
        llm_parallel_fastest_mode="off", dashscope_api_key=cfg.dashscope_api_key or "",
        llm_api_key=cfg.llm_api_key or cfg.openai_api_key or "", openai_api_key="",
    )
    ocr = resolve_ocr_settings()
    provider = spatial_ocr_provider()
    detector_type = config.LANGUAGE_DETECTOR_TYPE
    signature = (
        _primary_config_signature(cfg), cfg.terminology_enabled, detector_type, provider,
        ocr.base_url, ocr.model, _secret_fingerprint(ocr.key), ocr.timeout, ocr.native_url,
    )
    return _RuntimeSettings(signature, cfg, detector_type, ocr)


@dataclass(eq=False)
class _Clients:
    config_signature: tuple
    proxies: dict = field(repr=False)
    translator: object = None
    ocr: object = None
    detector: object = None
    translator_setup: asyncio.Task | None = None
    ocr_setup: asyncio.Task | None = None
    leases: int = 0
    retired: bool = False
    close_scheduled: bool = False


class SpatialTranslationRuntime:
    """Own client generations and bound all blocking work across captures."""

    def __init__(self, config_lock):
        self._config_lock = config_lock
        self._loop = self._thread = None
        self._closing = False
        self._clients = None
        self._requests = set()
        self._tasks = set()
        self._work = set()

    def _start(self):
        # SDK debug messages may contain the request body or the full upstream URL.
        for name in ("openai._base_client", "httpx", "httpcore.connection", "httpcore.http11", "httpcore.http2"):
            logging.getLogger(name).addFilter(_is_public_network_log)
        self._loop = asyncio.new_event_loop()
        self._executor = ThreadPoolExecutor(max_workers=TRANSLATE_CONCURRENCY, thread_name_prefix="spatial-worker")
        self._slots = asyncio.Semaphore(TRANSLATE_CONCURRENCY)
        self._thread = threading.Thread(target=self._run, name="spatial-runtime", daemon=True)
        self._thread.start()

    def _run(self):
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_forever()
        finally:
            self._executor.shutdown(wait=True)
            self._loop.close()

    def invalidate(self):
        with self._config_lock:
            if self._loop is not None and not self._closing:
                signature = _runtime_settings().signature
                self._schedule(self._invalidate(signature))

    async def _invalidate(self, signature):
        if self._clients is not None and self._clients.config_signature != signature:
            self._retire_current()

    def _schedule(self, coroutine):
        if self._loop is None:
            self._start()
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop)

    def submit(self, *, blocks=None, image=None, deadline):
        with self._config_lock:
            if self._closing:
                raise SpatialError("translator_not_ready", 409)
            settings = _runtime_settings()
            proxies = proxy_detector.refresh_system_proxy_env() or {}
            return self._schedule(self._request(settings, proxies, blocks, image, deadline))

    def submit_probe(self, overrides, deadline):
        with self._config_lock:
            if self._closing:
                raise SpatialError("ocr_not_configured", 409)
            settings = resolve_ocr_settings(**overrides)
            proxies = proxy_detector.refresh_system_proxy_env() or {}
            return self._schedule(self._probe(settings, proxies, deadline))

    async def _probe(self, settings, proxies, deadline):
        task = asyncio.current_task()
        self._requests.add(task)
        try:
            def probe():
                client = CloudOcrClient(settings, _proxy_for(settings.native_url or settings.base_url, proxies))
                try:
                    return client.recognize(*ocr_probe_image(), deadline)
                finally:
                    client.close()

            try:
                return await asyncio.wait_for(self._blocking(None, probe), settings.timeout)
            except TimeoutError:
                raise SpatialError("ocr_upstream_failed", 502) from None
        finally:
            self._requests.discard(task)

    def _keep_task(self, coroutine):
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)

        def done(work):
            self._tasks.discard(work)
            if not work.cancelled():
                work.exception()

        task.add_done_callback(done)
        return task

    def _retire_current(self):
        clients, self._clients = self._clients, None
        if clients is not None:
            clients.retired = True
            self._close_when_idle(clients)

    def _close_when_idle(self, clients):
        if clients is not None and clients.retired and not clients.leases and not clients.close_scheduled:
            clients.close_scheduled = True
            self._keep_task(self._close_clients(clients))

    async def _close_clients(self, clients):
        for client in (clients.translator, clients.ocr):
            if client is not None:
                try:
                    result = await self._blocking(None, client.close)
                    if inspect.isawaitable(result):
                        await result
                except Exception:
                    pass

    async def _blocking(self, clients, function, *args):
        await self._slots.acquire()
        try:
            work = self._loop.run_in_executor(self._executor, _run_private, function, args)
        except BaseException:
            self._slots.release()
            raise
        self._work.add(work)
        if clients is not None:
            clients.leases += 1

        def done(future):
            self._work.discard(future)
            self._slots.release()
            if not future.cancelled():
                future.exception()
            if clients is not None:
                clients.leases -= 1
                self._close_when_idle(clients)

        work.add_done_callback(done)
        return await asyncio.shield(work)

    async def _setup(self, clients, settings, *, ocr):
        try:
            if ocr:
                url = settings.ocr.native_url or settings.ocr.base_url
                clients.ocr = await self._blocking(clients, CloudOcrClient, settings.ocr, _proxy_for(url, clients.proxies))
            else:
                from streaming_translation.pipeline import build_spatial_translator

                cfg = settings.translator_config
                url = {
                    "qwen_mt": "https://dashscope-intl.aliyuncs.com" if cfg.use_international_endpoint
                    else "https://dashscope.aliyuncs.com",
                    "google_web": "https://translate.googleapis.com",
                    "google_dictionary": "https://dictionaryextension-pa.googleapis.com",
                }.get(cfg.translation_api_type, cfg.llm_base_url)
                cfg = replace(cfg, proxy_url=_proxy_for(url, clients.proxies))
                clients.detector = await self._blocking(clients, _build_detector, settings.detector_type)
                clients.translator = await self._blocking(clients, build_spatial_translator, cfg)
        finally:
            clients.leases -= 1
            self._close_when_idle(clients)

    async def _ensure(self, clients, settings, *, ocr=False):
        attr = "ocr_setup" if ocr else "translator_setup"
        task = getattr(clients, attr)
        if task is None:
            clients.leases += 1
            task = self._keep_task(self._setup(clients, settings, ocr=ocr))
            setattr(clients, attr, task)
        try:
            await asyncio.shield(task)
        except Exception as exc:
            if getattr(clients, attr) is task:
                setattr(clients, attr, None)
            if isinstance(exc, SpatialError):
                raise
            code = "ocr_upstream_failed" if ocr else "translator_not_ready"
            raise SpatialError(code, 502 if ocr else 409) from None

    def _translate_one(self, clients, text, target):
        from streaming_translation import translate_with_backend

        lang = _detect_lang(clients.detector, text)
        if lang != "und" and normalize_lang_code(lang) == normalize_lang_code(target):
            return text
        try:
            result = translate_with_backend(
                clients.translator, text, target,
                detected_source_language=None if lang == "und" else lang,
                source_language="auto", context_prefix=spatial_context_prefix(target),
                record_history=False, include_history=False,
            )
            result = (result or "").strip()
            if result and not result.startswith("[ERROR]"):
                return result
        except Exception:
            pass
        raise SpatialError("translation_failed", 502)

    async def _request(self, settings, proxies, blocks, image, deadline):
        task = asyncio.current_task()
        self._requests.add(task)
        if (self._clients is None or self._clients.config_signature != settings.signature
                or self._clients.proxies != proxies):
            self._retire_current()
            self._clients = _Clients(settings.signature, proxies)
        clients = self._clients
        clients.leases += 1
        target = settings.translator_config.target_language
        try:
            async with asyncio.timeout(max(0, deadline - time.monotonic())):
                indexed = None
                if image is not None:
                    await self._ensure(clients, settings, ocr=True)
                    try:
                        _, recognized = await asyncio.wait_for(
                            self._blocking(clients, clients.ocr.recognize, *image, deadline), settings.ocr.timeout,
                        )
                    except TimeoutError:
                        raise SpatialError("ocr_upstream_failed", 502) from None
                    blocks, indexed = await self._blocking(clients, _ocr_batch, recognized, *image[1:])
                translations = []
                if blocks:
                    await self._ensure(clients, settings)
                    # Let every submitted item release its worker even if a sibling fails.
                    translations = await asyncio.gather(*(
                        self._blocking(clients, self._translate_one, clients, text, target) for text in blocks
                    ), return_exceptions=True)
                    for result in translations:
                        if isinstance(result, BaseException):
                            raise result
                if indexed is None:
                    return target, {"translations": translations}
                return target, {"items": [
                    {"quad": item.quad, "text": item.text, "translation": translations[index]}
                    for item, index in indexed
                ]}
        except TimeoutError:
            raise SpatialError("deadline_exceeded", 504) from None
        finally:
            clients.leases -= 1
            self._close_when_idle(clients)
            self._requests.discard(task)

    async def _shutdown(self):
        for task in tuple(self._requests):
            task.cancel()
        await asyncio.gather(*self._requests, return_exceptions=True)
        self._retire_current()
        while self._tasks or self._work:
            await asyncio.gather(*self._tasks, *self._work, return_exceptions=True)

    def close(self):
        with self._config_lock:
            if not self._closing:
                self._closing = True
                if self._loop is not None:
                    self._shutdown_future = asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop)
            thread = self._thread
        if thread is not None:
            self._shutdown_future.result()
            with self._config_lock:
                if thread.is_alive() and not self._loop.is_closed():
                    self._loop.call_soon_threadsafe(self._loop.stop)
            thread.join()


def _ocr_batch(items, width, height):
    from vr_overlay.local_ocr import OcrBox, merge_boxes, translation_batch

    boxes = {i: OcrBox(item.quad, item.text, 1.0) for i, item in enumerate(items) if item.quad is not None}
    merged = {
        id(member): block
        for block in merge_boxes(list(boxes.values()), join_paragraphs=False)
        for member in block.members
    }
    # Keep unpositioned text in the order supplied by the provider.
    ordered = []
    seen = set()
    for i, item in enumerate(items):
        if item.quad is None:
            ordered.append(item)
        else:
            block = merged[id(boxes[i])]
            if id(block) not in seen:
                seen.add(id(block))
                ordered.append(OcrItem(block.text, _quad({"quad": block.quad}, width, height, native=True)))
    return translation_batch(ordered)
