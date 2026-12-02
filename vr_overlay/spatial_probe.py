"""Run the spatial overlays independently against SteamVR."""

import argparse
from contextlib import ExitStack, contextmanager
import json
import logging
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

log = logging.getLogger(__name__)


@contextmanager
def _probe_application(openvr):
    key = f"ganlan.vroverlay.spatial.probe.{os.getpid()}"
    with TemporaryDirectory(prefix="ganlan-vr-spatial-") as temporary:
        path = Path(temporary) / "probe.vrmanifest"
        path.write_text(json.dumps({"source": "builtin", "applications": [{
            "app_key": key,
            "launch_type": "binary",
            "binary_path_windows": sys.executable,
            "arguments": "-B -m vr_overlay.spatial_probe",
            "strings": {"en_us": {"name": "Ganlan Spatial Probe"}},
        }]}), encoding="utf-8")
        apps = openvr.VRApplications()
        apps.addApplicationManifest(str(path), True)
        try:
            apps.identifyApplication(os.getpid(), key)
            yield key
        finally:
            try:
                apps.removeApplicationManifest(str(path))
            except openvr.OpenVRError:
                log.debug("Probe manifest already unavailable", exc_info=True)


def _mock(capture_id, blocks, callback):
    if isinstance(blocks, dict):
        callback(True, {"capture_id": capture_id, "target_lang": "zh-CN", "items": [
            {"quad": None, "text": "Ganlan OCR probe", "translation": "甘岚 OCR 探针"},
        ]})
        return
    examples = {"hello world": "你好世界", "open the door": "打开门", "exit": "出口"}
    translations = [examples.get(text.casefold(), f"模拟译文 · {text}") for text in blocks]
    callback(True, {"capture_id": capture_id, "target_lang": "zh-CN", "translations": translations})


def _run(args):
    import openvr

    from .link import SpatialTranslationLink, request_json
    from .settings import Settings
    from .spatial_capture import SpatialCapture
    from .spatial_input import SteamVRInput
    from .spatial_overlay import SpatialOverlayController

    with ExitStack() as cleanup:
        openvr.init(openvr.VRApplication_Overlay)
        cleanup.callback(openvr.shutdown)
        key = cleanup.enter_context(_probe_application(openvr))
        system, overlay = openvr.VRSystem(), openvr.VROverlay()
        inputs = SteamVRInput(system, openvr.VRInput())
        eye = openvr.Eye_Left if args.eye == "left" else openvr.Eye_Right
        capture = SpatialCapture(system, openvr.VRCompositor(), eye)
        settings = Settings(path=None)
        settings.set("spatial_enabled", True)
        translate = _mock
        if args.backend == "http":
            def request(path, body, timeout):
                return request_json(args.server, path, body, timeout)

            link = SpatialTranslationLink(request)
            link.start()
            cleanup.callback(link.stop)
            translate = link.spatial_translate
        provider = args.ocr_provider or ("cloud" if args.backend == "http" else "local")
        controller = SpatialOverlayController(settings, inputs, capture, overlay, translate,
                                              key_prefix=key, ocr_provider=provider)
        cleanup.callback(controller.close)
        print("空间截图已开启。单手移到耳旁呼出取景框，短扣 Trigger 抓帧，长按 2 秒切换。Ctrl+C 退出。")
        event = openvr.VREvent_t()
        while True:
            started = time.monotonic()
            while system.pollNextEvent(event):
                if event.eventType == openvr.VREvent_Quit:
                    system.acknowledgeQuit_Exiting()
                    return
            controller.tick(dashboard=bool(overlay.isDashboardVisible()))
            time.sleep(max(0, 1 / 30 - (time.monotonic() - started)))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ganlan spatial screenshot translation probe (SteamVR)")
    parser.add_argument("--backend", choices=("mock", "http"), default="mock",
                        help="mock output (default) or translate through the Ganlan main process")
    parser.add_argument("--server", default="http://127.0.0.1:5001",
                        help="main process URL for --backend http")
    parser.add_argument("--eye", choices=("left", "right"), default="left", help="compositor eye to capture")
    parser.add_argument("--ocr-provider", choices=("cloud", "local"),
                        help="OCR mode (local for mock, cloud for HTTP by default)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        _run(args)
    except KeyboardInterrupt:
        pass
    except Exception:
        log.error("Spatial probe failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
