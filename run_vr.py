"""VR 附属程序的打包入口（GanlanTranslateVR.exe）。开发时直接跑 vr_overlay/main.py 即可。"""
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def _self_check():
    import json
    from pathlib import Path
    from unittest.mock import Mock

    def offline(event, _args):
        if event == "socket.connect":
            raise RuntimeError("Network access during the VR self-check")

    sys.addaudithook(offline)
    from PIL import Image, ImageDraw
    import numpy as np
    import onnxruntime
    import openvr
    from vr_overlay import main, render
    from vr_overlay.local_ocr import LocalOcrEngine
    from vr_overlay.settings import Settings
    from vr_overlay.spatial_input import HandInput, InputFrame
    from vr_overlay.unified_overlay import UnifiedOverlay

    assert onnxruntime.__version__ == "1.32.0"
    assert "DmlExecutionProvider" not in onnxruntime.get_available_providers()

    manifest = Path(main.ACTION_MANIFEST)
    bindings = json.loads(manifest.read_text(encoding="utf-8"))["default_bindings"]
    assert len(bindings) == 3, bindings
    for binding in bindings:
        path = manifest.parent / binding["binding_url"]
        assert json.loads(path.read_text(encoding="utf-8")), path
    print("OpenVR DLL, VR modules and input bindings loaded without starting SteamVR")

    settings = Settings(None)
    settings.set("mount", "space")
    settings.set("ray_pitch_offset", 0)
    overlay = Mock()
    overlay.createOverlay.side_effect = lambda key, _: key
    upload = Mock(return_value=True)
    app = main.OverlayApp.__new__(main.OverlayApp)
    app.settings, app.link = settings, Mock()
    world = app.unified = UnifiedOverlay(
        settings, overlay, upload, main.wrist_transform, app.on_action, prefix="check", hover_texture=lambda: False,
    )
    head = np.eye(4)
    draft = {
        "self_confirm_mode": True, "self_confirm_supported": True,
        "self": {"pending": "确认内容", "pending_id": "c" * 32, "pending_revision": 2, "confirm_status": "ready"},
        "others": {"lines": [{"original": "Exit", "translated": "出口"}]},
    }
    def prepare(sample=None):
        world.prepare(sample if sample is not None else InputFrame(head), draft, visible=True, ui_lang="zh-CN", version=1,
                      scroll=0, dashboard=False, capturing=False)
        world.frame()

    def texture_uploaded():
        return [call.args[1] for call in upload.call_args_list if call.args[0] == "check.unified"][-1]

    def ray_sample(button, trigger=False, grip=False):
        x0, y0, x1, y1 = render.UNIFIED_BUTTONS[button]
        width, height = render.UNIFIED_SIZE
        target = world.plane.local_to_world(((x0 + x1) / (2 * width), (y0 + y1) / (2 * height)))
        hand = world.plane.transform.copy()
        hand[:3, 3] = target + hand[:3, 2] * 0.4
        return InputFrame(head, {"right": HandInput(hand, trigger, grip)})

    try:
        prepare()
        assert texture_uploaded().getpixel((2, 2))[3] == 0
        assert texture_uploaded().getpixel((512, 76)) == (*render.hud.SHELL[:3], round(255 * 0.85))
        settings.set_many({"panel_bg_alpha": 0.0, "space_width": 0.81,
                           "space_x": 0.12, "space_y": 0.05, "space_z": 0.25})
        for key, rotation in (
            ("space_pitch", ((1, 0, 0), (0, 0, -1), (0, 1, 0))),
            ("space_yaw", ((0, 0, 1), (0, 1, 0), (-1, 0, 0))),
            ("space_roll", ((0, -1, 0), (1, 0, 0), (0, 0, 1))),
        ):
            app.on_action(("adjust", key, 90))
            prepare()
            np.testing.assert_allclose(world.plane.transform[:3, :3], rotation, atol=1e-12)
            np.testing.assert_allclose(world.plane.transform[:3, 3], (0.12, -0.15, -0.80))
            app.on_action(("adjust", key, -90))
        settings.set("space_yaw", 35)
        prepare()
        texture = texture_uploaded()
        assert texture.mode == "RGBA" and texture.size == render.UNIFIED_SIZE
        overlay.setOverlayWidthInMeters.assert_any_call("check.unified", 0.81)
        for region, color in (((32, render.UPPER_BODY_Y, 992, 438), render.hud.WHITE),
                              ((32, render.OWN_BODY_Y, 992, 752), render.hud.AMBER)):
            colors = {ink for _, ink in texture.crop(region).getcolors(texture.width * texture.height)}
            assert {color, (8, 12, 18, 230)} <= colors
        for pixel in ((2, 2), (16, 150), (46, 142), (220, 828), (686, 45)):
            assert texture.getpixel(pixel)[3] == 0, pixel
        for pixel in ((100, 827), (40, 828)):
            assert texture.getpixel(pixel)[3] == 255, pixel
        sample = ray_sample("clear")
        world.interact(sample, world.hits(sample, (), {}))
        world.frame()
        assert texture_uploaded().getpixel((220, 828))[3] == round(255 * 0.85)
        print("Transparent shell and outline, opaque translated and pending text and Confirm, hover reveal passed")

        before = world.plane.transform.copy()
        sample = ray_sample("mode", grip=True)
        assert world.interact(sample, world.hits(sample, (), {})) and world.held_side == "right"
        np.testing.assert_array_equal(world.plane.transform, before)
        hand = sample.hand("right").pose.copy()
        hand[0, 3] += 0.08
        held = InputFrame(head, {"right": HandInput(hand, False, True)})
        world.interact(held, {})
        moved = world.plane.transform.copy()
        np.testing.assert_allclose(moved[:3, 3] - before[:3, 3], (0.08, 0, 0), atol=1e-12)
        app.on_action(("lock",))
        assert world.held_side is None and settings.get("space_locked") is True
        prepare()
        np.testing.assert_allclose(world.plane.transform, moved, atol=1e-12)
        assert world._view["buttons"]["lock"] == ("已固定", ("lock",), True)
        for button in ("confirm", "lock"):
            for trigger, grip in ((False, False), (True, True), (False, True)):
                sample = ray_sample(button, trigger, grip)
                hits = world.hits(sample, (), {})
                assert hits["right"][2] == button and not hits["right"][4]
                world.interact(sample, hits)
        app.link.self_confirm_action.assert_called_once_with("confirm", "c" * 32, 2)
        assert settings.get("space_locked") is False
        print("Space width, three position and rotation axes, drag continuity, lock and release-to-confirm passed")

        settings.set_many({"gaze_only": False, "wrist_pitch": 20, "wrist_yaw": 30})
        tracked = np.eye(4)
        tracked[:3, 3] = (0.15, -0.3, -0.4)
        for side in ("left", "right"):
            app.on_action(("mount", f"{side}_wrist"))
            wrist = InputFrame(head, wrists={side: tracked})
            prepare(wrist)
            baseline = world.plane.transform.copy()
            app.on_action(("settings_toggle",))
            app.on_action(("settings_tab", "pose"))
            prepare(wrist)
            actions = {hit[-1] for hit in world._view["hits"]}
            for axis, key in enumerate(("wrist_offset_x", "wrist_offset_y", "wrist_offset_z")):
                for step in (-0.02, 0.02):
                    action = ("adjust", key, step)
                    assert action in actions, action
                    app.on_action(action)
                    prepare(wrist)
                    expected = baseline.copy()
                    expected[:3, 3] += baseline[:3, axis] * step
                    np.testing.assert_allclose(world.plane.transform, expected, atol=1e-12)
                    settings.set(key, 0)
            app.on_action(("settings_toggle",))
        print("Both wrists passed up/down, left/right and near/far settings adjustments in panel coordinates")

        for key in ("check.unified", "check.cursor"):
            overlay.setOverlayInputMethod.assert_any_call(key, openvr.VROverlayInputMethod_None)
            overlay.setOverlayFlag.assert_any_call(key, openvr.VROverlayFlags_MakeOverlaysInteractiveIfVisible, False)
        world.hide()
        assert not world.content.visible and not world.cursor.visible
    finally:
        world.close()
    print("Passive overlay input flags and hiding passed")

    image = Image.new("RGB", (760, 250), "white")
    draw = ImageDraw.Draw(image)
    font = render._font("cjk", 56)
    draw.text((25, 20), "HELLO WORLD", font=font, fill="black")
    draw.text((25, 115), "你好世界", font=font, fill="black")
    boxes = LocalOcrEngine().recognize(image)
    results = {box.text.replace(" ", ""): box for box in boxes}
    for expected in ("HELLOWORLD", "你好世界"):
        box = results[expected]
        assert box.confidence > 0.9, box
        assert len(box.quad) == 4 and all(0 <= x < image.width and 0 <= y < image.height for x, y in box.quad), box
        print(f"Offline OCR: {box.text} (confidence {box.confidence:.3f})")

if __name__ == '__main__':
    if sys.argv[1:2] == ['--self-check']:
        from shared.self_check import run_self_check
        sys.exit(run_self_check(_self_check, "GanlanTranslateVR"))

    from vr_overlay.main import run_and_exit
    run_and_exit()
