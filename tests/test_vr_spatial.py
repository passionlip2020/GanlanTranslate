"""Offline VR gestures, projection, OCR and translation integration."""

import asyncio
import base64
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
from dataclasses import replace
import json
from io import BytesIO
import math
import socket
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import openvr
from PIL import Image, ImageDraw
import pytest

from vr_overlay import render, spatial_capture, spatial_overlay
from vr_overlay.link import MainLink, SpatialTranslationLink
from vr_overlay.local_ocr import LocalOcrEngine, OcrBox, merge_boxes, translation_batch
from vr_overlay.settings import Settings
from vr_overlay.spatial_capture import CapturePlane, EyeProjection, StereoPair, crop_region, estimate_depth_plane, to_hmd34
from vr_overlay.spatial_input import ACTION_SET, HANDS, MANIFEST, HandInput, HeadGestures, InputFrame, SteamVRInput, tracked_frame
from vr_overlay.spatial_overlay import SpatialOverlayController
from vr_overlay.spatial_probe import main as probe_main
from vr_overlay.strings import translator
from vr_overlay.unified_overlay import axis_rotation

PROJECTION = np.array([[1.2, 0, 0.08, 0], [0, 1.35, -0.05, 0],
                       [0, 0, -1.001, -0.1], [0, 0, -1, 0]])
NEAR = (-0.20, 0.0, -0.03)
FAR = (0.58, 0.0, -0.15)


def pose(x=0.0, y=0.0, z=0.0, yaw=0.0):
    cos, sin = math.cos(yaw), math.sin(yaw)
    return np.array([[cos, 0, sin, x], [0, 1, 0, y], [-sin, 0, cos, z], [0, 0, 0, 1]], dtype=float)


def sample(*, left=NEAR, right=FAR, trigger=False, grip=False, stick=(0.0, 0.0),
           right_trigger=False, right_grip=False, head=None):
    head = np.eye(4) if head is None else head
    return InputFrame(head, {
        "left": HandInput(None if left is None else head @ pose(*left), trigger, grip, stick),
        "right": HandInput(None if right is None else head @ pose(*right), right_trigger, right_grip),
    })


def ocr_box(text, x=8, y=10, w=60, h=22):
    return OcrBox(((x, y), (x + w, y), (x + w, y + h), (x, y + h)), text, 0.95)


def tracked(matrix):
    return openvr.TrackedDevicePose_t(mDeviceToAbsoluteTracking=to_hmd34(matrix),
                                      bPoseIsValid=True, bDeviceIsConnected=True)


def test_production_manifest_has_bilateral_actions_and_no_face_buttons():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    names = {item["name"].rsplit("/", 1)[1] for item in manifest["actions"]}
    assert names == {"trigger", "grip", "stick", "hand_pose_left", "hand_pose_right", "haptic_left", "haptic_right"}
    assert [item["controller_type"] for item in manifest["default_bindings"]] == [
        "oculus_touch", "knuckles", "vive_controller",
    ]
    for default in manifest["default_bindings"]:
        binding = json.loads(MANIFEST.with_name(default["binding_url"]).read_text("utf-8"))
        group = binding["bindings"][ACTION_SET]
        for side in HANDS:
            sources = {s["path"].rsplit("/", 1)[1] for s in group["sources"] if f"/{side}/" in s["path"]}
            analog = "trackpad" if binding["controller_type"] == "vive_controller" else "joystick"
            assert sources == {"trigger", "grip", analog}
            assert any(p["output"].endswith(f"/hand_pose_{side}") for p in group["poses"])
            assert any(p["output"].endswith(f"/haptic_{side}") for p in group["haptics"])


def test_native_ctypes_active_set_left_right_input_and_haptics():
    vr_input, system = Mock(), Mock()
    vr_input.getInputSourceHandle.side_effect = [11, 22]
    vr_input.getActionSetHandle.return_value = 42
    vr_input.getActionHandle.side_effect = lambda path: path
    system.getDeviceToAbsoluteTrackingPose.side_effect = lambda _, dt, out: out.__setitem__(0, tracked(pose()))
    system.getRawZeroPoseToStandingAbsoluteTrackingPose.return_value = to_hmd34(pose(0.25, 1.5))
    vr_input.getPoseActionDataRelativeToNow.side_effect = lambda action, origin, dt, source: (
        openvr.InputPoseActionData_t(bActive=True, pose=tracked(pose(-0.2 if source == 11 else 0.2)))
    )
    vr_input.getDigitalActionData.side_effect = lambda action, source: openvr.InputDigitalActionData_t(
        bActive=True, bState=(source == 11) == action.endswith("trigger")
    )
    vr_input.getAnalogActionData.side_effect = lambda action, source: openvr.InputAnalogActionData_t(
        bActive=True, x=source / 100, y=0.5
    )
    inputs = SteamVRInput(system, vr_input)
    data = inputs.poll()
    np.testing.assert_array_equal(data.standing_from_raw, pose(0.25, 1.5))
    assert vr_input.mock_calls[0].args == (str(MANIFEST),)
    array, = vr_input.updateActionState.call_args.args
    assert isinstance(array, ctypes.Array) and isinstance(array[0], openvr.VRActiveActionSet_t)
    assert array[0].ulActionSet == 42
    assert (data.hand("left").trigger, data.hand("left").grip) == (True, False)
    assert (data.hand("right").trigger, data.hand("right").grip) == (False, True)
    assert data.hand("right").stick == pytest.approx((0.22, 0.5))
    inputs.pulse("left", double=True)
    calls = vr_input.triggerHapticVibrationAction.call_args_list
    assert [call.args[1] for call in calls] == [0, 0.14]
    assert all(call.args[-1] == 11 for call in calls)
    inputs.haptics.pop("right")
    inputs.pulse("right")
    assert vr_input.triggerHapticVibrationAction.call_count == 2
    vr_input.triggerHapticVibrationAction.side_effect = openvr.OpenVRError("disconnected")
    inputs.pulse("left")


@pytest.mark.parametrize("method", ["missing", "mock", "error", "invalid"])
def test_standing_origin_unavailable_keeps_tracked_head(method):
    system = Mock(spec=["getDeviceToAbsoluteTrackingPose", "getTrackedDeviceIndexForControllerRole"]
                  + ([] if method == "missing" else ["getRawZeroPoseToStandingAbsoluteTrackingPose"]))
    system.getDeviceToAbsoluteTrackingPose.side_effect = lambda _, dt, out: out.__setitem__(0, tracked(pose()))
    if method == "error":
        system.getRawZeroPoseToStandingAbsoluteTrackingPose.side_effect = openvr.OpenVRError("unavailable")
    elif method == "invalid":
        system.getRawZeroPoseToStandingAbsoluteTrackingPose.return_value = openvr.HmdMatrix34_t()
    frame = tracked_frame(system, (openvr.TrackedDevicePose_t * 1)())
    assert frame.standing_from_raw is None
    np.testing.assert_array_equal(frame.head, np.eye(4))


@pytest.mark.parametrize("yaw", [0, math.pi / 2])
def test_ray_pitch_moves_the_intersection_down_in_controller_space(yaw):
    hand_pose = pose(0.1, 1.4, -0.2, yaw)
    original = hand_pose.copy()
    plane = CapturePlane(hand_pose @ pose(z=-1), 1, 1)
    hand = HandInput(hand_pose)
    distance, uv = spatial_capture.ray_hit(plane, hand, front_only=True)
    assert distance == pytest.approx(1)
    np.testing.assert_allclose(uv, (0.5, 0.5))
    distance, uv = spatial_capture.ray_hit(plane, hand, front_only=True, pitch_deg=-18)
    assert distance == pytest.approx(1 / math.cos(math.radians(18)))
    np.testing.assert_allclose(uv, (0.5, 0.5 + math.tan(math.radians(18))))
    np.testing.assert_array_equal(hand.pose, original)


@pytest.mark.parametrize("position", [(0.079, 0, 0), (0.16, 0.161, 0), (0.16, 0, -0.181),
                                      (0.261, 0, 0), (0, 0.1, 0)])
def test_head_zone_rejects_positions_outside_each_limit(position):
    gesture = HeadGestures(Settings(path=None))
    assert gesture.update(sample(left=position), 0, True).frame_hand is None
    assert gesture.update(sample(left=position), 0.21, True).frame_hand is None


def test_dwell_hmd_local_hysteresis_and_dual_hand_filter():
    gesture = HeadGestures(Settings(path=None))
    head = pose(2, 1, -1, 0.9)

    def at(now, **kwargs):
        return gesture.update(sample(head=head, **kwargs), now, True)

    assert at(0).frame_hand is None
    assert at(0.199).frame_hand is None
    assert at(0.2).frame_hand == "left"
    assert at(0.3, left=(-0.30, 0, 0)).frame_hand == "left"
    dual = at(0.4, right=(0.28, 0, 0), trigger=True)
    assert dual.near_hands == set(HANDS) and dual.frame_hand is None
    assert at(3.8, trigger=True).toggle_hand is None
    assert at(3.9).capture_hand is None
    assert at(4.01).frame_hand == "left"
    assert at(4.1, left=(-0.341, 0, 0)).frame_hand is None


@pytest.mark.parametrize("seconds, capture", [(0.24, True), (0.799, True), (0.80, False), (1.99, False)])
def test_trigger_release_produces_only_valid_short_tap(seconds, capture):
    gesture = HeadGestures(Settings(path=None))
    gesture.update(sample(), 0, True)
    gesture.update(sample(), 0.22, True)
    gesture.update(sample(trigger=True), 0.5, True)
    result = gesture.update(sample(), 0.5 + seconds, True)
    assert (result.capture_hand == "left") is capture
    assert result.toggle_hand is None


@pytest.mark.parametrize("enabled", [True, False])
def test_two_second_hold_toggles_once_and_rearms_only_after_release(enabled):
    gesture = HeadGestures(Settings(path=None))
    gesture.update(sample(), 0, enabled)
    gesture.update(sample(), 0.24, enabled)
    start = gesture.update(sample(trigger=True), 0.5, enabled)
    assert start.progress == 0 and start.hold_hand == (None if enabled else "left")
    early = gesture.update(sample(trigger=True), 0.7, enabled)
    assert early.progress == pytest.approx(0 if enabled else 0.1)
    middle = gesture.update(sample(trigger=True), 1.5, enabled)
    assert middle.toggle_hand is None
    assert middle.progress == pytest.approx(0.5)
    assert middle.hold_hand == start.hold_hand
    assert gesture.update(sample(trigger=True), 2.499, enabled).toggle_hand is None
    done = gesture.update(sample(trigger=True), 2.5, enabled)
    assert done.toggle_hand == "left" and done.hold_hand is None
    assert gesture.update(sample(trigger=True), 7.0, not enabled).toggle_hand is None
    assert gesture.update(sample(), 7.1, not enabled).capture_hand is None
    gesture.update(sample(trigger=True), 8.0, not enabled)
    assert gesture.update(sample(trigger=True), 10.0, not enabled).toggle_hand == "left"


def test_held_before_entering_and_tracking_loss_do_not_trigger():
    g = HeadGestures(Settings(path=None))
    g.update(sample(left=FAR, trigger=True), 0, True)
    g.update(sample(trigger=True), 1, True)
    assert g.update(sample(trigger=True), 4.2, True).toggle_hand is None
    g.update(sample(), 5, True)
    g.update(sample(trigger=True), 5.1, True)
    assert g.update(sample(left=None, trigger=None), 5.2, True).capture_hand is None
    assert g.update(sample(), 5.3, True).capture_hand is None


@pytest.mark.parametrize("eye_x", [-0.032, 0.032])
def test_asymmetric_eye_projection_round_trip_under_one_pixel(eye_x):
    plane = CapturePlane(pose(0.1, 0.15, -1.3, 0.21), 0.8, 0.47)
    eye = EyeProjection(pose(0.015, -0.025, 0.01, -0.12) @ pose(eye_x), PROJECTION, 2152, 2352)
    uv = ((0, 0), (1, 0), (1, 1), (0, 1), (0.51, 0.78))
    pixels = eye.project(plane.local_to_world(uv))
    rebuilt = eye.unproject(pixels, plane)
    assert np.max(np.abs(eye.project(plane.local_to_world(rebuilt)) - pixels)) <= 1
    np.testing.assert_allclose(rebuilt, uv, atol=1e-9)


def test_roi_masks_skewed_frame_and_keeps_crop_offset():
    plane = CapturePlane(pose(0.68, 0.18, -1.0, -0.7), 1.25, 0.7)
    eye = EyeProjection(pose(yaw=0.22), PROJECTION, 280, 200)
    image = Image.new("RGBA", (280, 200), "black")
    region = crop_region(image, eye, plane)
    pixels = np.asarray(region.image)
    assert (pixels == 0).all(axis=2).any() and (pixels == 255).all(axis=2).any()
    assert region.origin[0] > 0
    uv = ((0.4, 0.4), (0.6, 0.5), (0.58, 0.6), (0.46, 0.64))
    eye_pixels = eye.project(plane.local_to_world(uv))
    np.testing.assert_allclose(region.quad_on_plane(eye_pixels - region.origin, plane), uv, atol=1e-9)
    with pytest.raises(ValueError, match="outside"):
        crop_region(image, eye, CapturePlane(pose(5, 0, -1), 0.5, 0.5))


@pytest.mark.parametrize(("eye", "mode"), [
    (openvr.Eye_Right, "stereo"),
    (openvr.Eye_Left, "stereo"),
    (openvr.Eye_Right, "mono"),
    (openvr.Eye_Left, "failure"),
])
@pytest.mark.parametrize("prepared", [False, True])
def test_capture_samples_standing_pose_and_selected_eye(monkeypatch, eye, mode, prepared):
    system, compositor, mirror = Mock(), Mock(), Mock()
    monkeypatch.setattr(spatial_capture, "MirrorCapture", Mock(return_value=mirror))
    system.getTimeSinceLastVsync.return_value = (True, 0.0, 11)
    system.getDeviceToAbsoluteTrackingPose.side_effect = lambda _, dt, out: out.__setitem__(0, tracked(pose(0.1)))
    system.getEyeToHeadTransform.side_effect = lambda side: to_hmd34(
        pose(0.032 if side == openvr.Eye_Right else -0.032)
    )
    proj = openvr.HmdMatrix44_t()
    for row, values in zip(proj.m, PROJECTION):
        row[:] = values
    system.getProjectionMatrix.return_value = proj
    info = SimpleNamespace(width=284, height=200)
    pixels = np.arange(info.height * info.width * 4, dtype=np.uint32).astype(np.uint8).reshape(200, 284, 4)
    mirror.texture_info.return_value = info if prepared else None
    secondary = openvr.Eye_Left if eye == openvr.Eye_Right else openvr.Eye_Right

    def capture_frame(side, region_box=None):
        if side == secondary and mode == "failure":
            raise RuntimeError("secondary eye unavailable")
        left, top, right, bottom = region_box or (0, 0, info.width, info.height)
        return spatial_capture.MirrorFrame(pixels[top:bottom, left:right], info, (left, top))

    mirror.capture.side_effect = capture_frame
    options = {"stereo": False} if mode == "mono" else {}
    capture = spatial_capture.SpatialCapture(system, compositor, eye, **options)
    if mode == "failure":
        mirror.prepare.side_effect = [None, RuntimeError("secondary eye unavailable")]
    capture.prepare()
    assert mirror.prepare.call_args_list == (
        [call((eye,))] if mode == "mono" else [call((eye,)), call((secondary,))]
    )
    assert capture.frame_index() == 11
    plane = CapturePlane(pose(0, 0, -1), 0.6, 0.4)
    region = capture.capture(plane)
    full = crop_region(Image.fromarray(pixels), region.projection, plane)
    assert region.origin == full.origin
    np.testing.assert_array_equal(region.image, full.image)
    assert region.projection.world_from_eye[0, 3] == pytest.approx(0.132 if eye == openvr.Eye_Right else 0.068)
    assert [call.args[0] for call in mirror.capture.call_args_list] == (
        [eye] if mode == "mono" else [eye, secondary]
    )
    for request in mirror.capture.call_args_list:
        box = request.kwargs.get("region_box")
        if prepared:
            left, top, right, bottom = box
            assert 0 < left < right < info.width and 0 < top < bottom < info.height
        else:
            assert box is None
    if mode == "stereo":
        assert region.stereo.image.mode == "L"
        assert region.stereo.projection.world_from_eye[0, 3] == pytest.approx(
            0.068 if eye == openvr.Eye_Right else 0.132
        )
        box = mirror.capture.call_args.kwargs.get("region_box", (0, 0, info.width, info.height))
        assert region.stereo.origin == box[:2]
        np.testing.assert_array_equal(region.stereo.image, Image.fromarray(pixels).crop(box).convert("L"))
    else:
        assert region.stereo is None
        assert estimate_depth_plane(region, plane, [ocr_box("Exit")]) is plane
    assert system.getDeviceToAbsoluteTrackingPose.call_args.args[0] == openvr.TrackingUniverseStanding
    capture.close()
    capture.close()
    mirror.close.assert_called_once()


def test_typeless_mirror_uses_srv_format(monkeypatch):
    def method(srv, slot, result, arg_type):
        assert slot == spatial_capture._SRV_GET_DESC
        return lambda out: setattr(out._obj, "Format", 29)

    monkeypatch.setattr(spatial_capture.d3d, "_method", method)
    assert spatial_capture.MirrorCapture._pixel_format(None, 27) == 29
    assert spatial_capture.decode_rgba(bytes((3, 2, 1, 201)), 1, 1, 87).tolist() == [[[1, 2, 3, 201]]]


@pytest.fixture
def mirror_device(monkeypatch):
    d3d = spatial_capture.d3d
    events = []
    device = Mock()
    device.close.side_effect = lambda: events.append(("close",))
    monkeypatch.setattr(d3d, "D3D11Textures", Mock(return_value=device))
    monkeypatch.setattr(d3d, "_release", lambda pointer: events.append(("release", pointer.value)))
    system = Mock()
    system.getDXGIOutputInfo.return_value = 0
    compositor = Mock()
    table = compositor.function_table

    def get_mirror(eye, device_pointer, out):
        assert device_pointer is device.device
        events.append(("open", eye))
        out._obj.value = table.getMirrorTextureD3D11.call_count * 10
        return openvr.VRCompositorError_None

    def method(pointer, slot, *types):
        if slot == spatial_capture._SRV_GET_RESOURCE:
            return lambda out: setattr(out._obj, "value", pointer.value + 1)
        if slot == spatial_capture._QUERY_INTERFACE:
            def query(iid, out):
                out._obj.value = pointer.value + 1
                return 0
            return query
        assert slot == spatial_capture._TEXTURE2D_GET_DESC

        def describe(out):
            out._obj.Width = out._obj.Height = out._obj.SampleDesc.Count = 1
            out._obj.Format = 28

        return describe

    table.getMirrorTextureD3D11.side_effect = get_mirror
    table.releaseMirrorTextureD3D11.side_effect = lambda srv: events.append(("release_srv", srv.value))
    monkeypatch.setattr(d3d, "_method", method)
    with spatial_capture.MirrorCapture(system, compositor) as mirror:
        yield mirror, events


def test_mirror_reuses_each_eye_and_reads_fresh_pixels(mirror_device, monkeypatch):
    mirror, events = mirror_device
    left, right = openvr.Eye_Left, openvr.Eye_Right
    read = Mock(side_effect=[bytes((n, 0, 0, 255)) for n in (1, 2, 3, 4)])
    monkeypatch.setattr(mirror, "_read_texture", read)
    mirror.prepare((left, right))
    first = [mirror.capture(eye).rgba[0, 0, 0] for eye in (left, right)]
    second = [mirror.capture(eye).rgba[0, 0, 0] for eye in (left, right)]
    assert first == [1, 2] and second == [3, 4]
    assert [args.args[0].value for args in read.call_args_list] == [12, 22, 12, 22]
    assert events == [("open", left), ("open", right)]
    mirror.close()
    mirror.close()
    assert events == [
        ("open", left), ("open", right),
        ("release", 12), ("release", 11), ("release_srv", 10),
        ("release", 22), ("release", 21), ("release_srv", 20), ("close",),
    ]


@pytest.mark.parametrize("samples", [1, 4])
def test_d3d_readback_copies_clamped_roi_and_reuses_bounded_staging(mirror_device, monkeypatch, samples):
    mirror, events = mirror_device
    d3d = spatial_capture.d3d
    eye = openvr.Eye_Left
    mirror.prepare((eye,))
    view = mirror._views[eye]
    view.desc.Width, view.desc.Height = 8, 6
    view.desc.MipLevels = view.desc.ArraySize = 1
    view.desc.SampleDesc.Count = samples
    pixels = np.arange(8 * 6 * 4, dtype=np.uint8).reshape(6, 8, 4)
    textures = {view.texture.value: pixels}
    created, copies, resolves, mapped = [], [], [], {}

    def create(desc, _, out):
        pointer = 100 + len(created)
        created.append((pointer, desc._obj.Usage, desc._obj.Width, desc._obj.Height))
        textures[pointer] = np.empty((desc._obj.Height, desc._obj.Width, 4), dtype=np.uint8)
        out._obj.value = pointer
        return 0

    def copy_region(dest, dest_sub, x, y, z, source, src_sub, bounds):
        box = bounds._obj
        assert (dest_sub, x, y, z, src_sub, box.front, box.back) == (0, 0, 0, 0, 0, 0, 1)
        copies.append((dest.value, source.value, box.left, box.top, box.right, box.bottom))
        textures[dest.value][:] = textures[source.value][box.top:box.bottom, box.left:box.right]

    def copy_full(dest, source):
        copies.append((dest.value, source.value))
        textures[dest.value][:] = textures[source.value]

    def resolve(dest, dest_sub, source, src_sub, pixel_format):
        assert (dest_sub, src_sub, pixel_format) == (0, 0, 28)
        resolves.append(dest.value)
        textures[dest.value][:] = textures[source.value]

    def map_texture(src, subresource, mode, flags, out):
        assert (subresource, mode, flags) == (0, d3d.D3D11_MAP_READ, 0)
        rows = textures[src.value]
        pitch = rows.shape[1] * 4 + 8
        mapped[src.value] = ctypes.create_string_buffer(b"".join(row.tobytes() + b"\0" * 8 for row in rows))
        out._obj.pData, out._obj.RowPitch = ctypes.addressof(mapped[src.value]), pitch
        return 0

    methods = {d3d._DEVICE_CREATE_TEXTURE2D: create, d3d._CTX_COPY_SUBRESOURCE_REGION: copy_region,
               d3d._CTX_COPY_RESOURCE: copy_full, spatial_capture._CONTEXT_RESOLVE_SUBRESOURCE: resolve,
               d3d._CTX_MAP: map_texture, d3d._CTX_UNMAP: lambda source, _: mapped.pop(source.value)}
    monkeypatch.setattr(d3d, "_method", lambda pointer, slot, *types: methods[slot])
    first = mirror.capture(eye, (-5, 2, 3, 11))
    second = mirror.capture(eye, (3, 1, 6, 5))
    assert (first.origin, second.origin) == ((0, 2), (3, 1))
    np.testing.assert_array_equal(first.rgba, pixels[2:6, :3])
    np.testing.assert_array_equal(second.rgba, pixels[1:5, 3:6])
    assert [copy[2:] for copy in copies] == [(0, 2, 3, 6), (3, 1, 6, 5)]
    first_staging = copies[0][0]
    assert copies[1][0] == first_staging
    assert [entry[2:] for entry in created if entry[1] == d3d.D3D11_USAGE_STAGING] == [(3, 4)]
    assert [copy[1] for copy in copies] == (resolves if samples > 1 else [view.texture.value] * 2)
    full = mirror.capture(eye, (8, 0, 9, 3))
    assert len(copies[-1]) == 2 and full.origin == (0, 0)
    np.testing.assert_array_equal(full.rgba, pixels)
    for width in range(3, 6):
        mirror.capture(eye, (0, 0, width, 1))
    assert len(mirror._staging) == 4 and ("release", first_staging) in events
    mirror.close()
    assert not mirror._staging and not mapped
    assert all(events.count(("release", pointer)) == 1 for pointer, *_ in created)


@pytest.mark.parametrize("retry_fails", [False, True])
def test_mirror_reopens_after_readback_failure(mirror_device, monkeypatch, retry_fails):
    mirror, events = mirror_device
    eye = openvr.Eye_Left
    mirror.prepare((eye,))

    def read(texture, desc, pixel_format, bytes_per_pixel, box):
        events.append(("read", texture.value))
        if texture.value == 12 or retry_fails:
            raise RuntimeError("readback failed")
        return bytes((42, 0, 0, 255))

    monkeypatch.setattr(mirror, "_read_texture", read)
    expected = [
        ("open", eye), ("read", 12),
        ("release", 12), ("release", 11), ("release_srv", 10),
        ("open", eye), ("read", 22),
    ]
    if retry_fails:
        with pytest.raises(RuntimeError, match="readback failed"):
            mirror.capture(eye)
        expected += [("release", 22), ("release", 21), ("release_srv", 20)]
        assert eye not in mirror._views
    else:
        assert mirror.capture(eye).rgba.tolist() == [[[42, 0, 0, 255]]]
    assert events == expected


def test_mirror_open_failure_releases_all_acquired_resources(mirror_device, monkeypatch):
    mirror, events = mirror_device
    eye = openvr.Eye_Left
    d3d = spatial_capture.d3d
    method = d3d._method
    release = d3d._release

    def bad_desc(pointer, slot, *types):
        if slot == spatial_capture._TEXTURE2D_GET_DESC:
            return Mock(side_effect=RuntimeError("get desc failed"))
        return method(pointer, slot, *types)

    def failing_release(pointer):
        release(pointer)
        if pointer.value == 12:
            raise RuntimeError("texture release failed")

    monkeypatch.setattr(d3d, "_method", bad_desc)
    monkeypatch.setattr(d3d, "_release", failing_release)
    with pytest.raises(RuntimeError, match="get desc failed"):
        mirror.prepare((eye,))
    assert eye not in mirror._views
    assert events == [("open", eye), ("release", 12), ("release", 11), ("release_srv", 10)]


def test_stereo_depth_rescales_plane_without_moving_main_eye_pixels():
    head = pose(0.10, 0.12, -0.2, 0.15)
    main = EyeProjection(head @ pose(-0.032), PROJECTION, 920, 620)
    secondary_matrix = PROJECTION.copy()
    secondary_matrix[0, :3] = (1.16, 0, -0.04)
    other = EyeProjection(head @ pose(0.032, 0.005, 0, 0.03), secondary_matrix, 896, 600)
    old = CapturePlane(main.world_from_eye @ pose(0.08, 0.03, -1.2), 0.65, 0.36)
    real_depth = 3.2
    scale = real_depth / 1.2
    real = CapturePlane(main.world_from_eye @ pose(0.08 * scale, 0.03 * scale, -real_depth),
                        old.width * scale, old.height * scale)

    def textured_eye(eye):
        yy, xx = np.mgrid[:eye.height, :eye.width]
        u, v = np.moveaxis(eye.unproject(np.stack((xx + 0.5, yy + 0.5), axis=-1), real), -1, 0)
        gray = (127 + 38 * np.sin(140 * u + 165 * v) + 28 * np.sin(207 * u - 41 * v)
                + 25 * np.cos(84 * u - 195 * v) + 24 * np.sin(91 * u + 123 * v))
        return Image.fromarray(np.rint(gray).astype(np.uint8))

    region = crop_region(textured_eye(main), main, old)
    region = replace(region, stereo=StereoPair(textured_eye(other), other))
    boxes = [ocr_box("Menu", x, y, 60, 37) for x, y in ((16, 18), (115, 36), (200, 63), (83, 78))]
    resolved = estimate_depth_plane(region, old, boxes)
    secondary_roi = spatial_capture._stereo_roi(region, other)
    assert secondary_roi[:2] != (0, 0)
    cropped_other = StereoPair(region.stereo.image.crop(secondary_roi), other, secondary_roi[:2])
    resolved_roi = estimate_depth_plane(replace(region, stereo=cropped_other), old, boxes)
    np.testing.assert_allclose(resolved_roi.transform, resolved.transform, atol=1e-12)
    assert (resolved_roi.width, resolved_roi.height) == pytest.approx((resolved.width, resolved.height))
    assert -main._to_eye(resolved.transform[:3, 3])[2] == pytest.approx(real_depth, abs=0.12)
    np.testing.assert_array_equal(resolved.transform[:3, :3], old.transform[:3, :3])
    uv = ((0, 0), (1, 0), (1, 1), (0, 1), (0.32, 0.65))
    np.testing.assert_allclose(main.project(resolved.local_to_world(uv)), main.project(old.local_to_world(uv)),
                               atol=1e-9)
    expected = other.project(real.local_to_world(uv))
    old_error = np.linalg.norm(other.project(old.local_to_world(uv)) - expected, axis=1).mean()
    new_error = np.linalg.norm(other.project(resolved.local_to_world(uv)) - expected, axis=1).mean()
    assert old_error > 12 and new_error < 0.5
    assert estimate_depth_plane(replace(region, stereo=None), old, boxes) is old
    assert estimate_depth_plane(region, old, []) is old
    assert estimate_depth_plane(replace(region, image=Image.new("L", region.image.size, 128)), old, boxes) is old
    flat_other = StereoPair(Image.new("L", (other.width, other.height), 128), other)
    assert estimate_depth_plane(replace(region, stereo=flat_other), old, boxes) is old


def test_ocr_groups_rows_and_paragraphs_with_independent_duplicate_boxes():
    first = ocr_box("Hello", 10, 10, 40, 20)
    second = ocr_box("world", 55, 12, 42, 20)
    lower = ocr_box("again", 10, 38, 71, 20)
    separate = ocr_box("Exit", 190, 12, 40, 20)
    repeat = ocr_box("Exit", 180, 100, 40, 20)
    merged = merge_boxes([repeat, second, separate, first, lower])
    assert [block.text for block in merged] == ["Hello world again", "Exit", "Exit"]
    assert merged[0].bounds == (10, 10, 97, 58)
    assert merged[0].members == (first, second, lower)
    texts, indexed = translation_batch(merged)
    assert texts == ["Hello world again", "Exit"]
    assert [index for _, index in indexed] == [0, 1, 1]
    assert indexed[1][0].quad != indexed[2][0].quad


@pytest.mark.parametrize(("upper", "lower"), [
    (ocr_box("Heading", y=10, h=32), ocr_box("Body", y=45, h=20)),
    (ocr_box("Play", y=10, h=20), ocr_box("Settings", y=43, h=20)),
    (ocr_box("Up", x=8, y=10, h=20), ocr_box("Down", x=22, y=33, h=20)),
])
def test_vertical_ocr_grouping_preserves_independent_text(upper, lower):
    texts, indexed = translation_batch(merge_boxes([lower, upper]))
    assert texts == [upper.text, lower.text]
    assert [(block.quad, index) for block, index in indexed] == [(upper.quad, 0), (lower.quad, 1)]


@pytest.mark.parametrize("position", [(72, 10), (8, 38)])
def test_nearby_repeated_labels_keep_independent_quads(position):
    labels = [ocr_box("Exit"), ocr_box("Exit", *position)]
    texts, indexed = translation_batch(merge_boxes(labels))
    assert texts == ["Exit"]
    assert [block.quad for block, _ in indexed] == [label.quad for label in labels]


def test_real_local_rapidocr_english_and_chinese_quads(monkeypatch):
    def offline(*args, **kwargs):
        raise AssertionError("Installed OCR models must work offline")

    monkeypatch.setattr(socket.socket, "connect", offline)
    image = Image.new("RGB", (760, 250), "white")
    draw = ImageDraw.Draw(image)
    font = render._font("cjk", 56)
    draw.text((25, 20), "HELLO WORLD", font=font, fill="black")
    draw.text((25, 115), "你好世界", font=font, fill="black")
    engine = LocalOcrEngine()
    assert engine._engine is None
    results = {box.text.replace(" ", ""): box for box in engine.recognize(image)}
    english, cjk = results["HELLOWORLD"], results["你好世界"]
    for box in (english, cjk):
        assert box.confidence > 0.9 and np.asarray(box.quad).shape == (4, 2)
        assert all(0 <= x < image.width and 0 <= y < image.height for x, y in box.quad)
    assert english.bounds[3] < cjk.bounds[1]


def test_frozen_ocr_prefers_bundled_models_with_user_cache_fallback(tmp_path, monkeypatch):
    from vr_overlay.local_ocr import _frozen_model_params

    internal = tmp_path / "_internal"
    models = internal / "rapidocr" / "models"
    models.mkdir(parents=True)
    detection = models / "PP-OCRv6_det_small.onnx"
    detection.touch()
    local_app_data = tmp_path / "LocalAppData"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(internal), raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(local_app_data))

    cache = local_app_data / "GanlanTranslate" / "rapidocr" / "models"
    assert _frozen_model_params() == {
        "Det.model_path": str(detection),
        "Global.model_root_dir": str(cache),
    }
    assert not cache.exists()


def test_result_renders_distinct_cards_with_transparent_space():
    quads = [np.array([[0.1, 0.14], [0.42, 0.17], [0.40, 0.27], [0.09, 0.24]]),
             np.array([[0.56, 0.66], [0.87, 0.65], [0.86, 0.79], [0.55, 0.8]])]
    image = render.render_spatial_result(0.6, 0.35, [(quad, "你好世界") for quad in quads], 0.82, 1.0)
    assert image.size == (1920, 1120)
    pixels = np.asarray(image)
    # Perspective resampling of premultiplied RGBA can change channels slightly.
    outline_error = np.abs(pixels.astype(np.int16) - render.hud.EDGE)
    assert (outline_error <= 3).all(axis=2).any()
    alpha = pixels[:, :, 3]
    assert alpha[round(image.height * 0.2), round(image.width * 0.26)] > 0
    assert alpha[round(image.height * 0.72), round(image.width * 0.7)] > 0
    assert alpha[round(image.height * 0.5), round(image.width * 0.5)] == 0
    assert alpha.max() == 255


@pytest.mark.parametrize("top", [0.01, 0.50])
def test_hover_callout_uses_available_space_and_stays_inside_texture(top):
    quad = np.array([[0.001, top], [0.16, top], [0.16, top + 0.10], [0.001, top + 0.10]])
    blocks = [(quad, "Translation")]
    baseline = np.asarray(render.render_spatial_result(0.7, 0.4, blocks, 0.82, 1.0))
    image = render.render_spatial_result(0.7, 0.4, blocks, 0.82, 1.0,
                                         hover_index=0, callout_text="Source text")
    pixels = np.asarray(image)
    y0, y1 = int(top * image.height), math.ceil((top + 0.10) * image.height)
    mint = (pixels == render.hud.MINT).all(axis=2)
    assert mint[y0:y1].any()
    assert not mint[:, 0].any()
    callout = mint[y1:] if top < 0.1 else mint[:y0]
    assert callout.any()
    assert (pixels[y0:y1] == render.hud.WHITE).all(axis=2).any()
    assert not (baseline == render.hud.MINT).all(axis=2).any()



class InlineExecutor:
    def submit(self, call, *args):
        future = Future()
        try:
            future.set_result(call(*args))
        except Exception as exc:
            future.set_exception(exc)
        return future

    def shutdown(self, **kwargs):
        pass


class Harness:
    def __init__(self, tmp_path, enabled=True):
        self.path = tmp_path / "settings.json"
        self.settings = Settings(self.path)
        self.settings.set("ray_pitch_offset", 0)
        self.settings.set("spatial_enabled", enabled)
        self.overlay = Mock()
        self.overlay.createOverlay.side_effect = lambda key, _: key
        self.inputs, self.ocr, self.capture = Mock(), Mock(), Mock()
        self.capture.frame_index.return_value = 100
        self.capture.capture.side_effect = lambda plane: crop_region(
            Image.new("RGBA", (640, 400), "black"),
            EyeProjection(pose(), PROJECTION, 640, 400), plane,
        )
        self.ocr.recognize.return_value = [ocr_box("Exit"), ocr_box("Exit", 120, 61)]
        self.translate = Mock()
        self.controller = SpatialOverlayController(self.settings, self.inputs, self.capture, self.overlay,
                                                   self.translate, ocr=self.ocr, executor=InlineExecutor())

    def step(self, now, **kwargs):
        self.controller.step(sample(**kwargs), now)

    def enter(self):
        self.step(0.0)
        self.step(0.22)

    def tap(self, at=0.3):
        self.step(at, trigger=True)
        self.step(at + 0.1)

    def grab(self, at=0.5, **kwargs):
        for offset in (0, 0.025, 0.05):
            self.capture.frame_index.return_value += 1
            self.step(at + offset, **kwargs)
        self.step(at + 0.1, **kwargs)

    def reply(self, at, *, request=-1, response_id=None, success=True, translated="出口", **kwargs):
        capture_id, texts, callback = self.translate.call_args_list[request].args
        callback(success, {"capture_id": response_id or capture_id, "translations": [translated] * len(texts)})
        self.step(at, **kwargs)

    def complete(self):
        self.enter()
        self.tap()
        self.grab()
        self.reply(0.7)


@pytest.fixture
def harness(tmp_path):
    h = Harness(tmp_path)
    yield h
    h.controller.close()


def test_disabled_hold_feedback_cancels_or_enables_with_distinct_pulses(tmp_path, monkeypatch):
    status = Mock(wraps=render.render_spatial_status)
    monkeypatch.setattr(render, "render_spatial_status", status)
    h = Harness(tmp_path, enabled=False)
    vr = h.controller
    enabling = translator("zh-CN")("spatial.enabling")
    try:
        h.enter()
        h.inputs.pulse.assert_not_called()
        assert not vr.status_surface.visible and not vr.frame_surface.visible
        h.step(0.3, trigger=True)
        h.inputs.pulse.assert_called_once_with("left")
        status.assert_called_with(enabling, 0.0)
        assert vr.status_surface.visible and vr.pending is None
        h.step(0.5, trigger=True)
        status.assert_called_with(enabling, 0.10)
        h.inputs.pulse.assert_called_once_with("left")
        h.step(0.6)
        assert not vr.status_surface.visible and vr._hold_feedback_hand is None

        h.step(0.7, trigger=True)
        h.step(0.8, left=(-0.30, 0, 0), trigger=True)
        assert not vr.status_surface.visible and vr._hold_feedback_hand is None
        h.step(0.9, trigger=True)
        assert not vr.status_surface.visible and h.inputs.pulse.call_count == 2
        h.step(0.95)

        h.step(1.0, trigger=True, grip=True)
        h.step(2.999, trigger=True, grip=True)
        assert not vr.enabled
        h.step(3.0, trigger=True)
        assert vr.enabled and Settings(h.path).get("spatial_enabled")
        assert [(call.args, call.kwargs) for call in h.inputs.pulse.call_args_list] == [
            (("left",), {}), (("left",), {}), (("left",), {}), (("left",), {"double": True}),
        ]
        status.assert_called_with(translator("zh-CN")("spatial.enabled"), None)
        assert vr.status_surface.visible
        h.step(3.1)
        assert vr.pending is None
        h.step(3.31)
        assert vr.frame_surface.visible
        h.inputs.pulse.assert_called_with("left")
    finally:
        vr.close()


def test_status_progress_slot_is_visible_at_zero_and_fills_as_hold_advances():
    empty = render.render_spatial_status("Hold", 0.0)
    half = render.render_spatial_status("Hold", 0.5)
    regular = render.render_spatial_status("Hold")
    assert empty.getpixel((190, 48)) == render.hud.CONTROL
    assert half.getpixel((190, 48)) == render.hud.MINT
    assert half.getpixel((270, 48)) == empty.getpixel((270, 48))
    assert regular.getpixel((190, 48)) != empty.getpixel((190, 48))


def test_enabled_hold_uses_frame_progress_then_disables_with_double_pulse(harness):
    h = harness
    vr = h.controller
    h.enter()
    h.inputs.pulse.reset_mock()
    h.step(0.5, trigger=True)
    h.step(1.5, trigger=True)
    assert vr.frame_surface._image_key[3] == 0.50
    assert not vr.status_surface.visible
    h.inputs.pulse.assert_not_called()
    h.step(2.499, trigger=True)
    assert vr.enabled
    h.step(2.5, trigger=True)
    assert not vr.enabled and not Settings(h.path).get("spatial_enabled")
    assert not vr.frame_surface.visible and vr.status_surface.visible
    h.inputs.pulse.assert_called_once_with("left", double=True)


def test_frame_grip_preview_limits_release_and_stick(harness, monkeypatch):
    frame = Mock(wraps=render.render_spatial_frame)
    monkeypatch.setattr(render, "render_spatial_frame", frame)
    h = harness
    vr = h.controller
    h.enter()
    assert frame.call_args.kwargs == {"resizing": False}
    h.step(0.3, left=(-0.25, 0, -0.03), grip=True)
    assert frame.call_args.kwargs == {"resizing": True}
    resize = vr._resize
    h.step(0.4, left=(0.105, 0.13, -0.21), right=(0.20, 0, -0.03), grip=True)
    assert vr.frame_surface.visible and vr._resize is resize
    assert vr._shown_frame.width == pytest.approx(1.36)
    assert vr._shown_frame.height == pytest.approx(0.62)
    assert vr._dimensions[2] == pytest.approx(1.65)
    far = (0.55, 0.50, 0.30)
    h.step(0.45, left=far, right=(0.20, 0, -0.03), grip=True, head=pose(1, 2, 3, 0.5))
    assert vr.frame_surface.visible and vr._resize is resize
    assert vr._dimensions == pytest.approx((0.5 * 1.45, 0.5 * 1.05, 0.5))
    assert frame.call_args.kwargs == {"resizing": True}
    assert h.settings.get("spatial_width") == pytest.approx(0.65)
    h.step(0.5, left=far, grip=False)
    assert not vr.frame_surface.visible and vr._resize is None
    disk = Settings(h.path)
    assert disk.get("spatial_width") == pytest.approx(0.725)
    assert disk.get("spatial_height") == pytest.approx(0.525)
    assert disk.get("spatial_distance") == 0.5
    h.step(0.6)
    h.step(0.81)
    assert frame.call_args.kwargs == {"resizing": False}
    centered = vr._shown_frame.transform.copy()
    for now in (0.9, 1.0, 1.1):
        h.step(now, stick=(1, -1))
        assert vr._offset is None
        np.testing.assert_array_equal(vr._shown_frame.transform, centered)
    assert [h.settings.get(key) for key in spatial_overlay.OFFSET_KEYS] == [0.0, 0.0]
    h.step(1.2, grip=True)
    h.step(1.3, grip=True, stick=(1, -1))
    assert vr._offset == pytest.approx((0.024, -0.024))
    h.step(1.4, stick=(1, -1))
    assert vr._offset is None
    disk = Settings(h.path)
    assert [disk.get(key) for key in spatial_overlay.OFFSET_KEYS] == pytest.approx((0.024, -0.024))


def test_resize_frame_adds_fill_corners_and_crosshair():
    normal = render.render_spatial_frame(0.65, 0.36, 1.2)
    resizing = render.render_spatial_frame(0.65, 0.36, 1.2, resizing=True)
    assert normal.getpixel((180, 190))[3] == 0
    assert resizing.getpixel((180, 190)) == (*render.hud.SHELL[:3], 36)
    assert resizing.getpixel((320, 192))[3] > 18
    assert resizing.getpixel((20, 9)) == render.hud.MINT


@pytest.mark.parametrize("lost", ["hand", "head"])
def test_resize_saves_dimensions_on_tracking_loss(harness, lost):
    h = harness
    vr = h.controller
    h.enter()
    h.step(0.3, grip=True)
    h.step(0.4, left=(0.10, 0.12, -0.26), grip=True)
    width, height, distance = vr._dimensions
    if lost == "hand":
        h.step(0.5, left=None, grip=True)
    else:
        vr.step(InputFrame(), 0.5)
    assert not vr.frame_surface.visible and vr._resize is None
    disk = Settings(h.path)
    assert [disk.get(key) for key in spatial_overlay.SIZE_KEYS] == pytest.approx((width, height, distance))


def test_capture_waits_three_frames_and_freezes_pose_when_hand_leaves(harness):
    h = harness
    vr = h.controller
    h.enter()
    h.step(0.3, trigger=True, head=pose(0.02))
    frozen = vr._shown_frame
    h.step(0.4, head=pose(0.12))
    h.inputs.pulse.assert_any_call("left", light=True)
    assert vr.pending.plane is frozen
    assert not vr.frame_surface.visible and not vr.status_surface.visible
    h.step(0.45)
    h.capture.frame_index.return_value = 101
    h.step(0.5, left=FAR)
    h.capture.capture.assert_not_called()
    h.capture.frame_index.return_value = 102
    h.step(0.55, left=FAR, head=pose(0.25, 0, 0))
    h.capture.capture.assert_not_called()
    h.capture.frame_index.return_value = 103
    h.step(0.575, left=FAR, head=pose(0.25, 0, 0))
    assert vr.status_surface.visible
    h.capture.capture.assert_called_once_with(frozen)
    assert not vr.frame_surface.visible
    h.step(0.60, left=FAR)
    assert h.translate.call_args.args[:2] == (1, ["Exit"])
    h.reply(0.7, left=FAR)
    assert vr.result_surface.visible and not vr.frame_surface.visible
    assert vr.result.capture_id == 1
    assert [block[2] for block in vr.result.blocks] == ["出口", "出口"]
    assert not np.array_equal(vr.result.blocks[0][0], vr.result.blocks[1][0])
    assert vr.result.plane is frozen
    assert h.overlay.setOverlayTransformAbsolute.call_args.args[1] == openvr.TrackingUniverseStanding


def test_viewfinder_dead_zone_hysteresis_and_slerp_preserve_laying_roll(harness):
    vr = harness.controller

    def rolled(degrees, x=0):
        transform = pose(x)
        transform[:3, :3] = axis_rotation('z', degrees)
        return transform

    dt = 0.07 * math.log(2)
    start = rolled(90)
    np.testing.assert_array_equal(vr._follow_head(start, dt), start)
    np.testing.assert_array_equal(vr._follow_head(rolled(92.1, 0.017), dt), start)
    assert not vr._follow_active
    np.testing.assert_allclose(vr._follow_head(rolled(94, 0.024), dt), rolled(92, 0.012), atol=1e-12)
    assert vr._follow_active
    np.testing.assert_allclose(vr._follow_head(rolled(94, 0.024), dt), rolled(93, 0.018), atol=1e-12)
    target = rolled(94, 0.024)
    for _ in range(8):
        settled = vr._follow_head(target, dt)
    angle, _ = spatial_overlay._rotation_delta(settled[:3, :3], target[:3, :3])
    assert math.degrees(angle) < 0.15
    assert np.linalg.norm(settled[:3, 3] - target[:3, 3]) < 0.002
    assert not vr._follow_active
    np.testing.assert_array_equal(vr._follow_head(rolled(94, 0.039), dt), settled)
    np.testing.assert_allclose(vr._follow_head(rolled(94, 0.044), dt)[:3, 3],
                               (settled[:3, 3] + (0.044, 0, 0)) / 2, atol=1e-12)
    assert vr._follow_active
    vr._hide_frame()
    assert not vr._follow_active and vr._smoothed_head is None
    vr._follow_head(start, dt)
    np.testing.assert_allclose(vr._follow_head(rolled(270), dt), rolled(180), atol=1e-12)
    vr._clear_interaction()
    assert not vr._follow_active and vr._smoothed_head is None


def test_capture_times_measure_readback_and_first_successful_show(harness, monkeypatch, caplog):
    h, vr = harness, harness.controller
    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(spatial_overlay, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    caplog.set_level('INFO', logger=spatial_overlay.__name__)
    grab = h.capture.capture.side_effect

    def capture(plane):
        clock.now = 10.08
        return grab(plane)

    def recognize(image):
        clock.now = 10.12
        return [ocr_box('private source')]

    def show(handle):
        if handle == vr.result_surface.handle:
            assert not any('Spatial result displayed' in message for message in caplog.messages)
            clock.now = 10.56

    h.capture.capture.side_effect = capture
    h.ocr.recognize.side_effect = recognize
    h.overlay.showOverlay.side_effect = show
    vr.result_surface.upload = Mock(side_effect=[False, True])
    h.enter()
    h.tap()
    job = vr.pending
    assert job.triggered_at == 10.0
    clock.now = 10.05
    h.grab()
    assert (job.captured_at, job.ocr_done_at) == (10.08, 10.12)
    assert any('hide_ms=50 capture_ms=30' in msg and 'status=captured' in msg for msg in caplog.messages)
    assert any('ocr_ms=40' in msg and 'status=submitted' in msg for msg in caplog.messages)
    capture_id, _, reply = h.translate.call_args.args
    clock.now = 10.42
    reply(True, {'capture_id': capture_id, 'translations': ['private translation'], 'api_key': 'private token'})
    clock.now = 10.50
    h.step(0.7)
    assert job.translated_at == 10.42 and not vr.result_surface.visible
    assert not any('Spatial result displayed' in msg for msg in caplog.messages)
    clock.now = 10.55
    h.step(0.8)
    h.step(0.9)
    displayed = [msg for msg in caplog.messages if msg.startswith('Spatial result displayed')]
    assert displayed == ['Spatial result displayed capture_id=1 display_ms=140 total_ms=560 ocr_mode=local placed_blocks=1']
    assert any('request_ms=300' in msg and 'status=placed' in msg for msg in caplog.messages)
    assert 'private' not in caplog.text and 'api_key' not in caplog.text and 'image_b64' not in caplog.text


@pytest.mark.parametrize("fails", [False, True])
def test_ocr_depth_resolution_places_translation_or_falls_back(harness, monkeypatch, fails):
    h = harness
    h.enter()
    h.tap()
    job = h.controller.pending
    old = job.plane
    transform = old.transform.copy()
    transform[:3, 3] *= 2.5
    resolved = CapturePlane(transform, old.width * 2.5, old.height * 2.5)
    depth = Mock(side_effect=RuntimeError("depth estimation failed")) if fails else Mock(return_value=resolved)
    monkeypatch.setattr(spatial_overlay, "estimate_depth_plane", depth)
    h.grab()
    region, plane, merged = depth.call_args.args
    assert region is job.region and plane is old and [block.text for block in merged] == ["Exit", "Exit"]
    h.reply(0.7)
    result = h.controller.result
    assert result.plane is (old if fails else resolved)
    np.testing.assert_array_equal(result.transform, result.plane.transform)
    for (quad, _, _), block in zip(result.blocks, merged, strict=True):
        np.testing.assert_allclose(quad, region.quad_on_plane(block.quad, old), atol=1e-9)


def test_three_loop_fallback_if_runtime_has_no_vsync_counter(harness):
    harness.capture.frame_index.return_value = None
    harness.enter()
    harness.tap()
    harness.step(0.45)
    harness.capture.capture.assert_not_called()
    harness.step(0.49)
    harness.capture.capture.assert_not_called()
    harness.step(0.53)
    harness.capture.capture.assert_called_once()


def test_begin_capture_prepares_mirror_after_hiding_and_before_frame_index(harness, monkeypatch):
    vr = harness.controller
    harness.complete()
    plane = vr._shown_frame
    system, compositor, mirror = Mock(), Mock(), Mock()
    factory = Mock(return_value=mirror)
    monkeypatch.setattr(spatial_capture, "MirrorCapture", factory)
    vr.capture = spatial_capture.SpatialCapture(system, compositor)
    unified, keyboard = Mock(), Mock()

    def prepare(eyes):
        assert vr.result is None
        assert not any(surface.visible for surface in (vr.result_surface, vr.frame_surface, vr.status_surface))
        unified.hide.assert_called_once()
        keyboard.hide.assert_called_once()
        system.getTimeSinceLastVsync.assert_not_called()

    def frame_index():
        assert mirror.prepare.call_args_list == [call((openvr.Eye_Left,)), call((openvr.Eye_Right,))]
        return True, 0.0, 25

    mirror.prepare.side_effect = prepare
    system.getTimeSinceLastVsync.side_effect = frame_index
    vr._begin_capture(plane, 1.0, unified=unified, keyboard=keyboard)
    factory.assert_called_once_with(system, compositor)
    assert vr.pending.frame_index == 25


def test_consecutive_captures_show_only_the_latest_translation(harness, caplog):
    h = harness
    vr = h.controller
    caplog.set_level("INFO", logger=spatial_overlay.__name__)
    h.complete()
    old = vr.result
    assert old.capture_id == 1 and vr.result_surface.visible

    def next_scene(plane):
        return crop_region(Image.new("RGBA", (640, 400), "white"),
                           EyeProjection(pose(), PROJECTION, 640, 400), plane)

    h.capture.capture.side_effect = next_scene
    h.ocr.recognize.return_value = [ocr_box("New scene source")]
    h.tap(at=1.0)
    assert vr.pending.phase == "hide" and vr.result is None and not vr.result_surface.visible
    for offset in (0, 0.025, 0.05):
        h.capture.frame_index.return_value += 1
        h.step(1.2 + offset)
        assert vr.result is None and not vr.result_surface.visible
    assert vr.pending.phase == "ocr"
    h.step(1.3)
    assert vr.pending.phase == "translate"
    assert vr.result is None and not vr.result_surface.visible
    assert h.translate.call_args.args[:2] == (2, ["New scene source"])
    h.reply(1.35, request=0)
    assert vr.pending.capture_id == 2 and vr.result is None

    h.reply(1.4, translated="New scene translation")
    assert vr.result.capture_id == 2 and vr.result_surface.visible
    assert [(source, translated) for _, source, translated in vr.result.blocks] == [
        ("New scene source", "New scene translation")
    ]
    latest = vr.result
    h.reply(1.45, request=0)
    assert vr.result is latest
    messages = caplog.messages
    crops = [message for message in messages if "status=captured" in message]
    assert len(crops) == 2
    assert "capture_id=1 ocr_mode=local crop=209x82" in crops[0]
    assert "capture_id=2 ocr_mode=local crop=209x82" in crops[1]
    assert any("boxed=1" in message and "status=submitted" in message for message in messages)
    assert any("boxed=1" in message and "status=placed" in message for message in messages)
    assert all("New scene" not in message for message in messages)


def test_superseded_and_mismatched_capture_ids_are_discarded(harness):
    h = harness
    vr = h.controller
    h.enter()
    h.tap()
    h.grab()
    h.tap(at=0.8)
    h.grab(at=1.0)
    assert h.translate.call_count == 2
    h.reply(1.2, request=0)
    assert vr.result is None
    h.reply(1.3, response_id=1)
    assert vr.result is None and vr.pending.capture_id == 2
    h.reply(1.4)
    assert vr.result.capture_id == 2


@pytest.mark.parametrize(("failure", "status"), [
    ("capture", "captureError"), ("ocr", "ocrError"), ("empty", "empty"), ("translation", "translateError"),
    ("timeout", "translateError"),
])
def test_failure_keeps_previous_result_cleared_and_restores_viewfinder(harness, caplog, failure, status):
    h = harness
    caplog.set_level("INFO", logger=spatial_overlay.__name__)
    h.complete()
    vr = h.controller
    assert vr.result.capture_id == 1 and vr.result_surface.visible
    if failure == "capture":
        h.capture.capture.side_effect = RuntimeError("read failed")
    elif failure == "ocr":
        h.ocr.recognize.side_effect = RuntimeError("private OCR diagnostic")
    elif failure == "empty":
        h.ocr.recognize.return_value = []
    h.tap(at=1.0)
    assert vr.result is None and not vr.result_surface.visible and not vr.frame_surface.visible
    h.grab(at=1.2)
    if failure == "translation":
        callback = h.translate.call_args.args[-1]
        callback(False, {"error": "private HTTP diagnostic"})
        h.step(1.4)
    elif failure == "timeout":
        h.step(vr.pending.started + spatial_overlay.JOB_TIMEOUT)
    assert vr.pending is None and vr.result is None
    assert not vr.result_surface.visible and vr.frame_surface.visible and vr.status_surface.visible
    assert vr._status == status
    assert all("private" not in message for message in caplog.messages)


def test_disable_hides_both_cancels_and_persists(harness):
    h = harness
    h.complete()
    vr = h.controller
    assert vr.frame_surface.visible and vr.result_surface.visible
    h.tap(at=1.0)
    h.grab(at=1.2)
    vr.set_enabled(False, 1.5)
    h.reply(1.6)
    assert not Settings(h.path).get("spatial_enabled")
    assert vr.result is None and vr.pending is None
    assert not vr.result_surface.visible and not vr.frame_surface.visible
    h.step(5.0)
    assert not vr.status_surface.visible


def test_screenshot_master_toggle_cancels_pending_vr_capture(harness):
    h = harness
    h.enter()
    h.tap()
    assert h.controller.pending is not None
    h.controller.step(sample(), 0.5, screenshot_enabled=False)
    assert not h.controller.enabled and h.controller.pending is None
    assert h.settings.get('spatial_enabled') is True
    h.controller.step(sample(), 0.6, screenshot_enabled=True)
    assert h.controller.enabled


def test_dashboard_suspends_input_and_cancels_hide_before_capture(harness):
    h = harness
    h.complete()
    h.tap(at=1.0)
    vr = h.controller
    vr.step(sample(), 1.2, dashboard=True)
    assert vr.pending is None and h.capture.capture.call_count == 1
    assert not vr.frame_surface.visible and not vr.result_surface.visible
    vr.step(sample(trigger=True), 3.1, dashboard=True)
    h.step(7.0, trigger=True)
    h.step(7.4)
    assert vr.enabled and vr.result is None and not vr.result_surface.visible and vr.pending is None


def test_close_releases_spatial_overlays_and_capture_device(tmp_path):
    h = Harness(tmp_path)
    h.complete()
    vr = h.controller
    vr.result.detached = True
    x, y, _ = vr.result.plane.local_to_world(vr.result.blocks[0][0].mean(axis=0))
    vr._pin_result()
    h.step(1.0, left=(x, y, -0.4))
    h.step(1.17, left=(x, y, -0.4))
    handles = {surface.handle for surface in vr.surfaces if surface.handle is not None}
    assert {vr.cursor_surface.handle, vr.pinned_surfaces[0].handle, vr.tooltip_surface.handle} <= handles
    vr.close()
    assert {call.args[0] for call in h.overlay.destroyOverlay.call_args_list} == handles
    h.capture.close.assert_called_once()


def test_ray_short_tap_shows_game_original_and_double_tap_closes(harness):
    h = harness
    h.complete()
    vr = h.controller
    hand = dict(left=(0.0, 0.0, -0.4))
    h.step(1.00, **hand)
    h.step(1.10, trigger=True, **hand)
    h.step(1.20, **hand)
    assert vr.result.original and not vr.result_surface.visible
    h.step(1.60, trigger=True, **hand)
    h.step(1.70, **hand)
    assert not vr.result.original and vr.result_surface.visible
    h.step(1.80, trigger=True, **hand)
    h.step(1.89, **hand)
    assert vr.result is None and not vr.result_surface.visible


def test_ray_hover_prefers_smaller_quad_and_only_redraws_when_block_changes(harness, monkeypatch):
    h = harness
    h.complete()
    vr = h.controller
    result = vr.result
    quad = result.blocks[0][0]
    center = quad.mean(axis=0)
    x, y = np.ptp(quad, axis=0) * 0.25
    diamond = np.array([center + delta for delta in ((0, -y), (x, 0), (0, y), (-x, 0))])
    result.blocks += ((diamond, "Small source", "Small translation"),)
    renderer = Mock(wraps=render.render_spatial_result)
    monkeypatch.setattr(render, "render_spatial_result", renderer)
    tooltip = Mock(wraps=render.render_spatial_bilingual_tooltip)
    monkeypatch.setattr(render, "render_spatial_bilingual_tooltip", tooltip)

    def aim(uv):
        x, y, _ = result.plane.local_to_world(uv)
        return (x, y, -0.45)

    h.step(1.0, left=aim(center))
    assert vr._hover_block == 2
    assert renderer.call_args.kwargs["hover_index"] == 2
    h.step(1.159, left=aim(center))
    assert not vr.tooltip_surface.visible
    h.step(1.16, left=aim(center))
    tooltip.assert_called_once_with("Small source", "Small translation", vr.language)
    surface = vr.tooltip_surface
    assert surface.visible and surface.handle != vr.result_surface.handle
    h.overlay.setOverlaySortOrder.assert_any_call(surface.handle, 24)
    h.overlay.setOverlayInputMethod.assert_any_call(surface.handle, openvr.VROverlayInputMethod_None)
    h.overlay.setOverlayFlag.assert_any_call(surface.handle, openvr.VROverlayFlags_MakeOverlaysInteractiveIfVisible, False)
    assert any(call.args[:2] == (surface.handle, openvr.TrackingUniverseStanding)
               for call in h.overlay.setOverlayTransformAbsolute.call_args_list)
    assert surface._transform[:3, 3] == pytest.approx((0, -.15, -.80))
    assert surface._size[0] == pytest.approx(.40)
    h.step(1.18, left=aim(center + (0.1 * x, 0.1 * y)))
    assert renderer.call_count == 1
    assert tooltip.call_count == 1
    h.step(1.2, left=aim(center + (0.8 * x, 0.8 * y)))
    assert vr._hover_block == 2 and tooltip.call_count == 1
    h.step(1.301, left=aim(center + (0.8 * x, 0.8 * y)))
    assert vr._hover_block == 0
    assert renderer.call_args.kwargs["hover_index"] == 0
    h.step(1.44, left=FAR)
    assert surface.visible
    h.step(1.61, left=FAR)
    assert vr._hover_block is None
    assert 0 < vr._tooltip_alpha < 1
    h.step(1.69, left=FAR)
    assert not surface.visible
    assert renderer.call_args.kwargs["hover_index"] is None

    result.detached = True
    h.step(1.7, left=aim(center), trigger=True)
    h.step(1.87, left=aim(center))
    assert result.original and vr.result_surface.visible
    assert renderer.call_args.kwargs["hover_index"] == 2
    assert surface.visible and tooltip.call_count == 3
    h.step(1.9, left=aim(center), grip=True)
    assert vr._drag is not None and vr._hover_block is None
    assert not surface.visible
    assert renderer.call_args.kwargs["hover_index"] is None


def test_ray_grip_drag_snaps_other_wrist_follows_then_returns_to_world(harness):
    h = harness
    h.complete()
    vr = h.controller
    wrist = (0.4, 0, -1.30)
    h.step(1.0, left=(0, 0, -0.80), right=wrist)
    h.step(1.1, left=(0, 0, -0.80), right=wrist, grip=True)
    assert vr.result.detached and vr.result.wrist is None
    h.step(1.2, left=(0.37, 0, -0.90), right=wrist, grip=True)
    assert vr.result.wrist == "right" and vr._result_plane(sample(right=wrist)).width == 0.25
    h.step(1.3, left=(0.37, 0, -0.90), right=wrist)
    pinned, = vr.pinned_results
    assert vr.result is None
    aimed = dict(left=(0.41, 0.075, -0.9), right=(0.41, 0, -1.30))
    h.step(1.4, **aimed)
    np.testing.assert_allclose(pinned.transform[:3, 3], (0.41, 0.075, -1.30))
    h.step(1.5, trigger=True, **aimed)
    h.step(1.6, **aimed)
    assert pinned.original and vr.pinned_surfaces[pinned.slot].visible
    h.step(1.7, grip=True, **aimed)
    h.step(1.8, left=(0.05, 0.075, -0.9), right=aimed["right"], grip=True)
    h.step(1.9, left=(0.05, 0.075, -0.9), right=aimed["right"])
    assert pinned.wrist is None and pinned.detached
    assert vr._result_plane(sample(), pinned).width == h.settings.get("spatial_width")


def _spatial_card(capture_id, z, *, detached=False, wrist=None):
    plane = CapturePlane(pose(z=z), 0.46, 0.26)
    quad = np.array(((.2, .2), (.8, .2), (.8, .8), (.2, .8)))
    return spatial_overlay.SpatialResult(capture_id, plane, ((quad, 'source', 'translation'),),
                                         plane.transform.copy(), detached=detached, wrist=wrist,
                                         wrist_local=pose(z=z) if wrist else None)


def open_reader(h, *, aim=(.20, 0, -.4)):
    # Aim outside the card's OCR quad, inside its panel.
    vr = h.controller
    h.step(0, left=aim)
    h.step(.1, left=aim, trigger=True)
    limit = max(.65, h.settings.get('spatial_trigger_tap'))
    h.step(.099 + limit, left=aim, trigger=True)
    assert vr._reader is None
    h.step(.1 + limit, left=aim, trigger=True)
    assert vr._reader.result is vr.result and vr._result_presses['left'].consumed
    h.step(.15 + limit, left=aim)
    assert not vr.result.original and not vr._last_taps and not vr._result_presses
    return .2 + limit


def test_hover_card_avoids_target_follows_independently_and_fades_up_close(harness):
    h, vr = harness, harness.controller
    result = vr.result = _spatial_card(21, -1.60)
    result.transform[1, 3] = -.30
    aim = dict(left=(0, -.30, -.35))
    h.step(0, **aim)
    h.step(.161, **aim)
    surface = vr.tooltip_surface
    assert surface.visible and abs(surface._transform[0, 3]) == pytest.approx(.22)
    assert vr._smoothed_head is None
    previous = surface._transform.copy()
    h.step(.241, head=pose(x=.01), **aim)
    assert surface._transform[0, 3] - previous[0, 3] == pytest.approx(.01 * (1-math.exp(-1)))
    result.transform[:3, 3] = (0, 0, -.54)
    for now in (.3, .35):
        h.step(now, left=(0, 0, -.35))
    assert surface.visible and vr._tooltip_alpha == pytest.approx(.5)
    h.step(.401, left=(0, 0, -.35))
    assert not surface.visible and vr._hover_block == 0


def test_reader_switch_to_another_pinned_result_and_double_click_cleanup(harness):
    h, vr = harness, harness.controller
    other = vr.result = _spatial_card(20, -1.55, detached=True)
    other.transform[0, 3] = .65
    vr._pin_result()
    original = vr.result = _spatial_card(21, -1.6)
    at = open_reader(h)
    other_aim = dict(left=(.65, 0, -.45))
    h.step(at, trigger=True, **other_aim)
    h.step(at + .81, trigger=True, **other_aim)
    assert vr._reader.result is other
    h.step(at + .82, **other_aim)
    assert not other.original and vr.result is original
    for offset, trigger in ((1, True), (1.1, False), (1.2, True), (1.3, False)):
        h.step(at + offset, trigger=trigger, **other_aim)
    assert not vr.pinned_results and vr._reader is None and not vr.tooltip_surface.visible


def test_reader_hold_stick_recenter_cooldown_and_release_lock(harness):
    h, vr = harness, harness.controller
    result = vr.result = _spatial_card(7, -1.6)
    q = result.blocks[0][0]
    result.blocks = tuple((q, f'source {i}', f'text {i}') for i in range(32))
    at = open_reader(h)
    h.inputs.pulse.assert_called_once_with('left', light=True)
    assert vr.tooltip_surface._size == (.56, .35, (1280, 800))
    np.testing.assert_allclose(vr.tooltip_surface._transform[:3, 3], (0, -.08, -.80))
    reader = vr._reader
    def stick(t, x, y, aim=(0, 0, -.4)):
        h.step(at + t, left=aim, stick=(x, y))
    stick(0, 0, -1)
    assert reader.page == 1
    stick(.31, 0, -1)
    assert reader.page == 1
    stick(.32, 0, 0)
    stick(.33, .67, -.60)
    assert reader.page == 1 and not reader.original
    anchor = reader.pages[1][0].block
    stick(.34, 1, 0)
    assert reader.original and any(l.block == anchor for l in reader.pages[reader.page])
    stick(.35, 0, 0)
    stick(.36, -1, 0)
    assert reader.original
    stick(.7, 0, 0, FAR)
    stick(.71, -1, 0)
    assert reader.original
    stick(.72, .25, 0)
    stick(.73, -.65, 0)
    assert not reader.original
    h.step(at + 1., left=(0, 0, -.4), trigger=True)
    h.step(at + 2., left=(0, 0, -.4), trigger=True)
    assert vr._reader is None and vr._result_presses['left'].consumed
    h.step(at + 2.1, left=(0, 0, -.4))
    assert vr.result is result and not result.original and not vr._last_taps


@pytest.mark.parametrize('event', ['dashboard', 'lost_head', 'capture', 'disabled', 'remove', 'evict'])
def test_reader_cleanup_hides_shared_surface_and_clears_state(harness, event):
    h, vr = harness, harness.controller
    result = vr.result = _spatial_card(8, -1.6, detached=True)
    at = open_reader(h)
    surface = vr.tooltip_surface
    assert surface in vr.surfaces and surface.visible
    if event == 'capture':
        vr._begin_capture(result.plane, at)
        for n in (1, 2):
            h.capture.frame_index.return_value += 1
            h.step(at + n / 100)
            assert not surface.visible
        h.capture.capture.assert_not_called()
        h.capture.frame_index.return_value += 1
        h.step(at + .03)
        h.capture.capture.assert_called_once()
    elif event == 'disabled':
        vr.set_enabled(False, at)
    elif event == 'remove':
        vr._remove_result(result)
    elif event == 'evict':
        vr._pin_result()
        for i in range(3):
            vr.result = _spatial_card(10+i, -2., detached=True)
            vr._pin_result()
    else:
        vr.step(sample() if event == 'dashboard' else InputFrame(), at, dashboard=event == 'dashboard')
    assert vr._reader is None and not surface.visible and not vr._result_presses


def test_hover_margin_keeps_slender_blocks_targetable_and_prefers_exact_matches(harness):
    h, vr = harness, harness.controller
    result = vr.result = _spatial_card(10, -1.0)
    narrow = np.array(((0.2, 0.49), (0.8, 0.49), (0.8, 0.50), (0.2, 0.50)))
    other = np.array(((0.2, 0.51), (0.8, 0.51), (0.8, 0.70), (0.2, 0.70)))
    result.blocks = ((narrow, 'line', 'translated line'), (other, 'other', 'translated other'))
    for now, v, expected in ((.1, .495, 0), (.2, .48, 0), (.3, .512, 0), (.401, .512, 1),
                             (.50, .40, 1), (.65, .40, None)):
        x, y, _ = result.plane.local_to_world((0.5, v))
        h.step(now, left=(x, y, -0.45))
        assert vr._hover_block == expected


def test_wrist_panel_rejects_back_ray_for_cursor_grip_and_tap(harness):
    h, vr = harness, harness.controller
    wrist = _spatial_card(1, -0.8, wrist='right')
    vr.result = wrist
    vr._pin_result()
    for now, trigger, grip in ((0, False, False), (0.1, True, False), (0.2, False, True), (0.3, False, False)):
        h.step(now, left=(0, 0, -1.1, math.pi), right=(0, 0, 0), trigger=trigger, grip=grip)
        assert vr._drag is None and not wrist.original and not vr.cursor_surface.visible
    h.step(0.4, left=(0, 0, -0.5), right=(0, 0, 0), trigger=True)
    assert vr.cursor_surface.visible
    h.step(0.5, left=(0, 0, -0.5), right=(0, 0, 0))
    assert wrist.original


def test_pinned_slots_and_cursor_survive_new_capture_and_visibility_changes(harness, monkeypatch):
    h, vr = harness, harness.controller
    world = _spatial_card(10, -1.5, detached=True)
    wrist = _spatial_card(11, -1.3, wrist='right')
    vr.result = world
    vr._pin_result()
    vr.result = wrist  # Capture also preserves a result fixed before a Grip release was observed.
    aimed = dict(left=(0, 0, -0.45), right=(0, 0, 0))
    h.step(-.07, **aimed)
    h.step(0.1, **aimed)
    assert vr.cursor_surface.visible and vr.result_surface.visible and vr.tooltip_surface.visible
    renderer = Mock(wraps=render.render_spatial_result)
    monkeypatch.setattr(render, 'render_spatial_result', renderer)
    before = vr.cursor_surface._transform.copy()
    raw_calls = h.overlay.setOverlayRaw.call_count
    h.step(0.2, **{**aimed, 'left': (0.03, 0, -0.45)})
    assert not np.array_equal(before, vr.cursor_surface._transform)
    renderer.assert_not_called()
    assert h.overlay.setOverlayRaw.call_count == raw_calls

    def pulse(side, **options):
        assert (side, options) == ('left', {'light': True}) and vr.cursor_surface.visible

    h.inputs.pulse.side_effect = pulse
    vr._begin_capture(world.plane, 0.3, capture_hand='left')
    h.inputs.pulse.assert_called_once_with('left', light=True)
    assert vr.result is None and vr.pinned_results == [world, wrist]
    pinned_surfaces = [vr.pinned_surfaces[card.slot] for card in vr.pinned_results]
    assert not any(surface.visible for surface in (*pinned_surfaces, vr.cursor_surface, vr.tooltip_surface))
    grab = h.capture.capture.side_effect

    def clean_capture(plane):
        assert not any(surface.visible for surface in (*pinned_surfaces, vr.cursor_surface, vr.tooltip_surface))
        return grab(plane)

    h.capture.capture.side_effect = clean_capture
    h.grab(0.4, **aimed)
    assert all(surface.visible for surface in pinned_surfaces)
    h.reply(0.6, **aimed)
    assert vr.result_surface.visible and vr.pinned_results == [world, wrist]
    vr.step(sample(**aimed), 0.7, dashboard=True)
    assert not any(surface.visible for surface in (*pinned_surfaces, vr.cursor_surface, vr.result_surface))
    h.step(0.8, **aimed)
    assert all(surface.visible for surface in (*pinned_surfaces, vr.cursor_surface, vr.result_surface))
    vr.set_enabled(False, 0.9)
    assert not any(surface.visible for surface in (*pinned_surfaces, vr.cursor_surface, vr.result_surface))
    assert vr.pinned_results == [world, wrist]
    managed = [*pinned_surfaces, vr.cursor_surface]
    for surface in managed:
        h.overlay.setOverlayInputMethod.assert_any_call(surface.handle, openvr.VROverlayInputMethod_None)
        h.overlay.setOverlayFlag.assert_any_call(surface.handle, openvr.VROverlayFlags_MakeOverlaysInteractiveIfVisible, False)
        h.overlay.setOverlaySortOrder.assert_any_call(surface.handle, 25 if surface is vr.cursor_surface else 19)


def test_pinned_pool_evicts_oldest_and_double_tap_closes_only_nearest(harness):
    h, vr = harness, harness.controller
    cards = [_spatial_card(i, -1.2 + i * .12, detached=True) for i in range(1, 5)]
    aimed = dict(left=(0, 0, -0.4), right=None)
    for index, result in enumerate(cards):
        vr.result = result
        vr._pin_result()
        h.step(index * .1, **aimed)
        if index == 0:
            oldest_handle = vr.pinned_surfaces[result.slot].handle
    assert vr.pinned_results == cards[1:]
    assert vr.pinned_surfaces[cards[3].slot].handle == oldest_handle
    h.overlay.hideOverlay.assert_any_call(oldest_handle)
    vr.result = _spatial_card(9, -0.9)
    h.step(1.0, **aimed)
    h.step(1.1, trigger=True, **aimed)
    h.step(1.2, **aimed)
    assert cards[3].original and not vr.result.original and not cards[2].original
    h.step(1.3, trigger=True, **aimed)
    h.step(1.4, **aimed)
    assert vr.pinned_results == cards[1:3] and vr.result.capture_id == 9
    assert not vr.pinned_surfaces[0].visible and vr.result_surface.visible
    h.step(1.5, left=FAR, right=None)
    assert not vr.cursor_surface.visible


def test_calibrated_ray_preserves_ear_capture_and_grip_movement(harness):
    h = harness
    pitch = -18.0
    h.settings.set("ray_pitch_offset", pitch)
    h.complete()
    h.capture.capture.assert_called_once()
    vr = h.controller
    result = vr.result
    original = result.transform.copy()
    center = result.blocks[0][0].mean(axis=0)
    x, y, z = result.plane.local_to_world(center)
    depth = 0.7
    aim = (x, y - depth * math.tan(math.radians(pitch)), z + depth)
    h.step(1.0, left=aim)
    assert vr._hover_block == 0
    h.step(1.1, left=aim, grip=True)
    assert vr._drag is not None
    motion = (0.12, 0.08, 0.03)
    moved = tuple(np.asarray(aim) + motion)
    h.step(1.2, left=moved, grip=True)
    h.step(1.3, left=moved)
    assert vr._drag is None
    np.testing.assert_allclose(result.transform, pose(*motion) @ original, atol=1e-12)


def test_settings_screenshot_action_shares_settings_and_controller(harness):
    from vr_overlay.main import OverlayApp

    h = harness
    app = OverlayApp.__new__(OverlayApp)
    app.link, app.settings, app.spatial, app.unified = Mock(), h.settings, h.controller, Mock()
    app.link.snapshot.return_value = {"toggles": {"screenshot": True}}
    view = render.unified_view({}, "en", 1, 0, 0, settings_open=True, settings_data=h.settings.data)
    toggle, = [rect[-1] for rect in view["hits"] if rect[-1] == ("toggle_lane", "screenshot")]
    app.on_action(toggle)
    assert not app.spatial.enabled and not Settings(h.path).get("spatial_enabled")
    app.link.set_toggles.assert_called_once_with(screenshot=False)
    app.on_action(toggle)
    assert app.spatial.enabled and Settings(h.path).get("spatial_enabled")
    app.link.set_toggles.assert_called_with(screenshot=True)


def test_cloud_capture_scales_back_and_places_fallback_cards(harness, monkeypatch, caplog):
    h = harness
    vr = h.controller
    vr.ocr_provider = "cloud"
    width, height = 2000, 1249
    projection = EyeProjection(pose(), PROJECTION, width, height)
    region = spatial_capture.CapturedRegion(Image.new("RGBA", (width, height), "black"), (0, 0), projection)
    h.capture.capture.side_effect = lambda _: region
    depth = Mock(side_effect=lambda region, plane, boxes: plane)
    monkeypatch.setattr(spatial_overlay, "estimate_depth_plane", depth)
    caplog.set_level("INFO", logger=spatial_overlay.__name__)
    h.enter()
    h.tap()
    h.grab()
    capture_id, payload, callback = h.translate.call_args.args
    assert capture_id == 1 and max(payload["width"], payload["height"]) == 1600
    with Image.open(BytesIO(base64.b64decode(payload["image_b64"]))) as uploaded:
        assert uploaded.mode == "RGB" and uploaded.size == (payload["width"], payload["height"])
    expected_uv = np.array(((.28, .29), (.45, .29), (.45, .37), (.28, .37)))
    expected_pixels = projection.project(vr.pending.plane.local_to_world(expected_uv))
    scale = np.array((width / payload["width"], height / payload["height"]))
    items = [
        {"quad": (expected_pixels / scale).tolist(), "text": "private-placed", "translation": "placed"},
        {"quad": None, "text": "private-first", "translation": "first"},
        {"quad": [[1, 1]] * 4, "text": "private-second", "translation": "second"},
    ]
    vr.ocr_provider = "local"  # An in-flight result keeps the route chosen at capture time.
    callback(True, {"capture_id": 999, "items": items})
    h.step(.65)
    assert vr.result is None and vr.pending.phase == "translate"
    callback(True, {"capture_id": capture_id, "items": items, "_http_status": 200})
    h.step(.7)
    h.step(.72)
    h.ocr.recognize.assert_not_called()
    boxes = depth.call_args.args[2]
    assert len(boxes) == 1 and np.allclose(boxes[0].quad, expected_pixels)
    real, first, second = vr.result.blocks
    assert vr.result.boxed_count == 1
    assert np.allclose(real[0], expected_uv)
    assert [first[2], second[2]] == ["first", "second"] and first[0][2][1] < second[0][0][1]
    assert second[0].min() >= 0 and second[0].max() <= 1
    for fallback in (first[0], second[0]):
        assert (fallback[:, 1].min() > real[0][:, 1].max()
                or fallback[:, 1].max() < real[0][:, 1].min()
                or fallback[:, 0].min() > real[0][:, 0].max()
                or fallback[:, 0].max() < real[0][:, 0].min())
    assert any("boxed=1 unboxed=2" in msg and "http_status=200" in msg and "ocr_ms=- request_ms=" in msg
               for msg in caplog.messages)
    assert "private-" not in caplog.text and payload["image_b64"] not in caplog.text


@pytest.mark.parametrize("ok, response, expected", [
    (True, {"items": []}, "empty"),
    (False, {"_http_status": 502, "error_code": "ocr_upstream_failed", "message": "private error"}, "ocrError"),
])
def test_cloud_capture_empty_or_fixed_error(harness, caplog, ok, response, expected):
    h = harness
    h.controller.ocr_provider = "cloud"
    h.enter()
    h.tap()
    h.grab()
    capture_id, _, callback = h.translate.call_args.args
    caplog.set_level("INFO", logger=spatial_overlay.__name__)
    callback(ok, {"capture_id": capture_id, **response})
    h.step(.7)
    assert h.controller.result is None and h.controller._status == expected
    assert "private error" not in caplog.text
    if not ok:
        assert "http_status=502 error_code=ocr_upstream_failed" in caplog.text


def test_settings_ocr_control_posts_and_synchronizes(harness, service, monkeypatch):
    from ui import app as ui
    from vr_overlay.main import OverlayApp

    client = service[0]
    link = MainLink(udp_port=0)
    initial = ui._vr_payload()
    link._receive_payload(initial)
    app = OverlayApp.__new__(OverlayApp)
    app.link, app.spatial, app.settings, app.unified = link, harness.controller, harness.settings, Mock()
    view = render.unified_view(initial, "en", 1, 0, 0, settings_open=True, settings_data=app.settings.data)
    action, = [rect[-1] for rect in view["hits"] if rect[-2] == "spatial_ocr_provider"]
    assert action == ("spatial_ocr_provider", "local")
    posted = threading.Event()

    def request(path, body, **_):
        response = client.post(path, json=body)
        posted.set()
        return response.status_code == 200, response.json

    monkeypatch.setattr(link, "request", request)
    app.on_action(action)
    assert link.snapshot()["spatial"]["ocr_provider"] == "local"
    worker = threading.Thread(target=link._self_action_loop, daemon=True)
    worker.start()
    try:
        assert posted.wait(3)
        assert client.get("/api/status").json["spatial"]["ocr_provider"] == "local"
        udp = ui._vr_payload()
        assert udp["config_applied_at_ms"] > initial["config_applied_at_ms"]
        link._receive_payload(udp)
        view = render.unified_view(link.snapshot(), "en", 1, 0, 0, settings_open=True, settings_data=app.settings.data)
        assert ("spatial_ocr_provider", "cloud") in [rect[-1] for rect in view["hits"]]
        bad = client.post("/api/spatial-ocr-provider", json={"ocr_provider": "local"},
                          headers={"Origin": "https://example.com"})
        assert bad.status_code == 403 and "Access-Control-Allow-Origin" not in bad.headers
        assert client.post("/api/spatial-ocr-provider", json={"ocr_provider": "bad"}).status_code == 400
    finally:
        link.stop()
        worker.join(3)


@pytest.mark.parametrize('confirmation', ['udp', 'http'])
def test_world_ocr_provider_survives_expired_snapshot(monkeypatch, confirmation):
    from vr_overlay import link as link_module
    from vr_overlay.main import OverlayApp

    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(link_module, 'time', SimpleNamespace(time=lambda: clock.now))
    link = MainLink(udp_port=0)
    app = OverlayApp.__new__(OverlayApp)
    app.link, app.settings = link, Settings(None)
    app.inputs, app.unified, app.spatial = Mock(), Mock(), Mock()
    app.inputs.poll.return_value = sample()
    app.spatial.hiding_for_capture = False
    app.self_history, app.others_history = [], []
    try:
        app._world_frame(False, 0)
        assert app.spatial.ocr_provider == 'cloud' and link.last_spatial_ocr_provider is None
        if confirmation == 'udp':
            link._receive_payload({'spatial': {'ocr_provider': 'local'}})
        else:
            link._receive_payload({'spatial': {'ocr_provider': 'cloud'}})
            link.set_spatial_ocr_provider('local')
            assert link.last_spatial_ocr_provider == 'cloud'
            link._receive_payload({'spatial': 'invalid'})
            assert link.snapshot()['spatial']['ocr_provider'] == 'local'

            def request(path, body, **kwargs):
                assert path == '/api/spatial-ocr-provider' and body == {'ocr_provider': 'local'}
                link._stop.set()
                return True, {}

            monkeypatch.setattr(link, 'request', request)
            link._self_action_loop()
        assert link.last_spatial_ocr_provider == 'local'
        app._world_frame(False, 1)
        assert app.spatial.ocr_provider == 'local'
        clock.now += 4.0
        assert link.snapshot() == {}
        app._world_frame(False, 2)
        assert app.spatial.ocr_provider == 'local'
        for payload in ({'spatial': {'ocr_provider': 'invalid'}}, {}, {'spatial': None}):
            link._receive_payload(payload)
            app._world_frame(False, 3)
            assert app.spatial.ocr_provider == link.last_spatial_ocr_provider == 'local'
        link._receive_payload({'spatial': {'ocr_provider': 'cloud'}})
        app._world_frame(False, 4)
        assert app.spatial.ocr_provider == link.last_spatial_ocr_provider == 'cloud'
    finally:
        link.stop()


def test_async_spatial_link_does_not_use_dashboard_queue_or_udp():
    entered, unblocked = threading.Event(), threading.Event()
    result = Future()

    def request(path, body, timeout):
        entered.set()
        assert unblocked.wait(3)
        assert path == "/api/vr/spatial-translate"
        if "image_b64" in body:
            assert body == {"capture_id": 13, "image_b64": "fixture", "width": 100, "height": 100}
            return False, {"_http_status": 502, "error_code": "ocr_upstream_failed"}
        assert body == {"capture_id": 12, "blocks": ["Exit"]}
        return True, {"capture_id": body["capture_id"], "translations": ["出口"]}

    link = MainLink.__new__(MainLink)
    link._spatial = SpatialTranslationLink(request)
    link._spatial.start()
    try:
        link.spatial_translate(12, ("Exit",), lambda ok, data: result.set_result((ok, data)))
        assert entered.wait(3) and not result.done()
        unblocked.set()
        assert result.result(timeout=3) == (True, {"capture_id": 12, "translations": ["出口"]})
        image = Future()
        link.spatial_translate(13, {"image_b64": "fixture", "width": 100, "height": 100},
                               lambda ok, data: image.set_result((ok, data)))
        assert image.result(timeout=3) == (False, {"_http_status": 502, "error_code": "ocr_upstream_failed"})
    finally:
        unblocked.set()
        link._spatial.stop()


def test_probe_help_keeps_openvr_uninitialized(monkeypatch, capsys):
    init = Mock(side_effect=AssertionError("SteamVR must stay off"))
    monkeypatch.setattr(openvr, "init", init)
    with pytest.raises(SystemExit, match="0"):
        probe_main(["--help"])
    assert "--backend {mock,http}" in capsys.readouterr().out
    init.assert_not_called()



@pytest.fixture
def service(monkeypatch):
    import app_state
    import spatial_translation
    import streaming_translation
    from streaming_translation import pipeline
    from ui import app as ui

    calls = []
    voice_state = Mock(return_value=None)
    runtime = spatial_translation.SpatialTranslationRuntime(ui._config_write_lock)
    factory = Mock(return_value=SimpleNamespace(close=Mock()))

    def translate(translator, text, target, **kwargs):
        calls.append((text, target, kwargs))
        return f"[{target}] {text}"

    monkeypatch.setattr(streaming_translation, "translate_with_backend", translate)
    monkeypatch.setattr(pipeline, "build_spatial_translator", factory)
    monkeypatch.setattr(ui, "spatial_runtime", runtime)
    monkeypatch.setattr(ui, "service_loop", None)
    monkeypatch.setattr(ui, "_get_service_lifecycle", lambda: "stopped")
    monkeypatch.setattr(app_state, "get_state", voice_state)
    monkeypatch.setattr(spatial_translation.config, "SPATIAL_TARGET_LANGUAGE", "ja")
    monkeypatch.setattr(spatial_translation.config, "SPATIAL_OCR_PROVIDER", "cloud")
    monkeypatch.setattr(spatial_translation.config, "SCREEN_OCR_API_KEY", "")
    monkeypatch.setattr(spatial_translation.config, "API_MODE", "custom")
    try:
        yield ui.app.test_client(), voice_state, calls, factory
    finally:
        runtime.close()


def test_flask_spatial_blocks_cold_start_without_voice(service):
    from ui import app as ui

    client, voice_state, calls, factory = service
    assert ui.service_loop is None and ui.spatial_runtime._loop is None
    assert ui._get_service_lifecycle() == "stopped"
    assert client.post("/api/spatial-ocr-provider", json={"ocr_provider": "local"}).status_code == 200
    response = client.post("/api/vr/spatial-translate", base_url="http://127.0.0.1:5001",
                           headers={"Origin": "http://127.0.0.1:5001"},
                           json={"capture_id": 12, "blocks": ["Hello", "Exit"]})
    assert response.status_code == 200
    assert response.json == {"capture_id": 12, "target_lang": "ja", "translations": ["[ja] Hello", "[ja] Exit"]}
    voice_state.assert_not_called()
    factory.assert_called_once()
    assert {call[0] for call in calls} == {"Hello", "Exit"}
    assert all(not call[2]["include_history"] and not call[2]["record_history"] for call in calls)


def _image_request(capture_id=1, *, size=(640, 240), format="JPEG"):
    buf = BytesIO()
    Image.new("RGB", size, "white").save(buf, format)
    return dict(capture_id=capture_id, image_b64=base64.b64encode(buf.getvalue()).decode("ascii"),
                width=size[0], height=size[1])


def _mock_ocr_transport(monkeypatch, handler):
    import httpx
    import spatial_translation as spatial

    original = spatial.CloudOcrClient

    class MockOcrClient(original):
        def __init__(self, settings, proxy):
            super().__init__(settings, proxy)
            headers = self.client.headers
            self.client.close()
            self.client = httpx.Client(headers=headers, transport=httpx.MockTransport(handler))

    monkeypatch.setattr(spatial, "CloudOcrClient", MockOcrClient)


def _ocr_reply(content, *, native=False):
    result = {"choices": [{"message": {"content": content}}]}
    return {"output": result} if native else result


def test_flask_spatial_image_cold_start_with_boxes_and_plain_text(service, monkeypatch):
    import config
    import httpx
    from ui import app as ui

    client, voice_state, calls, _ = service
    monkeypatch.setattr(config, "API_MODE", "bailian")
    monkeypatch.setattr(config, "DASHSCOPE_API_KEY", "credential-fixture")
    monkeypatch.setattr(config, "SCREEN_OCR_BASE_URL", config.DEFAULT_SCREEN_OCR_BASE_URL)
    monkeypatch.setattr(config, "SCREEN_OCR_MODEL", "qwen-vl-ocr-latest")
    payload = _image_request()

    def recognize(request):
        assert request.url.path.endswith("/multimodal-generation/generation")
        assert request.headers["authorization"].endswith(config.DASHSCOPE_API_KEY)
        body = json.loads(request.content)
        assert body["model"] == "qwen-vl-ocr"
        assert body["parameters"]["ocr_options"]["task"] == "advanced_recognition"
        assert body["input"]["messages"][0]["content"][0]["image"].endswith(payload["image_b64"])
        return httpx.Response(200, json=_ocr_reply([{"ocr_result": {"words_info": [
            {"text": "Enter", "location": [10, 10, 56, 10, 56, 30, 10, 30]},
            {"text": "Room", "rotate_rect": [83, 20, 42, 20, 90]},
            {"text": "Read me", "location": [0, 0, 1, 1]},
            {"text": "Exit", "rotate_rect": [140, 140, 50, 20, 78]},
            {"text": "Exit", "location": [215, 200, 269, 199, 270, 215, 217, 215]},
            {"text": "AFK"},
            {"text": "   "},
        ]}}], native=True))

    _mock_ocr_transport(monkeypatch, recognize)
    assert ui.spatial_runtime._loop is None and ui.service_loop is None
    response = client.post("/api/vr/spatial-translate", json=payload)
    assert response.status_code == 200
    items = response.json["items"]
    assert [item["text"] for item in items] == ["Enter Room", "Read me", "Exit", "Exit"]
    assert items[1]["quad"] is None
    assert items[2]["quad"] != items[3]["quad"]
    assert items[2]["translation"] == items[3]["translation"]
    assert sorted(text for text, *_ in calls) == ["Enter Room", "Exit", "Read me"]
    assert config.SCREEN_OCR_MODEL == "qwen-vl-ocr-latest"
    voice_state.assert_not_called()


def test_ocr_location_rotate_rect_and_custom_coordinate_formats():
    from spatial_translation import parse_ocr_response

    reference = [{"text": "Horizontal", "location": [331, 139, 465, 139, 465, 166, 331, 166]},
                 {"text": "Tilted", "location": [52, 54, 250, 57, 249, 106, 52, 103]}]
    rotated = [{"text": "Horizontal", "rotate_rect": [398, 153, 134, 27, 90]},
               {"text": "Tilted", "rotate_rect": [150, 80, 49, 197, -89]}]
    parse_native = lambda items: parse_ocr_response({"words_info": items}, 640, 240, native=True)
    for expected, actual in zip(parse_native(reference), parse_native(rotated), strict=True):
        assert np.allclose(expected.quad, actual.quad, atol=2)
    assert parse_native([{"text": "Angled", "rotate_rect": [150, 80, 60, 20, 75]}])[0].quad[1][1] < 80

    content = {"blocks": [
        {"text": "normalized", "bbox_2d": [100, 100, 400, 200]},
        {"text": "pixels", "bbox_2d": [40, 22, 220, 51], "coordinate_space": "pixels"},
        {"text": "wide image pixels", "bbox_2d": [925, 45, 1100, 75]},
        {"text": "quad", "quad": [[500, 30], [400, 30], [400, 10], [500, 10]]},
        {"text": "broken", "quad": [[0, 0], [3, 0], [2, 1], [0, float("inf")]]},
    ]}
    items = parse_ocr_response(_ocr_reply("```json\n" + json.dumps(content) + "\n```"), 1500, 300)
    assert items[0].quad == ((150, 30), (600, 30), (600, 60), (150, 60))
    assert items[1].quad[0] == (40, 22) and items[2].quad[1] == (1100, 45)
    assert items[3].quad == ((400, 10), (500, 10), (500, 30), (400, 30))
    assert items[4].quad is None


def test_ocr_native_fallback_empty_and_sanitized_upstream_errors(service, monkeypatch, caplog):
    import config
    import httpx
    from ui import app as ui

    client, _, calls, factory = service
    path = "/api/vr/spatial-translate"
    payload = _image_request()
    response = client.post(path, json=payload)
    assert response.status_code == 409 and response.json["error_code"] == "ocr_not_configured"
    monkeypatch.setattr(config, "SCREEN_OCR_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
    monkeypatch.setattr(config, "SCREEN_OCR_MODEL", "qwen3.5-ocr")
    monkeypatch.setattr(config, "SCREEN_OCR_API_KEY", "credential-fixture")
    private_text = "private supplier diagnostic"
    status = 400
    reply = _ocr_reply('{"blocks":[]}')
    attempts = []

    def recognize(request):
        body = json.loads(request.content)
        assert body["model"] == "qwen-vl-ocr"
        attempts.append(request.url.path)
        if request.url.path.endswith("/generation"):
            return httpx.Response(status, json={"error": private_text + config.SCREEN_OCR_API_KEY})
        return httpx.Response(200, json=reply)

    _mock_ocr_transport(monkeypatch, recognize)
    caplog.set_level("DEBUG")
    empty = client.post(path, json=payload)
    assert empty.status_code == 200 and empty.json["items"] == []
    assert attempts[-1] == "/compatible-mode/v1/chat/completions"
    factory.assert_not_called()
    assert not calls

    reply = _ocr_reply("Welcome\n\nAFK\n[EXIT]")
    plain = client.post(path, json=payload)
    assert [item["text"] for item in plain.json["items"]] == ["Welcome", "[EXIT]"]
    assert all(item["quad"] is None for item in plain.json["items"])

    status = 429
    failed = client.post(path, json=payload)
    assert failed.status_code == 502 and failed.json["error_code"] == "ocr_upstream_failed"
    diagnostics = caplog.text + failed.get_data(as_text=True)
    for value in (private_text, config.SCREEN_OCR_API_KEY, payload["image_b64"], "Welcome", "[ja] Welcome"):
        assert value not in diagnostics
    assert "http_status=502 error_code=ocr_upstream_failed" in caplog.text
    ui.spatial_runtime.close()


def test_spatial_image_protocol_limits(service):
    import io

    client, _, calls, factory = service
    path = "/api/vr/spatial-translate"
    payload = _image_request()
    invalid = [
        {**payload, "blocks": ["both"]}, {**payload, "width": True},
        {**payload, "width": payload["width"] + 1}, {**payload, "height": 2049},
        {**payload, "width": 2048, "height": 2048}, {**payload, "image_b64": "bad=JPEG"},
        {**payload, "image_b64": "AAAA"}, _image_request(format="PNG"),
        {**payload, "image_b64": payload["image_b64"][:100]},
    ]
    for body in invalid:
        response = client.post(path, json=body)
        assert response.status_code == 400 and response.json["error_code"] == "invalid_request"
    oversized = {**payload, "image_b64": base64.b64encode(bytes(2 * 1024**2 + 1)).decode("ascii")}
    assert client.post(path, json=oversized).status_code == 413
    assert client.post(path, data=b" " * (3 * 1024**2 + 1), content_type="application/json").status_code == 413
    stream = io.BytesIO(b" " * (3 * 1024**2 + 1))
    assert client.post(path, content_type="application/json", environ_overrides={
        "wsgi.input": stream, "wsgi.input_terminated": True, "CONTENT_LENGTH": "",
    }).status_code == 413
    assert not calls
    factory.assert_not_called()


@pytest.mark.parametrize("options", [
    {"environ_overrides": {"REMOTE_ADDR": "192.0.2.20"}},
    {"base_url": "http://arbitrary.example:5001"},
    {"headers": {"Host": "localhost:bad"}},
    {"headers": {"Origin": "https://localhost"}},
    {"headers": {"Origin": "http://localhost:5001"}},
    {"headers": {"Origin": "null"}},
    {"headers": {"Sec-Fetch-Site": "cross-site"}},
    {"headers": {"Origin": "http://localhost/read"}},
])
def test_flask_spatial_route_rejects_nonlocal_host_or_origin(service, options):
    client, _, calls, _ = service
    response = client.post("/api/vr/spatial-translate", json={"capture_id": 1, "blocks": ["Exit"]}, **options)
    assert response.status_code == 403
    assert "Access-Control-Allow-Origin" not in response.headers
    assert not calls


@pytest.mark.parametrize("payload", [
    None, [], {"capture_id": True, "blocks": ["X"]}, {"capture_id": 0, "blocks": ["X"]},
    {"capture_id": 1, "blocks": []}, {"capture_id": 1, "blocks": ["   "]},
    {"capture_id": 1, "blocks": [42]}, {"capture_id": 1, "blocks": ["X" * 2001]},
    {"capture_id": 1, "blocks": ["X"] * 65}, {"capture_id": 1, "blocks": ["X" * 2000] * 9},
])
def test_flask_spatial_route_validates_batch(payload, service):
    client, _, calls, _ = service
    response = client.post("/api/vr/spatial-translate", data=json.dumps(payload), content_type="application/json")
    assert response.status_code == 400
    assert not calls


def test_flask_route_size_mime_and_removed_endpoint(service):
    client, _, calls, _ = service
    path = "/api/vr/spatial-translate"
    assert client.post(path, data=b"invalid").status_code == 415
    assert client.post(path, data=b"[" * (100 * 1024), content_type="application/json").status_code == 413
    assert client.post(path, json={"capture_id": 1, "image_b64": "invalid"}).json["error_code"] == "invalid_request"
    assert client.post("/api/screen-translate", json={}).status_code == 404
    assert not calls


def test_spatial_translation_survives_last_voice_mode_stop_and_skips_same_language(service, monkeypatch):
    import main
    import spatial_translation
    from ui import app as ui

    client, voice_state, calls, factory = service
    detector = SimpleNamespace(detect=lambda text: {"language": "ja" if text == "出口" else "en"})
    monkeypatch.setattr(spatial_translation, "_build_detector", Mock(return_value=detector))
    lifecycle = {"value": "running"}
    monkeypatch.setattr(ui, "_get_service_lifecycle", lambda: lifecycle["value"])
    stop = Mock(side_effect=lambda *_: lifecycle.update(value="stopped"))
    monkeypatch.setattr(main, "submit_mode_action", stop)
    payload = {"capture_id": 4, "blocks": ["Exit", "出口"]}
    response = client.post("/api/vr/spatial-translate", json=payload)
    assert response.json == {"capture_id": 4, "target_lang": "ja", "translations": ["[ja] Exit", "出口"]}
    assert client.post("/api/modes/stop", json={"modes": ["self"]}).json["lifecycle"] == "stopped"
    stop.assert_called_once_with("stop", ["self"])
    assert client.post("/api/vr/spatial-translate", json=payload).status_code == 200
    assert ui.service_loop is None
    factory.assert_called_once()
    voice_state.assert_not_called()
    assert [text for text, _, _ in calls] == ["Exit", "Exit"]


@pytest.mark.parametrize("reason", ["backend_error", "missing_model", "missing_key"])
def test_flask_spatial_translation_readiness_error(service, reason, monkeypatch):
    import config
    from streaming_translation import pipeline

    client, _, calls, factory = service
    if reason == "backend_error":
        factory.side_effect = ValueError("private details")
    else:
        monkeypatch.setattr(pipeline.build_spatial_translator, "side_effect", lambda cfg: pipeline._build_api(
            pipeline.OpenRouterAPI, cfg,
        ))
        monkeypatch.setattr(pipeline, "get_terminology_manager", Mock())
        monkeypatch.setattr(config, "TRANSLATION_API_TYPE", "openrouter_streaming")
        monkeypatch.setattr(config, "OPENAI_API_KEY", "")
        monkeypatch.setattr(config, "LLM_API_KEY", "test-only" if reason == "missing_model" else "")
        monkeypatch.setattr(config, "LLM_MODEL", "" if reason == "missing_model" else "example-model")
    response = client.post("/api/vr/spatial-translate", json={"capture_id": 2, "blocks": ["Exit"]})
    assert response.status_code == 409
    assert response.json["error_code"] == "translator_not_ready"
    assert "private details" not in response.get_data(as_text=True)
    assert not calls


@pytest.mark.parametrize("payload, language", [
    ({"screen_translation": {"target_language": "jp", "enabled": True}}, "ja"),
    ({"SCREEN_TARGET_LANGUAGE": "en"}, "en"),
    ({"spatial": {"target_language": "ko"}, "SCREEN_TARGET_LANGUAGE": "en"}, "ko"),
    ({"SPATIAL_TARGET_LANGUAGE": "fr", "screen_translation": {"target_language": "en"}}, "fr"),
])
def test_apply_spatial_language_config_and_snapshots(payload, language, monkeypatch):
    import config
    from ui import app as ui

    monkeypatch.setattr(ui, "_get_service_lifecycle", lambda: "stopped")
    snapshot = ui._snapshot_runtime_config()
    try:
        client = ui.app.test_client()
        assert client.post("/api/config", json=payload).json["success"]
        assert config.SPATIAL_TARGET_LANGUAGE == language
        assert client.get("/api/config").json["spatial"]["target_language"] == language
        expected = {"target_language": language, "ocr_provider": config.SPATIAL_OCR_PROVIDER}
        assert client.get("/api/status").json["spatial"] == expected
        assert ui._vr_payload()["spatial"] == expected
        for route in ("/api/spatial-target-language", "/api/screen-target-language"):
            assert client.post(route, json={"target_language": "cn"}).json["target_language"] == "zh-CN"
            assert client.get("/api/status").json["spatial"]["target_language"] == "zh-CN"
    finally:
        ui._restore_runtime_config(snapshot)


def test_spatial_target_language_cli_and_module_fallback(monkeypatch):
    import config
    import spatial_translation
    from ui import app as ui

    snapshot = ui._snapshot_runtime_config()
    try:
        monkeypatch.delenv("SPATIAL_TARGET_LANGUAGE", raising=False)
        monkeypatch.setenv("SCREEN_TARGET_LANGUAGE", "jp")
        config.apply_cli_env()
        assert spatial_translation.spatial_target_language() == "ja"
        monkeypatch.setenv("SPATIAL_TARGET_LANGUAGE", "ko")
        config.apply_cli_env()
        assert spatial_translation.spatial_target_language() == "ko"
        monkeypatch.setattr(config, "SPATIAL_TARGET_LANGUAGE", "")
        monkeypatch.setattr(config, "SCREEN_TARGET_LANGUAGE", "fr", raising=False)
        assert spatial_translation.spatial_target_language() == "fr"
        monkeypatch.setattr(config, "SCREEN_TARGET_LANGUAGE", "")
        assert spatial_translation.spatial_target_language() == "zh-CN"
    finally:
        ui._restore_runtime_config(snapshot)


def test_translation_limits_workers_across_batches(service, monkeypatch):
    import spatial_translation
    import streaming_translation
    from ui import app as ui

    lock = threading.Lock()
    active = peak = 0

    def backend(translator, text, target, **kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.025)
        with lock:
            active -= 1
        return text.upper()

    monkeypatch.setattr(streaming_translation, "translate_with_backend", backend)
    futures = [ui.spatial_runtime.submit(blocks=["a", "b", "c"], deadline=time.monotonic() + 5)
               for _ in range(4)]
    results = [future.result(timeout=5) for future in futures]
    assert peak == spatial_translation.TRANSLATE_CONCURRENCY
    assert results[0] == ("ja", {"translations": ["A", "B", "C"]})
    service[3].assert_called_once()


def test_timed_out_batches_hold_slots_until_the_workers_return(service, monkeypatch):
    import spatial_translation
    import streaming_translation
    from ui import app as ui

    limit = spatial_translation.TRANSLATE_CONCURRENCY
    first_started, release, second_started = (threading.Event() for _ in range(3))
    lock = threading.Lock()
    active = 0

    def backend(translator, text, target, **kwargs):
        nonlocal active
        if text == "first":
            with lock:
                active += 1
                if active == limit:
                    first_started.set()
            assert release.wait(5)
        else:
            second_started.set()
        return text

    monkeypatch.setattr(streaming_translation, "translate_with_backend", backend)

    runtime = ui.spatial_runtime
    first = runtime.submit(blocks=["first"] * limit, deadline=time.monotonic() + .7)
    try:
        assert first_started.wait(.65)
        with pytest.raises(spatial_translation.SpatialError, match="deadline_exceeded"):
            first.result(timeout=2)
        second = runtime.submit(blocks=["second"], deadline=time.monotonic() + 3)
        assert not second_started.wait(.15)
    finally:
        release.set()
    assert second.result(timeout=3)[1]["translations"] == ["second"]


def test_spatial_config_changes_retire_clients_after_inflight_ocr(service, monkeypatch):
    import config
    import spatial_translation as spatial
    import streaming_translation
    from ui import app as ui

    client, _, _, factory = service
    monkeypatch.setattr(config, "TRANSLATION_API_TYPE", "openrouter")
    monkeypatch.setattr(config, "LLM_API_KEY", "fixture-one")
    monkeypatch.setattr(config, "SCREEN_OCR_API_KEY", "fixture-ocr-one")
    monkeypatch.setattr(config, "LLM_MODEL", "translate-v1")
    monkeypatch.setattr(config, "SCREEN_OCR_BASE_URL", "https://ocr.example/v1")
    monkeypatch.setattr(config, "SCREEN_OCR_MODEL", "vision-v1")
    proxy = {"https": "http://proxy-one:8080"}
    monkeypatch.setattr(spatial.proxy_detector, "refresh_system_proxy_env", lambda: dict(proxy))
    started, release = threading.Event(), threading.Event()
    built, ocr_clients = [], []

    def build(cfg):
        translator = SimpleNamespace(model=cfg.llm_model, proxy=cfg.proxy_url,
                                     first_key=cfg.llm_api_key == "fixture-one", close=Mock())
        built.append(translator)
        return translator

    factory.side_effect = build

    class FakeOcr:
        def __init__(self, settings, proxy_url):
            self.model, self.proxy = settings.model, proxy_url
            self.first_key = settings.key == "fixture-ocr-one"
            self.close = Mock()
            ocr_clients.append(self)

        def recognize(self, *_):
            if self.model == "vision-v1":
                started.set()
                assert release.wait(5)
            return 200, [spatial.OcrItem("sign")]

    monkeypatch.setattr(spatial, "CloudOcrClient", FakeOcr)
    monkeypatch.setattr(streaming_translation, "translate_with_backend",
                        lambda backend, *_args, **_kwargs: backend.model)
    runtime = ui.spatial_runtime
    path = "/api/vr/spatial-translate"
    # Warm the translator before starting a request that holds the old generation.
    assert client.post(path, json={"capture_id": 1, "blocks": ["sign"]}).status_code == 200
    with ThreadPoolExecutor(max_workers=2) as workers:
        old = workers.submit(ui.app.test_client().post, path, json=_image_request(2))
        try:
            assert started.wait(3)
            response = client.post("/api/config", json={
                "api_keys": {"llm": "fixture-two", "screen_ocr": "fixture-ocr-two"},
                "translation": {"llm_model": "translate-v2"},
                "spatial": {"ocr_model": "vision-v2"},
            })
            assert response.json["success"]
            fresh = client.post(path, json=_image_request(3))
            assert fresh.json["items"][0]["translation"] == "translate-v2"
            built[0].close.assert_not_called()
            ocr_clients[0].close.assert_not_called()
            assert [entry.first_key for entry in built] == [True, False]
            assert [entry.first_key for entry in ocr_clients] == [True, False]
            proxy["https"] = "http://proxy-two:8080"
            assert client.post(path, json=_image_request(4)).status_code == 200
            assert [entry.proxy for entry in built] == ["http://proxy-one:8080"] * 2 + ["http://proxy-two:8080"]
            assert [entry.proxy for entry in ocr_clients] == [entry.proxy for entry in built]
            built[0].close.assert_not_called()
        finally:
            release.set()
        assert old.result(timeout=5).json["items"][0]["translation"] == "translate-v1"
    runtime.close()
    runtime.close()
    for entry in [*built, *ocr_clients]:
        entry.close.assert_called_once()
    assert not runtime._thread.is_alive() and runtime._loop.is_closed()


def test_run_ui_hard_exit_closes_spatial_runtime_first(service, monkeypatch):
    import run_ui
    from ui import app as ui

    client, *_ = service
    assert client.post("/api/vr/spatial-translate", json={"capture_id": 1, "blocks": ["sign"]}).status_code == 200
    runtime = ui.spatial_runtime

    def exit_process(code):
        assert code == 7
        assert not runtime._thread.is_alive() and runtime._loop.is_closed()

    monkeypatch.setattr(run_ui.os, "_exit", Mock(side_effect=exit_process))
    run_ui._exit_process(7)
    run_ui.os._exit.assert_called_once_with(7)


def test_unified_settings_migrate_old_wrist_visibility_and_preserve_pose(tmp_path):
    path = tmp_path / 'settings.json'
    old = {'left_wrist': 'off', 'right_wrist': 'screen', 'wrist_width': 0.18,
           'wrist_yaw': -37, 'wrist_alpha': 0.82, 'wrist_font_scale': 1.17, 'spatial_distance': 2.2}
    path.write_text(json.dumps(old), encoding='utf-8')
    settings = Settings(path)
    assert settings.get('mount') == 'right_wrist' and settings.get('overlay_visible')
    assert settings.get('overlay_view') == 'subtitles'
    for key in ('wrist_width', 'wrist_yaw', 'wrist_alpha', 'wrist_font_scale', 'spatial_distance'):
        assert settings.get(key) == old[key]
    path.write_text(json.dumps(dict(old, mount='space', overlay_visible=False, overlay_view='screen')), encoding='utf-8')
    migrated = Settings(path)
    assert (migrated.get('mount'), migrated.get('overlay_visible'), migrated.get('overlay_view')) == ('space', False, 'subtitles')
    path.write_text(json.dumps({'left_wrist': 'off', 'right_wrist': 'off'}), encoding='utf-8')
    assert not Settings(path).get('overlay_visible')


def unified_payload(revision=1, pending='待确认内容'):
    return {
        'self_confirm_mode': True, 'self_confirm_supported': True,
        'self': {'pending': pending, 'pending_id': 'a' * 32, 'pending_revision': revision,
                 'confirm_status': 'ready', 'pending_correction': {'can_undo': True}},
        'others': {'lines': [{'speaker': 'A', 'original': 'Exit', 'translated': '出口'}]},
    }


def make_unified(settings, overlay):
    from vr_overlay.main import wrist_transform
    from vr_overlay.unified_overlay import UnifiedOverlay

    dispatch, uploads = Mock(), Mock(return_value=True)
    world = UnifiedOverlay(settings, overlay, uploads, wrist_transform, dispatch,
                           prefix='test', hover_texture=lambda: False)
    return world, dispatch, uploads


def prepare_unified(world, frame, payload=None, *, dashboard=False, capturing=False):
    payload = payload or unified_payload()
    world.prepare(frame, payload, visible=True, ui_lang='en', version=payload['self'].get('pending_revision'),
                  scroll=0, dashboard=dashboard, capturing=capturing)


def panel_ray(world, button, *, trigger=False, grip=False, delta=(0, 0, 0)):
    x0, y0, x1, y1 = render.UNIFIED_BUTTONS[button]
    width, height = render.UNIFIED_SIZE
    target = world.anchor_plane.local_to_world(((x0 + x1) / (2 * width), (y0 + y1) / (2 * height)))
    hand = world.plane.transform.copy()
    # Keep the controller outside the near-head gesture region.
    hand[:3, 3] = target + world.plane.transform[:3, 2] * 0.32 + delta
    hand[:3, :3] = hand[:3, :3] @ axis_rotation('x', -world.settings.get('ray_pitch_offset'))
    return InputFrame(pose(), {'right': HandInput(hand, trigger, grip)})


def test_unified_rgba_paging_hitboxes_and_no_raw_content_upload_on_pointer_motion():
    settings = Settings(None)
    settings.set('mount', 'space')
    overlay = Mock()
    overlay.createOverlay.side_effect = lambda key, _: key
    world, dispatch, uploads = make_unified(settings, overlay)
    prepare_unified(world, sample())
    world.frame()
    image = uploads.call_args.args[1]
    assert image.size == (1024, 880) and image.mode == 'RGBA'
    assert world.plane.height == pytest.approx(world.plane.width * 880 / 1024)
    colors = {color for _, color in image.getcolors(image.width * image.height)}
    assert {render.hud.SKY, render.hud.WHITE, render.hud.AMBER} <= colors
    for button in ('confirm', 'clear', 'mode'):
        frame = panel_ray(world, button)
        hits = world.hits(frame, (), {})
        assert hits['right'][2] == button
        world.interact(frame, hits)
        world.frame()
    assert [call.args[1].size for call in uploads.call_args_list] == [render.UNIFIED_SIZE, (32, 32)]
    assert [call.args[0] for call in overlay.createOverlay.call_args_list] == ['test.unified', 'test.cursor']
    for handle in ('test.unified', 'test.cursor'):
        overlay.setOverlayInputMethod.assert_any_call(handle, openvr.VROverlayInputMethod_None)
        overlay.setOverlayFlag.assert_any_call(handle, openvr.VROverlayFlags_MakeOverlaysInteractiveIfVisible, False)
    dispatch.assert_not_called()
    long = unified_payload(2, '中文 END ' * 100)
    prepare_unified(world, sample(), long)
    count = world._view['pages'][1][1]
    assert count > 1
    world.pages['self'] = count - 1
    prepare_unified(world, sample(), long)
    assert 'END' in ''.join(text for _, row in world._view['own'] for text, _, _ in row)
    world.close()


@pytest.mark.parametrize('lang', ['zh-CN', 'en', 'ja', 'ko'])
def test_unified_reverse_switch_fits_and_renders_in_all_languages(lang):
    payload = dict(unified_payload(pending=''), reverse_translation_enabled=True)
    payload['self']['reverse_translated'] = 'Back-translated speech'
    view = render.unified_view(payload, lang, 1, 0, 0)
    reverse = view['button_boxes']['reverse']
    mode = view['button_boxes']['mode']
    assert reverse[2] < mode[0]
    assert mode[2] - mode[0] < 380
    assert ('reverse_mode', False) == view['buttons']['reverse'][1]
    assert view['buttons']['reverse'][2] is True
    for key in ('reverse', 'mode'):
        label, _, active = view['buttons'][key]
        left, _, right, _ = view['button_boxes'][key]
        assert render._fitted(label, 23, right - left - 106, active)[0] == label
        assert render.render_unified(view).getpixel((right - 48, 838))[3] > 0
    assert any(text == 'Back-translated speech' for _, row in view['own'] for text, _, _ in row)
    payload['reverse_translation_enabled'] = False
    busy = render.unified_view(payload, lang, 1, 0, 0, link_state={'busy': {'reverse-translation-mode'}})
    assert busy['buttons']['reverse'][1:] == (None, False)
    assert busy['buttons']['reverse'][0].endswith('…')
    assert not any(text == 'Back-translated speech' for _, row in busy['own'] for text, _, _ in row)


def test_unified_reverse_switch_ray_posts_once_with_passive_overlay(monkeypatch):
    from vr_overlay.main import OverlayApp

    settings = Settings(None)
    settings.set('mount', 'space')
    overlay = Mock(createOverlay=Mock(side_effect=lambda key, _: key))
    world, dispatch, _ = make_unified(settings, overlay)
    app = OverlayApp.__new__(OverlayApp)
    link = MainLink(udp_port=0)
    app.settings, app.link, app.unified = settings, link, world
    dispatch.side_effect = app.on_action
    payload = dict(unified_payload(), reverse_translation_enabled=False)
    link._receive_payload(payload)

    def request(path, body, **_):
        link._stop.set()
        return True, {'success': True, 'enabled': body['enabled']}

    request = Mock(side_effect=request)
    monkeypatch.setattr(link, 'request', request)
    try:
        prepare_unified(world, sample(), payload)
        world.frame()
        for trigger in (False, True, False):
            frame = panel_ray(world, 'reverse', trigger=trigger)
            hits = world.hits(frame, (), {})
            assert hits['right'][2:4] == ('reverse', ('reverse_mode', True))
            world.interact(frame, hits)
            world.frame()
        dispatch.assert_called_once_with(('reverse_mode', True))
        app.on_action(('reverse_mode', True))
        assert link._self_actions.qsize() == 1
        link._self_action_loop()
        request.assert_called_once_with('/api/reverse-translation/mode', {'enabled': True}, timeout=4.0)
        assert link.payload['reverse_translation_enabled'] is True
        assert 'reverse-translation-mode' not in link.busy
        for handle in ('test.unified', 'test.cursor'):
            overlay.setOverlayInputMethod.assert_any_call(handle, openvr.VROverlayInputMethod_None)
            overlay.setOverlayFlag.assert_any_call(handle, openvr.VROverlayFlags_MakeOverlaysInteractiveIfVisible, False)
    finally:
        world.close()
        link.stop()


def test_unified_history_keeps_recent_self_translations_and_pages_taller_cards():
    from vr_overlay.main import OverlayApp, SELF_HISTORY_MAX

    app = OverlayApp.__new__(OverlayApp)
    app.settings, app.link = Settings(None), Mock()
    app.settings.set('mount', 'space')
    app.others_history, app.self_history = [], []
    app._history_version = -1
    overlay = Mock(createOverlay=Mock(side_effect=lambda key, _: key))
    world, dispatch, _ = make_unified(app.settings, overlay)
    dispatch.side_effect = app.on_action
    app.unified = world
    payload = {}

    def publish(version, **section):
        payload['self'] = section
        app.link.version = version
        app.link.snapshot.return_value = payload
        app.update_history()

    try:
        for index in range(SELF_HISTORY_MAX + 2):
            publish(index, original=f'Original {index}', translated=f'Translation {index}',
                    reverse_translated=f'Reverse {index}')
        latest = dict(payload['self'])
        publish(40, **latest)
        publish(41, original='Interim', ongoing=True)
        assert len(app.self_history) == SELF_HISTORY_MAX
        assert app.self_history[0] == latest
        assert app.self_history[-1]['original'] == 'Original 2'
        payload['others'] = {'lines': [{'translated': 'Other line'} for _ in range(20)]}
        staged = app._subtitle_payload(payload)
        assert 'history' not in payload['self']
        assert staged['self']['history'] == app.self_history
        assert staged['self']['history'] is not app.self_history
        prepare_unified(world, sample(), staged)
        world.frame()
        assert world._view['own'][0][1][0][0] == 'Interim'
        assert len(world._view['upper']) > 184 // (render.line_height(32) + 5)
        assert len(world._view['own']) > 149 // (render.line_height(24) + 5)

        def press(name):
            for trigger in (False, True, False):
                frame = panel_ray(world, name, trigger=trigger)
                world.interact(frame, world.hits(frame, (), {}))
            prepare_unified(world, sample(), staged)

        press('self_next')
        assert world._view['pages'][1][0] == 1
        assert 'Reverse 30' in [text for _, row in world._view['own'] for text, _, _ in row]
        press('self_prev')
        assert world._view['pages'][1][0] == 0
        press('self_next')
        publish(42, original='Newest finalized', translated='Latest')
        assert world.pages['self'] == 0
        world.pages['self'] = 1
        publish(43, **payload['self'], pending='New draft', pending_id='draft', pending_revision=1)
        prepare_unified(world, sample(), app._subtitle_payload(payload))
        assert world.pages['self'] == 0
        assert world._view['own'][0][1][0][0] == 'New draft'
    finally:
        world.close()


def test_unified_uses_actual_mounted_pose_and_space_grip_locks_world():
    settings = Settings(None)
    settings.set('gaze_only', False)
    world, dispatch, _ = make_unified(settings, Mock())
    try:
        wrists = {'left': pose(-0.42, -0.2, -0.5), 'right': pose(0.42, -0.2, -0.5)}
        tracked_frame = InputFrame(pose(), {'left': HandInput(pose(-9, -9, -9))}, wrists)
        for side in HANDS:
            settings.set('mount', side + '_wrist')
            prepare_unified(world, tracked_frame)
            np.testing.assert_allclose(world.plane.transform, wrists[side] @ world.wrist_transform(side, settings))
        assert not np.array_equal(world.wrist_transform('left', settings), world.wrist_transform('right', settings))
        settings.set('mount', 'space')
        prepare_unified(world, tracked_frame)
        world.frame()
        original = world.plane.transform.copy()
        prepare_unified(world, InputFrame(pose(1.2), wrists=wrists))
        np.testing.assert_allclose(world.plane.transform, original)
        for grip in (False, True):
            frame = panel_ray(world, 'mode', grip=grip)
            world.interact(frame, world.hits(frame, (), {}))
        assert world.held_side == 'right'
        moved_hand = frame.hand('right').pose.copy()
        moved_hand[0, 3] += 0.04
        held = InputFrame(pose(), {'right': HandInput(moved_hand, False, True)})
        world.interact(held, {})
        assert world.plane.transform[0, 3] == pytest.approx(original[0, 3] + 0.04)
        world.interact(InputFrame(pose(), {'right': HandInput(moved_hand, False, False)}), {})
        assert world.held_side is None
        world.reset_space()
        prepare_unified(world, InputFrame(pose(1.2), wrists=wrists))
        assert world.plane.transform[0, 3] == pytest.approx(1.2)
        dispatch.assert_not_called()
    finally:
        world.close()


@pytest.mark.parametrize('cancel', ['version', 'lost', 'dashboard', 'mount', 'other_button', None])
def test_unified_press_locks_hand_button_and_draft_until_release(cancel):
    settings = Settings(None)
    settings.set('mount', 'space')
    world, dispatch, _ = make_unified(settings, Mock())
    try:
        prepare_unified(world, sample())
        world.frame()
        for trigger in (False, True):
            frame = panel_ray(world, 'confirm', trigger=trigger)
            assert world.interact(frame, world.hits(frame, (), {})) == trigger
        assert world.held_side == 'right'
        if cancel == 'version':
            prepare_unified(world, frame, unified_payload(2))
        elif cancel == 'lost':
            world.interact(InputFrame(pose()), {})
        elif cancel == 'dashboard':
            prepare_unified(world, frame, dashboard=True)
            prepare_unified(world, frame)
            world.frame()
        elif cancel == 'mount':
            settings.set('mount', 'left_wrist')
            prepare_unified(world, frame)
            settings.set('mount', 'space')
            prepare_unified(world, frame)
            world.frame()
        release = panel_ray(world, 'clear' if cancel == 'other_button' else 'confirm')
        world.interact(release, world.hits(release, (), {}))
        if cancel is None:
            dispatch.assert_called_once_with(('pending', 'confirm', 'a' * 32, 1))
        else:
            dispatch.assert_not_called()
        assert world.held_side is None
    finally:
        world.close()


@pytest.mark.parametrize('depth,hidden,winner', [(0, False, 'unified'), (0.08, False, 'spatial'),
                                                 (-0.08, False, 'unified'), (0.08, True, 'unified')])
def test_shared_world_arbiter_prefers_nearest_action_and_excludes_hidden_recovery(harness, depth, hidden, winner):
    from vr_overlay.spatial_overlay import SpatialResult

    vr = harness.controller
    harness.settings.set('mount', 'space')
    world, dispatch, _ = make_unified(harness.settings, harness.overlay)
    try:
        prepare_unified(world, sample())
        world.frame()
        transform = world.plane.transform.copy()
        transform[2, 3] += depth
        plane = CapturePlane(transform, world.plane.width, world.plane.height)
        vr.result = SpatialResult(1, plane, (), transform, original=hidden)
        for now, trigger in [(0, False), (0.1, True), (0.2, False)]:
            frame = panel_ray(world, 'confirm', trigger=trigger)
            vr.step(frame, now, unified=world)
        assert bool(dispatch.called) == (winner == 'unified')
        assert vr.result.original == (hidden or winner == 'spatial')
    finally:
        world.close()


@pytest.mark.parametrize('collapsed', (False, True))
def test_spatial_capture_hides_unified_and_cursor_for_three_compositor_frames(harness, collapsed):
    vr = harness.controller
    harness.settings.set('mount', 'space')
    world, _, _ = make_unified(harness.settings, harness.overlay)
    try:
        world.set_collapsed(collapsed)
        prepare_unified(world, sample())
        world.frame()
        frame = panel_ray(world, 'hide' if collapsed else 'confirm')
        world.interact(frame, world.hits(frame, (), {}))
        world.frame()
        assert world.content.visible and world.cursor.visible
        vr._begin_capture(world.plane, 1.0, unified=world)
        assert not world.content.visible and not world.cursor.visible and vr.hiding_for_capture
        harness.capture.frame_index.return_value += 1
        vr.step(frame, 1.1, unified=world)
        world.frame(capturing=vr.hiding_for_capture)
        harness.capture.capture.assert_not_called()
        assert not world.content.visible and not world.cursor.visible
        capture = harness.capture.capture.side_effect
        def clean_capture(plane):
            assert not world.content.visible and not world.cursor.visible
            return capture(plane)
        harness.capture.capture.side_effect = clean_capture
        harness.capture.frame_index.return_value += 1
        vr.step(frame, 1.2, unified=world)
        harness.capture.capture.assert_not_called()
        assert not world.content.visible and not world.cursor.visible
        harness.capture.frame_index.return_value += 1
        vr.step(frame, 1.3, unified=world)
        harness.capture.capture.assert_called_once()
        prepare_unified(world, frame, capturing=vr.hiding_for_capture)
        world.frame(capturing=vr.hiding_for_capture)
        assert world.content.visible and not vr.hiding_for_capture
        assert world.collapsed is collapsed and world.settings.get('overlay_visible')
    finally:
        world.close()


def test_overlay_frame_polls_once_and_shares_frame_with_both_controllers():
    from vr_overlay.main import OverlayApp

    app = OverlayApp.__new__(OverlayApp)
    app.settings = Settings(None)
    app.inputs, app.unified, app.spatial, app.link = Mock(), Mock(), Mock(), Mock()
    frame = sample()
    app.inputs.poll.return_value = frame
    app.spatial.hiding_for_capture = False
    app.link.current_toast.return_value = ''
    app.link.busy = set()
    app.link.snapshot.return_value = unified_payload()
    app.others_history = []
    app.self_history = []
    app._world_frame(False, 42)
    app.inputs.poll.assert_called_once_with()
    assert app.unified.prepare.call_args.args[0] is frame
    assert app.spatial.step.call_args.args[0] is frame

    app.link.vr_mode = app.link.vr_overlay_enabled = False
    app._world_frame(False, 43)
    assert app.unified.prepare.call_args.kwargs['visible'] is False
    assert app.spatial.step.call_args.kwargs['screenshot_enabled'] is False
    assert app.spatial.step.call_args.kwargs['dashboard'] is True


def test_desktop_reset_waits_for_a_visible_hmd_frame_and_successful_openvr_submission(tmp_path):
    from vr_overlay.main import OverlayApp

    path = tmp_path / 'settings.json'
    app = OverlayApp.__new__(OverlayApp)
    app.settings = Settings(path)
    app.settings.set_many({'mount': 'space', 'space_x': 0.4, 'space_width': 0.8})
    app.inputs = Mock()
    app.spatial = Mock(hiding_for_capture=False)
    app.link = Mock(vr_mode=True, vr_overlay_enabled=True, busy=set())
    app.link.snapshot.return_value = unified_payload()
    app.link.current_toast.return_value = ''
    app.link.pop_commands.return_value = []
    app.self_history, app.others_history = [], []
    overlay = Mock(createOverlay=Mock(side_effect=lambda key, _: key))
    app.unified, dispatch, upload = make_unified(app.settings, overlay)
    world = app.unified
    first = InputFrame(pose(x=-2.0, y=1.4))
    app.inputs.poll.return_value = first
    app._world_frame(False, 0)
    assert world.content.visible
    old_anchor = world.space_base.copy()
    world.set_collapsed(True)
    world.settings_menu = ('ui_lang',)
    world.settings_open = True
    world._drag = ('right', np.eye(4))
    world._standing_from_raw = pose(x=8.0)
    world._head_at_anchor = np.array([1, 2, 3, 1])
    world._head_y_offset = 0.9
    overlay.reset_mock()

    version = Settings(path).reset_overlay_position()
    app.link.pop_commands.side_effect = [[{'kind': 'reset_overlay_position', 'overlay_reset_version': version}]]
    app.apply_link_commands()
    head = pose(x=1.0, y=1.8, z=0.5, yaw=np.pi / 3)
    valid = InputFrame(head, standing_from_raw=pose(x=-7.0))
    for enabled, frame, dashboard, capturing in (
        (False, valid, False, False),
        (True, InputFrame(), False, False),
        (True, valid, True, False),
        (True, valid, False, True),
    ):
        app.link.vr_mode = app.link.vr_overlay_enabled = enabled
        app.inputs.poll.return_value = frame
        app.spatial.hiding_for_capture = capturing
        app._world_frame(dashboard, 1)
        np.testing.assert_array_equal(world.space_base, old_anchor)
        assert app._pending_reset_version() == version and not world.content.visible
    overlay.setOverlayTransformAbsolute.assert_not_called()
    overlay.showOverlay.assert_not_called()
    app.link.acknowledge_reset.assert_not_called()

    # Capture avoidance can also start after the frame was prepared.
    app.spatial.hiding_for_capture = False
    app.spatial.step.side_effect = lambda *_, **__: setattr(app.spatial, 'hiding_for_capture', True)
    app._world_frame(False, 2)
    app.link.acknowledge_reset.assert_not_called()
    overlay.setOverlayTransformAbsolute.assert_not_called()

    app.spatial.hiding_for_capture = False
    app.spatial.step.side_effect = None
    upload.return_value = False
    app._world_frame(False, 3)
    overlay.setOverlayTransformAbsolute.assert_not_called()
    app.link.acknowledge_reset.assert_not_called()

    upload.return_value = True
    overlay.showOverlay.side_effect = RuntimeError('OpenVR show failed')
    with pytest.raises(RuntimeError, match='OpenVR show failed'):
        app._world_frame(False, 4)
    assert Settings(path).applied_reset_version == 0
    app.link.acknowledge_reset.assert_not_called()

    overlay.setOverlayTransformAbsolute.reset_mock()
    overlay.showOverlay.reset_mock(side_effect=True)
    app._world_frame(False, 5)
    expected = head @ pose(y=-0.20, z=-1.05)
    np.testing.assert_allclose(world.plane.transform, expected)
    np.testing.assert_array_equal(world._space_local, np.eye(4))
    np.testing.assert_array_equal(world._standing_from_raw, valid.standing_from_raw)
    assert world._head_at_anchor is None and world._head_y_offset == 0.0
    assert world.settings_menu is None and not world.settings_open and world.held_side is None
    assert not world.collapsed and world.content.visible and world.plane.width == 0.56
    overlay.setOverlayWidthInMeters.assert_called_with(world.content.handle, 0.56)
    handle, tracking, submitted = overlay.setOverlayTransformAbsolute.call_args.args
    assert handle == world.content.handle and tracking == openvr.TrackingUniverseStanding
    np.testing.assert_allclose(np.array(submitted.m), expected[:3], atol=1e-7)
    overlay.showOverlay.assert_called_once_with(handle)
    app.link.acknowledge_reset.assert_called_once_with(version)
    assert Settings(path).applied_reset_version == version and not app._pending_reset_version()
    dispatch.assert_not_called()
    app.inputs.pulse.assert_not_called()
    assert {event[0] for event in overlay.mock_calls} <= {
        'hideOverlay', 'setOverlayWidthInMeters', 'setOverlayTexelAspect', 'setOverlayTransformAbsolute',
        'showOverlay', 'setOverlayAlpha',
    }


def test_confirmation_fast_queue_runs_while_start_and_screenshot_are_busy(monkeypatch):
    start_entered, screen_entered, unblock = threading.Event(), threading.Event(), threading.Event()
    delivered = Future()
    link = MainLink(udp_port=0)

    def request(path, body=None, timeout=0):
        if path == '/api/modes/start':
            start_entered.set()
            unblock.wait(3)
        elif path == '/api/vr/spatial-translate':
            screen_entered.set()
            unblock.wait(3)
        elif path == '/api/self-confirm/confirm':
            delivered.set_result((body, timeout))
        return True, {'capture_id': (body or {}).get('capture_id'), 'translations': []}

    monkeypatch.setattr(link, 'request', request)
    link._spatial._request = request
    link.start()
    try:
        link.start_modes(['self'])
        link.spatial_translate(1, ['Exit'], lambda *_: None)
        assert start_entered.wait(3) and screen_entered.wait(3)
        link.self_confirm_action('confirm', 'a' * 32, 4)
        assert delivered.result(2) == ({'pending_id': 'a' * 32, 'revision': 4}, 4.0)
    finally:
        unblock.set()
        link.stop()
