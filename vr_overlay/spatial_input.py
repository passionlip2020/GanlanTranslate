"""SteamVR hand input and the head-side gesture recognizer."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path

import numpy as np
import openvr

from .spatial_capture import matrix34_to_44

log = logging.getLogger(__name__)
HANDS = ("left", "right")
ACTION_SET = "/actions/spatial"
MANIFEST = Path(__file__).resolve().parent / "input" / "actions.json"


@dataclass(frozen=True)
class HandInput:
    pose: np.ndarray | None = None
    trigger: bool | None = None
    grip: bool | None = None
    stick: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class InputFrame:
    head: np.ndarray | None = None
    hands: dict[str, HandInput] = field(default_factory=dict)
    wrists: dict[str, np.ndarray] = field(default_factory=dict)
    standing_from_raw: np.ndarray | None = None

    def hand(self, side):
        return self.hands.get(side, HandInput())


def tracked_frame(system, poses):
    system.getDeviceToAbsoluteTrackingPose(openvr.TrackingUniverseStanding, 0.0, poses)
    standing_from_raw = None
    try:
        transform = matrix34_to_44(system.getRawZeroPoseToStandingAbsoluteTrackingPose())
        if np.isfinite(transform).all() and abs(np.linalg.det(transform[:3, :3])) > 1e-6:
            standing_from_raw = transform
    except (AttributeError, TypeError, ValueError, openvr.OpenVRError):
        pass

    def tracked(index):
        if not isinstance(index, int) or not 0 <= index < len(poses):
            return None
        pose = poses[index]
        if pose.bPoseIsValid and pose.bDeviceIsConnected:
            return matrix34_to_44(pose.mDeviceToAbsoluteTracking)
        return None

    head = tracked(openvr.k_unTrackedDeviceIndex_Hmd)
    if head is None:
        return InputFrame(standing_from_raw=standing_from_raw)
    wrists = {}
    for side, role in zip(HANDS, (openvr.TrackedControllerRole_LeftHand, openvr.TrackedControllerRole_RightHand)):
        wrist = tracked(system.getTrackedDeviceIndexForControllerRole(role))
        if wrist is not None:
            wrists[side] = wrist
    return InputFrame(head, wrists=wrists, standing_from_raw=standing_from_raw)


class SteamVRInput:
    def __init__(self, system, vr_input):
        self.system = system
        self.vr_input = vr_input
        vr_input.setActionManifestPath(str(MANIFEST))
        self.action_sets = (openvr.VRActiveActionSet_t * 1)()
        self.action_sets[0].ulActionSet = vr_input.getActionSetHandle(ACTION_SET)
        self.sources = {side: vr_input.getInputSourceHandle(f"/user/hand/{side}") for side in HANDS}
        self.actions = {
            name: vr_input.getActionHandle(f"{ACTION_SET}/in/{name}")
            for name in ("trigger", "grip", "stick", "hand_pose_left", "hand_pose_right")
        }
        self.haptics = {}
        for side in HANDS:
            try:
                self.haptics[side] = vr_input.getActionHandle(f"{ACTION_SET}/out/haptic_{side}")
            except openvr.OpenVRError:
                pass
        self.poses = (openvr.TrackedDevicePose_t * openvr.k_unMaxTrackedDeviceCount)()

    def _digital(self, action, source):
        data = self.vr_input.getDigitalActionData(self.actions[action], source)
        return bool(data.bState) if data.bActive else None

    def _hand(self, side):
        source = self.sources[side]
        data = self.vr_input.getPoseActionDataRelativeToNow(
            self.actions[f"hand_pose_{side}"], openvr.TrackingUniverseStanding, 0.0, source
        )
        pose = data.pose
        if not (data.bActive and pose.bPoseIsValid and pose.bDeviceIsConnected):
            return HandInput()
        stick = self.vr_input.getAnalogActionData(self.actions["stick"], source)
        return HandInput(
            matrix34_to_44(pose.mDeviceToAbsoluteTracking),
            self._digital("trigger", source),
            self._digital("grip", source),
            (float(stick.x), float(stick.y)) if stick.bActive else (0.0, 0.0),
        )

    def poll(self):
        self.vr_input.updateActionState(self.action_sets)
        frame = tracked_frame(self.system, self.poses)
        if frame.head is None:
            return frame
        hands = {}
        for side in HANDS:
            try:
                hands[side] = self._hand(side)
            except openvr.OpenVRError:
                log.debug("Spatial input unavailable on %s", side, exc_info=True)
        return InputFrame(frame.head, hands, frame.wrists, frame.standing_from_raw)

    def pulse(self, side, double=False, light=False):
        handle = self.haptics.get(side)
        if not handle:
            return
        try:
            if double:
                for delay in (0.0, 0.14):
                    self.vr_input.triggerHapticVibrationAction(handle, delay, 0.075, 130, 0.8, self.sources[side])
            elif light:
                self.vr_input.triggerHapticVibrationAction(handle, 0.0, 0.018, 140, 0.28, self.sources[side])
            else:
                self.vr_input.triggerHapticVibrationAction(handle, 0.0, 0.035, 110, 0.3, self.sources[side])
        except openvr.OpenVRError:
            log.debug("Haptic feedback unavailable on %s", side, exc_info=True)


@dataclass(frozen=True)
class HeadGesture:
    frame_hand: str | None = None
    toggle_hand: str | None = None
    capture_hand: str | None = None
    near_hands: frozenset[str] = frozenset()
    local_positions: dict[str, np.ndarray] = field(default_factory=dict)
    progress: float = 0.0
    hold_hand: str | None = None


@dataclass(frozen=True)
class HeadTriggerPress:
    started: float
    can_capture: bool


class HeadGestures:
    def __init__(self, settings):
        self.settings = settings
        self.reset()

    def reset(self):
        self._candidate = None
        self._entered = 0.0
        self._frame_hand = None
        self._previous = dict.fromkeys(HANDS)
        self._presses: dict[str, HeadTriggerPress] = {}

    @property
    def holding(self):
        return bool(self._presses)

    @property
    def held_sides(self):
        return self._presses.keys()

    def update(self, sample, now, enabled, *, blocked=False, blocked_sides=()):
        get = self.settings.get
        positions = {}
        if sample.head is not None:
            inverse = np.linalg.inv(sample.head)
            for side in HANDS:
                pose = sample.hand(side).pose
                if pose is not None:
                    positions[side] = (inverse @ pose)[:3, 3]
        distances = {side: np.linalg.norm(pos) for side, pos in positions.items()}
        near = frozenset(side for side, distance in distances.items() if distance < get("spatial_head_exit"))
        candidate = None
        if len(near) == 1:
            side = next(iter(near))
            x, y, z = positions[side]
            if (distances[side] <= get("spatial_head_enter")
                    and abs(x) >= get("spatial_head_min_x")
                    and abs(y) <= get("spatial_head_max_y")
                    and abs(z) <= get("spatial_head_max_z")):
                candidate = side
        if candidate != self._candidate:
            self._candidate, self._entered = candidate, now

        frame_before = self._frame_hand
        if not enabled or near != {self._frame_hand}:
            self._frame_hand = None
        if enabled and candidate and now >= self._entered + get("spatial_head_dwell"):
            self._frame_hand = candidate

        toggle = capture = hold_hand = None
        progress = 0.0
        for side in HANDS:
            trigger = None if blocked or side in blocked_sides else sample.hand(side).trigger
            previous = self._previous[side]
            self._previous[side] = trigger
            if side != candidate or trigger is None:
                self._presses.pop(side, None)
                continue
            if trigger and previous is False:
                self._presses[side] = HeadTriggerPress(now, enabled and frame_before == side)
            press = self._presses.get(side)
            if press is None:
                continue
            if trigger and now >= press.started + get("spatial_trigger_hold"):
                toggle = side
                del self._presses[side]
            elif not trigger:
                if (press.can_capture and enabled and self._frame_hand == side
                        and now < press.started + get("spatial_trigger_tap")):
                    capture = side
                del self._presses[side]
            elif not enabled:
                hold_hand = side
                progress = min(1.0, max(0.0, (now - press.started) / get("spatial_trigger_hold")))
            elif self._frame_hand == side and now >= press.started + get("spatial_trigger_tap"):
                progress = (now - press.started) / get("spatial_trigger_hold")
        return HeadGesture(self._frame_hand, toggle, capture, near, positions, progress, hold_hand)
