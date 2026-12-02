"""Streaming microphone conditioning and quiet-segment normalization."""

import math
import time

import numpy as np


def idle_mic_meter() -> dict:
    return dict(active=False, level=0.0, raw_level=0.0, peak=0.0, gain_db=0.0, clipped=False)


def _rms_to_meter(rms: float) -> float:
    if rms <= 1e-6:
        return 0.0
    dbfs = 20.0 * math.log10(rms)
    return min(1.0, max(0.0, (dbfs + 55.0) / 49.0))


class MicrophoneAudioProcessor:
    """Process mono audio on the capture worker, preserving state across reads."""

    def __init__(
        self,
        sample_rate: int = 16000,
        *,
        auto_gain: bool = True,
        gain_db: float = 0.0,
        target_rms: float = 0.12,
        max_auto_gain: float = 10.0,
        highpass_hz: float = 80.0,
        noise_floor_min: float = 0.0025,
    ):
        self.sample_rate = sample_rate
        self._target_rms = target_rms
        self._max_auto_gain = max_auto_gain
        self._noise_floor_min = noise_floor_min
        self._alpha = 1.0 / (1.0 + 2.0 * math.pi * highpass_hz / sample_rate)
        self.auto_gain = bool(auto_gain)
        self.gain_db = 0.0
        self.configure(gain_db=gain_db)
        self.reset()

    def reset(self):
        self._previous_input = 0.0
        self._previous_output = 0.0
        self._auto_gain = 1.0
        self._noise_rms = 0.0015
        self._meter = None

    def meter_snapshot(self, *, now: float | None = None, stale_after: float = 1.5) -> dict:
        meter = self._meter
        if now is None:
            now = time.monotonic()
        if meter is None or now - meter[0] > stale_after:
            return idle_mic_meter()
        _, raw_rms, out_rms, out_peak, applied_gain, clipped = meter
        return dict(
            active=True,
            level=round(_rms_to_meter(out_rms), 3),
            raw_level=round(_rms_to_meter(raw_rms), 3),
            peak=round(min(1.0, out_peak), 3),
            gain_db=round(20.0 * math.log10(max(applied_gain, 1e-6)), 1),
            clipped=bool(clipped),
        )

    def configure(self, *, auto_gain: bool | None = None, gain_db: float | None = None):
        if auto_gain is not None and self.auto_gain != bool(auto_gain):
            self.auto_gain = bool(auto_gain)
            self.reset()
        if gain_db is not None:
            self.gain_db = min(24.0, max(0.0, float(gain_db)))

    def _highpass(self, samples: np.ndarray) -> np.ndarray:
        # Iterate Python floats rather than doing NumPy scalar arithmetic per sample.
        alpha = self._alpha
        previous_input = self._previous_input
        previous_output = self._previous_output
        output = []
        for sample in samples.tolist():
            previous_output = alpha * (previous_output + sample - previous_input)
            previous_input = sample
            output.append(previous_output)
        self._previous_input = previous_input
        self._previous_output = previous_output
        return np.asarray(output, dtype=np.float32)

    def process_pcm16(self, data: bytes) -> bytes:
        if not data:
            return data
        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        out = self.process_float32(samples)
        if out is samples:
            return data
        return np.clip(np.rint(out * 32768.0), -32768, 32767).astype(np.int16).tobytes()

    def process_float32(self, samples: np.ndarray) -> np.ndarray:
        if samples.size == 0:
            return samples
        raw = self._highpass(samples) if self.auto_gain else samples.astype(np.float32, copy=False)
        raw_rms = math.sqrt(float(np.mean(raw * raw)))
        raw_peak = float(np.max(np.abs(raw)))
        if not self.auto_gain and self.gain_db <= 0.0:
            self._meter = (time.monotonic(), raw_rms, raw_rms, raw_peak, 1.0,
                           raw_peak >= 32767 / 32768)
            return samples

        if self.auto_gain:
            out = raw
            duration = out.size / self.sample_rate
            old_gain = self._auto_gain
            if raw_rms > max(self._noise_floor_min, self._noise_rms * 2.5):
                boost_db = min(12.0, self.gain_db)
                target_rms = min(0.26, self._target_rms * (10 ** (boost_db / 30.0)))
                max_gain = min(16.0, self._max_auto_gain * (10 ** (boost_db / 40.0)))
                desired = max(1.0, min(max_gain, target_rms / max(raw_rms, 1e-6)))
                desired = min(desired, max(0.5, 0.88 / max(raw_peak, 1e-6)))
                remaining = 0.35 if desired < old_gain else 0.65
                self._auto_gain = desired + (old_gain - desired) * remaining ** (duration / 0.1)
            elif raw_rms <= max(self._noise_floor_min, self._noise_rms * 2.2):
                noise_weight = -math.expm1(-duration / 4.0)
                noise_rms = self._noise_rms + noise_weight * (raw_rms - self._noise_rms)
                self._noise_rms = min(0.015, max(0.0003, noise_rms))

            applied_gain = self._auto_gain
            if old_gain != applied_gain:
                # End this ramp at the gain used to start the next block.
                out *= np.linspace(old_gain, applied_gain, out.size + 1, dtype=np.float32)[1:]
            else:
                out *= applied_gain
        else:
            applied_gain = 10 ** (self.gain_db / 20.0)
            out = raw * applied_gain

        # The ramp can still carry gain learned from a quieter block into a peak.
        ceiling = 0.92 if self.auto_gain else 0.98
        knee_range = ceiling - 0.85
        magnitude = np.abs(out)
        over_knee = magnitude > 0.85
        if np.any(over_knee):
            limited = 0.85 + knee_range * np.tanh((magnitude[over_knee] - 0.85) / knee_range)
            out[over_knee] = np.copysign(limited, out[over_knee])
        np.clip(out, -ceiling, ceiling, out=out)
        out_rms = math.sqrt(float(np.mean(out * out)))
        out_peak = float(np.max(np.abs(out)))
        self._meter = (time.monotonic(), raw_rms, out_rms, out_peak, applied_gain,
                       out_peak >= np.float32(ceiling))
        return out


def normalize_speech_segment(
    audio: np.ndarray,
    *,
    target_rms: float = 0.10,
    min_rms: float = 0.001,
    trigger_rms: float = 0.06,
    trigger_peak: float = 0.35,
    max_gain: float = 8.0,
    peak_ceiling: float = 0.85,
) -> np.ndarray:
    """Bring an unusually quiet speech segment into the encoder's input range."""
    if audio.size == 0:
        return audio
    rms = math.sqrt(float(np.mean(audio * audio)))
    peak = float(np.max(np.abs(audio)))
    if rms < min_rms or rms >= trigger_rms or peak >= trigger_peak:
        return audio
    gain = min(max_gain, target_rms / rms, peak_ceiling / max(peak, 1e-6))
    if gain <= 1.05:
        return audio
    return np.clip(audio * gain, -0.98, 0.98).astype(np.float32, copy=False)
