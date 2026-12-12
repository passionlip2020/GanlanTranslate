"""Live Windows microphone discovery and recording by exact WASAPI endpoint ID.

Enumeration never reinitializes the audio engine or touches an active recorder.
COM enumeration scopes and recorder leases are created/closed on their owning
threads. Only plain endpoint IDs and metadata leave an enumeration scope.
"""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import sys
import threading
import uuid
import warnings

import numpy as np

from audio_runtime_guard import MicrophoneSelectionError

PREFIX = 'wasapi:'
_backend = None
_backend_lock = threading.Lock()


@contextmanager
def com_apartment():
    ole32 = ctypes.WinDLL('ole32')
    ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    ole32.CoInitializeEx.restype = ctypes.c_long
    ole32.CoUninitialize.argtypes = []
    ole32.CoUninitialize.restype = None
    # S_OK/S_FALSE both own an initialization count. An existing STA is usable
    # after RPC_E_CHANGED_MODE, but we must not uninitialize someone else's COM.
    initialized = False
    try:
        result = ole32.CoInitializeEx(None, 0)
        if result >= 0:
            initialized = True
        elif result & 0xffffffff != 0x80010106:
            raise OSError(f'COM initialization failed: 0x{result & 0xffffffff:08x}')
        yield
    finally:
        if initialized:
            ole32.CoUninitialize()


def soundcard_backend():
    global _backend
    with _backend_lock:
        if _backend is None:
            def load():
                already_loaded = 'soundcard.mediafoundation' in sys.modules
                import soundcard
                if not already_loaded:
                    # SoundCard 0.4.6 initializes COM at import and incorrectly
                    # treats S_FALSE (already initialized MTA) as a failure.
                    # Import on a fresh thread, then balance its initialization
                    # there. Our scopes/leases own all subsequent COM lifetime.
                    from soundcard import mediafoundation
                    if mediafoundation._com.com_loaded:
                        mediafoundation._ole32.CoUninitialize()
                        mediafoundation._com.com_loaded = False
                return soundcard

            with ThreadPoolExecutor(max_workers=1, thread_name_prefix='wasapi-import') as pool:
                _backend = pool.submit(load).result()
            try:
                from soundcard.mediafoundation import SoundcardRuntimeWarning
                warnings.filterwarnings(
                    'ignore',
                    message='data discontinuity in recording',
                    category=SoundcardRuntimeWarning,
                )
            except Exception:
                pass
    return _backend


_CAPTURE = 1
_CONSOLE = 0
_ACTIVE = 1
_CLSCTX_ALL = 23
_FRIENDLY_NAME = [[0xa45c254e, 0xdf1c, 0x4efd, [0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0]], 14]


@contextmanager
def _com_pointer(mf, interface):
    pointer = mf._ffi.new(f'{interface} **')
    try:
        yield pointer
    finally:
        mf._com.release(pointer)


@contextmanager
def _endpoint_enumerator(mf):
    with _com_pointer(mf, 'IMMDeviceEnumerator') as enumerator:
        mf._com.check_error(mf._ole32.CoCreateInstance(
            mf._guidof('{BCDE0395-E52F-467C-8E3D-C4579291692E}'), mf._ffi.NULL, _CLSCTX_ALL,
            mf._guidof('{A95664D2-9614-4F35-A746-DE8DB63617E6}'),
            mf._ffi.cast('void **', enumerator),
        ))
        yield enumerator[0]


def _endpoint_id(mf, device):
    pointer = mf._ffi.new('LPWSTR *')
    try:
        mf._com.check_error(device.lpVtbl.GetId(device, pointer))
        return mf._ffi.string(pointer[0])
    finally:
        if pointer[0] != mf._ffi.NULL:
            mf._ole32.CoTaskMemFree(pointer[0])


def _friendly_name(mf, device):
    with _com_pointer(mf, 'IPropertyStore') as store:
        mf._com.check_error(device.lpVtbl.OpenPropertyStore(device, 0, store))
        key = mf._ffi.new('PROPERTYKEY *', _FRIENDLY_NAME)
        # The SoundCard PROPVARIANT declaration models only a pointer in the
        # union. Reserve the native union's full size using its BLOB layout.
        storage = mf._ffi.new('BLOB_PROPVARIANT *')
        value = mf._ffi.cast('PROPVARIANT *', storage)
        try:
            mf._com.check_error(store[0].lpVtbl.GetValue(store[0], key, value))
            if value[0].vt != 31 or value[0].data == mf._ffi.NULL:  # VT_LPWSTR
                raise RuntimeError('WASAPI friendly name is not a string')
            return mf._ffi.string(mf._ffi.cast('wchar_t *', value[0].data))
        finally:
            mf._ole32.PropVariantClear(value)


class _Endpoint:
    """A plain endpoint ID with lookups scoped to the caller's COM apartment."""

    def __init__(self, mf, endpoint_id):
        self._mf = mf
        self.id = endpoint_id

    @contextmanager
    def _device(self):
        mf = self._mf
        with _endpoint_enumerator(mf) as enumerator, _com_pointer(mf, 'IMMDevice') as device:
            endpoint_name = mf._ffi.new('wchar_t[]', self.id)
            mf._com.check_error(enumerator.lpVtbl.GetDevice(enumerator, endpoint_name, device))
            yield device[0]

    @property
    def name(self):
        with self._device() as device:
            return _friendly_name(self._mf, device)

    @property
    def channels(self):
        return _query_microphone_mix_format(self).nChannels

    def _audio_client(self):
        mf = self._mf
        client = mf._ffi.new('IAudioClient **')
        try:
            with self._device() as device:
                mf._com.check_error(device.lpVtbl.Activate(
                    device, mf._guidof('{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}'),
                    _CLSCTX_ALL, mf._ffi.NULL, mf._ffi.cast('void **', client),
                ))
        except BaseException:
            mf._com.release(client)
            raise
        return client


class _NativeEndpoints:
    def __init__(self):
        soundcard_backend()  # Imports the CFFI declarations on a clean COM thread.
        from soundcard import mediafoundation
        self._mf = mediafoundation

    def all_microphones(self, *, include_loopback=False):
        mf = self._mf
        endpoints = []
        with _endpoint_enumerator(mf) as enumerator, _com_pointer(mf, 'IMMDeviceCollection') as collection:
            mf._com.check_error(enumerator.lpVtbl.EnumAudioEndpoints(enumerator, _CAPTURE, _ACTIVE, collection))
            count = mf._ffi.new('UINT *')
            mf._com.check_error(collection[0].lpVtbl.GetCount(collection[0], count))
            for index in range(count[0]):
                try:
                    with _com_pointer(mf, 'IMMDevice') as device:
                        mf._com.check_error(collection[0].lpVtbl.Item(collection[0], index, device))
                        endpoints.append(_Endpoint(mf, _endpoint_id(mf, device[0])))
                except RuntimeError:
                    # Endpoint unplugged during enumeration.
                    continue
        return endpoints

    def default_microphone(self):
        mf = self._mf
        with _endpoint_enumerator(mf) as enumerator, _com_pointer(mf, 'IMMDevice') as device:
            mf._com.check_error(enumerator.lpVtbl.GetDefaultAudioEndpoint(enumerator, _CAPTURE, _CONSOLE, device))
            return _Endpoint(mf, _endpoint_id(mf, device[0]))


class _WaveFormatEx(ctypes.Structure):
    """mmreg.h WAVEFORMATEX (packed, 18 bytes)."""
    _pack_ = 1
    _fields_ = [('wFormatTag', ctypes.c_uint16), ('nChannels', ctypes.c_uint16),
                ('nSamplesPerSec', ctypes.c_uint32), ('nAvgBytesPerSec', ctypes.c_uint32),
                ('nBlockAlign', ctypes.c_uint16), ('wBitsPerSample', ctypes.c_uint16),
                ('cbSize', ctypes.c_uint16)]


class _WaveFormatExtensible(ctypes.Structure):
    """mmreg.h WAVEFORMATEXTENSIBLE (packed, 40 bytes).

    SoundCard's cdef of this struct is not packed, so its Samples and SubFormat
    fields sit 2-4 bytes off; the real layout is built here instead.
    """
    _pack_ = 1
    _fields_ = [('Format', _WaveFormatEx), ('wValidBitsPerSample', ctypes.c_uint16),
                ('dwChannelMask', ctypes.c_uint32), ('SubFormat', ctypes.c_ubyte * 16)]


_WAVE_FORMAT_EXTENSIBLE = 0xFFFE
_SUBTYPE_IEEE_FLOAT = uuid.UUID('00000003-0000-0010-8000-00aa00389b71').bytes_le
_SPEAKER_MASKS = {1: 0x4, 2: 0x3}  # front center / front left + right
# SoundCard 0.4.6's own flags: rate adjust | auto-convert PCM | better SRC | no persist
_STREAM_FLAGS = 0x00100000 | 0x80000000 | 0x08000000 | 0x00080000
_STREAM_FLAG_LOOPBACK = 0x00020000


def _float32_format(samplerate, channels, channel_mask=0):
    fmt = _WaveFormatExtensible()
    fmt.Format.wFormatTag = _WAVE_FORMAT_EXTENSIBLE
    fmt.Format.nChannels = channels
    fmt.Format.nSamplesPerSec = samplerate
    fmt.Format.nAvgBytesPerSec = samplerate * channels * 4
    fmt.Format.nBlockAlign = channels * 4
    fmt.Format.wBitsPerSample = 32
    fmt.Format.cbSize = ctypes.sizeof(_WaveFormatExtensible) - ctypes.sizeof(_WaveFormatEx)
    fmt.wValidBitsPerSample = 32
    fmt.dwChannelMask = channel_mask or _SPEAKER_MASKS.get(channels, 0)
    fmt.SubFormat[:] = _SUBTYPE_IEEE_FLOAT
    return fmt


def _get_mix_format(mf, client):
    """Copy the common header before releasing the WASAPI allocation."""
    pp_format = mf._ffi.new('WAVEFORMATEXTENSIBLE**')
    try:
        mf._com.check_error(client[0][0].lpVtbl.GetMixFormat(client[0], pp_format))
        if pp_format[0] == mf._ffi.NULL:
            raise RuntimeError('WASAPI returned an empty mix format')
        address = int(mf._ffi.cast('uintptr_t', pp_format[0]))
        header = _WaveFormatEx.from_buffer_copy(ctypes.string_at(address, ctypes.sizeof(_WaveFormatEx)))
        channel_mask = 0
        if header.wFormatTag == _WAVE_FORMAT_EXTENSIBLE and header.cbSize >= 22:
            extended = _WaveFormatExtensible.from_buffer_copy(
                ctypes.string_at(address, ctypes.sizeof(_WaveFormatExtensible)),
            )
            channel_mask = extended.dwChannelMask
        return header, channel_mask
    finally:
        if pp_format[0] != mf._ffi.NULL:
            mf._ole32.CoTaskMemFree(pp_format[0])


def _query_microphone_mix_format(microphone):
    from soundcard import mediafoundation as mf

    client = microphone._audio_client()
    try:
        return _get_mix_format(mf, client)[0]
    finally:
        mf._com.release(client)


def _microphone_channels(microphone):
    try:
        return microphone.channels
    except AssertionError:
        # SoundCard 0.4.6 expects a 40-byte WAVEFORMATEXTENSIBLE property.
        return _query_microphone_mix_format(microphone).nChannels


def _microphone_format(microphone):
    if hasattr(microphone, '_audio_client'):
        try:
            fmt = _query_microphone_mix_format(microphone)
            return fmt.nChannels, fmt.nSamplesPerSec or 48000
        except Exception:
            pass
    return microphone.channels, 48000


def _float32_recorder(mf, client, samplerate, channels, blocksize, isloopback, channel_mask):
    """A SoundCard _Recorder initialized with our own float32 format.

    Mirrors _AudioClient.__init__ of SoundCard 0.4.6 (pinned in
    requirements.txt) minus its mix-format assertions.
    """
    recorder = mf._Recorder.__new__(mf._Recorder)
    recorder._ptr = client
    recorder.channelmap = list(range(channels))
    if blocksize is None:
        blocksize = recorder.deviceperiod[0] * samplerate
    fmt = _float32_format(int(samplerate), channels, channel_mask)
    flags = _STREAM_FLAGS | (_STREAM_FLAG_LOOPBACK if isloopback else 0)
    hr = client[0][0].lpVtbl.Initialize(
        client[0], mf._ole32.AUDCLNT_SHAREMODE_SHARED, flags,
        int(blocksize / samplerate * 10_000_000), 0,
        mf._ffi.cast('WAVEFORMATEXTENSIBLE*', ctypes.addressof(fmt)), mf._ffi.NULL)
    mf._com.check_error(hr)
    recorder.samplerate = samplerate
    recorder._idle_start_time = None
    return recorder


def _open_recorder(microphone, samplerate, channels, blocksize):
    """microphone.recorder(), but also for endpoints SoundCard cannot parse.

    SoundCard asserts the shared-mode mix format is float32
    WAVEFORMATEXTENSIBLE before IAudioClient::Initialize. Some drivers report
    plain WAVEFORMATEX / PCM, and recorder() dies with a bare AssertionError
    (2026-10-17 on a friend's PC: self mode never started). Shared mode with
    auto-convert PCM accepts any format, so ask for float32 directly.
    """
    from soundcard import mediafoundation as mf

    channels = int(channels)
    isloopback = bool(getattr(microphone, 'isloopback', False))
    client = microphone._audio_client()
    try:
        fmt, channel_mask = _get_mix_format(mf, client)
        if fmt.wFormatTag != _WAVE_FORMAT_EXTENSIBLE or fmt.cbSize != 22:
            print(f'[Audio] 麦克风「{microphone.name}」的系统格式 '
                  f'0x{fmt.wFormatTag:04X} / {fmt.nChannels}ch / '
                  f'{fmt.nSamplesPerSec}Hz / {fmt.wBitsPerSample}bit，改用 32 位浮点格式打开')
        return _float32_recorder(
            mf, client, samplerate, channels, blocksize, isloopback,
            channel_mask if fmt.nChannels == channels else 0,
        )
    except BaseException:
        mf._com.release(client)
        raise


class WasapiStream:
    """Expose the PCM16 read/close interface consumed by audio_capture."""

    def __init__(self, microphone, rate, channels, blocksize):
        from soundcard import mediafoundation as mf

        self._mf = mf
        self.recorder = _open_recorder(microphone, rate, channels, blocksize)
        recorder = self.recorder
        recorder._ppCaptureClient = None
        try:
            recorder._ppCaptureClient = mf._ffi.new('IAudioCaptureClient **')
            recorder._pending_chunk = np.zeros(0, dtype=np.float32)
            recorder._is_first_frame = True
            client = recorder._ptr[0]
            iid = mf._guidof('{C8ADBD64-E71E-48A0-A4DE-185C395CD317}')
            mf._com.check_error(client[0].lpVtbl.GetService(
                client, iid, mf._ffi.cast('void **', recorder._ppCaptureClient),
            ))
            mf._com.check_error(client[0].lpVtbl.Start(client))
        except BaseException:
            self.recorder = None
            self._release_clients(recorder)
            raise

    def read(self, frames, exception_on_overflow=False):
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='data discontinuity in recording')
            data = self.recorder.record(numframes=frames)
        samples = np.nan_to_num(np.asarray(data), nan=0.0, posinf=1.0, neginf=-1.0)
        return np.clip(np.rint(samples * 32768.0), -32768, 32767).astype(np.int16).tobytes()

    def stop_stream(self):
        self.close()

    def close(self):
        recorder, self.recorder = self.recorder, None
        if recorder is not None:
            try:
                client = recorder._ptr[0]
                self._mf._com.check_error(client[0].lpVtbl.Stop(client))
            finally:
                self._release_clients(recorder)

    def _release_clients(self, recorder):
        try:
            if recorder._ppCaptureClient is not None:
                self._mf._com.release(recorder._ppCaptureClient)
        finally:
            self._mf._com.release(recorder._ptr)


class WasapiSession:
    def __init__(self, microphone, apartment):
        self.microphone = microphone
        self.apartment = apartment
        self.device_id = PREFIX + str(microphone.id)
        channels, sample_rate = _microphone_format(microphone)
        self.info = dict(index=0, name=microphone.name, maxInputChannels=channels,
                         defaultSampleRate=sample_rate, capture_all_channels=True,
                         prefer_native_rate=True)

    def get_device_info_by_index(self, index):
        if index != 0:
            raise MicrophoneSelectionError('Invalid microphone session index')
        return self.info

    def get_default_input_device_info(self):
        return self.info

    def open(self, *, rate, channels, frames_per_buffer, input_device_index=0, **kwargs):
        self.get_device_info_by_index(input_device_index)
        return WasapiStream(self.microphone, rate, channels, frames_per_buffer)

    def close(self):
        if self.apartment is not None:
            apartment, self.apartment = self.apartment, None
            apartment.__exit__(None, None, None)


class WasapiAudioDevices:
    supports_hotplug = True

    def __init__(self, backend=None, apartment=com_apartment):
        self.backend = backend or _NativeEndpoints
        self.apartment = apartment
        self.active_captures = 0

    def refresh(self):
        # Every list_inputs call enumerates the current OS endpoints.
        pass

    def shutdown(self):
        # Recorder leases belong to the audio executor, which closes them.
        pass

    def list_inputs(self):
        with self.apartment():
            sc = self.backend()
            microphones = sc.all_microphones(include_loopback=False)
            devices = []
            for microphone in microphones:
                endpoint = str(microphone.id)
                try:
                    name, channels = microphone.name, _microphone_channels(microphone)
                except RuntimeError:
                    # An endpoint can disappear between enumeration and lookup.
                    continue
                devices.append(dict(id=PREFIX + endpoint, name=name,
                                    max_input_channels=channels,
                                    label_suffix=hashlib.sha256(endpoint.encode()).hexdigest()[:8]))
            try:
                default = sc.default_microphone()
                default_id, default_name = PREFIX + str(default.id), default.name
            except RuntimeError:
                default_id, default_name = None, None
        return dict(devices=devices, default_id=default_id, default_name=default_name)

    @staticmethod
    def validate(token, legacy_index=None):
        if legacy_index is not None and not token:
            raise MicrophoneSelectionError('旧麦克风序号无法安全恢复，请重新选择麦克风。')
        if token and (not isinstance(token, str) or not token.startswith(PREFIX)):
            raise MicrophoneSelectionError('麦克风选择已失效，请重新选择麦克风。')

    def _microphone(self, sc, token, legacy_index=None):
        self.validate(token, legacy_index)
        if not token:
            return sc.default_microphone()
        # Never use SoundCard's name/fuzzy matching API for a saved ID.
        for microphone in sc.all_microphones(include_loopback=False):
            if PREFIX + str(microphone.id) == token:
                return microphone
        raise MicrophoneSelectionError('所选麦克风未连接，正在等待该设备恢复。')

    def resolve(self, token, legacy_index=None):
        with self.apartment():
            mic = self._microphone(self.backend(), token, legacy_index)
            return PREFIX + str(mic.id)

    def acquire(self, token, legacy_index=None):
        apartment = self.apartment()
        apartment.__enter__()
        try:
            microphone = self._microphone(self.backend(), token, legacy_index)
            session = WasapiSession(microphone, apartment)
        except BaseException:
            apartment.__exit__(None, None, None)
            raise
        self.active_captures += 1
        return session, 0

    def release(self, session):
        try:
            session.close()
        finally:
            self.active_captures = max(0, self.active_captures - 1)
