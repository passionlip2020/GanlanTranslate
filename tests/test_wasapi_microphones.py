"""Tests for wasapi_microphones: opening endpoints whose mix format SoundCard rejects."""

from __future__ import annotations

import ctypes
from contextlib import nullcontext
import sys
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(sys.platform != 'win32', reason='WASAPI is Windows only')

import wasapi_microphones as wm  # noqa: E402

FLOAT_SUBTYPE = bytes.fromhex('0300000000001000800000aa00389b71')


@pytest.fixture(scope='module')
def mf():
    wm.soundcard_backend()
    from soundcard import mediafoundation
    return mediafoundation


class FakeAudioClient:
    """Stands in for IAudioClient**: client[0][0].lpVtbl.Method(client[0], ...)."""

    def __init__(self, mf, mix_format: bytes, allocation_size=48):
        self.mf = mf
        self.mix_format = mix_format
        self.initialized = None
        self.flags = None
        self.released = 0
        self.allocation_size = allocation_size
        self.ole32 = ctypes.WinDLL('ole32')
        self.ole32.CoTaskMemAlloc.restype = ctypes.c_void_p
        self.ole32.CoTaskMemAlloc.argtypes = [ctypes.c_size_t]

    def as_pointer(self):
        return [[SimpleNamespace(lpVtbl=self)]]

    def GetMixFormat(self, this, pp_format):
        # Real GetMixFormat hands out CoTaskMemAlloc memory; SoundCard's
        # struct is 44 bytes unpacked, so leave room for it to read.
        address = self.ole32.CoTaskMemAlloc(self.allocation_size)
        ctypes.memset(address, 0, self.allocation_size)
        ctypes.memmove(address, self.mix_format, len(self.mix_format))
        pp_format[0] = self.mf._ffi.cast('WAVEFORMATEXTENSIBLE*', address)
        return 0

    def GetDevicePeriod(self, this, p_default, p_minimum):
        p_default[0] = 100_000
        p_minimum[0] = 30_000
        return 0

    def Initialize(self, this, sharemode, flags, duration, periodicity, p_format, session):
        address = int(self.mf._ffi.cast('uintptr_t', p_format))
        self.initialized = ctypes.string_at(address, 40)
        self.flags = flags
        return 0

    def Release(self, this):
        self.released += 1
        return 0


class FakeMicrophone:
    name = 'Fake Mic'
    isloopback = False

    def __init__(self, client):
        self.client = client

    def _audio_client(self):
        return self.client.as_pointer()


def pcm16_stereo_waveformatex(rate=48000) -> bytes:
    fmt = wm._WaveFormatEx(wFormatTag=1, nChannels=2, nSamplesPerSec=rate,
                           nAvgBytesPerSec=rate * 4, nBlockAlign=4, wBitsPerSample=16, cbSize=0)
    return bytes(fmt)


def float32_extensible() -> bytes:
    return bytes(wm._float32_format(48000, 2))


def test_float32_format_layout():
    assert ctypes.sizeof(wm._WaveFormatEx) == 18
    assert ctypes.sizeof(wm._WaveFormatExtensible) == 40
    data = bytes(wm._float32_format(16000, 1))
    fmt = wm._WaveFormatEx.from_buffer_copy(data[:18])
    assert (fmt.wFormatTag, fmt.nChannels, fmt.nSamplesPerSec) == (0xFFFE, 1, 16000)
    assert (fmt.nAvgBytesPerSec, fmt.nBlockAlign, fmt.wBitsPerSample, fmt.cbSize) == (64000, 4, 32, 22)
    assert int.from_bytes(data[18:20], 'little') == 32      # wValidBitsPerSample
    assert int.from_bytes(data[20:24], 'little') == 0x4     # front center
    assert data[24:40] == FLOAT_SUBTYPE


def test_plain_pcm_endpoint_falls_back_to_float32(mf, capsys):
    client = FakeAudioClient(mf, pcm16_stereo_waveformatex())
    recorder = wm._open_recorder(FakeMicrophone(client), 16000, 2, 1024)

    assert isinstance(recorder, mf._Recorder)
    assert recorder.samplerate == 16000
    assert recorder.channelmap == [0, 1]
    assert client.initialized == bytes(wm._float32_format(16000, 2))
    assert client.flags == wm._STREAM_FLAGS
    assert client.released == 0
    out = capsys.readouterr().out
    assert 'Fake Mic' in out and '0x0001 / 2ch / 48000Hz / 16bit' in out


def test_float32_endpoint_uses_packed_format_without_fallback_message(mf, capsys):
    client = FakeAudioClient(mf, float32_extensible())
    recorder = wm._open_recorder(FakeMicrophone(client), 16000, 1, 1024)

    assert isinstance(recorder, mf._Recorder)
    # Native float32 devices keep the normal quiet startup.
    initialized = wm._WaveFormatEx.from_buffer_copy(client.initialized[:18])
    assert (initialized.wFormatTag, initialized.nChannels, initialized.nSamplesPerSec) == (0xFFFE, 1, 16000)
    assert capsys.readouterr().out == ''


def test_failed_fallback_releases_client(mf):
    client = FakeAudioClient(mf, pcm16_stereo_waveformatex())
    client.Initialize = lambda *args: 0x88890008 - (1 << 32)  # AUDCLNT_E_UNSUPPORTED_FORMAT

    with pytest.raises(Exception):
        wm._open_recorder(FakeMicrophone(client), 16000, 1, 1024)
    assert client.released == 1


def test_plain_pcm_channel_fallback_preserves_endpoint_and_releases_resources(mf, monkeypatch):
    import soundcard

    freed = []

    def free_mix_format(pointer):
        freed.append(int(mf._ffi.cast('uintptr_t', pointer)))
        mf._ole32.CoTaskMemFree(pointer)

    monkeypatch.setattr(soundcard, 'mediafoundation', SimpleNamespace(
        _ffi=mf._ffi, _com=mf._com, _ole32=SimpleNamespace(CoTaskMemFree=free_mix_format),
    ))

    class PlainMicrophone(FakeMicrophone):
        id = '{0.0.1.00000000}.{endpoint-id}'

        @property
        def channels(self):
            raise AssertionError('SoundCard expected a 40-byte property')

    client = FakeAudioClient(mf, pcm16_stereo_waveformatex(44100), allocation_size=18)
    mic = PlainMicrophone(client)
    other = SimpleNamespace(id='standard-endpoint', name='Standard Mic', channels=1)
    backend = SimpleNamespace(
        all_microphones=lambda include_loopback: [mic, other],
        default_microphone=lambda: mic,
    )
    devices = wm.WasapiAudioDevices(backend=lambda: backend, apartment=nullcontext)
    listed = devices.list_inputs()
    assert listed['default_id'] == 'wasapi:' + mic.id
    assert [(d['id'], d['max_input_channels']) for d in listed['devices']] == [
        ('wasapi:' + mic.id, 2), ('wasapi:standard-endpoint', 1),
    ]
    session, index = devices.acquire('wasapi:' + mic.id)
    try:
        assert session.device_id == 'wasapi:' + mic.id
        info = session.get_device_info_by_index(index)
        assert info['maxInputChannels'] == 2
        assert info['defaultSampleRate'] == 44100
        assert info['prefer_native_rate'] is True
    finally:
        devices.release(session)
    assert client.released == len(freed) == 2

@pytest.mark.parametrize('failure', ['get-id', 'friendly-name', None])
def test_native_endpoint_allocations_are_freed_on_success_and_failure(mf, monkeypatch, failure):
    from unittest.mock import Mock
    import soundcard

    ffi = mf._ffi
    ole32 = ctypes.WinDLL('ole32')
    ole32.CoTaskMemAlloc.argtypes = [ctypes.c_size_t]
    ole32.CoTaskMemAlloc.restype = ctypes.c_void_p
    endpoint_id = '{0.0.1.00000000}.{test-microphone}'
    friendly_name = '甘岚测试麦克风'
    allocations, released, references = [], [], []

    def allocate_text(text):
        encoded = (text + '\0').encode('utf-16-le')
        address = ole32.CoTaskMemAlloc(len(encoded))
        ctypes.memmove(address, encoded, len(encoded))
        allocations.append(address)
        return address

    def interface(name, **methods):
        def release(_this):
            released.append(name)
            return 0

        table = ffi.new(f'{name}Vtbl *')
        for method, implementation in {**methods, 'Release': release}.items():
            callback = ffi.callback(ffi.typeof(getattr(table, method)), implementation)
            setattr(table, method, callback)
            references.append(callback)
        instance = ffi.new(f'{name} *', {'lpVtbl': table})
        references.extend([table, instance])
        return instance

    def get_id(_this, out):
        out[0] = ffi.cast('LPWSTR', allocate_text(endpoint_id))
        return -1 if failure == 'get-id' else 0

    def get_value(_this, _key, out):
        out.vt = 31
        out.data = ffi.cast('void *', allocate_text(friendly_name))
        return -1 if failure == 'friendly-name' else 0

    store = interface('IPropertyStore', GetValue=get_value)

    def open_store(_this, _access, out):
        out[0] = store
        return 0

    def get_mix_format(_this, out):
        data = pcm16_stereo_waveformatex()
        address = ole32.CoTaskMemAlloc(len(data))
        ctypes.memmove(address, data, len(data))
        allocations.append(address)
        out[0] = ffi.cast('WAVEFORMATEXTENSIBLE *', address)
        return 0

    client = interface('IAudioClient', GetMixFormat=get_mix_format)

    def activate(_this, _iid, _context, _params, out):
        out[0] = ffi.cast('void *', client)
        return 0

    device = interface('IMMDevice', GetId=get_id, OpenPropertyStore=open_store, Activate=activate)

    def item(_this, _index, out):
        out[0] = device
        return 0

    def count(_this, out):
        out[0] = 1
        return 0

    collection = interface('IMMDeviceCollection', Item=item, GetCount=count)

    def enumerate_endpoints(_this, _flow, _state, out):
        out[0] = collection
        return 0

    def default(_this, _flow, _role, out):
        out[0] = device
        return 0

    enumerator = interface('IMMDeviceEnumerator', EnumAudioEndpoints=enumerate_endpoints,
                           GetDefaultAudioEndpoint=default, GetDevice=item)

    def create(_class, _outer, _context, _interface, out):
        out[0] = ffi.cast('void *', enumerator)
        return 0

    freed, cleared = [], []

    def free(pointer):
        freed.append(int(ffi.cast('uintptr_t', pointer)))
        mf._ole32.CoTaskMemFree(pointer)

    def clear(pointer):
        cleared.append(int(ffi.cast('uintptr_t', pointer.data)))
        return mf._ole32.PropVariantClear(pointer)

    monkeypatch.setattr(wm, 'soundcard_backend', Mock())
    monkeypatch.setattr(soundcard, 'mediafoundation', SimpleNamespace(
        _ffi=ffi, _com=mf._com, _guidof=mf._guidof,
        _ole32=SimpleNamespace(CoCreateInstance=create, CoTaskMemFree=free, PropVariantClear=clear),
    ))
    devices = wm.WasapiAudioDevices(apartment=nullcontext)
    result = devices.list_inputs()
    assert result['default_id'] == (None if failure else wm.PREFIX + endpoint_id)
    if failure is None:
        assert [(d['id'], d['name'], d['max_input_channels']) for d in result['devices']] == [
            (wm.PREFIX + endpoint_id, friendly_name, 2),
        ]
        assert devices.resolve(wm.PREFIX + endpoint_id) == wm.PREFIX + endpoint_id
        assert devices.resolve(None) == wm.PREFIX + endpoint_id
        session, _ = devices.acquire(wm.PREFIX + endpoint_id)
        assert session.info['defaultSampleRate'] == 48000
        devices.release(session)
        assert released.count('IAudioClient') == 2
    else:
        assert result['devices'] == []
    assert sorted(allocations) == sorted(freed + cleared)
    assert released.count('IPropertyStore') == len(cleared)
    assert released.count('IMMDeviceCollection') >= 1
    assert released.count('IMMDevice') >= 2
    assert released.count('IMMDeviceEnumerator') >= 2


@pytest.mark.parametrize('failure', ['get-service', 'start', 'stop'])
def test_stream_releases_both_clients_on_native_failure(mf, failure):
    ffi = mf._ffi
    releases = []

    @ffi.callback(ffi.typeof(ffi.new('IAudioCaptureClientVtbl *').Release))
    def release(_this):
        releases.append('capture')
        return 0

    table = ffi.new('IAudioCaptureClientVtbl *', {'Release': release})
    capture = ffi.new('IAudioCaptureClient *', {'lpVtbl': table})
    client = FakeAudioClient(mf, float32_extensible())

    def get_service(_this, _iid, out):
        out[0] = ffi.cast('void *', capture)
        return -1 if failure == 'get-service' else 0

    client.GetService = get_service
    client.Start = lambda _this: -1 if failure == 'start' else 0
    client.Stop = lambda _this: -1 if failure == 'stop' else 0

    if failure == 'stop':
        stream = wm.WasapiStream(FakeMicrophone(client), 16000, 1, 1024)
        with pytest.raises(RuntimeError):
            stream.close()
        stream.close()
    else:
        with pytest.raises(RuntimeError):
            wm.WasapiStream(FakeMicrophone(client), 16000, 1, 1024)
    assert releases == ['capture']
    assert client.released == 1
