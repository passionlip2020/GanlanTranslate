"""Capture startup diagnostics for the windowed launchers."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
import ctypes
import http.client
from importlib import import_module
from ipaddress import ip_address
import json
from pathlib import Path
import sys
from tempfile import gettempdir
import traceback
from threading import Thread


def _isolated_network(event, args):
    if event in ('socket.bind', 'socket.connect', 'socket.sendto'):
        address = args[1]
        if not isinstance(address, tuple) or not ip_address(address[0]).is_loopback or address[1] == 5001:
            raise RuntimeError(f'Self-check networking must use isolated loopback ports: {event} {address!r}')


@contextmanager
def loopback_http(app):
    from werkzeug.serving import make_server

    server = make_server("127.0.0.1", 0, app)
    assert server.server_port != 5001
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def check_main_asr_runtime(port):
    """Exercise the packaged native modules and the ASR routes over loopback HTTP."""
    from unittest.mock import patch

    # Keep main-only dependencies out of the VR launcher's import graph.
    config = import_module("config")
    onnxruntime = import_module("onnxruntime")
    soundfile = import_module("soundfile")
    models = import_module("local_asr.model_manager")
    wasapi = import_module("wasapi_microphones")

    def request(path, payload=None):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        try:
            if payload is None:
                connection.request("GET", path)
            else:
                connection.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
            response = connection.getresponse()
            return response.status, json.load(response)
        finally:
            connection.close()

    for module_name in ("audioop", "gguf", "huggingface_hub", "kaldi_native_fbank", "pydub", "sentencepiece", "socksio"):
        import_module(module_name)
    assert soundfile.__libsndfile_version__
    assert onnxruntime.__version__ == "1.32.0", onnxruntime.__version__
    assert "DmlExecutionProvider" not in onnxruntime.get_available_providers()
    status, features = request("/api/features")
    assert status == 200 and features["local_asr_build_enabled"] is True
    for engine in ("sensevoice", "qwen3-asr"):
        assert features["engines"][engine]["runtime_available"] is True, features["engines"][engine]
    status, local = request("/api/local-asr/status")
    assert status == 200 and all(engine["runtime_available"] for engine in local["engines"].values())
    runtime = models.qwen_llama_runtime_dir()
    assert runtime is not None
    if getattr(sys, "frozen", False):
        assert runtime.is_relative_to(Path(sys._MEIPASS))
        assert (Path(sys._MEIPASS) / "GANLAN_LOCAL_ASR_BUILD").is_file()
    models.prepare_qwen_llama_runtime_env()
    vendor = models.ensure_vendor_sources("qwen3-asr")
    with patch.object(sys, "path", [str(vendor.parent), *sys.path]):
        llama = import_module("qwen_asr_gguf.inference.llama")
        import_module("qwen_asr_gguf.inference.asr")
        llama.init_llama_lib()
        assert Path(llama.llama._name).name == "llama.dll"
        llama.llama.llama_supports_gpu_offload.restype = ctypes.c_bool
        print(f"llama.dll loaded, Vulkan GPU offload={llama.llama.llama_supports_gpu_offload()}")
    print("Local ASR build enabled, SenseVoice and Qwen3-ASR runtimes available, standard ONNX Runtime 1.32.0")

    status, devices = request("/api/audio/input-devices")
    assert status == 200, status
    backend = wasapi.soundcard_backend()
    with wasapi.com_apartment():
        expected = {wasapi.PREFIX + str(device.id) for device in backend.all_microphones(include_loopback=False)}
    assert expected == {device["id"] for device in devices["devices"]}
    assert all(device["max_input_channels"] > 0 for device in devices["devices"])
    print(f"GET /api/audio/input-devices HTTP 200, all {len(expected)} WASAPI input endpoints")

    with (
        patch.object(config, "PREFERRED_ASR_BACKEND", "qwen_audio3"),
        patch.object(config, "OTHERS_ASR_BACKEND", ""),
        patch.object(config, "USE_INTERNATIONAL_ENDPOINT", False),
        patch.object(config, "CONFIG_APPLIED_AT_MS", config.CONFIG_APPLIED_AT_MS),
    ):
        status, models = request("/api/asr/models")
        assert status == 200 and set(config.ASR_MODEL_IDS) == {model["id"] for model in models["models"]}
        assert models["others_model"] == "" and models["effective_others"] == "qwen_audio3"
        status, models = request("/api/asr/models", {"self_model": "qwen", "others_model": "local:sensevoice"})
        assert status == 200 and (models["effective_self"], models["effective_others"]) == ("qwen", "local:sensevoice")
        status, models = request("/api/asr/models", {"self_model": "local:qwen3-asr"})
        assert status == 200 and (models["effective_self"], models["effective_others"]) == (
            "local:qwen3-asr", "local:sensevoice",
        )
        assert request("/api/asr/models", {"self_model": "invalid"})[0] == 400
        with patch.object(config, "USE_INTERNATIONAL_ENDPOINT", True):
            status, models = request("/api/asr/models", {"self_model": "dashscope", "others_model": ""})
            assert status == 200 and models["effective_self"] == models["effective_others"] == "qwen_audio3"
            assert next(model for model in models["models"] if model["id"] == "dashscope")["available"] is False
    print("ASR model API passed: six models, independent cloud Qwen, two local engines, follow Self, international Fun-ASR")


def run_self_check(check, name):
    report = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(gettempdir()) / f"{name}-self-check.log"
    sys.addaudithook(_isolated_network)
    with report.open("w", encoding="utf-8", buffering=1) as output:
        with redirect_stdout(output), redirect_stderr(output):
            print(f"{name} runtime: {'frozen' if getattr(sys, 'frozen', False) else 'source'}")
            try:
                check()
            except Exception:
                traceback.print_exc(file=output)
                return 1
        print("PASS", file=output)
    return 0
