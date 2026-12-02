from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock, Thread
from urllib.request import Request, urlopen

from proxy_detector import refresh_system_proxy_env
from resource_path import get_persistent_data_path, get_user_data_path


DEFAULT_MODEL = "qwen2.5-3b"
LOCAL_TRANSLATION_MODELS = {
    "qwen2.5-3b": {
        "name": "Qwen2.5-3B Instruct",
        "filename": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
    },
    "qwen2.5-1.5b": {
        "name": "Qwen2.5-1.5B Instruct",
        "filename": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
    },
    "custom": {"name": "Custom GGUF"},
}
_lock = Lock()
_download = {"running": False, "model": None, "percent": None, "error": None}


def storage_dir() -> Path:
    return Path(get_persistent_data_path("local_translation_models"))


def get_model_path(model_id: str, custom_path: str = "") -> Path | None:
    if model_id == "custom":
        if not custom_path:
            return None
        paths = (Path(custom_path).expanduser().absolute(),)
    else:
        entry = LOCAL_TRANSLATION_MODELS.get(model_id)
        if entry is None:
            return None
        filename = entry["filename"]
        paths = (storage_dir() / filename, Path(get_user_data_path("local_translation_models")) / filename)
    return next((path for path in paths if path.suffix.lower() == ".gguf" and path.is_file()), None)


def is_model_ready(model_id: str, custom_path: str = "") -> bool:
    return get_model_path(model_id, custom_path) is not None


def get_download_status() -> dict:
    with _lock:
        return dict(_download)


def _update_download(**values):
    with _lock:
        _download.update(values)


def _download_worker(model_id, destination):
    temporary = None
    try:
        refresh_system_proxy_env()
        destination.parent.mkdir(parents=True, exist_ok=True)
        request = Request(LOCAL_TRANSLATION_MODELS[model_id]["url"], headers={"User-Agent": "GanlanTranslate"})
        with urlopen(request, timeout=30) as response:
            total = int(response.headers.get("Content-Length") or 0)
            with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as output:
                temporary = Path(output.name)
                header = response.read(4)
                if header != b"GGUF":
                    raise ValueError("Invalid GGUF header")
                done = output.write(header)
                while chunk := response.read(1024 * 1024):
                    done += output.write(chunk)
                    if total:
                        _update_download(percent=min(99, done * 100 // total))
            if total and done != total:
                raise ValueError("Incomplete GGUF download")
        temporary.replace(destination)
        _update_download(running=False, percent=100)
    except Exception:
        try:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        finally:
            _update_download(running=False, error="GGUF download failed")


def download_local_translation_model(model_id: str) -> bool:
    """Start a background download and return whether a new job was started."""
    entry = LOCAL_TRANSLATION_MODELS.get(model_id)
    if entry is None or "url" not in entry:
        raise ValueError("Unknown downloadable translation model")
    with _lock:
        if _download["running"] or is_model_ready(model_id):
            return False
        _download.update(running=True, model=model_id, percent=None, error=None)
        try:
            Thread(
                target=_download_worker, args=(model_id, storage_dir() / entry["filename"]),
                name="local-translation-download", daemon=True,
            ).start()
        except BaseException:
            _download.update(running=False)
            raise
    return True
