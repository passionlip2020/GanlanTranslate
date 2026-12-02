from __future__ import annotations

import logging
import ctypes
import hashlib
import os
import shutil
import sys
from pathlib import Path
from threading import Lock, Thread
from typing import Optional
from urllib.request import Request, urlopen

from . import LOCAL_ASR_DISPLAY_NAMES, get_engine_runtime_issues
from proxy_detector import refresh_system_proxy_env
from resource_path import get_persistent_data_path, get_user_data_path

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
VENDOR_DIR = PACKAGE_DIR / "vendor"

# Qwen3 GGUF 解码依赖的 llama.cpp Vulkan 运行时（Windows DLL / Linux .so），与权重一并放用户可写目录
QWEN_LLAMA_VULKAN_BIN_DIR_NAME = "qwen_llama_vulkan_bin"
_llama_probe_lock = Lock()
_verified_llama_bins: dict[Path, list] = {}
_download_lock = Lock()
_silero_download_lock = Lock()
_download_state = {"running": False, "engine": None, "phase": None, "percent": None, "error": None}
_download_errors: dict[str, str] = {}


def _qwen_llama_vulkan_user_bin() -> Path:
    return MODELS_DIR / QWEN_LLAMA_VULKAN_BIN_DIR_NAME


def _qwen_llama_vulkan_vendor_bin() -> Path:
    return VENDOR_DIR / "qwen_asr_gguf" / "inference" / "bin"


def qwen_llama_bundle_dir() -> Path:
    return PACKAGE_DIR / "models" / QWEN_LLAMA_VULKAN_BIN_DIR_NAME


def _llama_vulkan_bin_has_core_dlls(path: Path) -> bool:
    if not path.is_dir():
        return False
    if sys.platform == "win32":
        # Windows: ggml CPU backend depends on OpenMP runtime in this folder.
        names = ("llama.dll", "ggml.dll", "ggml-base.dll", "libomp140.x86_64.dll",
                 "ggml-vulkan.dll", "ggml-cpu-x64.dll")
    elif sys.platform == "darwin":
        names = ("libllama.dylib", "libggml.dylib", "libggml-base.dylib")
    else:
        # Linux: OpenMP runtime (libgomp/libomp) is expected from system packages.
        # We only require llama/ggml core .so files here for readiness checks.
        names = ("libllama.so", "libggml.so", "libggml-base.so")
    return all((path / n).is_file() for n in names)


def _probe_llama_bin(path: Path) -> bool:
    if not _llama_vulkan_bin_has_core_dlls(path):
        return False
    with _llama_probe_lock:
        if path in _verified_llama_bins:
            return True
        try:
            libraries = []
            if sys.platform == "win32":
                with os.add_dll_directory(str(path)):
                    for name in ("llama.dll", "ggml-vulkan.dll", "ggml-cpu-x64.dll"):
                        libraries.append(ctypes.CDLL(str(path / name)))
                    libraries[0].llama_model_default_params
            else:
                suffix = "dylib" if sys.platform == "darwin" else "so"
                libraries.append(ctypes.CDLL(str(path / f"libllama.{suffix}")))
                libraries[0].llama_model_default_params
        except (OSError, AttributeError):
            logger.debug("Cannot load llama.cpp runtime from %s", path, exc_info=True)
            return False
        # ggml registers process-wide C++ handlers. Keep the DLLs loaded.
        _verified_llama_bins[path] = libraries
        return True


def qwen_llama_runtime_dir() -> Path | None:
    cached_bins = (root / QWEN_LLAMA_VULKAN_BIN_DIR_NAME for root in _model_roots())
    for path in (qwen_llama_bundle_dir(), *cached_bins, _qwen_llama_vulkan_vendor_bin()):
        if _probe_llama_bin(path.resolve()):
            return path.resolve()
    return None


def prepare_qwen_llama_runtime_env() -> Path | None:
    """供 llama.py 通过 GANLAN_QWEN_LLAMA_BIN 加载与 exe 同目录下的 Vulkan DLL（先于 import llama 调用）。"""
    path = qwen_llama_runtime_dir()
    if path is None:
        os.environ.pop("GANLAN_QWEN_LLAMA_BIN", None)
    else:
        os.environ["GANLAN_QWEN_LLAMA_BIN"] = str(path)
    return path


def _default_models_dir() -> Path:
    get_path = get_persistent_data_path if getattr(sys, "frozen", False) else get_user_data_path
    return Path(get_path("local_asr_models"))


MODELS_DIR = _default_models_dir()


def _model_roots() -> tuple[Path, ...]:
    return tuple(dict.fromkeys((
        MODELS_DIR,
        Path(get_user_data_path("local_asr_models")),
        Path(get_persistent_data_path("local_asr_models")),
    )))

# 单文件运行时 VENDOR_DIR 在 _MEIPASS 下，仅用于读取打包自带的只读副本；可写 vendor 代码见 _qwen_vendor_package_dir()
SENSEVOICE_ONNX_DIR_NAME = "sensevoice-onnx"
SENSEVOICE_ONNX_REPO = "lovemefan/SenseVoice-onnx"
SENSEVOICE_ENCODER_ONNX = "sense-voice-encoder-int8.onnx"
SENSEVOICE_ONNX_FILES = (
    "embedding.npy",
    SENSEVOICE_ENCODER_ONNX,
    "am.mvn",
    "chn_jpn_yue_eng_ko_spectok.bpe.model",
)

ASR_MODEL_IDS = {
    "sensevoice": SENSEVOICE_ONNX_REPO,
    "qwen3-asr": "Qwen3-ASR-1.7B",
}

QWEN3_ASR_FILES = [
    "qwen3_asr_encoder_frontend.int4.onnx",
    "qwen3_asr_encoder_backend.int4.onnx",
    "qwen3_asr_llm.q4_k.gguf",
]

QWEN3_ASR_DIR_NAME = "qwen3-asr"

# HaujetZhao/Qwen3-ASR-GGUF zip 内仅有 Encoder ONNX×2 + Decoder GGUF；llama.cpp Vulkan DLL 由 download_qwen3_asr() / prefetch_llama_cpp_vulkan_for_pyinstaller_bundle() 从 ggml-org 拉取，不进 Git（手动 workflow「Pack Local ASR model bundles」或本机运行同上函数下载）。
QWEN3_ASR_MODEL_URL = (
    "https://github.com/HaujetZhao/Qwen3-ASR-GGUF/releases/download/models/"
    "Qwen3-ASR-1.7B-gguf.zip"
)
LLAMA_CPP_DLL_URL_TEMPLATE = (
    "https://github.com/ggml-org/llama.cpp/releases/download/{tag}/"
    "llama-{tag}-bin-win-vulkan-x64.zip"
)
LLAMA_CPP_TAG = "b8391"
LLAMA_CPP_ZIP_SHA256 = "6994fc2f2122de0cd5b404124969084c326bf5dc80ca0808340bb5bd988bfe6f"

SILERO_VAD_DIR_NAME = "silero_vad"
SILERO_VAD_ONNX_NAME = "silero_vad_16k_op15.onnx"
SILERO_VAD_ONNX_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/master/"
    f"src/silero_vad/data/{SILERO_VAD_ONNX_NAME}"
)

_MODEL_SIZE_BYTES = {
    "silero-vad": 1_300_000,
    "sensevoice": 380_000_000,
    "qwen3-asr": 770_000_000,
}

_QWEN3_VENDOR_URLS = {
    "asr_engine.py": "https://raw.githubusercontent.com/TheDeathDragon/LiveTranslate/main/qwen_asr_gguf/asr_engine.py",
    "inference/asr.py": "https://raw.githubusercontent.com/TheDeathDragon/LiveTranslate/main/qwen_asr_gguf/inference/asr.py",
    "inference/schema.py": "https://raw.githubusercontent.com/TheDeathDragon/LiveTranslate/main/qwen_asr_gguf/inference/schema.py",
    "inference/encoder.py": "https://raw.githubusercontent.com/TheDeathDragon/LiveTranslate/main/qwen_asr_gguf/inference/encoder.py",
    "inference/llama.py": "https://raw.githubusercontent.com/TheDeathDragon/LiveTranslate/main/qwen_asr_gguf/inference/llama.py",
    "inference/utils.py": "https://raw.githubusercontent.com/TheDeathDragon/LiveTranslate/main/qwen_asr_gguf/inference/utils.py",
}


def _qwen_vendor_files_complete(base_dir: Path) -> bool:
    required = list(_QWEN3_VENDOR_URLS) + ["__init__.py", "inference/__init__.py"]
    return all((base_dir / relative_path).is_file() for relative_path in required)


def apply_cache_env() -> None:
    resolved = str(MODELS_DIR.resolve())
    os.environ["HF_HOME"] = os.path.join(resolved, "huggingface")
    # 让 HuggingFace Hub、urllib 下载、websocket/socks 代理等统一复用系统代理。
    refresh_system_proxy_env()


def _qwen_vendor_package_dir() -> Path:
    """Qwen 胶水代码：开发态用仓库 vendor；冻结构建优先用打包进 _MEIPASS 的只读副本，完整则不再依赖 local_asr_models 或联网下载。"""
    if not getattr(sys, "frozen", False):
        return VENDOR_DIR / "qwen_asr_gguf"
    bundle = VENDOR_DIR / "qwen_asr_gguf"
    if bundle.is_dir() and _qwen_vendor_files_complete(bundle):
        return bundle
    for root in _model_roots():
        cached = root / "vendor" / "qwen_asr_gguf"
        if _qwen_vendor_files_complete(cached):
            return cached
    return MODELS_DIR / "vendor" / "qwen_asr_gguf"


def _seed_qwen_vendor_from_bundle(dest: Path) -> None:
    """将 exe 内只读 vendor 树合并复制到 dest，避免首次运行向 _MEIPASS 下载且重启后丢失。"""
    if not getattr(sys, "frozen", False):
        return
    bundle_root = VENDOR_DIR / "qwen_asr_gguf"
    if not bundle_root.is_dir():
        return
    binary_suffixes = {".dll", ".so", ".dylib"}
    for path in bundle_root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() in binary_suffixes:
            continue
        rel = path.relative_to(bundle_root)
        dst = dest / rel
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)


def _silero_onnx_bundle_path() -> Path:
    return PACKAGE_DIR / "models" / SILERO_VAD_DIR_NAME / SILERO_VAD_ONNX_NAME


def _silero_onnx_user_path() -> Path:
    if getattr(sys, "frozen", False):
        return MODELS_DIR / SILERO_VAD_DIR_NAME / SILERO_VAD_ONNX_NAME
    return PACKAGE_DIR / "models" / SILERO_VAD_DIR_NAME / SILERO_VAD_ONNX_NAME


def _silero_paths():
    relative = Path(SILERO_VAD_DIR_NAME) / SILERO_VAD_ONNX_NAME
    return (
        _silero_onnx_bundle_path(),
        _silero_onnx_user_path(),
        *(root / relative for root in _model_roots()),
        Path(get_user_data_path("local_asr/models")) / relative,
    )


def silero_onnx_path() -> Path:
    """Bundled ONNX (PyInstaller) first, else user cache under MODELS_DIR."""
    return next((path for path in _silero_paths() if path.is_file()), _silero_onnx_user_path())


def _sensevoice_onnx_bundle_dir() -> Path:
    return PACKAGE_DIR / "models" / SENSEVOICE_ONNX_DIR_NAME


def _sensevoice_onnx_user_dir() -> Path:
    return MODELS_DIR / SENSEVOICE_ONNX_DIR_NAME


def _sensevoice_onnx_ready(path: Path) -> bool:
    return all((path / name).is_file() for name in SENSEVOICE_ONNX_FILES)


def sensevoice_onnx_model_dir() -> Path | None:
    """PyInstaller bundled tree first, then user cache."""
    bundle = _sensevoice_onnx_bundle_dir()
    if _sensevoice_onnx_ready(bundle):
        return bundle
    for root in _model_roots():
        cached = root / SENSEVOICE_ONNX_DIR_NAME
        if _sensevoice_onnx_ready(cached):
            return cached
    return None


def _ensure_llama_cpp_vulkan_to(bin_dir: Path) -> None:
    """若 bin_dir 中缺少 llama/ggml 主库，则从 ggml-org llama.cpp win-vulkan x64 release 解压写入。"""
    from tempfile import TemporaryDirectory
    import zipfile

    if sys.platform != "win32":
        logger.info("Skipping llama.cpp Vulkan bundle download on %s", sys.platform)
        return

    tag_file = bin_dir / "release-tag.txt"
    if (tag_file.is_file() and tag_file.read_text(encoding="ascii").strip() == LLAMA_CPP_TAG
            and _probe_llama_bin(bin_dir.resolve())):
        return

    bin_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=bin_dir.parent) as work:
        staging = Path(work)
        dll_zip = staging / "llama-cpp-vulkan.zip"
        tag = LLAMA_CPP_TAG
        _download_file(LLAMA_CPP_DLL_URL_TEMPLATE.format(tag=tag), dll_zip, f"llama.cpp Vulkan {tag}")
        with dll_zip.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != LLAMA_CPP_ZIP_SHA256:
                raise RuntimeError(f"llama.cpp Vulkan {tag}: SHA-256 mismatch")
        with zipfile.ZipFile(dll_zip) as archive:
            for member in archive.namelist():
                basename = os.path.basename(member)
                if basename in ("llama.dll", "libomp140.x86_64.dll") or (
                    basename.startswith("ggml") and basename.endswith(".dll")
                ):
                    with archive.open(member) as src, (staging / basename).open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        if not _llama_vulkan_bin_has_core_dlls(staging):
            raise RuntimeError(f"llama.cpp Vulkan {tag}: incomplete archive")
        for dll in staging.glob("*.dll"):
            dll.replace(bin_dir / dll.name)
        tag_file.write_text(tag + "\n", encoding="ascii")
    logger.info("llama.cpp Vulkan DLLs extracted to %s", bin_dir)


def prefetch_llama_cpp_vulkan_for_pyinstaller_bundle() -> None:
    """将 llama.cpp Vulkan DLL 写入 local_asr/models/qwen_llama_vulkan_bin，供 Qwen3 资源 zip（手动 workflow）或本机缓存。"""
    _ensure_llama_cpp_vulkan_to(qwen_llama_bundle_dir())


def prefetch_sensevoice_for_pyinstaller_bundle() -> None:
    """将 SenseVoice INT8 ONNX 下载到 local_asr/models/sensevoice-onnx，供 SenseVoice 资源 zip（手动 workflow）或本机开发打包。"""
    apply_cache_env()
    dest = _sensevoice_onnx_bundle_dir()
    if _sensevoice_onnx_ready(dest):
        logger.info("SenseVoice ONNX already present under %s", dest)
        return
    from huggingface_hub import snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading SenseVoice ONNX (INT8) to %s", dest)
    snapshot_download(
        repo_id=SENSEVOICE_ONNX_REPO,
        local_dir=str(dest),
        allow_patterns=list(SENSEVOICE_ONNX_FILES),
    )


def _write_text_if_missing(path: Path, content: str) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _download_text_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading vendor source: %s", dest.name)
    request = Request(url, headers={"User-Agent": "GanlanTranslate"})
    with urlopen(request, timeout=60) as response:
        dest.write_bytes(response.read())


def _ensure_qwen_vendor_scaffold(base_dir: Path) -> None:
    _write_text_if_missing(
        base_dir / "__init__.py",
        "import logging\n\nlogger = logging.getLogger('GanlanTranslate.LocalASR.Qwen3')\n",
    )
    _write_text_if_missing(
        base_dir / "inference" / "__init__.py",
        "from .. import logger as logger  # noqa: F401\n",
    )


def ensure_vendor_sources(engine: str) -> Path | None:
    if engine == "sensevoice":
        return None

    if engine == "qwen3-asr":
        base_dir = _qwen_vendor_package_dir()
        if _qwen_vendor_files_complete(base_dir):
            return base_dir
        if getattr(sys, "frozen", False):
            _seed_qwen_vendor_from_bundle(base_dir)
        _ensure_qwen_vendor_scaffold(base_dir)
        for relative_path, url in _QWEN3_VENDOR_URLS.items():
            dest = base_dir / relative_path
            if not dest.exists():
                _download_text_file(url, dest)
        return base_dir

    raise ValueError(f"Unknown local ASR engine: {engine}")


def _vendor_ready(engine: str) -> bool:
    if engine == "sensevoice":
        return True
    if engine == "qwen3-asr":
        return _qwen_vendor_files_complete(_qwen_vendor_package_dir())
    return False


def is_silero_cached() -> bool:
    for path in _silero_paths():
        if path.is_file() and path.stat().st_size > 100_000:
            return True
    return False


def _ms_model_path(org: str, name: str) -> Path:
    for sub in (
        MODELS_DIR / "modelscope" / org / name,
        MODELS_DIR / "modelscope" / "hub" / "models" / org / name,
    ):
        if sub.exists():
            return sub
    return MODELS_DIR / "modelscope" / org / name


def get_local_model_path(engine: str) -> str | None:
    if engine == "qwen3-asr":
        model_dir = _qwen3_weights_dir()
        return str(model_dir) if model_dir else None
    if engine == "sensevoice":
        resolved = sensevoice_onnx_model_dir()
        return str(resolved) if resolved else None
    model_id = ASR_MODEL_IDS.get(engine)
    if not model_id:
        return None
    org, name = model_id.split("/")

    def _try_ms() -> str | None:
        local = _ms_model_path(org, name)
        return str(local) if local.exists() else None

    def _try_hf() -> str | None:
        snap_dir = MODELS_DIR / "huggingface" / "hub" / f"models--{org}--{name}" / "snapshots"
        if snap_dir.exists():
            snapshots = sorted(snap_dir.iterdir())
            if snapshots:
                return str(snapshots[-1])
        return None

    # 下载始终走 HuggingFace；仍识别旧版 ModelScope 缓存目录
    return _try_hf() or _try_ms()


def is_qwen3_asr_ready() -> bool:
    return _qwen3_weights_ready() and qwen_llama_runtime_dir() is not None


def _qwen3_weights_ready() -> bool:
    return _qwen3_weights_dir() is not None


def _qwen3_weights_dir() -> Path | None:
    for root in _model_roots():
        model_dir = root / QWEN3_ASR_DIR_NAME
        if all((model_dir / filename).is_file() for filename in QWEN3_ASR_FILES):
            return model_dir
    return None


def is_asr_models_ready(engine: str) -> bool:
    """主 ASR 权重与 Qwen 原生库已就绪（不含 Silero、不检查 Python 包 import）。"""
    if not _vendor_ready(engine):
        return False
    if engine == "qwen3-asr":
        return is_qwen3_asr_ready()
    if engine == "sensevoice":
        return sensevoice_onnx_model_dir() is not None
    model_id = ASR_MODEL_IDS.get(engine)
    if not model_id:
        return False
    org, name = model_id.split("/")
    if _ms_model_path(org, name).exists():
        return True
    return (MODELS_DIR / "huggingface" / "hub" / f"models--{org}--{name}").exists()


def is_asr_cached(engine: str) -> bool:
    if not is_silero_cached():
        return False
    if get_engine_runtime_issues(engine):
        return False
    if not _vendor_ready(engine):
        return False
    if engine == "qwen3-asr":
        return is_qwen3_asr_ready()
    if engine == "sensevoice":
        return sensevoice_onnx_model_dir() is not None
    model_id = ASR_MODEL_IDS.get(engine)
    if not model_id:
        return False
    org, name = model_id.split("/")
    if _ms_model_path(org, name).exists():
        return True
    return (MODELS_DIR / "huggingface" / "hub" / f"models--{org}--{name}").exists()


def get_missing_models(engine: str) -> list[dict]:
    missing: list[dict] = []
    if not is_silero_cached():
        missing.append(
            {
                "name": "Silero VAD",
                "type": "silero-vad",
                "estimated_bytes": _MODEL_SIZE_BYTES["silero-vad"],
            }
        )
    if not is_asr_cached(engine):
        missing.append(
            {
                "name": LOCAL_ASR_DISPLAY_NAMES.get(engine, engine),
                "type": engine,
                "estimated_bytes": _MODEL_SIZE_BYTES.get(engine, 0),
            }
        )
    return missing


def download_silero() -> None:
    apply_cache_env()
    with _silero_download_lock:
        if is_silero_cached():
            logger.info("Silero VAD ONNX already present")
            return
        dest = _silero_onnx_user_path()
        logger.info("Downloading Silero VAD (ONNX)...")
        _download_file(SILERO_VAD_ONNX_URL, dest, "Silero VAD (ONNX)")
        logger.info("Silero VAD downloaded to %s", dest)


def _download_file(url: str, dest: Path, desc: str = "", timeout: int = 30, progress=None) -> None:
    """下载文件到 dest，带超时与镜像回退。

    直连 GitHub 在国内常超时，失败后自动尝试 gh-proxy.com 镜像。
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s", desc or url)

    candidates = [url]
    if "raw.githubusercontent.com" in url:
        candidates.append(url.replace("https://raw.githubusercontent.com/", "https://gh-proxy.com/https://raw.githubusercontent.com/", 1))
    elif "github.com" in url:
        candidates.append(url.replace("https://github.com/", "https://gh-proxy.com/https://github.com/", 1))

    last_err: Optional[Exception] = None
    for candidate in candidates:
        try:
            request = Request(candidate, headers={"User-Agent": "GanlanTranslate"})
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            with urlopen(request, timeout=timeout) as response, open(tmp, "wb") as fh:
                total = int(response.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    fh.write(chunk)
                    done += len(chunk)
                    if progress and total:
                        progress(min(99, done * 100 // total))
            os.replace(tmp, dest)
            logger.info("Downloaded %s to %s", desc or url, dest)
            return
        except Exception as exc:
            last_err = exc
            logger.warning("Download failed (%s), trying next source...", exc)
            try:
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
            except Exception:
                pass

    raise RuntimeError(f"下载失败: {desc or url}: {last_err}")


def download_qwen3_asr(progress=None) -> None:
    apply_cache_env()
    ensure_vendor_sources("qwen3-asr")

    import zipfile

    model_dir = MODELS_DIR / QWEN3_ASR_DIR_NAME
    model_dir.mkdir(parents=True, exist_ok=True)
    if not _qwen3_weights_ready():
        zip_path = MODELS_DIR / "qwen3-asr-1.7b-gguf.zip"
        _download_file(QWEN3_ASR_MODEL_URL, zip_path, "Qwen3-ASR model", progress=progress)
        with zipfile.ZipFile(str(zip_path), "r") as archive:
            for member in archive.namelist():
                basename = os.path.basename(member)
                if basename and basename in QWEN3_ASR_FILES:
                    dest = model_dir / basename
                    temporary = dest.with_suffix(dest.suffix + ".tmp")
                    with archive.open(member) as src, temporary.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    temporary.replace(dest)
        if not _qwen3_weights_ready():
            raise RuntimeError("Qwen3-ASR archive is missing model weights")
        zip_path.unlink(missing_ok=True)

    if sys.platform == "win32" and qwen_llama_runtime_dir() is None:
        _ensure_llama_cpp_vulkan_to(_qwen_llama_vulkan_user_bin())
    if qwen_llama_runtime_dir() is None:
        raise RuntimeError("Cannot load the Qwen3-ASR llama.cpp Vulkan runtime")


def download_asr(engine: str, progress=None) -> None:
    apply_cache_env()
    ensure_vendor_sources(engine)

    if engine == "qwen3-asr":
        download_qwen3_asr(progress)
        return
    if engine == "sensevoice":
        if sensevoice_onnx_model_dir() is not None:
            logger.info("SenseVoice ONNX already available (bundled or cached)")
            return
        from huggingface_hub import snapshot_download
        from tqdm.auto import tqdm

        class ModelDownloadProgress(tqdm):
            def display(self, *args, **kwargs):
                if progress and self.total:
                    progress(min(99, self.n * 100 // self.total))

        dest = _sensevoice_onnx_user_dir()
        dest.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading SenseVoice ONNX (INT8) from %s", SENSEVOICE_ONNX_REPO)
        snapshot_download(
            repo_id=SENSEVOICE_ONNX_REPO,
            local_dir=str(dest),
            allow_patterns=list(SENSEVOICE_ONNX_FILES),
            tqdm_class=ModelDownloadProgress,
            token=False,
        )
        return

    raise ValueError(f"Unknown local ASR engine: {engine}")


def prepare_engine(engine: str) -> None:
    ensure_vendor_sources(engine)
    if not is_silero_cached():
        download_silero()
    if not is_asr_cached(engine):
        download_asr(engine)


def get_download_status() -> dict:
    with _download_lock:
        return {**_download_state, "errors": dict(_download_errors)}


def _download_worker(engine: str) -> None:
    def update(**changes):
        with _download_lock:
            _download_state.update(changes)

    try:
        if not is_silero_cached():
            update(phase="vad")
            download_silero()
        update(phase="weights")
        download_asr(engine, lambda percent: update(percent=percent))
        if not is_asr_cached(engine):
            raise RuntimeError("Local ASR resources or runtime are incomplete")
        update(running=False, phase="complete", percent=100)
    except Exception as exc:
        from log_tools import redact

        error = redact(str(exc))
        with _download_lock:
            _download_errors[engine] = error
            _download_state.update(running=False, phase="error", error=error)


def start_model_download(engine: str) -> bool:
    if engine not in LOCAL_ASR_DISPLAY_NAMES:
        raise ValueError("Unknown local ASR engine")
    with _download_lock:
        if _download_state["running"]:
            return False
        _download_errors.pop(engine, None)
        _download_state.update(running=True, engine=engine, phase="preparing", percent=None, error=None)
        try:
            Thread(target=_download_worker, args=(engine,), daemon=True, name="local-asr-download").start()
        except BaseException:
            _download_state.update(running=False, phase=None)
            raise
    return True


def get_engine_status(engine: str) -> dict:
    runtime_issues = get_engine_runtime_issues(engine)
    return {
        "engine": engine,
        "display_name": LOCAL_ASR_DISPLAY_NAMES.get(engine, engine),
        "runtime_issues": runtime_issues,
        "runtime_available": not runtime_issues,
        "vendor_ready": _vendor_ready(engine),
        "model_cached": bool(get_local_model_path(engine)) if engine != "qwen3-asr" else _qwen3_weights_ready(),
        "ready": is_asr_cached(engine),
        "missing": get_missing_models(engine),
    }
