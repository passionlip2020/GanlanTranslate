import sys
from threading import Lock

from local_asr import model_manager as asr_models
from .model_manager import DEFAULT_MODEL, get_model_path


def build_chatml_prompt(system_prompt: str, user_prompt: str) -> str:
    def escape(text):
        for token in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
            text = text.replace(token, token.replace("|", "｜"))
        return text

    return (
        f"<|im_start|>system\n{escape(system_prompt)}<|im_end|>\n"
        f"<|im_start|>user\n{escape(user_prompt)}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


class LocalTranslationEngine:
    def __init__(self, model_id=DEFAULT_MODEL, custom_path="", n_gpu_layers=-1, n_ctx=2048):
        self.model_id = model_id
        self.custom_path = custom_path
        self.n_gpu_layers = n_gpu_layers
        self.n_ctx = n_ctx
        self._lock = Lock()
        self._llama = self._model = self._context = None

    def _load(self):
        if self._model is not None:
            return
        path = get_model_path(self.model_id, self.custom_path)
        if path is None:
            raise RuntimeError("Local translation model file is missing")
        if asr_models.prepare_qwen_llama_runtime_env() is None:
            raise RuntimeError("llama.cpp Vulkan runtime is unavailable")
        # Use the same module identity as the Qwen ASR adapter.
        vendor = asr_models.VENDOR_DIR
        if not (vendor / "qwen_asr_gguf/inference/llama.py").is_file():
            raise RuntimeError("Bundled llama.cpp Python adapter is unavailable")
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        from qwen_asr_gguf.inference import llama

        model = llama.LlamaModel(str(path), n_gpu_layers=self.n_gpu_layers)
        try:
            context = llama.LlamaContext(
                model, n_ctx=self.n_ctx, n_batch=self.n_ctx, n_ubatch=min(512, self.n_ctx),
                offload_kqv=self.n_gpu_layers != 0,
            )
        except BaseException:
            model.close()
            raise
        self._llama, self._model, self._context = llama, model, context

    def unload(self):
        with self._lock:
            if self._context is not None:
                self._context.close()
                self._context = None
            if self._model is not None:
                self._model.close()
                self._model = None

    def chat_complete(self, system_prompt, user_prompt, max_tokens=256, *, context_messages=(), cancelled=None):
        with self._lock:
            if cancelled and cancelled():
                return ""
            self._load()
            if cancelled and cancelled():
                return ""
            model, ctx = self._model, self._context
            history = list(context_messages)
            budget = min(max_tokens, self.n_ctx // 4)
            while True:
                supplementary = "\n\n" + "\n".join(history) if history else ""
                tokens = model.tokenize(build_chatml_prompt(system_prompt + supplementary, user_prompt))
                if len(tokens) + budget <= self.n_ctx or not history:
                    break
                history.pop(0)
            limit = min(max_tokens, self.n_ctx - len(tokens))
            if limit <= 0:
                raise ValueError("The input exceeds the local translation context window")

            stop = {model.token_eos()}
            for marker in ("<|im_end|>", "<|im_start|>", "<|endoftext|>"):
                ids = model.tokenize(marker)
                if len(ids) == 1:
                    stop.add(ids[0])
            ctx.clear_kv_cache()
            batch = self._llama.LlamaBatch(len(tokens))
            batch.n_tokens = len(tokens)
            for position, token in enumerate(tokens):
                batch.token[position] = token
                batch.pos[position] = position
                batch.n_seq_id[position] = 1
                batch.seq_id[position][0] = 0
                batch.logits[position] = position == len(tokens) - 1
            if ctx.decode(batch) != 0:
                raise RuntimeError("Local translation prompt decoding failed")

            generated = []
            with self._llama.LlamaSampler(temperature=0) as sampler:
                for position in range(len(tokens), len(tokens) + limit):
                    if cancelled and cancelled():
                        return ""
                    token = sampler.sample(ctx.ptr)
                    if token in stop:
                        break
                    generated.append(token)
                    if position + 1 < len(tokens) + limit and ctx.decode_token(token, position) != 0:
                        raise RuntimeError("Local translation token decoding failed")
            return model.detokenize(generated).strip()

    def translate(
        self, text, *, target_language, source_language="auto", formality="medium",
        style="standard", context=None, context_pairs=None, cancelled=None,
    ):
        system = (
            f"Translate the user's message from {source_language} to {target_language}. "
            f"Formality: {formality}. Style: {style}. Preserve the meaning. "
            "Use any relevant terminology, and output only the translated text."
        )
        history = [
            f"Prior source: {pair.get('source', '')}\nPrior translation: {pair.get('target', '')}"
            for pair in reversed(context_pairs or ())
        ]
        if context:
            history.append(f"Context and terminology:\n{context}")
        return self.chat_complete(system, text, context_messages=history, cancelled=cancelled)
