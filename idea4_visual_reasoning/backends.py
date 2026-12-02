"""Bounded GPU worker plus an explicitly synthetic backend for pipeline tests."""
from __future__ import annotations

import hashlib
import importlib.metadata
import multiprocessing as mp
import os
import queue
import signal
import time

from .state import canonical, empty_state


class APIBackend:
    """OpenAI-compatible gateway; CallLog owns caching, with no hidden retries."""

    def __init__(self, model, base_url, timeout=180, env_file=None):
        from openai import OpenAI
        if env_file is not None:
            from dotenv import load_dotenv
            load_dotenv(env_file, override=False)
        key = (os.environ.get("LITELLM_API_KEY") or os.environ.get("LITELLM_KEY")
               or os.environ.get("MMML_LITELLM_API_KEY"))
        if not key:
            raise ValueError("Set LITELLM_API_KEY or LITELLM_KEY, or supply --env-file")
        self.client = OpenAI(api_key=key, base_url=base_url, timeout=timeout, max_retries=0)
        self.model = model
        self.metadata = {"backend": "api", "model": model, "base_url": base_url,
                         "revision": "provider-managed-unpinned", "timeout_seconds": timeout,
                         "max_retries": 0, "temperature": 0, "seed": 0,
                         "openai_version": importlib.metadata.version("openai")}

    def generate(self, messages, max_tokens, kind):
        from openai import APITimeoutError
        start = time.monotonic()
        try:
            result = self.client.chat.completions.create(
                model=self.model, messages=messages, max_tokens=max_tokens,
                temperature=0, seed=0)
        except APITimeoutError:
            raise TimeoutError("Gateway request timed out") from None
        except Exception as exc:
            # Do not persist provider error bodies that might echo credentials or inputs.
            raise RuntimeError(f"Gateway {type(exc).__name__}; HTTP {getattr(exc, 'status_code', 'unavailable')}") from None
        choice = result.choices[0]
        usage = result.usage
        return {"text": choice.message.content or "",
                "input_tokens": usage.prompt_tokens if usage else None,
                "output_tokens": usage.completion_tokens if usage else None,
                "finish_reason": choice.finish_reason,
                "latency_seconds": time.monotonic() - start,
                "served_model": result.model, "response_id": result.id,
                "system_fingerprint": getattr(result, "system_fingerprint", None)}

    def close(self):
        self.client.close()


class MockBackend:
    metadata = {"backend": "mock", "model": "SYNTHETIC_PIPELINE_TEST", "revision": "mock-v1"}

    def generate(self, messages, max_tokens, kind):
        if kind == "state":
            state = empty_state()
            state["query_frame"] = "image_2"
            state["notes"] = ["Synthetic unknown state for infrastructure testing only."]
            return {"text": canonical(state), "input_tokens": None, "output_tokens": None,
                    "finish_reason": "stop", "latency_seconds": 0.0}
        h = hashlib.sha256(canonical(messages).encode()).digest()
        return {"text": f"``{'ABCD'[h[0] % 4]}``", "input_tokens": None, "output_tokens": None,
                "finish_reason": "stop", "latency_seconds": 0.0}

    def close(self):
        pass


def _gpu_worker(requests, results, model, revision, tp):
    if hasattr(os, "setsid"):
        os.setsid()
    try:
        from huggingface_hub import model_info
        from idea3_consistency.mmsi_consistency import VLLMBackend as SharedVLLMBackend
        from vllm import SamplingParams
        # Resolve once, then load the immutable commit, including the tokenizer.
        resolved = model_info(model, revision=revision).sha
        backend = SharedVLLMBackend(model, max_imgs=3, tp=tp, revision=resolved)
        versions = {p: importlib.metadata.version(p) for p in ("vllm", "torch", "transformers", "Pillow")}
        model_config = getattr(backend.llm.llm_engine, "model_config", None)
        results.put({"ready": True, "metadata": {"backend": "vllm", "model": model,
                     "requested_revision": revision, "revision": resolved, "versions": versions,
                     "dtype": str(getattr(model_config, "dtype", "unavailable")),
                     "quantization": getattr(model_config, "quantization", None),
                     "tensor_parallel_size": tp}})
    except Exception as exc:
        results.put({"ready": False, "error": f"{type(exc).__name__}: {exc}"})
        return
    while True:
        request = requests.get()
        if request is None:
            return
        try:
            start = time.monotonic()
            output = backend.llm.chat([request["messages"]], sampling_params=SamplingParams(
                temperature=0, top_p=1, seed=0, max_tokens=request["max_tokens"]), use_tqdm=False)[0]
            generated = output.outputs[0]
            results.put({"text": generated.text,
                         "input_tokens": len(output.prompt_token_ids) if output.prompt_token_ids is not None else None,
                         "output_tokens": len(generated.token_ids), "finish_reason": generated.finish_reason,
                         "latency_seconds": time.monotonic() - start})
        except Exception as exc:
            results.put({"error": f"{type(exc).__name__}: {exc}"})


class GPUBackend:
    def __init__(self, model, revision="main", tp=1, timeout=180, startup_timeout=600):
        self.timeout = timeout
        context = mp.get_context("spawn")
        self.requests, self.results = context.Queue(), context.Queue()
        self.process = context.Process(target=_gpu_worker, args=(self.requests, self.results, model, revision, tp))
        self.process.start()
        try:
            result = self.results.get(timeout=startup_timeout)
        except queue.Empty:
            self.close()
            raise TimeoutError("GPU model initialization timed out")
        if not result.get("ready"):
            self.close()
            raise RuntimeError(result.get("error", "GPU initialization failed"))
        self.metadata = result["metadata"]
        self.metadata.update(timeout_seconds=timeout, startup_timeout_seconds=startup_timeout)

    def generate(self, messages, max_tokens, kind):
        if not self.process.is_alive():
            raise RuntimeError("GPU worker unavailable after an earlier failure")
        self.requests.put({"messages": messages, "max_tokens": max_tokens})
        try:
            response = self.results.get(timeout=self.timeout)
        except queue.Empty:
            self.close()
            raise TimeoutError(f"Inference exceeded {self.timeout} seconds; worker stopped")
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def close(self):
        if self.process.is_alive():
            if hasattr(os, "killpg"):
                os.killpg(self.process.pid, signal.SIGTERM)
            else:
                self.process.terminate()
            self.process.join(timeout=5)
            if self.process.is_alive():
                if hasattr(os, "killpg"):
                    os.killpg(self.process.pid, signal.SIGKILL)
                else:
                    self.process.kill()
                self.process.join(timeout=5)
