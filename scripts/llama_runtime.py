"""vLLM settings used by the Llama main experiment."""

import functools
import importlib

import vllm


def configure_llama_runtime():
    utils = importlib.import_module("vllm.lora.ops.triton_ops.utils")
    utils.is_batch_invariant = True
    utils.get_lora_op_configs.cache_clear()
    utils.load_lora_op_config.cache_clear()
    original_init = vllm.LLM.__init__

    @functools.wraps(original_init)
    def init(self, *args, **kwargs):
        kwargs["async_scheduling"] = False
        return original_init(self, *args, **kwargs)

    vllm.LLM.__init__ = init
