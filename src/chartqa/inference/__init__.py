from importlib import import_module


def create(config):
    decode = config["training"]
    name = decode["backend"]
    if name not in ("transformers", "vllm", "openai"):
        raise ValueError(name)
    return import_module(f".{name}_backend", __name__).Backend(config["model"]["base"], decode)
