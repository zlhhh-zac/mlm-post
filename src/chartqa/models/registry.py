from chartqa.infrastructure.runtime import ROOT


def adapter_path(config, name):
    path = ROOT / config["model"]["adapters"].get(name, name)
    if not (path / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(path)
    return path
