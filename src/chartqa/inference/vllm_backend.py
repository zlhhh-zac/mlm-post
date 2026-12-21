import os
import subprocess
from contextlib import ExitStack

from PIL import Image


class Backend:
    def __init__(self, base, decode):
        # vLLM 0.19.1 parses visible devices as integers. Match CUDA PCI order.
        uid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if uid.startswith("GPU-"):
            listing = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=pci.bus_id,uuid", "--format=csv,noheader"], text=True)
            ids = [line.split(",")[1].strip() for line in sorted(listing.splitlines())]
            os.environ["CUDA_VISIBLE_DEVICES"] = str(ids.index(uid))
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        self.processor = AutoProcessor.from_pretrained(base, local_files_only=True)
        self.engine = LLM(model=base, dtype="bfloat16", max_model_len=decode["max_length"],
                          max_num_seqs=decode["batch_size"], enforce_eager=True,
                          gpu_memory_utilization=decode["gpu_memory_utilization"],
                          enable_lora=True, max_lora_rank=16, max_loras=1, max_cpu_loras=2,
                          limit_mm_per_prompt={"image": 1, "video": 0},
                          mm_processor_kwargs={"max_pixels": int(os.environ["MAX_PIXELS"])})
        self.sampling = SamplingParams(seed=decode["seed"], **decode["sampling"])
        self.adapters = {}

    def generate(self, rows, adapter):
        from vllm.lora.request import LoRARequest

        index = self.adapters.setdefault(adapter, len(self.adapters) + 1)
        request = LoRARequest(f"chartqa-{index}", index, str(adapter))
        with ExitStack() as stack:
            batch = []
            for row in rows:
                text = row["messages"][0]["content"].removeprefix("<image>")
                content = [{"type": "image"}, {"type": "text", "text": text}]
                prompt = self.processor.apply_chat_template([{"role": "user", "content": content}],
                                                            tokenize=False, add_generation_prompt=True)
                image = stack.enter_context(Image.open(row["images"][0]))
                batch.append({"prompt": prompt, "multi_modal_data": {"image": image.convert("RGB")}})
            results = self.engine.generate(batch, self.sampling, lora_request=request, use_tqdm=False)
        return [dict(completion=r.outputs[0].text, finish_reason=r.outputs[0].finish_reason,
                     tokens=dict(prompt=len(r.prompt_token_ids), completion=len(r.outputs[0].token_ids))) for r in results]
