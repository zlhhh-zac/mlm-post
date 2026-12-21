from chartqa.models.loaders import transformers_engine


class Backend:
    def __init__(self, base, decode):
        self.base, self.decode = base, decode
        self.active = self.engine = None

    def generate(self, rows, adapter):
        import gc
        import torch
        from swift import InferRequest, RequestConfig
        from transformers import set_seed

        if adapter != self.active:
            self.active = self.engine = None
            gc.collect()
            torch.cuda.empty_cache()
            self.engine = transformers_engine(self.base, adapter, self.decode)
            self.active = adapter
        set_seed(self.decode["seed"])
        requests = [InferRequest(messages=r["messages"], images=r["images"]) for r in rows]
        with torch.inference_mode():
            answers = self.engine.infer(requests, RequestConfig(**self.decode["sampling"]), use_tqdm=False)
        results = []
        for response in answers:
            if isinstance(response, Exception):
                raise response
            choice = response.choices[0]
            results.append(dict(completion=choice.message.content, finish_reason=choice.finish_reason,
                                tokens=dict(prompt=response.usage.prompt_tokens, completion=response.usage.completion_tokens)))
        return results
