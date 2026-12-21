def transformers_engine(base, adapter, decode):
    import torch
    from peft import PeftModel
    from swift import TransformersEngine, get_model_processor
    from swift.template import get_template
    from . import templates  # registers multimodal position handling

    model, processor = get_model_processor(str(base), torch_dtype=torch.bfloat16, attn_impl="sdpa", device_map={"": 0})
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False).eval()
    template = get_template(processor, template_type=decode["template"], max_length=decode["max_length"])
    return TransformersEngine(model, template=template, max_batch_size=decode["batch_size"])
