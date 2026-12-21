"""Register native Qwen2.5-VL position handling during Transformers rollout."""

from dataclasses import replace

from swift.template import TEMPLATE_MAPPING, register_template
from swift.template.templates.qwen import Qwen2_5VLTemplate


class ChartQAQwenTemplate(Qwen2_5VLTemplate):
    def prepare_generate_kwargs(self, generate_kwargs, *, model=None):
        kwargs = super().prepare_generate_kwargs(generate_kwargs, model=model)
        # Transformers 4.57 slices explicit position IDs as a 2D tensor during
        # cached decoding. Qwen2.5-VL derives the correct multi-axis IDs itself.
        kwargs.pop("position_ids", None)
        return kwargs


register_template(replace(TEMPLATE_MAPPING["qwen2_5_vl"],
                          template_type="chartqa_qwen2_5_vl",
                          template_cls=ChartQAQwenTemplate))
