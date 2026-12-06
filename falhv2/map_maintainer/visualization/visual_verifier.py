"""Optional local visual verifier, owned exclusively by a query worker.

Importing this module loads no model, CUDA state, or optional dependency.
The caller must opt in after validation; this is not a mapping-frame operation.
"""
from pathlib import Path
import sys
import time

import numpy as np


PROMPT = ('第一张图中灰色背景以外的物体是唯一待判断实例。第二张图只提供该实例的场景上下文，'
          '红框指示其位置。不要把第二张图中其他相邻物体认作这个实例。查询：{query}。'
          '仅判断待判断实例本身是否符合查询，必须同时符合类别和描述属性。'
          '可见证据明确符合时回答YES，明确不符时回答NO，物体太暗、模糊、截断或所需属性不可见'
          '而无法判断时回答UNCERTAIN。只输出YES、NO或UNCERTAIN中的一个，不要解释。')


def parse_answer(answer):
    """Accept only the specified complete response, never a substring in prose."""
    answer = str(answer).strip().upper()
    return {'YES': 'yes', 'NO': 'no', 'UNCERTAIN': 'uncertain'}.get(answer, 'uncertain')


class QwenVisualVerifier:
    """Callable backend for QueryVerificationWorker; never share across threads."""
    def __init__(self, model_path, dependency_dir=None, four_bit=True, device='cuda:0'):
        if dependency_dir:
            dependency_dir = str(Path(dependency_dir).resolve())
            if dependency_dir not in sys.path:
                sys.path.insert(0, dependency_dir)
        # Optional packages are only imported by the lazy worker factory.
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

        self.torch = torch
        started = time.perf_counter()
        kwargs = dict(dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True)
        if four_bit:
            kwargs.update(device_map={'': device}, quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True, llm_int8_skip_modules=['visual', 'lm_head']))
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(str(model_path), **kwargs).eval()
        if not four_bit:
            self.model = self.model.to(device)
        self.processor = AutoProcessor.from_pretrained(
            str(model_path), local_files_only=True, min_pixels=65536, max_pixels=262144)
        self.load_ms = (time.perf_counter() - started) * 1000

    def __call__(self, query, payload):
        from PIL import Image

        # Immutable QueryView instances defer the context copy/red rectangle to
        # this worker, while offline probes can pass an already-owned mapping.
        if hasattr(payload, 'materialize'):
            payload = payload.materialize()
        images = []
        for key in ('masked_rgb', 'context_rgb'):
            image = np.asarray(payload[key])
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3 or not image.size:
                raise ValueError(f'{key} must be a nonempty uint8 RGB image')
            images.append(Image.fromarray(image))
        started = time.perf_counter()
        messages = [{'role': 'user', 'content': [
            *[{'type': 'image', 'image': image} for image in images],
            {'type': 'text', 'text': PROMPT.format(query=query)}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors='pt').to(self.model.device)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=8, do_sample=False)
        answer = self.processor.decode(
            output[0, inputs['input_ids'].shape[-1]:], skip_special_tokens=True).strip()
        decision = parse_answer(answer)
        return dict(decision=decision, raw_answer=answer,
                    reason={'yes': '图像核验支持该实例', 'no': '图像核验不支持该实例',
                            'uncertain': '图像证据不足或核验输出无效'}[decision],
                    elapsed_ms=(time.perf_counter() - started) * 1000)
