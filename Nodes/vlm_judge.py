"""
vlm_judge.py  -- module of the norfmare_nodes pack.

Loads a small vision-language model (default Moondream2) once and hands the
director a callable judge. Wire its VLM output into Candidate Select Norfmare.

First run downloads the model from Hugging Face (~3-4 GB for Moondream2). You may
need, in your ComfyUI python env:
    pip install transformers einops accelerate

Register in __init__.py:
    from .vlm_judge import (
        NODE_CLASS_MAPPINGS as _VJ_CLASSES,
        NODE_DISPLAY_NAME_MAPPINGS as _VJ_NAMES,
    )
    NODE_CLASS_MAPPINGS.update(_VJ_CLASSES)
    NODE_DISPLAY_NAME_MAPPINGS.update(_VJ_NAMES)
"""

import torch

_CACHE = {}  # keep the model resident across the cycler's repeated runs


class _VLM:
    """Thin wrapper so the director can just call .ask(pil_image, question)."""

    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    @torch.no_grad()
    def ask(self, pil_image, question):
        m = self.model
        # Moondream2 (current API)
        if hasattr(m, "query"):
            try:
                return str(m.query(pil_image, question)["answer"])
            except Exception:
                pass
        # Moondream2 (legacy API)
        if hasattr(m, "answer_question") and hasattr(m, "encode_image"):
            try:
                enc = m.encode_image(pil_image)
                return str(m.answer_question(enc, question, self.tokenizer))
            except Exception:
                pass
        # generic transformers VQA fallback (processor + chat template)
        try:
            msgs = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": question}]}]
            prompt = self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(images=pil_image, text=prompt,
                                    return_tensors="pt").to(self.device)
            out = m.generate(**inputs, max_new_tokens=32)
            return str(self.tokenizer.batch_decode(out, skip_special_tokens=True)[0])
        except Exception as e:
            return f"error: {e}"


class VLMJudgeNorfmare:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_id": ("STRING", {"default": "vikhyatk/moondream2"}),
                "device": (["cuda", "cpu"], {"default": "cuda"}),
                "precision": (["fp16", "bf16", "fp32"], {"default": "fp16"}),
            },
            "optional": {
                "revision": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("VLM",)
    RETURN_NAMES = ("vlm",)
    FUNCTION = "load"
    CATEGORY = "Norfmare/Vision"

    def load(self, model_id, device, precision, revision=""):
        key = (model_id, device, precision, revision)
        if key in _CACHE:
            return (_CACHE[key],)

        from transformers import AutoModelForCausalLM, AutoTokenizer
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[precision]

        kw = {"trust_remote_code": True, "torch_dtype": dtype}
        tkw = {"trust_remote_code": True}
        if revision.strip():
            kw["revision"] = revision.strip()
            tkw["revision"] = revision.strip()

        model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        tok = AutoTokenizer.from_pretrained(model_id, **tkw)
        model = model.to(device).eval()

        vlm = _VLM(model, tok, device)
        _CACHE[key] = vlm
        print(f"[VLMJudgeNorfmare] loaded {model_id} ({precision}) on {device}")
        return (vlm,)


NODE_CLASS_MAPPINGS = {"VLMJudgeNorfmare": VLMJudgeNorfmare}
NODE_DISPLAY_NAME_MAPPINGS = {"VLMJudgeNorfmare": "VLM Judge Norfmare"}
