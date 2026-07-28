"""
NorfmarePromptFork
==================
Splits one Router-tagged prompt into two outputs so a single prompt
source (Prompt Cycler etc.) can feed both branches of the chain:

  tagged_prompt -> Flux Klein / Character Router branch
  clean_prompt  -> LTX i2v branch (tags removed)

Two modes, chosen automatically:

1. DELIMITER MODE (preferred, most robust)
   If the delimiter (default "|") appears in the prompt, everything
   left of it is treated as tags and everything right is the body:

       indoormarius, marstylehqcbow | Marius throws his hands up...

   tagged_prompt = "indoormarius, marstylehqcbow, Marius throws his hands up..."
                   (delimiter removed, so the Router sees the normal
                    leading-tag convention)
   clean_prompt  = "Marius throws his hands up..."

2. TAG-STRIP MODE (fallback for existing prompts)
   If no delimiter is present, known tags are peeled off the front of
   the prompt one at a time (case-insensitive, word-boundary safe).
   tagged_prompt = original prompt, untouched
   clean_prompt  = prompt with leading tags removed

OPTIONAL: strip_suffix removes a trailing style suffix (e.g. the full
MARBOW ink-style suffix) from the CLEAN output only. Useful for i2v,
where the Klein image already carries the style and the suffix text
just wastes tokens. Leave empty to disable.
"""


def _parse_tag_list(raw):
    """Comma- or newline-separated tag list -> normalized list."""
    raw = (raw or "").replace("\n", ",")
    return [t.strip().lower() for t in raw.split(",") if t.strip()]


class NorfmarePromptFork:
    CATEGORY = "Norfmare/prompt"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "", "forceInput": True}),
            },
            "optional": {
                "delimiter": ("STRING", {"default": "|"}),
                "strip_tags": ("STRING", {
                    "multiline": True,
                    "default": "indoormarius, outdoormarius, marstylehqcbow",
                }),
                "strip_suffix": ("STRING", {"multiline": True, "default": ""}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("tagged_prompt", "clean_prompt")
    FUNCTION = "fork"

    def fork(self, prompt, delimiter="|", strip_tags="", strip_suffix=""):
        prompt = (prompt or "").strip()
        delimiter = (delimiter or "").strip()

        if delimiter and delimiter in prompt:
            tags, body = prompt.split(delimiter, 1)
            tags = tags.strip().rstrip(",")
            body = body.strip()
            tagged = f"{tags}, {body}" if tags else body
            clean = body
        else:
            tagged = prompt
            clean = self._strip_leading_tags(prompt, strip_tags)

        clean = self._strip_style_suffix(clean, strip_suffix)
        return (tagged, clean)

    # ------------------------------------------------------------------

    @staticmethod
    def _strip_leading_tags(text, strip_tags):
        tags = _parse_tag_list(strip_tags)
        if not tags:
            return text

        changed = True
        while changed:
            changed = False
            stripped = text.lstrip(" ,\t")
            low = stripped.lower()
            for tag in tags:
                if low.startswith(tag):
                    rest = stripped[len(tag):]
                    # word-boundary check so "indoormarius" never eats
                    # a prompt that merely begins with a similar word
                    if rest == "" or rest[0] in " ,.\t\n":
                        text = rest
                        changed = True
                        break
        return text.lstrip(" ,\t").strip()

    @staticmethod
    def _strip_style_suffix(text, strip_suffix):
        suffix = (strip_suffix or "").strip()
        if not suffix:
            return text
        t = text.rstrip(" \t\n.,")
        s = suffix.rstrip(" \t\n.,")
        if s and t.lower().endswith(s.lower()):
            return t[: len(t) - len(s)].rstrip(" \t\n.,")
        return text


NODE_CLASS_MAPPINGS = {
    "NorfmarePromptFork": NorfmarePromptFork,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NorfmarePromptFork": "Prompt Fork (Norfmare)",
}
