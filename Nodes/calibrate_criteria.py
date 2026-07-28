"""
calibrate_criteria.py -- find out which reject-criteria phrases Moondream can
actually see, using frames you have already judged with your own eyes.

You have the perfect test set already: every audit jpg the gate saved under
<rejects>/clip_NNN/audit/. Sort a handful into two folders and this script
asks each candidate phrase, one at a time, about every image -- then reports
which phrases catch real breakage and which fire on clips that were fine.

    bad/    frames you consider genuinely broken (two dogs, melted face, ...)
    good/   frames you consider fine (INCLUDING the ones falsely rejected:
            the mannequin-heavy workshop shots, the bystander shots)

Usage:
    python calibrate_criteria.py --good good --bad bad
    python calibrate_criteria.py --good good --bad bad --phrases my_phrases.txt
    python calibrate_criteria.py --good good --bad bad --device cpu

Run it with ComfyUI's python so transformers/torch are the same ones the gate
uses, e.g.:
    ..\\..\\python_embeded\\python.exe calibrate_criteria.py --good good --bad bad

Reads: nothing but the two folders. Writes: nothing. It only prints a table.
"""

import argparse
import os
import sys

DEFAULT_PHRASES = [
    # -- reliable: strong visual signature, ordinary caption vocabulary
    "a melted or distorted face",
    "deformed hands",
    "eyeglasses fused into the skin",
    "extra fingers on a hand",
    # -- moderate: concept-level, no counting required
    "twins",
    "two identical people",
    "an animal with extra legs",
    "an extra arm or leg",
    # -- stretch: needs counting and spatial reasoning
    "a wristwatch on both wrists",
    "a dog with six legs",
    # -- your originals, for comparison
    "duplicates",
    "duplicated character",
    "two dogs",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_images(folder):
    from PIL import Image
    out = []
    if not os.path.isdir(folder):
        print(f"  ! not a folder: {folder}")
        return out
    for name in sorted(os.listdir(folder)):
        if os.path.splitext(name)[1].lower() not in IMAGE_EXTS:
            continue
        try:
            out.append((name, Image.open(os.path.join(folder, name)).convert("RGB")))
        except Exception as e:
            print(f"  ! could not open {name}: {e}")
    return out


def is_yes(text):
    return str(text or "").strip().lower().lstrip("*_ ").startswith("y")


class Judge:
    """Same call chain the gate uses, so results transfer directly."""

    def __init__(self, model_id, device, dtype):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"loading {model_id} on {device} ({dtype}) ...")
        kw = {"trust_remote_code": True}
        if device == "cuda":
            kw["torch_dtype"] = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(
                dtype, torch.bfloat16)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw).to(device).eval()
        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.device = device
        print("loaded.\n")

    def encode(self, img):
        m = self.model
        if hasattr(m, "encode_image"):
            try:
                return m.encode_image(img)
            except Exception:
                pass
        return None

    def ask(self, enc, img, question):
        m = self.model
        if enc is not None:
            if hasattr(m, "query"):
                try:
                    return str(m.query(enc, question)["answer"])
                except Exception:
                    pass
            if hasattr(m, "answer_question"):
                try:
                    return str(m.answer_question(enc, question, self.tok))
                except Exception:
                    pass
        if hasattr(m, "query"):
            try:
                return str(m.query(img, question)["answer"])
            except Exception:
                pass
        return "error"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--good", required=True, help="folder of frames that are FINE")
    ap.add_argument("--bad", required=True, help="folder of frames that are BROKEN")
    ap.add_argument("--phrases", help="text file, one candidate phrase per line")
    ap.add_argument("--model", default="vikhyatk/moondream2")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--dtype", default="bf16", choices=["fp16", "bf16"])
    args = ap.parse_args()

    phrases = DEFAULT_PHRASES
    if args.phrases:
        with open(args.phrases, "r", encoding="utf-8") as f:
            phrases = [ln.strip() for ln in f
                       if ln.strip() and not ln.startswith("#")]

    good = load_images(args.good)
    bad = load_images(args.bad)
    if not good and not bad:
        print("No images found. Point --good and --bad at folders of frames.")
        sys.exit(1)
    print(f"{len(bad)} broken frame(s), {len(good)} good frame(s), "
          f"{len(phrases)} phrase(s) -> "
          f"{(len(bad) + len(good)) * len(phrases)} questions\n")

    judge = Judge(args.model, args.device, args.dtype)

    # Encode every image once, then reuse across all phrases.
    encoded = [(n, im, judge.encode(im)) for n, im in bad + good]
    n_bad = len(bad)

    rows = []
    for ph in phrases:
        q = f"Answer only yes or no. Does this frame clearly show {ph}?"
        hits_bad, hits_good, fired_on = 0, 0, []
        for i, (name, img, enc) in enumerate(encoded):
            if is_yes(judge.ask(enc, img, q)):
                if i < n_bad:
                    hits_bad += 1
                else:
                    hits_good += 1
                    fired_on.append(name)
        rows.append((ph, hits_bad, hits_good, fired_on))
        print(f"  tested: {ph:<34} caught {hits_bad}/{n_bad} broken, "
              f"false-fired {hits_good}/{len(good)}")

    print("\n" + "=" * 78)
    print(f"{'PHRASE':<36}{'CATCHES':>10}{'FALSE POS':>12}   VERDICT")
    print("=" * 78)
    # Best phrases first: catch the most, false-fire the least.
    for ph, hb, hg, fired in sorted(rows, key=lambda r: (-r[1], r[2])):
        cr = f"{hb}/{n_bad}" if n_bad else "-"
        fr = f"{hg}/{len(good)}" if good else "-"
        if hg and good and hg / len(good) >= 0.34:
            verdict = "DROP - fires on good frames"
        elif hb and not hg:
            verdict = "KEEP - clean signal"
        elif hb:
            verdict = "maybe - some false positives"
        else:
            verdict = "useless - never fires"
        print(f"{ph:<36}{cr:>10}{fr:>12}   {verdict}")
        if fired:
            print(f"{'':<36}false-fired on: {', '.join(fired[:3])}"
                  f"{' ...' if len(fired) > 3 else ''}")

    keep = [ph for ph, hb, hg, _ in sorted(rows, key=lambda r: (-r[1], r[2]))
            if hb and not hg]
    print("\n" + "=" * 78)
    if keep:
        print("Suggested reject_criteria (caught something, never false-fired):\n")
        print("    " + ", ".join(keep))
    else:
        print("Nothing scored clean. Widen the test set, or this model cannot\n"
              "see these failures and a bigger judge is the real answer.")
    print("=" * 78)


if __name__ == "__main__":
    main()
