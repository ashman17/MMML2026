from PIL import Image
import torch
from data import choices


class Reader:
    def __init__(self, device, revision=None):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        name = "Qwen/Qwen3-VL-8B-Instruct"
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            name, revision=revision, torch_dtype=torch.bfloat16).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(name, revision=revision)
        self.device = device

    @torch.inference_mode()
    def ask(self, paths, prompt):
        content = []
        for path in paths:
            with Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((768, 768))
                content.append(dict(type="image", image=im))
        content.append(dict(type="text", text=prompt))
        inputs = self.processor.apply_chat_template([dict(role="user", content=content)],
                    tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=8, do_sample=False)
        return self.processor.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

    def answer(self, root, row, evidence):
        opts = choices(row)
        question = (f"From image 1 to image 2, how did the horizontal screen position of {row['phrase']} "
                    "change? A shift of at most 10% of image width counts as roughly unchanged. "
                    + " ".join(f"{chr(65+i)}. {opt}" for i, opt in enumerate(opts)))
        if evidence is not None:
            coords = ["unknown" if xy is None else f"({xy[0]:.4f},{xy[1]:.4f})" for xy in evidence]
            question += f" Normalized screen centers (x increases to the right): image 1 {coords[0]}, image 2 {coords[1]}."
        reply = self.ask([root / row['src'], root / row['dst']], question + " Reply with the option letter only.")
        letter = reply.strip("(). ").upper()
        return opts[ord(letter)-65] if letter in ("A", "B", "C") else "invalid"
