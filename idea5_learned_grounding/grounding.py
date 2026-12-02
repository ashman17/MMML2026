"""Two-image phrase grounding. Only the final affine combination is fitted."""
from functools import lru_cache
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from data import center


class Grounder:
    def __init__(self, device, revision=None):
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
        name = "CIDAS/clipseg-rd64-refined"
        self.device = device
        self.model = CLIPSegForImageSegmentation.from_pretrained(name, revision=revision).to(device).eval()
        self.processor = CLIPSegProcessor.from_pretrained(name, revision=revision)

    @lru_cache(maxsize=64)
    @torch.inference_mode()
    def encode(self, path, phrase):
        with Image.open(path) as image:
            # Explicit square resize maps the entire original image to the feature grid.
            image = image.convert("RGB").resize((352, 352), Image.Resampling.BILINEAR)
            inputs = self.processor(images=image, text=[phrase], return_tensors="pt").to(self.device)
        result = self.model(**inputs, output_hidden_states=True)
        patches = result.vision_model_output.last_hidden_state[0, 1:].float()
        side = int(len(patches) ** .5)
        return result.logits[0].float().cpu(), patches.T.reshape(-1, side, side).cpu()


def prototype(encoded):
    logits, patches = encoded
    weight = F.adaptive_avg_pool2d(logits.sigmoid()[None], patches.shape[-2:])
    return (patches * weight).sum((1, 2)) / weight.sum().clamp_min(1e-8)


def features(target, query):
    logits, patches = target
    sim = F.cosine_similarity(patches, query[:, None, None], dim=0)
    sim = F.interpolate(sim[None, None], size=logits.shape, mode="bilinear", align_corners=False)[0, 0]
    return torch.stack((logits, sim))


def score(features_, weights):
    return weights[0] * features_[0] + weights[1] * features_[1] + weights[2]


def fit(examples, loss_log=None):
    weights = torch.tensor([1., 1., 0.], requires_grad=True)
    optimizer = torch.optim.Adam([weights], lr=.03)
    for epoch in range(4):
        for i in np.random.default_rng(epoch).permutation(len(examples)):
            x, y = examples[i]
            logits = score(x, weights)
            p = logits.sigmoid()
            loss = F.binary_cross_entropy_with_logits(logits, y) + 1 - (2*(p*y).sum()+1)/(p.sum()+y.sum()+1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if loss_log is not None:
                loss_log.append(float(loss.detach()))
    return weights.detach().tolist()


def prediction(features_, weights, shape):
    logits = score(features_, weights)
    resized = F.interpolate(logits[None, None], size=shape, mode="bilinear", align_corners=False)
    mask = resized[0, 0].numpy() >= 0
    return mask, center(mask)
