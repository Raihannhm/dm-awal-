"""Gerbang hewan vs non-hewan zero-shot berbasis CLIP ViT-B/16."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "animal_gate.json"


def load_config(path=DEFAULT_CONFIG):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prompt_margin(image_embedding, text_vectors, animal_index, nonanimal_indices):
    sims = np.asarray(image_embedding) @ np.asarray(text_vectors).T
    animal = float(sims[animal_index])
    nonanimal = float(sims[list(nonanimal_indices)].max())
    return animal - nonanimal, animal, nonanimal


def apply_animal_gate(record, runtime, score):
    """Terapkan hasil gerbang ke record pipeline tanpa mengubah artefak."""
    record = dict(record)
    reject = not bool(score["is_animal"])
    record["animal_margin"] = float(score["margin"])
    record["animal_gate_threshold"] = float(score["threshold"])
    record["animal_gate_reject"] = reject
    record["animal_gate_pass"] = not reject
    record["animal_similarity"] = float(score["animal_similarity"])
    record["nonanimal_similarity"] = float(score["nonanimal_similarity"])

    if reject:
        if record.get("level") == "out_of_domain":
            record["rejection_source"] = "pipeline+gate"
        else:
            record["pipeline_level"] = record.get("level")
            record["pipeline_prediction"] = record.get("prediction")
            record.update(prediction=runtime["taxonomy"].out_label,
                          level="out_of_domain", node_id=-1, path=[],
                          rejection_source="gate")
    elif record.get("level") == "out_of_domain":
        record["rejection_source"] = "pipeline"
    else:
        record["rejection_source"] = None
    return record


class AnimalGate:
    """Skor margin hewan - non-hewan; model dimuat sekali saat startup."""

    def __init__(self, config_path=DEFAULT_CONFIG):
        self.config = load_config(config_path)
        self.enabled = bool(self.config.get("enabled", True))
        self.threshold = float(self.config["threshold_margin"])
        self.model_name = self.config["clip_model"]
        self.pretrained = self.config["clip_pretrained"]
        self.force_quick_gelu = bool(self.config.get("force_quick_gelu", True))
        self.prompts = self.config["prompts"]
        self.model = None
        self.preprocess = None
        self.device = None
        self.names = None
        self.texts = None
        self.animal_index = None
        self.nonanimal_indices = None
        if self.enabled:
            self._load()

    def _load(self):
        import open_clip
        import torch

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name, pretrained=self.pretrained,
            force_quick_gelu=self.force_quick_gelu)
        model = model.to(self.device).eval()
        tokenizer = open_clip.get_tokenizer(self.model_name)

        names, vectors = [], []
        with torch.inference_mode():
            for name, prompts in self.prompts.items():
                tokens = tokenizer(prompts).to(self.device)
                emb = model.encode_text(tokens).float()
                emb = torch.nn.functional.normalize(emb, dim=1).cpu().numpy()
                vec = emb.mean(axis=0)
                vec = vec / np.linalg.norm(vec)
                names.append(name)
                vectors.append(vec)

        self.model = model
        self.preprocess = preprocess
        self.names = names
        self.texts = np.stack(vectors)
        self.animal_index = names.index("animal")
        self.nonanimal_indices = [i for i, name in enumerate(names)
                                  if name != "animal"]

    def score_image(self, image):
        import torch

        if not self.enabled:
            return None
        with torch.inference_mode():
            batch = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
            emb = self.model.encode_image(batch).float()
            emb = torch.nn.functional.normalize(emb, dim=1)
            vector = emb.cpu().numpy()[0]
        margin, animal, nonanimal = prompt_margin(
            vector, self.texts, self.animal_index, self.nonanimal_indices)
        return {
            "margin": margin,
            "threshold": self.threshold,
            "is_animal": margin >= self.threshold,
            "animal_similarity": animal,
            "nonanimal_similarity": nonanimal,
        }
