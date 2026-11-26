"""Local model adapters for routing_benchmark.py. No handlers are imported."""

from collections import defaultdict

import torch
from transformers import AutoModel, AutoTokenizer


class SentenceEncoder:
    """MiniLM's masked mean pooling and L2 normalization for cosine similarity."""

    def __init__(self, path, device):
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def encode(self, texts):
        tokens = self.tokenizer(
            texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
        ).to(self.device)
        hidden = self.model(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1)
        mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        return torch.nn.functional.normalize(mean).cpu()


class ExampleIndex:
    def __init__(self, encoder, definitions):
        self.encoder = encoder
        self.examples = [
            (item["id"], text) for item in definitions for text in item.get("examples", [])
        ]
        self.vectors = encoder.encode([text for _, text in self.examples])

    def similarities(self, text):
        return (self.vectors @ self.encoder.encode([text])[0]).tolist()

    def scores(self, text):
        by_label = defaultdict(list)
        for (label, _), score in zip(self.examples, self.similarities(text)):
            by_label[label].append(score)
        return {label: max(scores) for label, scores in by_label.items()}

    def retrieve(self, text, count=3):
        scores = self.similarities(text)
        nearest = sorted(range(len(scores)), key=lambda i: -scores[i])[:count]
        return [self.examples[i] for i in nearest]


class EdgeClassifier:
    PROMPT = (
        "Select every capability the speaker explicitly requests as an independent action. "
        "Ignore capabilities merely mentioned as a topic, name, or content of another action. "
        "For an unresolved choice of capability, select only the clarification outcome. "
        "Use conversation for speech without a request, unsupported for unavailable actions, "
        "and general knowledge for ordinary questions that need no specialized capability.\n\n"
    )

    def __init__(self, path, device):
        from gliclass import GLiClassModel, ZeroShotClassificationPipeline

        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = GLiClassModel.from_pretrained(path, local_files_only=True).eval()
        self.pipeline = ZeroShotClassificationPipeline(
            model, tokenizer, device=device, max_length=1024, progress_bar=False
        )

    def scorer(self, definitions, index=None):
        labels = {item["id"]: f'{item["id"]}: {item["description"]}' for item in definitions}

        def score(text):
            examples = []
            if index is not None:
                examples = [
                    {"text": example, "labels": [labels[label]]}
                    for label, example in index.retrieve(text)
                ]
            results = self.pipeline(
                text, list(labels.values()), threshold=0.0, prompt=self.PROMPT, examples=examples
            )[0]
            scores = {item["label"].split(":", 1)[0]: item["score"] for item in results}
            if scores.keys() != labels.keys():
                raise RuntimeError("GLiClass did not score every candidate")
            return scores

        return score
