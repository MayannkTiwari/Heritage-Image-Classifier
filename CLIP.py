
from __future__ import annotations

from pathlib import Path

import open_clip
import torch
from PIL import Image


class ClipTextImageScorer:
    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "openai"):
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()

    def score(self, prompt: str, image_path: str | Path) -> float:
        """Returns cosine similarity between prompt and image, range -1 to 1."""
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.preprocess(image).unsqueeze(0)
        text_tokens = self.tokenizer([prompt])

        with torch.no_grad():
            image_features = self.model.encode_image(image_tensor)
            text_features = self.model.encode_text(text_tokens)

            # normalize to unit vectors so the dot product = cosine similarity
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)

            similarity = (image_features @ text_features.T).item()

        return similarity

    def rank(self, prompt: str, image_paths: list[str | Path]) -> list[tuple[str, float]]:
        """Scores multiple candidate images against one prompt, best first."""
        results = [(str(p), self.score(prompt, p)) for p in image_paths]
        results.sort(key=lambda r: r[1], reverse=True)
        return results

# Benchmark runner 

def run_benchmark(scorer: ClipTextImageScorer):
    """
    Edit the pairs below with your own prompt + image paths:
    - GOOD pairs: prompt genuinely describes the image
    - BAD pairs: prompt does NOT match the image
    This prints the real score distribution so you can see where good
    and bad separate, instead of assuming 0.93-0.95.
    """
    good_pairs = [
        ("a traditional madhubani painting of peacocks", "Image/Good1.webp"),
        ("a sun temple in Maharashtra", "Image/Good2.jpg"),
        # add more known-correct prompt/image pairs here
    ]
    bad_pairs = [
        ("a traditional madhubani painting of peacocks", "Image/Bad1.avif"),
        ("a terracotta temple in Bishnupur, West Bengal", "Image/Bad2.jpg"),

        # add more known-mismatched prompt/image pairs here
    ]

    print("=== GOOD (should-match) pairs ===")
    good_scores = []
    for prompt, path in good_pairs:
        if not Path(path).exists():
            print(f"  [skip] {path} not found")
            continue
        s = scorer.score(prompt, path)
        good_scores.append(s)
        print(f"  {s:.4f}  |  '{prompt}'  <->  {path}")

    print("\n=== BAD (should-not-match) pairs ===")
    bad_scores = []
    for prompt, path in bad_pairs:
        if not Path(path).exists():
            print(f"  [skip] {path} not found")
            continue
        s = scorer.score(prompt, path)
        bad_scores.append(s)
        print(f"  {s:.4f}  |  '{prompt}'  <->  {path}")

    if good_scores and bad_scores:
        avg_good = sum(good_scores) / len(good_scores)
        avg_bad = sum(bad_scores) / len(bad_scores)
        suggested_threshold = (avg_good + avg_bad) / 2
        print(f"\nAverage GOOD score: {avg_good:.4f}")
        print(f"Average BAD score:  {avg_bad:.4f}")
        print(f"Suggested threshold (midpoint): {suggested_threshold:.4f}")
        print(
            "\nCompare this to the 0.93-0.95 target — if your good scores "
            "top out well below that, this is your evidence to bring back "
            "to your lead."
        )


if __name__ == "__main__":
    scorer = ClipTextImageScorer()
    run_benchmark(scorer)