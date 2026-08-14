#main wala hai to be pushed on git
import io
import json
import logging
from typing import List, Dict, Any, Optional
import requests
from PIL import Image
import torch
import open_clip

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("KathaAI-CVGuardrail")


class ClipTextImageScorer:
    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "openai", device: Optional[str] = None):
        """
        Initializes the OpenCLIP Multimodal Model for Text-Image similarity.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading OpenCLIP model '{model_name}' ({pretrained}) on device: {self.device}")

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()

    def download_image(self, url: str, timeout: int = 5) -> Optional[Image.Image]:
        """
        Downloads and decodes an image from a HTTP URL.
        Handles headers, timeouts, and decoding issues smoothly.
        """
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        try:
            response = requests.get(url, headers=headers, timeout=timeout, stream=True)
            response.raise_for_status()
            
            # Read image content
            image_bytes = io.BytesIO(response.content)
            image = Image.open(image_bytes).convert("RGB")
            return image
        except Exception as e:
            logger.warning(f"Failed to fetch/decode image from {url[:60]}... Error: {e}")
            return None

    def compute_similarity(self, prompt: str, image: Image.Image) -> float:
        """
        Computes the cosine similarity score between a text prompt and a PIL Image.
        """
        try:
            # Preprocess inputs
            image_input = self.preprocess(image).unsqueeze(0).to(self.device)
            text_input = self.tokenizer([prompt]).to(self.device)

            with torch.no_grad():
                # Generate normalized embeddings
                image_features = self.model.encode_image(image_input)
                text_features = self.model.encode_text(text_input)

                image_features /= image_features.norm(dim=-1, keepdim=True)
                text_features /= text_features.norm(dim=-1, keepdim=True)

                # Cosine Similarity = Dot product of normalized vectors
                similarity = (text_features @ image_features.T).item()

            return float(similarity)
        except Exception as e:
            logger.error(f"Error during CLIP inference: {e}")
            return -1.0


def find_matching_image(
    prompt: str,
    image_links: List[str],
    threshold: float = 0.28,
    timeout_per_image: int = 5,
    model_instance: Optional[ClipTextImageScorer] = None
) -> Dict[str, Any]:
    """
    Sequentially processes image URLs against a text prompt using OpenCLIP.
    
    Early-stopping rule: As soon as an image's score >= threshold, processing stops 
    and the image is selected immediately.
    """
    if model_instance is None:
        model_instance = ClipTextImageScorer()

    evaluated_scores: List[Optional[float]] = []
    best_similarity: float = -1.0
    best_image_url: Optional[str] = None
    best_index: Optional[int] = None

    logger.info(f"Starting visual verification for prompt: '{prompt}' (Threshold: {threshold})")

    for index, url in enumerate(image_links):
        logger.info(f"[{index + 1}/{len(image_links)}] Fetching: {url[:70]}...")
        
        #  Fetch Image
        img = model_instance.download_image(url, timeout=timeout_per_image)
        if img is None:
            evaluated_scores.append(None)
            continue

        #  Compute Similarity
        score = model_instance.compute_similarity(prompt, img)
        score_rounded = round(score, 4)
        evaluated_scores.append(score_rounded)

        logger.info(f"[{index + 1}/{len(image_links)}] Score: {score_rounded}")

        # Track overall best candidate in case none cross the threshold
        if score > best_similarity:
            best_similarity = score
            best_image_url = url
            best_index = index

        #  Early Stopping Check
        if score >= threshold:
            logger.info(f"SUCCESS: Image at index {index} crossed threshold ({score_rounded} >= {threshold}). STOPPING EARLY.")
            return {
                "selected": True,
                "image_url": url,
                "similarity": score_rounded,
                "index": index,
                "threshold": threshold,
                "scores_evaluated": evaluated_scores,
                "total_processed": index + 1
            }

    # Fallback when no image crosses threshold
    logger.info(f"FINISHED: No image reached threshold {threshold}. Returning best candidate.")
    return {
        "selected": False,
        "image_url": None,
        "similarity": None,
        "index": None,
        "threshold": threshold,
        "best_candidate": {
            "image_url": best_image_url,
            "best_similarity": round(best_similarity, 4) if best_similarity > -1 else None,
            "best_index": best_index
        },
        "scores_evaluated": evaluated_scores,
        "total_processed": len(image_links)
    }



# Verification and Test Execution
if __name__ == "__main__":
    # Test Data from Context
    test_prompt = "Photograph of the exterior façade of Kailasa Temple at Ellora Caves, from the Archaeological Survey of India (ASI) archive."
    test_urls = [
        "https://c8.alamy.com/comp/2R2ABE0/exterior-of-the-kailasa-temple-ellora-caves-maharashtra-india-asia-of-the-kailasa-temple-ellora-caves-maharashtra-india-asia-2R2ABE0.jpg",
        "https://www.worldhistory.org/uploads/images/4565.jpg",
        "https://t3.ftcdn.net/jpg/02/28/13/18/360_F_228131841_gXQYbxB5Nd8HKU8Yez7wMmvJr3JGkj3H.jpg",
        "https://media.gettyimages.com/id/481998549/photo/kailasa-temple-ellora-caves.jpg?s=612x612&w=gi&k=20&c=0rHPVK2LWC9yzXyxEMhidWsOjKVq_HaGZNN6NjcEcLM=",
        "https://t4.ftcdn.net/jpg/03/08/64/97/360_F_308649761_xjmkBqc7GaRm8Kf6Wd71AVa9KI4e2M6q.jpg",
        "https://hinduinfopedia.com/wp-content/uploads/2025/03/11340509364_0c813e2fe2_o-Kailasa-Temple-Ellora-scaled.jpg",
        "https://imp-art.org/wp-content/uploads/2022/07/kailashnath-temple-1l.jpg",
        "https://media.gettyimages.com/id/76002736/photo/several-men-stand-in-the-kailash-temple-ellora-maharashtra-india-1893-the-large-structure-at.jpg?s=612x612&w=gi&k=20&c=62JpS2K1mNIkYMtz2XLytIOj3giiSLbvzO2ApcPP01c=",
        "https://thumbs.dreamstime.com/b/kailas-temple-ellora-maharashtra-state-india-50522219.jpg",
        "https://media.gettyimages.com/id/1410728785/photo/kailas-temple.jpg?s=612x612&w=gi&k=20&c=Zlqjdb564OJqJWHNadys9tMwSnf5mCfNGDdKg5tMEhQ="
    ]

    scorer_engine = ClipTextImageScorer()

    # Execute Sequential Match
    result = find_matching_image(
        prompt=test_prompt,
        image_links=test_urls,
        threshold=0.28,
        model_instance=scorer_engine
    )

    print("\n" + "=" * 50)
    print("FINAL JSON RESULT FOR KATHAAI PIPELINE:")
    print("=" * 50)
    print(json.dumps(result, indent=2))