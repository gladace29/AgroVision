"""
BioCLIP Zero-Shot Biological Species Classifier (imageomics/bioclip)
Provides biological vision-language species disambiguation for unseen online pests,
zoomed-in insect crops, and lookalike species (e.g., diamondback moth, whitefly, aphid, beetle).
"""

import os
import logging
from typing import Dict, List, Optional, Tuple
from PIL import Image
import torch

logger = logging.getLogger(__name__)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

BIOCLIP_CLASS_PROMPTS: Dict[str, str] = {
    'aphid': "a photo of aphids on a plant stem or leaf",
    'army worm': "a photo of an armyworm caterpillar, Spodoptera litura",
    'black cutworm': "a photo of a black cutworm caterpillar, Agrotis ipsilon",
    'blister beetle': "a photo of a beetle, blister beetle or scarab beetle on a leaf",
    'brown planthopper': "a photo of a brown planthopper, Nilaparvata lugens",
    'cabbage army worm': "a photo of a cabbage armyworm caterpillar, Mamestra brassicae",
    'cotton bollworm': "a photo of a cotton bollworm caterpillar, Helicoverpa armigera",
    'cutworm': "a photo of a cutworm caterpillar",
    'diamondback moth': "a photo of a diamondback moth, Plutella xylostella",
    'fruit fly': "a photo of a fruit fly, Bactrocera dorsalis",
    'green leafhopper': "a photo of a green leafhopper, Nephotettix or Cicadella",
    'mealybug': "a photo of white cottony mealybugs, Pseudococcidae",
    'mole cricket': "a photo of a mole cricket, Gryllotalpa",
    'pod borer': "a photo of a legume pod borer caterpillar, Maruca vitrata",
    'red spider': "a photo of a red spider mite, Tetranychus urticae",
    'rice gall midge': "a photo of a rice gall midge fly, Orseolia oryzae",
    'rice leaf roller': "a photo of a rice leaf roller moth or caterpillar, Cnaphalocrocis medinalis",
    'rice water weevil': "a photo of a rice water weevil beetle, Lissorhoptrus",
    'stem borer': "a photo of a rice stem borer moth or caterpillar, Scirpophaga incertulas",
    'wheat phloeothrips': "a photo of tiny slender thrips, Haplothrips tritici",
    'white backed plant hopper': "a photo of a white-backed planthopper, Sogatella furcifera",
    'whitefly': "a photo of tiny white winged whiteflies, Bemisia tabaci or Trialeurodes",
}


class BioCLIPSpeciesClassifier:
    """Zero-shot biological classifier powered by imageomics/bioclip."""

    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.preprocess = None
        self.labels: List[str] = list(BIOCLIP_CLASS_PROMPTS.keys())
        self.text_features = None
        self.available = False
        self._load_model()

    def _load_model(self):
        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        hf_const = None
        prev_hf_const = None
        try:
            # Set HF_HUB_OFFLINE before importing huggingface_hub/open_clip so local cache loads instantly
            os.environ["HF_HUB_OFFLINE"] = "1"
            try:
                import huggingface_hub.constants as hf_const
                prev_hf_const = hf_const.HF_HUB_OFFLINE
                hf_const.HF_HUB_OFFLINE = True
            except Exception:
                hf_const = None

            import open_clip
        except ImportError:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline
            logger.warning("open_clip_torch not installed; BioCLIP classifier disabled.")
            return

        try:
            try:
                model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
            except Exception:
                # Fall back to online download only if not cached locally
                if prev_offline is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = prev_offline
                if hf_const is not None:
                    hf_const.HF_HUB_OFFLINE = bool(prev_hf_const)
                model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")

            tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip")
            self.model = model.to(self.device).eval()
            self.preprocess = preprocess

            prompts = [BIOCLIP_CLASS_PROMPTS[k] for k in self.labels]
            tokens = tokenizer(prompts).to(self.device)
            with torch.no_grad():
                tf = self.model.encode_text(tokens)
                tf = tf / tf.norm(dim=-1, keepdim=True)
            self.text_features = tf
            self.available = True
            logger.info(f"✓ Loaded BioCLIP Biological Vision-Language Model on {self.device} ({len(self.labels)} pest classes)")
        except Exception as e:
            logger.warning(f"BioCLIP initialization skipped: {e}")
            self.available = False
        finally:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline
            if hf_const is not None:
                hf_const.HF_HUB_OFFLINE = bool(prev_hf_const)

    def classify_crop(self, pil_img: Image.Image) -> Dict:
        """Return ranked BioCLIP species probabilities for a PIL image/crop."""
        if not self.available or self.model is None or self.text_features is None:
            return {"available": False, "top_species": None, "top_prob": 0.0, "probs": {}}

        try:
            tensor = self.preprocess(pil_img.convert("RGB")).unsqueeze(0).to(self.device)
            with torch.no_grad():
                imf = self.model.encode_image(tensor)
                imf = imf / imf.norm(dim=-1, keepdim=True)
                probs = (100.0 * imf @ self.text_features.T).softmax(dim=-1)[0].cpu().tolist()

            prob_map = {lbl: float(p) for lbl, p in zip(self.labels, probs)}
            top_species, top_prob = max(prob_map.items(), key=lambda kv: kv[1])
            return {
                "available": True,
                "top_species": top_species,
                "top_prob": top_prob,
                "probs": prob_map,
            }
        except Exception as e:
            logger.warning(f"BioCLIP inference error: {e}")
            return {"available": False, "top_species": None, "top_prob": 0.0, "probs": {}}

    def refine_species(self, pil_img: Image.Image, current_species: str, yolo_conf_pct: float) -> Tuple[str, Optional[float]]:
        """
        Disambiguate lookalike or low-confidence YOLO detections using BioCLIP:
        1. Rescued/generic detections or weak YOLO (< 60%) -> trust strong BioCLIP (>= 80%).
        2. Aphid vs Whitefly tie-breaker (when specialist lacks whitefly class).
        """
        if not self.available:
            return current_species, None

        res = self.classify_crop(pil_img)
        if not res["available"]:
            return current_species, None

        top_sp = res["top_species"]
        top_prob = res["top_prob"]
        probs = res["probs"]
        cur_lower = (current_species or "").lower()

        # 1. Aphid vs Whitefly disambiguation (when YOLO specialist lacks a whitefly class)
        wf_p = probs.get("whitefly", 0.0)
        ap_p = probs.get("aphid", 0.0)
        if "aphid" in cur_lower and wf_p >= 0.10 and wf_p > ap_p * 2.5:
            return "whitefly", round(max(wf_p, yolo_conf_pct / 100.0) * 100.0, 1)

        # 2. High-certainty BioCLIP upgrade for weak/uncertain YOLO detections (< 60%)
        if yolo_conf_pct < 60.0 and top_prob >= 0.80 and top_sp != cur_lower:
            return top_sp, round(top_prob * 100.0, 1)

        return current_species, round(top_prob * 100.0, 1)
