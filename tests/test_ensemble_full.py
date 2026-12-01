import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import cv2
from PIL import Image
from ultralytics import YOLO
from pest_efficientnet_b0 import LeafHeuristicGuard, PestLeafEfficientNetB0

m_primary = YOLO('models/pest_yolov8_best.pt')
m_expert = YOLO('models/Yashwanth1508.pt')
verifier = PestLeafEfficientNetB0()
leaf_guard = LeafHeuristicGuard()

CLASS_NORMALIZER = {
    'prodenia litura': 'army worm',
    'lytta polita': 'blister beetle',
    'legume blister beetle': 'blister beetle',
    'blister beetle': 'blister beetle',
    'deporaus marginatus pascoe': 'red bug',
    'red spider': 'red spider',
    'army worm': 'army worm',
    'cabbage army worm': 'cabbage army worm',
    'beet army worm': 'beet army worm',
    'wheat phloeothrips': 'wheat phloeothrips',
    'rice water weevil': 'rice water weevil',
    'rice leaf roller': 'rice leaf roller',
    'asiatic rice borer': 'stem borer',
    'yellow rice borer': 'stem borer'
}

MICRO_PESTS = {
    'wheat phloeothrips', 'thrips', 'aphid', 'aphids', 'whitefly',
    'spider mite', 'gall midge', 'rice gall midge', 'scale insect'
}

TINY_WEEVILS = {'rice water weevil', 'flea beetle'}

def test_full_pipeline(img_path):
    pil_img = Image.open(img_path).convert('RGB')
    cv_img = cv2.imread(img_path)
    h_img, w_img = cv_img.shape[:2]
    img_area = h_img * w_img

    raw_cands = []
    
    # 1. Expert 102-class model
    r_exp = m_expert.predict(pil_img, conf=0.12, verbose=False)[0]
    for b in r_exp.boxes:
        cls_name = m_expert.names[int(b.cls[0].item())].lower()
        norm_name = CLASS_NORMALIZER.get(cls_name, cls_name)
        conf = float(b.conf[0].item())
        x1, y1, x2, y2 = map(round, b.xyxy[0].tolist())
        raw_cands.append({'name': norm_name, 'raw_name': cls_name, 'yolo_conf': conf, 'box': [x1, y1, x2, y2], 'model': 'expert_102'})

    # 2. Primary 21-class model
    r_pri = m_primary.predict(pil_img, conf=0.12, verbose=False)[0]
    for b in r_pri.boxes:
        cls_name = m_primary.names[int(b.cls[0].item())].lower()
        norm_name = CLASS_NORMALIZER.get(cls_name, cls_name)
        conf = float(b.conf[0].item())
        x1, y1, x2, y2 = map(round, b.xyxy[0].tolist())
        raw_cands.append({'name': norm_name, 'raw_name': cls_name, 'yolo_conf': conf, 'box': [x1, y1, x2, y2], 'model': 'primary_21'})

    # Verify each with LeafGuard and EfficientNet-B0
    verified = []
    for cand in raw_cands:
        x1, y1, x2, y2 = cand['box']
        crop_cv = cv_img[y1:y2, x1:x2]
        crop_pil = pil_img.crop((x1, y1, x2, y2))
        
        is_leaf, _, _ = leaf_guard.evaluate_crop(crop_cv, (x1, y1, x2, y2), (h_img, w_img))
        if is_leaf:
            continue
            
        eff_res = verifier.verify_crop(crop_pil)
        if not eff_res['is_pest'] or eff_res['pest_prob'] < 0.40:
            continue
            
        fused = 0.45 * cand['yolo_conf'] + 0.55 * eff_res['pest_prob']
        verified.append({
            'pest_name': cand['name'],
            'raw_name': cand['raw_name'],
            'confidence': round(fused * 100, 1),
            'yolo_conf': round(cand['yolo_conf'] * 100, 1),
            'efficientnet_pest_prob': round(eff_res['pest_prob'] * 100, 1),
            'bbox': [x1, y1, x2, y2],
            'model': cand['model']
        })

    # Disambiguation & Morphological Rules
    # Step A: Individual morphological correction
    for det in verified:
        p_name = det['pest_name'].lower()
        box = det['bbox']
        bw = max(1, box[2] - box[0])
        bh = max(1, box[3] - box[1])
        aspect = max(bw, bh) / max(1, min(bw, bh))
        box_area = bw * bh
        area_ratio = box_area / img_area

        # Rule 1: Elongated caterpillar cannot be micro-pest
        if aspect >= 1.6 and (box_area >= 2000 or max(bw, bh) >= 60 or area_ratio >= 0.006):
            if any(m in p_name for m in MICRO_PESTS):
                det['pest_name'] = 'army worm'

        # Rule 2: Large macroscopic beetle cannot be tiny 2mm rice water weevil
        if (max(bw, bh) >= 120 or box_area >= 15000 or area_ratio >= 0.03):
            if any(w in p_name for w in TINY_WEEVILS):
                det['pest_name'] = 'blister beetle'

    def get_overlap(b1, b2):
        x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
        x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        union = a1 + a2 - inter
        if union <= 0: return 0.0, 0.0
        return inter / union, inter / max(1, min(a1, a2))

    def priority(d):
        p = d['pest_name'].lower()
        conf = d['confidence']
        box = d['bbox']
        bw, bh = max(1, box[2] - box[0]), max(1, box[3] - box[1])
        aspect = max(bw, bh) / max(1, min(bw, bh))
        box_area = bw * bh
        
        score = conf
        # Expert 102 model carries high taxonomic authority
        if d.get('model') == 'expert_102':
            score += 25.0
            
        # Caterpillar on elongated body
        if aspect >= 1.6 and 'army' in p:
            score += 40.0
            
        # Blister beetle on large body
        if (max(bw, bh) >= 100 or box_area >= 10000) and 'blister' in p:
            score += 40.0
            
        # Severe penalty for micro pests on big bodies
        if (bw > 80 or bh > 80) and any(m in p for m in MICRO_PESTS):
            score -= 60.0
        if (bw > 100 or bh > 100) and any(w in p for w in TINY_WEEVILS):
            score -= 60.0

        return score

    sorted_dets = sorted(verified, key=priority, reverse=True)
    kept = []
    for d in sorted_dets:
        is_dup = False
        for k in kept:
            iou, iomin = get_overlap(d['bbox'], k['bbox'])
            if iou > 0.25 or iomin > 0.35:
                is_dup = True
                if d.get('confidence', 0) > k.get('confidence', 0):
                    k['confidence'] = d['confidence']
                break
        if not is_dup:
            kept.append(d)

    print(f"=== Final Result for {img_path} ===")
    for k in kept:
        print(f"  -> {k['pest_name'].title()} ({k['confidence']}%) {k['bbox']}")

if __name__ == '__main__':
    test_full_pipeline(r'C:\Users\godgl\Downloads\istockphoto-2231812608-1024x1024.jpg')
    test_full_pipeline(r'C:\Users\godgl\Downloads\istockphoto-2159255330-1024x1024.jpg')
    test_full_pipeline('static/sample_healthy.jpg')
    test_full_pipeline('static/sample_pest1.jpg')
    test_full_pipeline('static/sample_pest2.webp')
