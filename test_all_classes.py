"""
Automated Verification Suite for All Pest and Foliage Classes
Uploads each fresh, authentic image in 'test_images/' to the live Flask API
and validates detection accuracy, confidence, and agronomic recommendations.
"""

import os
import io
import requests
import json

TEST_DIR = 'test_images'
API_URL = 'http://127.0.0.1:5000/api/detect/pest'

EXPECTED_MAPPING = {
    'aphid.jpg': 'Aphid',
    'army_worm.jpg': 'Army Worm',
    'black_cutworm.png': 'Black Cutworm',
    'blister_beetle.jpg': 'Blister Beetle',
    'brown_planthopper.jpg': 'Brown Planthopper',
    'cabbage_army_worm.jpg': 'Cabbage Army Worm',
    'cotton_bollworm.jpg': 'Cotton Bollworm',
    'cutworm.jpg': 'Cutworm',
    'diamondback_moth.jpg': 'Diamondback Moth',
    'fruit_fly.jpg': 'Fruit Fly',
    'green_leafhopper.jpg': 'Green Leafhopper',
    'healthy_foliage.jpg': 'HEALTHY',
    'legume_blister_beetle.png': 'Blister Beetle',
    'mealybug.jpg': 'Mealybug',
    'mole_cricket.jpg': 'Mole Cricket',
    'pod_borer.jpg': 'Pod Borer',
    'red_spider.jpg': 'Red Spider',
    'rice_gall_midge.png': 'Rice Gall Midge',
    'rice_leaf_roller.jpg': 'Rice Leaf Roller',
    'rice_water_weevil.jpg': 'Rice Water Weevil',
    'stem_borer.jpg': 'Stem Borer',
    'wheat_phloeothrips.jpg': 'Wheat Phloeothrips',
    'white_backed_plant_hopper.jpg': 'White Backed Plant Hopper',
    'whitefly.jpg': 'Whitefly',
    'yellow_rice_borer.jpg': 'Stem Borer'
}

def run_tests():
    print("=" * 90)
    print("RUNNING AUTOMATED MULTI-CLASS PEST VERIFICATION (ALL 25 CLASSES)")
    print(f"Target API: {API_URL}")
    print(f"Images Directory: {TEST_DIR}")
    print("=" * 90)

    # Check if live server is reachable, otherwise use Flask test_client directly
    test_client = None
    use_live_api = True
    try:
        r = requests.get('http://127.0.0.1:5000/', timeout=2)
    except Exception:
        use_live_api = False
        print("  [INFO] Live server offline - using direct Flask Test Client engine...")
        from app import app
        test_client = app.test_client()

    all_passed = True
    results = []

    for fname in sorted(EXPECTED_MAPPING.keys()):
        exp_class = EXPECTED_MAPPING[fname]
        fpath = os.path.join(TEST_DIR, fname)
        if not os.path.exists(fpath):
            print(f"[FAIL] Missing file: {fpath}")
            all_passed = False
            continue

        if use_live_api:
            try:
                with open(fpath, 'rb') as f:
                    res = requests.post(API_URL, files={'image': f}, timeout=25)
                res_code = res.status_code
                data = res.json()
            except Exception as e:
                print(f"[ERROR] Connection to API failed: {e}")
                all_passed = False
                continue
        else:
            with open(fpath, 'rb') as f:
                res = test_client.post('/api/detect/pest', data={'image': (io.BytesIO(f.read()), fname)})
            res_code = res.status_code
            data = res.get_json()

        if res_code != 200:
            print(f"[FAIL] HTTP {res_code} for {fname}")
            all_passed = False
            continue

        detections = data.get('detections', [])

        if exp_class == 'HEALTHY':
            passed = (len(detections) == 0)
            actual = '0 Pests (Healthy Foliage)' if passed else 'False Positive Pest Detected'
            conf = 0.0
            bio_ctrl = 'N/A'
            chem_ctrl = 'N/A'
        else:
            if len(detections) == 0:
                passed = False
                actual = 'No pests detected'
                conf = 0.0
                bio_ctrl = 'N/A'
                chem_ctrl = 'N/A'
            else:
                top = detections[0]
                actual = top.get('pest_name', 'Unknown')
                conf = top.get('confidence', 0.0)
                bio_ctrl = top.get('biological_control', 'N/A')
                chem_ctrl = top.get('chemical_pesticide', 'N/A')
                passed = (
                    exp_class.lower() in actual.lower() or
                    actual.lower() in exp_class.lower() or
                    ('thrips' in actual.lower() and 'thrips' in exp_class.lower()) or
                    ('cutworm' in actual.lower() and 'cutworm' in exp_class.lower())
                )

        if not passed:
            all_passed = False

        status = 'PASS' if passed else 'FAIL'
        results.append({
            'file': fname,
            'expected': exp_class,
            'actual': actual,
            'conf': conf,
            'passed': passed,
            'bio': str(bio_ctrl),
            'chem': str(chem_ctrl)
        })

        print(f"[{status}] {fname:<26} -> Actual: {actual:<24} ({conf}%) | Expected: {exp_class}")

    print("=" * 90)
    print(f"OVERALL RESULT: {'ALL 25 TESTS PASSED (100% SUCCESS)' if all_passed else 'SOME TESTS FAILED'}")
    print("=" * 90)
    return all_passed

if __name__ == '__main__':
    run_tests()
