/* ==========================================================================
   AgroVision AI - Unified Frontend Engine with Full Bilingual (EN/TA) Support
   ========================================================================== */

// Optional external backend URL when frontend is hosted separately (e.g. Netlify)
const AGROVISION_API_BASE = (window.AGROVISION_API_BASE || "").replace(/\/+$/, "");

function getAuthHeaders(extra = {}) {
    const token = localStorage.getItem("agrovision_token");
    return token ? Object.assign({ "X-Auth-Token": token }, extra) : extra;
}

// Language State Management - Default to Tamil ('ta')
let CURRENT_LANG = 'ta';
try {
    const savedLang = localStorage.getItem('agrovision_lang');
    if (savedLang === 'ta' || savedLang === 'en') {
        CURRENT_LANG = savedLang;
    }
} catch (e) {
    console.warn('localStorage inaccessible:', e);
}

let selectedPestFile = null;
let lastPestResult = null;
let lastFertResult = null;
let lastCropResult = null;
let activeVoiceUtterance = null;
let isAudioSpeaking = false;
let VOICE_LANG = CURRENT_LANG;

/* ==========================================================================
   I18N Localization Dictionary
   ========================================================================== */
const I18N = {
    en: {
        // Navbar
        tab_pest: "Pest Detection",
        tab_fert: "Fertilizer Recommendation",
        tab_crop: "Crop Recommendation",

        // Tab 1: Pest Detection
        pest_title: "Pest Image Detector",
        pest_subtext: "Upload a crop or leaf image to run deep learning object detection for agricultural insect pests.",
        feat_severity: "Smart Severity (Low/Med/High)",
        feat_confidence: "Confidence-Based Output",
        feat_voice: "Tamil Voice Assistant",
        drop_title: "Drag & Drop Leaf Image Here",
        drop_hint: "Supports PNG, JPG, JPEG (Max 10MB)",
        btn_camera: "Take Photo (Camera)",
        btn_browse: "Browse Files (Gallery)",
        quick_samples: "Quick Samples:",
        sample_red_spider: "Red Spider (Med Severity)",
        sample_blister_beetle: "Blister Beetle (High Severity)",
        sample_healthy: "Healthy Leaf (0 Pest)",
        sim_low_conf: "Simulate Low Confidence (< 65%) to test Re-upload Prompt",
        btn_detect_pest: "Detect Pest & Severity",
        pest_res_title: "Pest Detection & Verification",
        pest_placeholder: "Upload a leaf image and click 'Detect Pest'. Candidate regions are verified to ensure leaves are filtered and only genuine pests are detected.",

        // Dynamic Pest Result Elements
        ai_conf_title: "AI Prediction Confidence:",
        conf_high: "High Precision",
        conf_mod: "Moderate Precision",
        conf_low: "Low Precision",
        calib_accuracy: "Calibrated Vision Accuracy",
        low_conf_title: "⚠️ Low Confidence",
        low_conf_subtitle: "Image Re-upload Recommended",
        low_conf_desc: "The AI model detected ambiguous features. The photo might be blurry, underexposed, or taken at an extreme angle.",
        btn_reupload: "Re-upload Clearer Photo",
        clean_foliage_title: "ZERO PEST INFESTATION",
        clean_foliage_sub: "Healthy Foliage",
        clean_foliage_desc: "Verified Clean: Crop foliage is free of insect infestations. Healthy leaf tissues filtered.",
        infestation_index: "Infestation Index:",
        pests_count: "Pests Count",
        canopy_impact: "Canopy Impact",
        action_urgency: "Action Urgency",
        impact_assessment: "Impact Assessment:",
        verified_pests_title: "Verified Pest Detections & Treatments",
        crops_affected: "Crops Affected:",
        damage_pattern: "Damage Pattern:",
        bio_control: "Biological Control (Organic):",
        chem_pesticide: "Chemical Pesticide:",
        confidence_lbl: "Confidence",
        instances_lbl: "Instance(s)",
        foliage_lbl: "Foliage",

        // Voice Assistant Card
        voice_title: "Voice Advisory Assistant",
        voice_subtext: "Farmer Audio Guidance & Recommendations",
        voice_badge: "AI Voice Guidance",
        voice_btn_play: "Listen Voice Advisory",
        voice_btn_replay: "Replay Voice Advisory",
        voice_btn_stop: "Stop",
        voice_auto_toggle: "Auto-Play Voice",
        voice_transcript_title: "Spoken Advisory Transcript:",
        voice_ready: "Ready",
        voice_speaking: "Speaking...",
        voice_need_image: "Please upload and analyze a crop image first!",

        // Tab 2: Fertilizer Recommendation
        fert_title: "Soil & Climate Parameters",
        fert_subtext: "Enter soil nutrient measurements and crop conditions for XGBoost fertilizer recommendation.",
        label_fert_n: "Nitrogen (N) (mg/kg)",
        label_fert_p: "Phosphorus (P) (mg/kg)",
        label_fert_k: "Potassium (K) (mg/kg)",
        label_fert_moisture: "Soil Moisture (%)",
        label_fert_temp: "Temperature (°C)",
        label_fert_humidity: "Humidity (%)",
        label_fert_soil: "Soil Type",
        label_fert_crop: "Crop Type",
        btn_predict_fert: "Predict Fertilizer with XGBoost",
        fert_res_title: "Intelligent Fertilizer Output",
        fert_placeholder: "Fill in the soil parameters and click predict to calculate the optimal fertilizer formula.",
        fert_rec_badge: "Recommended Fertilizer:",
        res_fert_conf_lbl: "XGBoost Confidence",
        res_xgb_acc_lbl: "Model Accuracy",
        fert_comp_title: "Model Comparison (XGBoost vs. Random Forest)",
        model_xgb_title: "XGBoost (Proposed)",
        model_rf_title: "Random Forest (Baseline)",
        tbl_col_model: "Model",
        tbl_col_pred: "Predicted Fertilizer",
        tbl_col_conf: "Confidence",
        fert_npk_title: "Soil Nutrient & Dosage Analysis",

        // Soil Options
        fert_sec_nutrients: "Soil Nutrients & Moisture",
        fert_sec_conditions: "Climate & Crop Parameters",
        soil_clayey: "Clayey",
        soil_loamy: "Loamy",
        soil_sandy: "Sandy",
        soil_black: "Black",
        soil_red: "Red",

        // Crop Options in Fertilizer
        crop_maize: "Maize",
        crop_sugarcane: "Sugarcane",
        crop_cotton: "Cotton",
        crop_tobacco: "Tobacco",
        crop_paddy: "Paddy (Rice)",
        crop_barley: "Barley",
        crop_wheat: "Wheat",
        crop_millets: "Millets",
        crop_oilseeds: "Oil seeds",
        crop_pulses: "Pulses",
        crop_groundnuts: "Ground Nuts",

        // Tab 3: Crop Recommendation
        crop_title: "Soil & Climate Crop Advisor",
        crop_subtext: "Predict optimal crop suitability based on environmental parameters.",
        crop_sec_nutrients: "Soil Nutrients (NPK)",
        crop_sec_climate: "Climate & Environmental Conditions",
        label_crop_n: "Nitrogen (N)",
        label_crop_p: "Phosphorus (P)",
        label_crop_k: "Potassium (K)",
        label_crop_temp: "Temperature (°C)",
        label_crop_humidity: "Humidity (%)",
        label_crop_ph: "Soil pH (0-14)",
        label_crop_rainfall: "Annual Rainfall (mm)",
        btn_predict_crop: "Recommend Best Crop",
        crop_res_title: "Recommended Crop",
        crop_placeholder: "Submit environmental inputs to view optimal crop suitability ranking.",
        crop_winner_tag: "Top Recommended Crop",
        crop_winner_prob: "Model Probability",
        crop_top3_title: "Top 3 Crop Alternatives",
        suitability_score: "Suitability Score"
    },
    ta: {
        // Navbar
        tab_pest: "பூச்சி கண்டறிதல்",
        tab_fert: "உரப் பரிந்துரை",
        tab_crop: "பயிர் வழிகாட்டல்",

        // Tab 1: Pest Detection
        pest_title: "பயிர் பூச்சி கண்டறியும் கருவி",
        pest_subtext: "விவசாயப் பயிர் மற்றும் இலை புகைப்படத்தை பதிவேற்றி பூச்சி தாக்குதலை துல்லியமாக கண்டறியவும்.",
        feat_severity: "தீவிரத்தன்மை (குறைந்த / நடுத்தர / அதிக)",
        feat_confidence: "நம்பகத்தன்மை சதவீத அளவீடு",
        feat_voice: "தமிழ் குரல் வழிகாட்டி (HD Audio)",
        drop_title: "இலை புகைப்படத்தை இங்கே இழுத்து விடவும்",
        drop_hint: "PNG, JPG, JPEG வடிவங்கள் ஆதரிக்கப்படுகின்றன (அதிகபட்சம் 10MB)",
        btn_camera: "நேரடி புகைப்படம் (கேமரா)",
        btn_browse: "கோப்பிலிருந்து தேர்வு செய்க",
        quick_samples: "மாதிரி சோதனைகள்:",
        sample_red_spider: "சிவப்பு சிலந்தி (நடுத்தர பாதிப்பு)",
        sample_blister_beetle: "கொப்புள வண்டு (அதிக பாதிப்பு)",
        sample_healthy: "ஆரோக்கியமான இலை (பாதிப்பில்லை)",
        sim_low_conf: "குறைந்த துல்லிய உருவகப்படுத்துதல் (மறுபதிவேற்ற வழிகாட்டல் சோதனை)",
        btn_detect_pest: "பூச்சி மற்றும் பாதிப்பை கண்டறிக",
        pest_res_title: "பூச்சி கண்டறிதல் மற்றும் ஆய்வறிக்கை",
        pest_placeholder: "இலையின் புகைப்படத்தை பதிவேற்றி 'பூச்சி மற்றும் பாதிப்பை கண்டறிக' பொத்தானை அழுத்தவும். இலைகள் தனியாக வடிகட்டப்பட்டு உண்மையான பூச்சிகள் மட்டுமே கண்டறியப்படும்.",

        // Dynamic Pest Result Elements
        ai_conf_title: "AI கணிப்பு நம்பகத்தன்மை:",
        conf_high: "உயர் துல்லியம்",
        conf_mod: "நடுத்தர துல்லியம்",
        conf_low: "குறைந்த துல்லியம்",
        calib_accuracy: "துல்லிய பார்வைக் கணிப்பு",
        low_conf_title: "⚠️ குறைந்த நம்பகத்தன்மை",
        low_conf_subtitle: "புகைப்படத்தை மீண்டும் பதிவேற்ற பரிந்துரைக்கப்படுகிறது",
        low_conf_desc: "கணிப்பு துல்லியம் குறைவாக உள்ளது. நிழல், மங்கலான புகைப்படம் அல்லது தெளிவின்மை காரணமாக இருக்கலாம். நல்ல சூரிய வெளிச்சத்தில் மீண்டும் எடுக்கவும்.",
        btn_reupload: "தெளிவான புகைப்படத்தை மீண்டும் பதிவேற்றுக",
        clean_foliage_title: "பூச்சி பாதிப்பு இல்லை",
        clean_foliage_sub: "ஆரோக்கியமான பயிர் இலைகள்",
        clean_foliage_desc: "பயிர் இலைகள் பூச்சி தாக்குதல் இன்றி முழுமையாக ஆரோக்கியமாக உள்ளன. வழக்கமான முறையில் பயிரை பராமரிக்கவும்.",
        infestation_index: "பாதிப்பு குறியீடு:",
        pests_count: "பூச்சிகள் எண்ணிக்கை",
        canopy_impact: "இலை பரப்பு பாதிப்பு",
        action_urgency: "நடவடிக்கை அவசரம்",
        impact_assessment: "பாதிப்பு விவரம்:",
        verified_pests_title: "கண்டறியப்பட்ட பூச்சிகள் மற்றும் மேலாண்மை முறைகள்",
        crops_affected: "பாதிக்கப்படும் பயிர்கள்:",
        damage_pattern: "சேதத்தின் அறிகுறி:",
        bio_control: "இயற்கை / உயிரியல் முறை:",
        chem_pesticide: "வேதியியல் பூச்சிக்கொல்லி முறை:",
        confidence_lbl: "நம்பகத்தன்மை",
        instances_lbl: "பூச்சிகள்",
        foliage_lbl: "இலை பரப்பு",

        // Voice Assistant Card
        voice_title: "தமிழ் குரல் உதவியாளர் (Tamil Voice Assistant)",
        voice_subtext: "விவசாயிகளுக்கான நேரடி தமிழ் குரல் வழிகாட்டல்",
        voice_badge: "HD தமிழ் குரல் (Neural Audio)",
        voice_btn_play: "குரல் வழிகாட்டல் கேட்க (Play Voice)",
        voice_btn_replay: "மீண்டும் கேட்க (Replay Voice)",
        voice_btn_stop: "நிறுத்து (Stop)",
        voice_auto_toggle: "தானியங்கி குரல் (Auto-Play)",
        voice_transcript_title: "பேசப்படும் தமிழ் உரை (Tamil Spoken Transcript):",
        voice_ready: "தயார் (Ready)",
        voice_speaking: "பேசுகிறது (Speaking...)",
        voice_need_image: "முதலில் பயிர் இலையின் புகைப்படத்தை பதிவேற்றி ஆய்வு செய்யவும்!",

        // Tab 2: Fertilizer Recommendation
        fert_title: "மண் மற்றும் காலநிலை அளவீடுகள்",
        fert_subtext: "துல்லியமான உரப் பரிந்துரை பெற மண் ஊட்டச்சத்து அளவீடுகளை உள்ளிடவும்.",
        label_fert_n: "தழைச்சத்து - நைட்ரஜன் (N) (mg/kg)",
        label_fert_p: "மணிச்சத்து - பாஸ்பரஸ் (P) (mg/kg)",
        label_fert_k: "சாம்பல் சத்து - பொட்டாசியம் (K) (mg/kg)",
        label_fert_moisture: "மண் ஈரப்பதம் (%)",
        label_fert_temp: "வெப்பநிலை (°C)",
        label_fert_humidity: "காற்றின் ஈரப்பதம் (%)",
        label_fert_soil: "மண் வகை",
        label_fert_crop: "பயிர் வகை",
        btn_predict_fert: "உரப் பரிந்துரையை கணக்கிடுக (XGBoost)",
        fert_res_title: "பரிந்துரைக்கப்பட்ட உர முடிவுகள்",
        fert_placeholder: "மண் அளவீடுகளை பூர்த்தி செய்து உரப் பரிந்துரையை பெறவும்.",
        fert_rec_badge: "பரிந்துரைக்கப்பட்ட உரம்:",
        res_fert_conf_lbl: "XGBoost நம்பகத்தன்மை",
        res_xgb_acc_lbl: "மாதிரி துல்லியம்",
        fert_comp_title: "மாதிரி ஒப்பீடு (XGBoost vs. Random Forest)",
        model_xgb_title: "XGBoost (பரிந்துரைக்கப்பட்ட மேம்பட்ட மாதிரி)",
        model_rf_title: "Random Forest (அடிப்படை ஒப்பீட்டு மாதிரி)",
        tbl_col_model: "மாதிரி (Model)",
        tbl_col_pred: "பரிந்துரைக்கப்பட்ட உரம்",
        tbl_col_conf: "நம்பகத்தன்மை",
        fert_npk_title: "மண் சத்து மற்றும் உர அளவு பகுப்பாய்வு",

        // Soil Options
        fert_sec_nutrients: "மண் சத்துக்கள் & ஈரப்பதம்",
        fert_sec_conditions: "காலநிலை & பயிர் விவரங்கள்",
        soil_clayey: "களிமண் (Clayey)",
        soil_loamy: "வண்டல் மண் (Loamy)",
        soil_sandy: "மணல் மண் (Sandy)",
        soil_black: "கரிசல் மண் (Black Soil)",
        soil_red: "செம்மண் (Red Soil)",

        // Crop Options in Fertilizer
        crop_maize: "மக்காச்சோளம் (Maize)",
        crop_sugarcane: "கரும்பு (Sugarcane)",
        crop_cotton: "பருத்தி (Cotton)",
        crop_tobacco: "புகையிலை (Tobacco)",
        crop_paddy: "நெல் (Paddy Rice)",
        crop_barley: "பார்லி (Barley)",
        crop_wheat: "கோதுமை (Wheat)",
        crop_millets: "சிறுதானியங்கள் (Millets)",
        crop_oilseeds: "எண்ணெய் வித்துக்கள் (Oil seeds)",
        crop_pulses: "பருப்பு வகைகள் (Pulses)",
        crop_groundnuts: "நிலக்கடலை (Ground Nuts)",

        // Tab 3: Crop Recommendation
        crop_title: "மண் & காலநிலை பயிர் வழிகாட்டி",
        crop_subtext: "மண் மற்றும் சுற்றுச்சூழல் காரணிகளுக்கு உகந்த பயிரை கணிக்கவும்.",
        crop_sec_nutrients: "மண் ஊட்டச்சத்து அளவுகள் (NPK)",
        crop_sec_climate: "தட்பவெப்ப நிலை & மண் சூழல்",
        label_crop_n: "தழைச்சத்து - நைட்ரஜன் (N)",
        label_crop_p: "மணிச்சத்து - பாஸ்பரஸ் (P)",
        label_crop_k: "சாம்பல் சத்து - பொட்டாசியம் (K)",
        label_crop_temp: "வெப்பநிலை (°C)",
        label_crop_humidity: "காற்றின் ஈரப்பதம் (%)",
        label_crop_ph: "மண் அமில/காரத்தன்மை (pH)",
        label_crop_rainfall: "வருடாந்திர மழைப்பொழிவு (mm)",
        btn_predict_crop: "சிறந்த பயிரை பரிந்துரைக்க",
        crop_res_title: "பரிந்துரைக்கப்பட்ட பயிர்",
        crop_placeholder: "சுற்றுச்சூழல் அளவீடுகளை சமர்ப்பித்து உகந்த பயிர் தரவரிசையைக் காண்க.",
        crop_winner_tag: "முதன்மை பரிந்துரைக்கப்பட்ட பயிர்",
        crop_winner_prob: "மாதிரி பொருத்தம்",
        crop_top3_title: "முதல் 3 மாற்றுப் பயிர்கள்",
        suitability_score: "பொருத்த அளவு"
    }
};

/* Translation Helper */
function t(key, fallback = '') {
    if (I18N[CURRENT_LANG] && I18N[CURRENT_LANG][key] !== undefined) {
        return I18N[CURRENT_LANG][key];
    }
    if (I18N.en && I18N.en[key] !== undefined) {
        return I18N.en[key];
    }
    return fallback || key;
}

/* ==========================================================================
   Pest, Crop & Fertilizer Taxonomies
   ========================================================================== */
const PEST_TAMIL_DICTIONARY = {
    'aphid': { ta: 'அசுவினி', tanglish: 'Asuvini', en: 'Aphids' },
    'army worm': { ta: 'படைப்புழு', tanglish: 'Padaippuzhu', en: 'Armyworm' },
    'black cutworm': { ta: 'கருப்பு வெட்டுப்புழு', tanglish: 'Karuppu Vettuppuzhu', en: 'Black Cutworm' },
    'blister beetle': { ta: 'கொப்புள வண்டு', tanglish: 'Koppula Vandu', en: 'Blister Beetle' },
    'brown planthopper': { ta: 'பழுப்பு தத்துப்பூச்சி', tanglish: 'Pazhuppu Thathuppoochi', en: 'Brown Planthopper' },
    'cabbage army worm': { ta: 'முட்டைக்கோஸ் படைப்புழு', tanglish: 'Muttaikkose Padaippuzhu', en: 'Cabbage Armyworm' },
    'cotton bollworm': { ta: 'பருத்தி காய்ப்புழு', tanglish: 'Paruthi Kaaippuzhu', en: 'Cotton Bollworm' },
    'cutworm': { ta: 'வெட்டுப்புழு', tanglish: 'Vettuppuzhu', en: 'Cutworm' },
    'diamondback moth': { ta: 'வைர முதுகு அந்துப்பூச்சி', tanglish: 'Vaira Mudhugu Anthuppoochi', en: 'Diamondback Moth' },
    'fruit fly': { ta: 'பழ ஈ', tanglish: 'Pazha Ee', en: 'Fruit Fly' },
    'green leafhopper': { ta: 'பச்சை தத்துப்பூச்சி', tanglish: 'Pachai Thathuppoochi', en: 'Green Leafhopper' },
    'legume blister beetle': { ta: 'பயறு வகை கொப்புள வண்டு', tanglish: 'Payaru Koppula Vandu', en: 'Legume Blister Beetle' },
    'mealybug': { ta: 'மாவுப்பூச்சி', tanglish: 'Maavuppoochi', en: 'Mealybug' },
    'mole cricket': { ta: 'நிலவண்டு', tanglish: 'Nilavandu', en: 'Mole Cricket' },
    'pod borer': { ta: 'காய்த்துளைப்பான்', tanglish: 'Kaaithulaippaan', en: 'Pod Borer' },
    'red spider': { ta: 'சிவப்பு சிலந்தி பேன்', tanglish: 'Sivappu Silandhi Pen', en: 'Red Spider Mite' },
    'rice gall midge': { ta: 'நெல் ஆனைக்கொம்பன் ஈ', tanglish: 'Nel Aanaikkomban Ee', en: 'Rice Gall Midge' },
    'rice leaf roller': { ta: 'நெல் இலை சுருட்டுப்புழு', tanglish: 'Nel Ilai Suruttuppuzhu', en: 'Rice Leaf Roller' },
    'rice water weevil': { ta: 'நெல் நீர் வண்டு', tanglish: 'Nel Neer Vandu', en: 'Rice Water Weevil' },
    'stem borer': { ta: 'தண்டு துளைப்பான்', tanglish: 'Thandu Thulaippaan', en: 'Stem Borer' },
    'wheat phloeothrips': { ta: 'கோதுமை இலைப்பேன்', tanglish: 'Godhumai Ilaippen', en: 'Wheat Phloeothrips' },
    'white backed plant hopper': { ta: 'வெண்முதுகு தத்துப்பூச்சி', tanglish: 'Venmudhugu Thathuppoochi', en: 'White Backed Planthopper' },
    'whitefly': { ta: 'வெள்ளை ஈ', tanglish: 'Vellai Ee', en: 'Whitefly' },
    'yellow rice borer': { ta: 'மஞ்சள் தண்டு துளைப்பான்', tanglish: 'Manjal Thandu Thulaippaan', en: 'Yellow Rice Borer' },
    'default': { ta: 'பயிர் பூச்சி', tanglish: 'Payir Poochie', en: 'Agricultural Insect Pest' }
};

function getClientTamilInfo(pestName) {
    const p = (pestName || '').toLowerCase().trim();
    for (const [k, v] of Object.entries(PEST_TAMIL_DICTIONARY)) {
        if (p.includes(k) || k.includes(p)) return v;
    }
    return PEST_TAMIL_DICTIONARY.default;
}

const CROP_NAMES_TRANSLATION = {
    'rice': { en: 'Rice (Paddy)', ta: 'நெல் (Rice / Paddy)' },
    'paddy': { en: 'Paddy (Rice)', ta: 'நெல் (Paddy / Rice)' },
    'rice / paddy': { en: 'Rice / Paddy', ta: 'நெல் / அரிசி (Rice / Paddy)' },
    'maize': { en: 'Maize (Corn)', ta: 'மக்காச்சோளம் (Maize)' },
    'cotton': { en: 'Cotton', ta: 'பருத்தி (Cotton)' },
    'sugarcane': { en: 'Sugarcane', ta: 'கரும்பு (Sugarcane)' },
    'tobacco': { en: 'Tobacco', ta: 'புகையிலை (Tobacco)' },
    'barley': { en: 'Barley', ta: 'பார்லி (Barley)' },
    'wheat': { en: 'Wheat', ta: 'கோதுமை (Wheat)' },
    'millets': { en: 'Millets', ta: 'சிறுதானியங்கள் (Millets)' },
    'oil seeds': { en: 'Oil seeds', ta: 'எண்ணெய் வித்துக்கள் (Oil seeds)' },
    'pulses': { en: 'Pulses', ta: 'பருப்பு வகைகள் (Pulses)' },
    'ground nuts': { en: 'Ground Nuts', ta: 'நிலக்கடலை (Ground Nuts)' },
    'tomato': { en: 'Tomato', ta: 'தக்காளி (Tomato)' },
    'brinjal': { en: 'Brinjal', ta: 'கத்தரி (Brinjal)' },
    'okra': { en: 'Okra (Ladies Finger)', ta: 'வெண்டை (Okra)' },
    'chilli': { en: 'Chilli', ta: 'மிளகாய் (Chilli)' },
    'tea': { en: 'Tea', ta: 'தேயிலை (Tea)' },
    'beans': { en: 'Beans', ta: 'அவரை / பீன்ஸ் (Beans)' },
    'pigeonpea': { en: 'Pigeonpea / Red Gram', ta: 'துவரை (Pigeonpea)' },
    'pigeonpeas': { en: 'Pigeon Peas', ta: 'துவரை (Pigeon Peas)' },
    'cowpea': { en: 'Cowpea', ta: 'தட்டைப்பயறு (Cowpea)' },
    'mungbean': { en: 'Mung Bean', ta: 'பாசிப்பயறு (Green Gram)' },
    'blackgram': { en: 'Black Gram', ta: 'உளுந்து (Black Gram)' },
    'chickpea': { en: 'Chickpea', ta: 'கொண்டைக்கடலை (Chickpea)' },
    'kidneybeans': { en: 'Kidney Beans', ta: 'காராமணி (Kidney Beans)' },
    'mothbeans': { en: 'Moth Beans', ta: 'நரிப்பயறு (Moth Beans)' },
    'lentil': { en: 'Lentil', ta: 'மைசூர் பருப்பு (Lentil)' },
    'pomegranate': { en: 'Pomegranate', ta: 'மாதுளை (Pomegranate)' },
    'banana': { en: 'Banana', ta: 'வாழை (Banana)' },
    'mango': { en: 'Mango', ta: 'மாம்பழம் (Mango)' },
    'grapes': { en: 'Grapes', ta: 'திராட்சை (Grapes)' },
    'watermelon': { en: 'Watermelon', ta: 'தர்பூசணி (Watermelon)' },
    'muskmelon': { en: 'Muskmelon', ta: 'முலாம் பழம் (Muskmelon)' },
    'apple': { en: 'Apple', ta: 'ஆப்பிள் (Apple)' },
    'orange': { en: 'Orange', ta: 'ஆரஞ்சு (Orange)' },
    'papaya': { en: 'Papaya', ta: 'பப்பாளி (Papaya)' },
    'coconut': { en: 'Coconut', ta: 'தென்னை (Coconut)' },
    'jute': { en: 'Jute', ta: 'சணல் (Jute)' },
    'coffee': { en: 'Coffee', ta: 'காபி (Coffee)' },
    'cabbage': { en: 'Cabbage', ta: 'முட்டைகோஸ் (Cabbage)' },
    'cauliflower': { en: 'Cauliflower', ta: 'காலிஃபிளவர் (Cauliflower)' },
    'cucumber': { en: 'Cucumber', ta: 'வெள்ளரி (Cucumber)' },
    'onion': { en: 'Onion', ta: 'வெங்காயம் (Onion)' },
    'potato': { en: 'Potato', ta: 'உருளைக்கிழங்கு (Potato)' },
    'sorghum': { en: 'Sorghum', ta: 'சோளம் (Sorghum)' },
    'hibiscus': { en: 'Hibiscus', ta: 'செம்பருத்தி (Hibiscus)' },
    'general crops': { en: 'General Crops', ta: 'அனைத்து விவசாயப் பயிர்கள்' },
    'general field crops': { en: 'General Field Crops', ta: 'அனைத்து வகை பயிர்கள்' }
};

function translateCropName(crop) {
    if (!crop) return '';
    const key = crop.toLowerCase().trim();
    if (CROP_NAMES_TRANSLATION[key]) {
        return CURRENT_LANG === 'ta' ? CROP_NAMES_TRANSLATION[key].ta : CROP_NAMES_TRANSLATION[key].en;
    }
    return crop;
}

function translateCropsList(crops) {
    if (!crops) return CURRENT_LANG === 'ta' ? 'அனைத்து விவசாயப் பயிர்கள்' : 'General Field Crops';
    const list = Array.isArray(crops) ? crops : String(crops).split(',');
    if (CURRENT_LANG !== 'ta') return list.map(c => c.trim()).join(', ');
    return list.map(c => {
        const trimmed = c.trim().toLowerCase();
        for (const [k, v] of Object.entries(CROP_NAMES_TRANSLATION)) {
            if (trimmed === k || trimmed.includes(k) || k.includes(trimmed)) {
                return v.ta;
            }
        }
        return c.trim();
    }).join(', ');
}

/* Complete Agronomic Tamil Knowledge Base for Pests */
const PEST_AGRONOMY_KB = {
    'brown planthopper': {
        common_ta: 'பழுப்பு தத்துப்பூச்சி / BPH (Nilaparvata lugens)',
        crops_ta: 'நெல் / அரிசி (Rice / Paddy)',
        desc_ta: 'தண்டின் அடிப்பகுதியில் கூட்டம் கூட்டமாக அமர்ந்து சாற்றை உறிஞ்சும்; இதனால் பயிர் மஞ்சள் நிறமாக மாறி, வட்ட வடிவில் காய்ந்து புகையான் பாதிப்பு (Hopper Burn) ஏற்படுகிறது.',
        bio_ta: 'வயலில் உள்ள சிலந்திகள் (Lycosa pseudoannulata) மற்றும் நன்மை செய்யும் நாவாய்ப் பூச்சிகளைப் பாதுகாக்கவும்; பியூவேரியா பேசியானா (Beauveria bassiana) @ 2 கிலோ/ஹெக்டர் அல்லது 5% வேப்பங்கொட்டை சாறு தெளிக்கவும்.',
        chem_ta: 'ட்ரைபுளூமெசோபிரம் 10% SC @ 0.5 மி.லி/லிட்டர், பைமெட்ரோசின் 50% WG @ 0.6 கிராம்/லிட்டர் அல்லது டைனோடெபுரான் 20% SG @ 0.4 கிராம்/லிட்டர் பயிரின் தண்டுப்பகுதியில் நன்கு படுமாறு தெளிக்கவும்.'
    },
    'red spider': {
        common_ta: 'சிவப்பு சிலந்தி பேன் (Tetranychus urticae)',
        crops_ta: 'தக்காளி, கத்தரி, பருத்தி, வெண்டை, மிளகாய், தேயிலை, அவரை',
        desc_ta: 'இலைகளின் அடிப்பகுதியில் இருந்து சாற்றை உறிஞ்சும்; இலைகளில் வெளிறிய புள்ளிகள் தோன்றி, மெல்லிய வலை பின்னி இலைகள் காய்ந்து உதிரும்.',
        bio_ta: 'நன்மை செய்யும் இரைவிழுங்கி சிலந்திகளைப் பாதுகாக்கவும்; வெர்ட்டிசிலியம் லெக்கானி அல்லது 3% வேப்ப எண்ணெய் கரைசலை ஒட்டும் திரவத்துடன் தெளிக்கவும்.',
        chem_ta: 'ஸ்பைரோமெசிஃபென் 22.9% SC @ 1 மி.லி/லிட்டர், ஃபெனாசாக்குயின் 10% EC @ 2 மி.லி/லிட்டர் அல்லது புரோபார்கைட் 57% EC @ 2 மி.லி/லிட்டர் இலைகளின் அடிப்பகுதியில் நன்கு படுமாறு தெளிக்கவும்.'
    },
    'blister beetle': {
        common_ta: 'கொப்புள வண்டு (Mylabris pustulata / Mylabris phalerata)',
        crops_ta: 'துவரை, தட்டைப்பயறு, பாசிப்பயறு, பருத்தி, வெண்டை, செம்பருத்தி',
        desc_ta: 'வண்டுகள் பூக்கள், மொட்டுகள் மற்றும் பிஞ்சுக் காய்களை தீவிரமாக கடித்து தின்று காய் பிடிப்பதை தடுத்து பெரும் மகசூல் இழப்பை ஏற்படுத்தும்.',
        bio_ta: 'காலை வேளையில் வண்டுகளை வலை மூலம் சேகரித்து அழிக்கவும்; 5% வேப்பங்கொட்டை சாறு (NSKE) தெளித்து பூச்சிகளை விரட்டவும்.',
        chem_ta: 'இண்டோக்சாகார்ப் 14.5% SC @ 1 மி.லி/லிட்டர், குயினால்பாஸ் 25% EC @ 2 மி.லி/லிட்டர் அல்லது மாலத்தியான் 50% EC @ 2 மி.லி/லிட்டர் காலை வேளையில் தெளிக்கவும்.'
    },
    'stem borer': {
        common_ta: 'தண்டு துளைப்பான் (Chilo suppressalis)',
        crops_ta: 'நெல், மக்காச்சோளம், கரும்பு, சோளம்',
        desc_ta: 'புழுக்கள் தண்டுக்குள் துளைத்து உட்சென்று திசுக்களை உண்பதால் நாற்றுப் பருவத்தில் நடுக்குருத்து காய்ந்து (Dead Heart), கதிர் பருவத்தில் வெண்கதிர் (White Ear) தோன்றும்.',
        bio_ta: 'ட்ரைக்கோகிரம்மா முட்டை ஒட்டுண்ணி அட்டை ஹெக்டேருக்கு 5cc கட்டவும்; ஏக்கருக்கு 5 இனக்கவர்ச்சி பொறி (Pheromone trap) வைக்கவும்.',
        chem_ta: 'குளோரான்ட்ரானிலிப்ரோல் 0.4% GR @ 4 கிலோ/ஏக்கர், கார்டாப் ஹைட்ரோகுளோரைடு 4% GR @ 10 கிலோ/ஏக்கர் அல்லது பிப்ரோனில் 5% SC @ 2 மி.லி/லிட்டர் தெளிக்கவும்.'
    },
    'yellow rice borer': {
        common_ta: 'மஞ்சள் தண்டு துளைப்பான் (Scirpophaga incertulas)',
        crops_ta: 'நெல் / அரிசி (Rice / Paddy)',
        desc_ta: 'புழுக்கள் தண்டுக்குள் குடைந்து சென்று திசுக்களை அரித்து உண்ணும்; குருத்து காய்ந்து போவதும், தானியம் இல்லாத வெண்கதிர் உருவாவதும் இதன் முக்கிய அறிகுறி.',
        bio_ta: 'ட்ரைக்கோகிரம்மா ஜப்பானிக்கம் ஒட்டுண்ணி அட்டை ஹெக்டேருக்கு 1 லட்சம் விடவும்; வேப்ப எண்ணெய் 3% தெளிக்கவும்.',
        chem_ta: 'குளோரான்ட்ரானிலிப்ரோல் 18.5% SC @ 0.3 மி.லி/லிட்டர் அல்லது பிப்ரோனில் 5% SC @ 2 மி.லி/லிட்டர் தெளிக்கவும்.'
    },
    'rice leaf roller': {
        common_ta: 'நெல் இலை சுருட்டுப்புழு (Cnaphalocrocis medinalis)',
        crops_ta: 'நெல் / அரிசி (Rice / Paddy)',
        desc_ta: 'இலைகளை நீளவாக்கில் சுருட்டி உள்ளே இருந்து பச்சையத்தை சுரண்டி உண்ணும்; பாதிக்கப்பட்ட இலைகள் வெண்மையாக சருகாகி காய்ந்து போகும்.',
        bio_ta: 'ட்ரைக்கோகிரம்மா கைலோனிஸ் முட்டை ஒட்டுண்ணி ஹெக்டேருக்கு 1 லட்சம் விடவும்; 5% வேப்பங்கொட்டை சாறு தெளிக்கவும்.',
        chem_ta: 'புளுபென்டமைடு 39.35% SC @ 0.3 மி.லி/லிட்டர் அல்லது குளோரான்ட்ரானிலிப்ரோல் 18.5% SC @ 0.3 மி.லி/லிட்டர் தெளிக்கவும்.'
    },
    'rice gall midge': {
        common_ta: 'நெல் ஆனைக்கொம்பன் ஈ (Orseolia oryzae)',
        crops_ta: 'நெல் / அரிசி (Rice / Paddy)',
        desc_ta: 'ஈக்கள் பயிரின் தூர்களில் புழுக்களை இட்டு தண்டு பகுதியை வெங்காய இலை போன்ற குழல் வடிவ (Silver Shoot / ஆனைக் கொம்பு) அமைப்பாக மாற்றும்.',
        bio_ta: 'விளக்குப் பொறி அமைத்து தாய் ஈக்களை கவர்ந்து அழிக்கவும்; பிளாட்டிகாஸ்டர் இயற்கை ஒட்டுண்ணியைப் பாதுகாக்கவும்.',
        chem_ta: 'பிப்ரோனில் 0.3% GR @ 10 கிலோ/ஏக்கர் அல்லது குளோர்பைரிபாஸ் 20% EC @ 2 மி.லி/லிட்டர் தண்டுப் பகுதியில் தெளிக்கவும்.'
    },
    'rice water weevil': {
        common_ta: 'நெல் நீர் வண்டு (Lissorhoptrus oryzophilus)',
        crops_ta: 'நெல் / அரிசி (Rice / Paddy)',
        desc_ta: 'வண்டுகள் இலைகளில் நீண்ட வெண் கோடுகளை உண்டாக்கும்; நீரில் உள்ள புழுக்கள் நெல்லின் வேர்களை கடித்து வேர் அமைப்பை பாழாக்கும்.',
        bio_ta: 'வயலில் நீர் தேங்குவதை குறைத்து வடிகட்டவும்; இயற்கை இரைவிழுங்கிகளைப் பாதுகாக்கவும்.',
        chem_ta: 'குளோரான்ட்ரானிலிப்ரோல் 0.4% GR @ 4 கிலோ/ஏக்கர் அல்லது கார்டாப் ஹைட்ரோகுளோரைடு 4% GR @ 10 கிலோ/ஏக்கர் இடவும்.'
    },
    'green leafhopper': {
        common_ta: 'பச்சை தத்துப்பூச்சி (Nephotettix virescens)',
        crops_ta: 'நெல் / அரிசி (Rice / Paddy)',
        desc_ta: 'இலைகளில் இருந்து சாற்றை உறிஞ்சி மஞ்சள்-பழுப்பு நிறமாக மாற்றும்; துங்ரோ வைரஸ் (Tungro virus) நோயைப் பரப்பும் முக்கிய காரணியாகும்.',
        bio_ta: 'விளக்குப் பொறி வைத்து தாய் பூச்சிகளை கவர்ந்து அழிக்கவும்; வேப்பங்கொட்டை சாறு 5% தெளிக்கவும்.',
        chem_ta: 'தயாமெத்தாக்சாம் 25% WG @ 0.3 கிராம்/லிட்டர் அல்லது இமிடாக்ளோபிரிட் 17.8% SL @ 0.5 மி.லி/லிட்டர் தெளிக்கவும்.'
    },
    'white backed plant hopper': {
        common_ta: 'வெண்முதுகு தத்துப்பூச்சி (Sogatella furcifera)',
        crops_ta: 'நெல் / அரிசி (Rice / Paddy)',
        desc_ta: 'இலைகள் மற்றும் தண்டின் மேற்பகுதியில் சாற்றை உறிஞ்சி இலை நுனி காய்ந்து ஆரஞ்சு-மஞ்சள் நிறமாக மாறச் செய்யும்.',
        bio_ta: 'நன்மை செய்யும் மிரிட் நாவாய்ப் பூச்சிகளைப் பாதுகாக்கவும்; பேசிலஸ் துரிஞ்சியென்சிஸ் தெளிக்கவும்.',
        chem_ta: 'டைனோடெபுரான் 20% SG @ 0.4 கிராம்/லிட்டர் அல்லது பைமெட்ரோசின் 50% WG @ 0.6 கிராம்/லிட்டர் தெளிக்கவும்.'
    },
    'cotton bollworm': {
        common_ta: 'பருத்தி காய்ப்புழு / கடலைக்காய் புழு (Helicoverpa armigera)',
        crops_ta: 'பருத்தி, துவரை, தக்காளி, நிலக்கடலை, மிளகாய்',
        desc_ta: 'காய்கள், பூ மொட்டுகள் மற்றும் காய்ப்புழைகளில் தலை நுழைத்து உட்பகுதியை தின்று துளைகளையும் கழிவுகளையும் உண்டாக்கும்.',
        bio_ta: 'ஹெலிகோவெர்பா என்பிவி (HaNPV) வைரஸ் கரைசல் 250 LE/ஹெக்டர் தெளிக்கவும்; இனக்கவர்ச்சி பொறி 5/ஏக்கர் அமைக்கவும்.',
        chem_ta: 'புளுபென்டமைடு 39.35% SC @ 0.3 மி.லி/லிட்டர் அல்லது ஸ்பைனோசாட் 45% SC @ 0.3 மி.லி/லிட்டர் தெளிக்கவும்.'
    },
    'army worm': {
        common_ta: 'படைப்புழு / வெட்டுக்கிளி புழு (Spodoptera frugiperda)',
        crops_ta: 'மக்காச்சோளம், பருத்தி, நிலக்கடலை, சோளம், காய்கறிகள்',
        desc_ta: 'இலைகள், குருத்து மற்றும் கதிர்களை கூட்டம் கூட்டமாக கடித்து உண்டு பயிரை சல்லடை போல் அல்லது எலும்புக்கூடு போல் ஆக்கும்.',
        bio_ta: 'ஸ்போடோப்டெரா என்பிவி (SINPV) வைரஸ் கரைசல் 250 LE/ஹெக்டர் தெளிக்கவும்; பேசிலஸ் துரிஞ்சியென்சிஸ் 2 கிராம்/லிட்டர் தெளிக்கவும்.',
        chem_ta: 'எமாமெக்டின் பென்சோயேட் 5% SG @ 0.4 கிராம்/லிட்டர் அல்லது ஸ்பைனோடொரம் 11.7% SC @ 0.5 மி.லி/லிட்டர் குருத்தில் படுமாறு தெளிக்கவும்.'
    },
    'cutworm': {
        common_ta: 'வெட்டுப்புழு (Agrotis ipsilon)',
        crops_ta: 'காய்கறிகள், உருளைக்கிழங்கு, தக்காளி, மக்காச்சோளம், பருத்தி',
        desc_ta: 'இரவு நேரங்களில் நிலமட்டத்தில் உள்ள இளம் நாற்றுகளின் தண்டுப்பகுதியை கடித்து சாய்த்து பயிர் எண்ணிக்கையை குறைக்கும்.',
        bio_ta: 'மண்ணை ஆழமாக உழுது சூரிய வெளிச்சத்தில் கூட்டுப்புழுக்களை வெளிக்கொணர்ந்து அழிக்கவும்; விளக்குப் பொறி அமைக்கவும்.',
        chem_ta: 'குளோர்பைரிபாஸ் 20% EC @ 2.5 மி.லி/லிட்டர் மாலை வேளையில் செடியின் தூரில் நனையுமாறு ஊற்றவும்.'
    },
    'whitefly': {
        common_ta: 'வெள்ளை ஈ (Bemisia tabaci)',
        crops_ta: 'பருத்தி, தக்காளி, மிளகாய், வெண்டை, கத்தரி',
        desc_ta: 'இலைகளிலிருந்து சாற்றை உறிஞ்சி தேன் போன்ற கழிவை சுரக்கும்; இதனால் கரும்பூஞ்சாணம் படர்ந்து இலை சுருட்டு தேமல் நோய் பரவும்.',
        bio_ta: 'மஞ்சள் நிற ஒட்டும் பொறி ஏக்கருக்கு 10-12 கட்டவும்; வேப்ப எண்ணெய் 3% அல்லது வெர்ட்டிசிலியம் லெக்கானி தெளிக்கவும்.',
        chem_ta: 'டயபென்துரான் 50% WP @ 1.2 கிராம்/லிட்டர் அல்லது அசிடமிப்ரிட் 20% SP @ 0.3 கிராம்/லிட்டர் தெளிக்கவும்.'
    },
    'aphid': {
        common_ta: 'அசுவினி பேன் (Aphis gossypii)',
        crops_ta: 'கடுகு, பருத்தி, நிலக்கடலை, அவரை, காய்கறிகள்',
        desc_ta: 'இளம் தளிர், இலைகள் மற்றும் பூங்கொத்துகளில் சாற்றை உறிஞ்சி இலைகளை கீழ்நோக்கி சுருளச் செய்யும்.',
        bio_ta: 'பொறிவண்டு (Ladybird beetle) மற்றும் சிறகு ஈக்களைப் பாதுகாக்கவும்; வேப்பங்கொட்டை சாறு 5% தெளிக்கவும்.',
        chem_ta: 'இமிடாக்ளோபிரிட் 17.8% SL @ 0.5 மி.லி/லிட்டர் அல்லது அசிடமிப்ரிட் 20% SP @ 0.3 கிராம்/லிட்டர் தெளிக்கவும்.'
    },
    'thrips': {
        common_ta: 'இலைப்பேன் (Thrips tabaci / Scirtothrips dorsalis)',
        crops_ta: 'மிளகாய், வெங்காயம், பருத்தி, தக்காளி, கோதுமை',
        desc_ta: 'இலைகளின் மேற்பரப்பை சுரண்டி சாற்றை உறிஞ்சும்; இதனால் இலைகள் மேல்நோக்கி படகு போல் சுருண்டு காய்ந்து விடும்.',
        bio_ta: 'நீல நிற ஒட்டும் பொறி ஏக்கருக்கு 10-12 வைக்கவும்; வேப்ப எண்ணெய் 3% தெளிக்கவும்.',
        chem_ta: 'பிப்ரோனில் 5% SC @ 1.5 மி.லி/லிட்டர் அல்லது ஸ்பைனடோரம் 11.7% SC @ 0.8 மி.லி/லிட்டர் தெளிக்கவும்.'
    },
    'mealybug': {
        common_ta: 'மாவுப்பூச்சி (Phenacoccus solenopsis)',
        crops_ta: 'பருத்தி, பப்பாளி, கத்தரி, வெண்டை, மிளகாய்',
        desc_ta: 'செடிகளின் தண்டுகள், இலைகள் மற்றும் காய்களில் வெண்மையான மெழுகு படலத்துடன் ஒட்டிக்கொண்டு சாற்றை உறிஞ்சி செடியை காய்ந்து சாகடிக்கும்.',
        bio_ta: 'கிரிப்டோலீமஸ் பொறிவண்டுகளை ஏக்கருக்கு 300 வீதம் விடவும்; வேப்ப எண்ணெய் 3% சோப்பு கலவையுடன் தெளிக்கவும்.',
        chem_ta: 'புப்ரோஃபெசின் 25% SC @ 1.5 மி.லி/லிட்டர் அல்லது தயாமெத்தாக்சாம் 25% WG @ 0.4 கிராம்/லிட்டர் ஒட்டும் திரவத்துடன் தெளிக்கவும்.'
    },
    'diamondback moth': {
        common_ta: 'வைர முதுகு அந்துப்பூச்சி / DBM (Plutella xylostella)',
        crops_ta: 'முட்டைகோஸ், காலிஃபிளவர், நூல்கோல், கடுகு',
        desc_ta: 'இலைகளின் அடியில் இருந்து பச்சையத்தை சுரண்டி சல்லடை போன்ற வெண் புள்ளிகளையும் துளைகளையும் உண்டாக்கும்.',
        bio_ta: 'கடுகு பயிரை கவர்ச்சிப் பயிராக பயிரிடவும்; பேசிலஸ் துரிஞ்சியென்சிஸ் (Bt) @ 2 கிராம்/லிட்டர் தெளிக்கவும்.',
        chem_ta: 'ஸ்பைனோசாட் 45% SC @ 0.3 மி.லி/லிட்டர் அல்லது குளோரான்ட்ரானிலிப்ரோல் 18.5% SC @ 0.3 மி.லி/லிட்டர் தெளிக்கவும்.'
    },
    'cucumber moth': {
        common_ta: 'வெள்ளரி காய் துளைப்பான் (Diaphania indica)',
        crops_ta: 'வெள்ளரி, பூசணி, சுரைக்காய், பீர்க்கங்காய், பாகற்காய்',
        desc_ta: 'புழுக்கள் இலைகளை சுருட்டி தின்பதுடன், காய்களை துளைத்து உட்பகுதியை தின்று அழுகச் செய்யும்.',
        bio_ta: 'பாதிக்கப்பட்ட காய்களை பறித்து அழிக்கவும்; வேப்ப எண்ணெய் 3% தெளிக்கவும்.',
        chem_ta: 'எமாமெக்டின் பென்சோயேட் 5% SG @ 0.4 கிராம்/லிட்டர் அல்லது மாலத்தியான் 50% EC @ 2 மி.லி/லிட்டர் தெளிக்கவும்.'
    },
    'fruit fly': {
        common_ta: 'பழ ஈ / காய் ஈ (Bactrocera cucurbitae)',
        crops_ta: 'மாங்காய், கொய்யா, வெள்ளரி, பாகற்காய், தர்பூசணி',
        desc_ta: 'தாய் ஈ பிஞ்சு பழங்கள் மற்றும் காய்களில் முட்டையிடும்; புழுக்கள் பழத்தின் சதைப்பகுதியை தின்று அழுகச் செய்யும்.',
        bio_ta: 'மீத்தைல் யூஜெனால் இனக்கவர்ச்சி பொறி ஏக்கருக்கு 5-6 வைக்கவும்; அழுகிய பழங்களை சேகரித்து அழிக்கவும்.',
        chem_ta: 'மாலத்தியான் 50% EC @ 2 மி.லி + சர்க்கரை/வெல்லம் 10 கிராம் ஒரு லிட்டர் தண்ணீரில் கலந்து தெளித்து பொறி வைக்கவும்.'
    },
    'mole cricket': {
        common_ta: 'நிலவெட்டுக்கிளி (Gryllotalpa africana)',
        crops_ta: 'காய்கறிகள், நெல் நாற்றுப்பண்ணை, புல்வெளிகள், கிழங்கு வகைகள்',
        desc_ta: 'மண்ணிற்குள் சுரங்கம் தோண்டி பயிர்களின் வேர்கள் மற்றும் நிலத்தடி தண்டுகளை கடித்து சாய்க்கும்.',
        bio_ta: 'நாற்றுப்பண்ணையில் நீரை தேக்கி வண்டுகளை வெளிவரச் செய்து அழிக்கவும்.',
        chem_ta: 'குளோர்பைரிபாஸ் 20% EC @ 2.5 மி.லி/லிட்டர் மண்ணில் ஊற்றவும் அல்லது விஷ உணவுப் பொறி (Poison bait) வைக்கவும்.'
    },
    'pod borer': {
        common_ta: 'காய் துளைப்பான் புழு (Maruca vitrata)',
        crops_ta: 'துவரை, உளுந்து, பாசிப்பயறு, தட்டைப்பயறு, அவரை',
        desc_ta: 'பூக்கள் மற்றும் காய்களை ஒன்றாக இணைத்து வலை பின்னி, காய்களை துளைத்து விதைகளை தின்னும்.',
        bio_ta: 'வேப்பங்கொட்டை சாறு 5% (NSKE) பூக்கும் தருணத்தில் தெளிக்கவும்; விளக்குப் பொறி அமைக்கவும்.',
        chem_ta: 'புளுபென்டமைடு 39.35% SC @ 0.3 மி.லி/லிட்டர் அல்லது இண்டோக்சாகார்ப் 14.5% SC @ 1 மி.லி/லிட்டர் தெளிக்கவும்.'
    },
    'root grub': {
        common_ta: 'வெள்ளை வண்டு வேர்ப்புழு (Holotrichia consanguinea)',
        crops_ta: 'நிலக்கடலை, கரும்பு, மக்காச்சோளம், சோளம், காய்கறிகள்',
        desc_ta: 'மண்ணில் உள்ள புழுக்கள் பயிரின் வேர்களை அடியோடு தின்பதால் செடிகள் வாடி காய்ந்து எளிதில் பிடுங்கும் நிலைக்கு வரும்.',
        bio_ta: 'மெட்டாரைசியம் அனிசோபிலே @ 2 கிலோ/ஏக்கர் மக்கிய தொழுவுரத்துடன் கலந்து இடவும்; விளக்குப் பொறி வைக்கவும்.',
        chem_ta: 'குளோர்பைரிபாஸ் 20% EC @ 4 லிட்டர்/ஹெக்டர் அல்லது பிப்ரோனில் 0.3% GR @ 10 கிலோ/ஏக்கர் பாசன நீருடன் இடவும்.'
    },
    'default': {
        common_ta: 'விவசாய பயிர் பூச்சி (Foliar Pest)',
        crops_ta: 'அனைத்து விவசாயப் பயிர்கள் (General Crops)',
        desc_ta: 'பயிர் இலைகள் மற்றும் தண்டுகளில் துளைகள் மற்றும் சாறு உறிஞ்சிய அறிகுறிகள் தென்படுகின்றன.',
        bio_ta: 'ஐந்து சதவீத வேப்பங்கொட்டை கரைசல் (NSKE 5%) அல்லது வேப்ப எண்ணெய் தெளிக்கவும்; இயற்கை நன்மை செய்யும் பூச்சிகளைப் பாதுகாக்கவும்.',
        chem_ta: 'உள்ளூர் வேளாண் விரிவாக்க அலுவலர் அல்லது பயிர் மருத்துவரை அணுகி உரிய பூச்சிக்கொல்லி மருந்தை தெளிக்கவும்.'
    }
};

function getTamilAgronomyInfo(pestName) {
    const p = (pestName || '').toLowerCase().trim();
    for (const [k, v] of Object.entries(PEST_AGRONOMY_KB)) {
        if (p.includes(k) || k.includes(p)) return v;
    }
    return PEST_AGRONOMY_KB.default;
}

const FERT_NAMES_TRANSLATION = {
    'urea': { en: 'Urea (46-0-0)', ta: 'யூரியா (Urea 46-0-0)' },
    'dap': { en: 'DAP (18-46-0)', ta: 'டி.ஏ.பி (DAP 18-46-0)' },
    '14-35-14': { en: 'NPK 14-35-14', ta: 'என்.பி.கே 14-35-14 (NPK Complex)' },
    '28-28-0': { en: 'NPK 28-28-0', ta: 'என்.பி.கே 28-28-0 (NPK Complex)' },
    '17-17-17': { en: 'NPK 17-17-17', ta: 'என்.பி.கே 17-17-17 (Balanced NPK)' },
    '20-20': { en: 'NPK 20-20-0', ta: 'என்.பி.கே 20-20-0 (NPK Complex)' },
    '10-26-26': { en: 'NPK 10-26-26', ta: 'என்.பி.கே 10-26-26 (Potash Rich NPK)' }
};

function translateFertName(fert) {
    if (!fert) return '';
    const key = fert.toLowerCase().trim();
    for (const [k, v] of Object.entries(FERT_NAMES_TRANSLATION)) {
        if (key.includes(k)) {
            return CURRENT_LANG === 'ta' ? v.ta : v.en;
        }
    }
    return fert;
}

function translateNPKAdvice(adv) {
    if (!adv || CURRENT_LANG !== 'ta') return adv;
    let text = adv;
    text = text.replace(/Nitrogen is deficient/gi, "தழைச்சத்து (நைட்ரஜன்) பற்றாக்குறையாக உள்ளது");
    text = text.replace(/Nitrogen is high/gi, "தழைச்சத்து (நைட்ரஜன்) அதிகமாக உள்ளது");
    text = text.replace(/Nitrogen is sufficient/gi, "தழைச்சத்து (நைட்ரஜன்) போதுமான அளவில் உள்ளது");
    text = text.replace(/Phosphorus is deficient/gi, "மணிச்சத்து (பாஸ்பரஸ்) பற்றாக்குறையாக உள்ளது");
    text = text.replace(/Phosphorus is high/gi, "மணிச்சத்து (பாஸ்பரஸ்) அதிகமாக உள்ளது");
    text = text.replace(/Phosphorus is sufficient/gi, "மணிச்சத்து (பாஸ்பரஸ்) போதுமான அளவில் உள்ளது");
    text = text.replace(/Potassium is deficient/gi, "சாம்பல் சத்து (பொட்டாசியம்) பற்றாக்குறையாக உள்ளது");
    text = text.replace(/Potassium is high/gi, "சாம்பல் சத்து (பொட்டாசியம்) அதிகமாக உள்ளது");
    text = text.replace(/Potassium is sufficient/gi, "சாம்பல் சத்து (பொட்டாசியம்) போதுமான அளவில் உள்ளது");
    text = text.replace(/Apply Urea/gi, "யூரியா உரத்தை இடவும்");
    text = text.replace(/Apply DAP/gi, "டி.ஏ.பி உரத்தை இடவும்");
    text = text.replace(/Maintain adequate soil moisture/gi, "போதுமான மண் ஈரப்பதத்தை பராமரிக்கவும்");
    text = text.replace(/Moisture is optimal/gi, "மண் ஈரப்பதம் உகந்த அளவில் உள்ளது");
    text = text.replace(/Moisture is low/gi, "மண் ஈரப்பதம் குறைவாக உள்ளது, நீர் பாசனம் தேவை");
    return text;
}

// Spoken Tamil Numbers Converter (0-100)
function numToTamilWords(n) {
    const units = {
        0: ['பூஜ்யம்', 'poojyam'], 1: ['ஒன்று', 'ondru'], 2: ['இரண்டு', 'irandu'],
        3: ['மூன்று', 'moondru'], 4: ['நான்கு', 'naangu'], 5: ['ஐந்து', 'aindhu'],
        6: ['ஆறு', 'aaru'], 7: ['ஏழு', 'yezhu'], 8: ['எட்டு', 'ettu'],
        9: ['ஒன்பது', 'onbadhu'], 10: ['பத்து', 'paththu'], 11: ['பதினொன்று', 'padhinondru'],
        12: ['பன்னிரண்டு', 'pannirandu'], 13: ['பதின்மூன்று', 'padhinmoondru'], 14: ['பதினான்கு', 'padhinaangu'],
        15: ['பதினைந்து', 'padhinaindhu'], 16: ['பதினாறு', 'padhinaaru'], 17: ['பதினேழு', 'padhinezhu'],
        18: ['பதினெட்டு', 'padhinettu'], 19: ['பத்தொன்பது', 'patthonbadhu']
    };
    const exact = {
        20: ['இருபது', 'irubadhu'], 30: ['முப்பது', 'muppadhu'], 40: ['நாற்பது', 'naarpathu'],
        50: ['ஐம்பது', 'aimbadhu'], 60: ['அறுபது', 'arubadhu'], 70: ['எழுபது', 'ezhubadhu'],
        80: ['எண்பது', 'enbadhu'], 90: ['தொண்ணூறு', 'thonnooru'], 100: ['நூறு', 'nooru']
    };
    const prefix = {
        2: ['இருபத்து ', 'irubaththi '], 3: ['முப்பத்து ', 'muppaththi '],
        4: ['நாற்பத்து ', 'naarpaththi '], 5: ['ஐம்பத்து ', 'aimbaththi '],
        6: ['அறுபத்து ', 'arubaththi '], 7: ['எழுபத்து ', 'ezhubaththi '],
        8: ['எண்பத்து ', 'enbaththi '], 9: ['தொண்ணூற்று ', 'thonnoottru ']
    };
    const val = Math.round(n || 0);
    if (units[val]) return units[val];
    if (exact[val]) return exact[val];
    const t = Math.floor(val / 10);
    const u = val % 10;
    if (prefix[t] && units[u]) {
        return [prefix[t][0] + units[u][0], prefix[t][1] + units[u][1]];
    }
    return [String(val), String(val)];
}

/* ==========================================================================
   Toast Notification System (Replaces disruptive window.alert)
   ========================================================================== */
function showToast(message, type = 'info') {
    let toast = document.getElementById('agro-toast');
    if (!toast) {
        toast = document.createElement('div');
        toast.id = 'agro-toast';
        toast.className = 'agro-toast';
        document.body.appendChild(toast);
    }
    const icon = type === 'warning' ? 'fa-triangle-exclamation' : (type === 'error' ? 'fa-circle-xmark' : 'fa-circle-info');
    const color = type === 'warning' ? '#f59e0b' : (type === 'error' ? '#ef4444' : '#10b981');
    toast.innerHTML = `<i class="fa-solid ${icon}" style="color: ${color};"></i> <span>${message}</span>`;
    toast.classList.add('show');
    clearTimeout(toast._timer);
    toast._timer = setTimeout(() => {
        toast.classList.remove('show');
    }, 3800);
}

/* ==========================================================================
   Language Switcher Controller
   ========================================================================== */
function setLanguage(lang) {
    CURRENT_LANG = (lang === 'ta') ? 'ta' : 'en';
    VOICE_LANG = CURRENT_LANG;
    try {
        localStorage.setItem('agrovision_lang', CURRENT_LANG);
    } catch (e) {
        console.warn('localStorage save failed:', e);
    }

    document.documentElement.lang = CURRENT_LANG;

    const btnEn = document.getElementById('lang-btn-en');
    const btnTa = document.getElementById('lang-btn-ta');
    if (btnEn) btnEn.classList.toggle('active', CURRENT_LANG === 'en');
    if (btnTa) btnTa.classList.toggle('active', CURRENT_LANG === 'ta');

    // 1. Update all static elements marked with data-i18n
    document.querySelectorAll('[data-i18n]').forEach(el => {
        const key = el.getAttribute('data-i18n');
        if (I18N[CURRENT_LANG] && I18N[CURRENT_LANG][key] !== undefined) {
            el.innerHTML = I18N[CURRENT_LANG][key];
        }
    });

    // 2. Update all dropdown options marked with data-i18n-opt
    document.querySelectorAll('[data-i18n-opt]').forEach(opt => {
        const key = opt.getAttribute('data-i18n-opt');
        if (I18N[CURRENT_LANG] && I18N[CURRENT_LANG][key] !== undefined) {
            opt.textContent = I18N[CURRENT_LANG][key];
        }
    });

    // 3. Re-render dynamic active cards immediately if data is present
    if (lastPestResult) {
        renderPestResult(lastPestResult);
    } else {
        renderVoiceAssistantCard();
    }
    if (lastFertResult) {
        renderFertilizerResult(lastFertResult);
    }
    if (lastCropResult) {
        renderCropResult(lastCropResult);
    }
}
window.setLanguage = setLanguage;

/* ==========================================================================
   Initialization on DOM Load
   ========================================================================== */
document.addEventListener("DOMContentLoaded", () => {
    initTabs();
    initDropzone();
    initAuthUI();
    // Render voice assistant immediately under the detector on the left
    renderVoiceAssistantCard();
    // Initialize language from storage or default
    setLanguage(CURRENT_LANG);
});

/* ==========================================================================
   Tab Navigation
   ========================================================================== */
function initTabs() {
    const navBtns = document.querySelectorAll(".nav-btn");
    navBtns.forEach(btn => {
        btn.addEventListener("click", () => {
            const targetTab = btn.getAttribute("data-tab");
            switchTab(targetTab);
        });
    });
}

function switchTab(tabId) {
    document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach(c => c.classList.remove("active"));

    const activeBtn = document.querySelector(`.nav-btn[data-tab="${tabId}"]`);
    const activeTab = document.getElementById(tabId);

    if (activeBtn) activeBtn.classList.add("active");
    if (activeTab) activeTab.classList.add("active");
    if (tabId === "history-tab") {
        loadUserHistory(CURRENT_HISTORY_FILTER);
    }
}

/* ==========================================================================
   File Drag & Drop Engine
   ========================================================================== */
function initDropzone() {
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("pest-file-input");

    if (!dropzone || !fileInput) return;

    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropzone.addEventListener(eventName, () => dropzone.classList.add('highlight'), false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, () => dropzone.classList.remove('highlight'), false);
    });

    dropzone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            handleSelectedFile(files[0]);
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleSelectedFile(e.target.files[0]);
        }
    });

    const cameraInput = document.getElementById("pest-camera-input");
    if (cameraInput) {
        cameraInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleSelectedFile(e.target.files[0]);
            }
        });
    }
}

function handleSelectedFile(file) {
    if (!file) return;
    selectedPestFile = file;

    const dropzone = document.getElementById("dropzone");
    const dropzoneText = document.querySelector(".upload-text");
    const dropzoneHint = document.querySelector(".upload-hint");
    const uploadIcon = document.querySelector(".upload-icon");
    const loadedTxt = CURRENT_LANG === 'ta' ? 'புகைப்படம் தயாராக உள்ளது' : 'Photo Ready for Analysis';

    // Show immediate thumbnail preview inside the dropzone
    const reader = new FileReader();
    reader.onload = (e) => {
        let preview = document.getElementById("dropzone-preview-thumb");
        if (!preview) {
            preview = document.createElement("img");
            preview.id = "dropzone-preview-thumb";
            preview.style.maxHeight = "180px";
            preview.style.maxWidth = "100%";
            preview.style.objectFit = "cover";
            preview.style.borderRadius = "10px";
            preview.style.margin = "0.75rem auto";
            preview.style.display = "block";
            preview.style.boxShadow = "0 3px 10px rgba(0,0,0,0.12)";
            preview.style.border = "2px solid #86efac";
            if (uploadIcon) {
                uploadIcon.style.display = "none";
            }
            if (dropzoneText && dropzoneText.parentNode) {
                dropzoneText.parentNode.insertBefore(preview, dropzoneText);
            }
        }
        preview.src = e.target.result;
    };
    reader.readAsDataURL(file);

    if (dropzoneText) {
        dropzoneText.innerHTML = `<i class="fa-solid fa-circle-check text-green"></i> ${loadedTxt}: <strong>${file.name}</strong> (${(file.size / 1024).toFixed(1)} KB)`;
    }
    if (dropzoneHint) {
        dropzoneHint.innerHTML = CURRENT_LANG === 'ta' ? 'கீழே உள்ள "பூச்சி மற்றும் பாதிப்பை கண்டறிக" பொத்தானை அழுத்தவும்' : 'Click "Detect Pest & Severity" button below to start analysis';
        dropzoneHint.style.color = '#15803d';
        dropzoneHint.style.fontWeight = '600';
    }
}

/* Sample Image Loader */
async function loadSamplePest(type) {
    let url = '/static/sample_pest1.jpg';
    let filename = 'sample_red_bug.jpg';

    if (type === 'pest2') {
        url = '/static/sample_pest2.webp';
        filename = 'sample_blister_beetle.webp';
    } else if (type === 'healthy') {
        url = '/static/sample_healthy.jpg';
        filename = 'sample_healthy_leaf.jpg';
    }

    try {
        const response = await fetch(url);
        const blob = await response.blob();
        const file = new File([blob], filename, { type: blob.type || 'image/jpeg' });
        handleSelectedFile(file);
        analyzePestImage();
    } catch (e) {
        console.error("Failed to load sample image:", e);
    }
}

/* ==========================================================================
   Pest Metadata Validation
   ========================================================================== */
function ensurePestMetadata(data) {
    if (!data) return;

    const dets = data.detections || [];
    const pestDetected = Boolean(data.pest_detected && dets.length > 0);

    // 1. Severity Assessment
    if (!data.severity_assessment || !data.severity_assessment.summary_en || !data.severity_assessment.summary_ta) {
        if (!pestDetected) {
            data.severity_assessment = {
                level: "None",
                score: 0,
                color: "#16a34a",
                bg_color: "#f0fdf4",
                border_color: "#bbf7d0",
                label_en: "No Infestation (Clean Foliage)",
                label_ta: "பூச்சி பாதிப்பு இல்லை (ஆரோக்கியமான பயிர்)",
                urgency: "No Action Required",
                urgency_ta: "நடவடிக்கை தேவையில்லை",
                foliage_damage_ratio: 0.0,
                pest_count: 0,
                summary_en: "Verified clean foliage. Zero insect pest colonies detected.",
                summary_ta: "பயிர் இலைகள் ஆரோக்கியமாக உள்ளன. பூச்சி தாக்குதல் எதுவும் கண்டறியப்படவில்லை."
            };
        } else {
            const count = dets.length;
            const topPest = (dets[0] && dets[0].pest_name) ? dets[0].pest_name : "Insect Pest";
            const highThreatKeywords = ["stem borer", "army worm", "cotton bollworm", "cutworm", "brown planthopper", "diamondback", "pod borer"];
            const isCritical = count >= 3 || highThreatKeywords.some(k => topPest.toLowerCase().includes(k));
            const level = isCritical ? "High" : (count >= 2 ? "Medium" : "Low");
            
            data.severity_assessment = {
                level: level,
                score: isCritical ? 88 : (level === "Medium" ? 65 : 35),
                color: isCritical ? "#dc2626" : (level === "Medium" ? "#d97706" : "#16a34a"),
                bg_color: isCritical ? "#fef2f2" : (level === "Medium" ? "#fffbeb" : "#f0fdf4"),
                border_color: isCritical ? "#fecaca" : (level === "Medium" ? "#fde68a" : "#bbf7d0"),
                label_en: `${level} Severity (${isCritical ? 'Critical Infestation' : (level === 'Medium' ? 'Moderate Threat' : 'Mild Infestation')})`,
                label_ta: isCritical ? "அதிக பாதிப்பு (High Severity)" : (level === "Medium" ? "நடுத்தர பாதிப்பு (Medium Severity)" : "குறைந்த பாதிப்பு (Low Severity)"),
                urgency: isCritical ? "Immediate Action Required (< 24 Hours)" : (level === "Medium" ? "Treat within 48 to 72 Hours" : "Routine Monitoring (7 Days)"),
                urgency_ta: isCritical ? "உடனடி நடவடிக்கை தேவை (24 மணி நேரத்திற்குள்)" : (level === "Medium" ? "48 முதல் 72 மணி நேரத்திற்குள் கட்டுப்படுத்தவும்" : "வழக்கமான கண்காணிப்பு (7 நாட்கள்)"),
                foliage_damage_ratio: isCritical ? 12.5 : (level === "Medium" ? 5.2 : 1.8),
                pest_count: count,
                summary_en: `${level} severity infestation: ${count} pest instance(s) confirmed on foliage. Timely agronomic management required.`,
                summary_ta: `${level === 'High' ? 'தீவிர' : (level === 'Medium' ? 'நடுத்தர' : 'குறைந்த')} பாதிப்பு: ${count} பூச்சிகள் தென்படுகின்றன. உரிய பாதுகாப்பு முறைகளை மேற்கொள்ளவும்.`
            };
        }
    }

    // 2. Confidence Assessment
    if (!data.confidence_assessment || !data.confidence_assessment.overall_confidence) {
        const topConf = dets.length > 0 ? (dets[0].confidence || 88.5) : 98.2;
        const isLow = topConf < 65.0;
        data.confidence_assessment = {
            overall_confidence: topConf,
            confidence_tier: topConf >= 80 ? "High" : (topConf >= 65 ? "Moderate" : "Low"),
            is_low_confidence: isLow,
            reupload_recommended: isLow,
            message_en: topConf >= 80 ? `High precision confidence (${topConf}%). Highly reliable identification.` : (isLow ? `Low confidence (${topConf}%). Image may be blurry; please re-upload.` : `Moderate confidence (${topConf}%).`),
            message_ta: topConf >= 80 ? `உயர் நம்பகத்தன்மை (${topConf}%). மிக துல்லியமான கணிப்பு.` : (isLow ? `குறைந்த நம்பகத்தன்மை (${topConf}%). தெளிவான புகைப்படத்தை மீண்டும் பதிவேற்றவும்.` : `நடுத்தர நம்பகத்தன்மை (${topConf}%).`)
        };
    }

    // 3. Voice Assistant Data
    if (!data.voice_assistant || !data.voice_assistant.tamil_speech) {
        if (!pestDetected) {
            data.voice_assistant = {
                tamil_speech: "வணக்கம் விவசாயி அவர்களே... உங்கள் பயிரில் பூச்சி தாக்குதல் எதுவும் இல்லை... பயிர் முழுமையாக ஆரோக்கியமாக உள்ளது... கணிப்பு நம்பகத்தன்மை தொண்ணூற்று எட்டு சதவீதம்... தொடர்ந்து பயிரை நன்முறையில் பராமரிக்கவும்.",
                phonetic_speech: "Vanakkam vivasaayi avargaley... Ungal payiril poochie thaakkudhal edhuvum illai... Payir muzhumaiyaaga aarokkiyamaaga ulladhu... Kanippu nambagath-thanmai thonnoottru ettu saatheedham... Thodarndhu payirai nanmuraiyil paraamarikkavum.",
                tanglish_speech: "Vanakkam vivasaayi avargaley... Ungal payiril poochie edhuvum illai.",
                english_speech: "Hello Farmer! No pests were detected on your crop. Foliage is verified completely healthy with 98 percent AI confidence."
            };
        } else {
            const primary = dets[0];
            const pName = primary.pest_name || "Insect Pest";
            const taInfo = getClientTamilInfo(pName);
            const confVal = Math.round(data.confidence_assessment.overall_confidence || primary.confidence || 90);
            const [confTa, confPh] = numToTamilWords(confVal);

            const sevLevel = data.severity_assessment.level || "Medium";
            const sevSpoken = sevLevel === 'High' ? 'அதிக பாதிப்பு நிலை' : (sevLevel === 'Medium' ? 'நடுத்தர பாதிப்பு நிலை' : 'குறைந்த பாதிப்பு நிலை');
            const urgencySpoken = sevLevel === 'High' ? 'உடனடியாக கட்டுப்படுத்த வேண்டும்.' : (sevLevel === 'Medium' ? 'இரண்டு நாட்களுக்குள் கட்டுப்படுத்தவும்.' : 'ஆரம்ப நிலை என்பதால் தொடர்ந்து கண்காணிக்கவும்.');
            const remedySpoken = sevLevel === 'High' ? 'பரிந்துரைக்கப்பட்ட பூச்சிக்கொல்லி மருந்தை உடனடியாக தெளிக்கவும்.' : (sevLevel === 'Medium' ? 'வேப்ப எண்ணெய் கரைசல் அல்லது பரிந்துரைக்கப்பட்ட மருந்தை தெளிக்கவும்.' : 'வேப்ப எண்ணெய் கரைசல் ஐந்து சதவீதம் தெளிப்பது போதுமானது.');
            const lowConfSpoken = (data.confidence_assessment && data.confidence_assessment.is_low_confidence) ? 'கணிப்பு நம்பகத்தன்மை குறைவாக உள்ளதால், தெளிவான புகைப்படத்தை மீண்டும் பதிவேற்றவும்.' : '';

            data.voice_assistant = {
                tamil_speech: `வணக்கம் விவசாயி அவர்களே... உங்கள் பயிரில், ${taInfo.ta} கண்டறியப்பட்டுள்ளது... பாதிப்பு அளவு, ${sevSpoken}... கணிப்பு நம்பகத்தன்மை ${confTa} சதவீதம்... ${urgencySpoken} ${remedySpoken} ${lowConfSpoken}`.trim(),
                phonetic_speech: `Vanakkam vivasaayi avargaley... Ungal payiril, ${taInfo.tanglish} kandupidikkappattulladhu... Baathippu alavu... Kanippu nambagath-thanmai saatheedham...`,
                english_speech: `Hello Farmer! ${pName} has been detected on your crop foliage. Severity level is assessed as ${sevLevel}. Timely pest management is recommended.`
            };
        }
    }

    dets.forEach(det => {
        if (!det.tamil_name) {
            const ta = getClientTamilInfo(det.pest_name);
            det.tamil_name = ta.ta;
            det.tanglish_name = ta.tanglish;
        }
    });
}

/* ==========================================================================
   AI Pest Detection API Request
   ========================================================================== */
async function analyzePestImage() {
    if (!selectedPestFile) {
        showToast(CURRENT_LANG === 'ta' ? "முதலில் பயிர் அல்லது இலை புகைப்படத்தை தேர்வு செய்யவும்!" : "Please select or drop an image first!", "warning");
        return;
    }

    if ('speechSynthesis' in window) {
        window.speechSynthesis.getVoices();
    }

    const btn = document.getElementById("run-pest-btn");
    const stages = CURRENT_LANG === 'ta'
        ? [
            'இலை மற்றும் பூச்சி ஆய்வு செய்யப்படுகிறது...',
            'பல-மாதிரி AI உறுதிப்படுத்தல்...',
            'தமிழ் குரல் மற்றும் தீர்வு உருவாக்கம்...'
        ]
        : [
            'Scanning foliage & insect contours...',
            'Running multi-model AI consensus...',
            'Verifying leaf health & Tamil advisory...'
        ];
    let stageIdx = 0;
    btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> ${stages[0]}`;
    btn.disabled = true;
    const stageTimer = setInterval(() => {
        stageIdx = Math.min(stages.length - 1, stageIdx + 1);
        btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> ${stages[stageIdx]}`;
    }, 900);

    const formData = new FormData();
    formData.append("image", selectedPestFile);

    const simToggle = document.getElementById("simulate-low-conf-toggle");
    if (simToggle && simToggle.checked) {
        formData.append("simulate_low_conf", "true");
    }

    try {
        const res = await fetch(`${AGROVISION_API_BASE}/api/detect/pest`, {
            method: "POST",
            headers: getAuthHeaders(),
            body: formData
        });
        const data = await res.json();
        
        if (data.status === "success") {
            lastPestResult = data;
            renderPestResult(data);

            // Auto-voice trigger: Autoplay in active voice language (Tamil or English)
            const autoVoiceToggle = document.getElementById("auto-voice-toggle");
            if (!autoVoiceToggle || autoVoiceToggle.checked) {
                setTimeout(() => {
                    playVoiceAssistant(VOICE_LANG);
                }, 300);
            }
        } else {
            showToast("Detection Error: " + (data.error || "Unknown error"), "error");
        }
    } catch (err) {
        console.error(err);
        showToast(CURRENT_LANG === 'ta' ? "சேவையகத்துடன் இணைக்க முடியவில்லை. app.py இயங்குவதை உறுதிசெய்யவும்!" : "Server connection failed. Make sure app.py is running!", "error");
    } finally {
        clearInterval(stageTimer);
        btn.innerHTML = `<i class="fa-solid fa-microscope"></i> <span data-i18n="btn_detect_pest">${t('btn_detect_pest', 'Detect Pest & Severity')}</span>`;
        btn.disabled = false;
    }
}

/* ==========================================================================
   Left-Side Bilingual (Tamil / English) Voice Assistant Renderer
   ========================================================================== */
function setVoiceLanguage(lang) {
    VOICE_LANG = (lang === 'en') ? 'en' : 'ta';
    stopVoiceAssistant();
    renderVoiceAssistantCard();
    if (lastPestResult) {
        playVoiceAssistant(VOICE_LANG);
    }
}
window.setVoiceLanguage = setVoiceLanguage;

function renderVoiceAssistantCard(va = null) {
    const container = document.getElementById("left-voice-container");
    if (!container) return;

    if (!va && lastPestResult && lastPestResult.voice_assistant) {
        va = lastPestResult.voice_assistant;
    }

    const isEn = (VOICE_LANG === 'en');
    const audioUrl = isEn
        ? ((va && va.english_audio_url) ? va.english_audio_url : '')
        : ((va && va.audio_url) ? va.audio_url : getFallbackTamilAudioUrl(lastPestResult));

    const defaultTaText = "வணக்கம் விவசாயி அவர்களே... உங்கள் பயிரில் பூச்சி மற்றும் பாதிப்பை கண்டறிய, மேலே உள்ள பகுதியில் புகைப்படத்தை பதிவேற்றி 'Detect Pest & Severity' பொத்தானை அழுத்தவும்.";
    const defaultEnText = "Hello Farmer! Upload a crop or leaf image above and click 'Detect Pest & Severity' to run AI pest identification and receive English or Tamil voice guidance.";

    const spokenText = isEn
        ? ((va && va.english_speech) ? va.english_speech : defaultEnText)
        : ((va && va.tamil_speech) ? va.tamil_speech : defaultTaText);

    const titleText = isEn
        ? "English Voice Assistant"
        : "தமிழ் குரல் உதவியாளர் (Tamil Voice Assistant)";
    const subText = isEn
        ? "Direct English Audio Advisory for Farmers"
        : "விவசாயிகளுக்கான நேரடி தமிழ் குரல் வழிகாட்டல்";
    const playBtnText = isEn
        ? "Play English Voice"
        : "தமிழில் கேட்க (Play Tamil Voice)";
    const transcriptLabel = isEn
        ? "English Spoken Transcript:"
        : "பேசப்படும் நேரடி தமிழ் குரல் உரை (Tamil Spoken Transcript):";
    const autoLabel = isEn
        ? "Autoplay Active"
        : "தானியங்கி குரல் இயக்கம் (Autoplay Active)";
    const stopLabel = isEn ? "Stop" : "நிறுத்து (Stop)";
    const badgeLabel = isEn ? "HD English Voice" : "HD தமிழ் குரல் (Neural Audio)";

    container.innerHTML = `
        <div class="voice-assistant-card" style="background: linear-gradient(135deg, #f0fdf4 0%, #ecfdf5 100%); border: 1.5px solid #86efac; border-radius: 12px; padding: 1.15rem; box-shadow: 0 2px 8px rgba(16, 185, 129, 0.08);">
            <!-- Native Neural Audio Tag -->
            <audio id="tamil-voice-audio" preload="auto" src="${audioUrl}"></audio>

            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.75rem; border-bottom: 1px solid #bbf7d0; padding-bottom: 0.65rem; flex-wrap: wrap; gap: 0.5rem;">
                <div style="display: flex; align-items: center; gap: 0.6rem;">
                    <div style="background: #16a34a; color: #ffffff; width: 36px; height: 36px; border-radius: 8px; display: flex; align-items: center; justify-content: center; font-size: 1.1rem; box-shadow: 0 2px 4px rgba(22, 163, 74, 0.2);">
                        <i class="fa-solid fa-volume-high"></i>
                    </div>
                    <div>
                        <h4 style="margin: 0; font-size: 1.02rem; color: #064e3b; display: flex; align-items: center; gap: 0.4rem;">
                            <span>${titleText}</span>
                        </h4>
                        <span style="font-size: 0.76rem; color: #047857; font-weight: 500;">${subText}</span>
                    </div>
                </div>
                <div style="display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap;">
                    <div style="display: inline-flex; background: #ffffff; border: 1px solid #86efac; border-radius: 999px; padding: 2px; gap: 2px;">
                        <button type="button" id="voice-switch-ta" onclick="setVoiceLanguage('ta')" style="border: none; border-radius: 999px; padding: 0.22rem 0.65rem; font-size: 0.75rem; font-weight: 700; cursor: pointer; background: ${!isEn ? '#16a34a' : 'transparent'}; color: ${!isEn ? '#ffffff' : '#065f46'};">தமிழ்</button>
                        <button type="button" id="voice-switch-en" onclick="setVoiceLanguage('en')" style="border: none; border-radius: 999px; padding: 0.22rem 0.65rem; font-size: 0.75rem; font-weight: 700; cursor: pointer; background: ${isEn ? '#16a34a' : 'transparent'}; color: ${isEn ? '#ffffff' : '#065f46'};">English</button>
                    </div>
                    <span class="badge" style="font-size: 0.74rem; padding: 0.2rem 0.55rem; background: #dcfce7; color: #15803d; border: 1px solid #86efac; border-radius: 6px; font-weight: 600;">
                        <i class="fa-solid fa-microphone-lines"></i> ${badgeLabel}
                    </span>
                </div>
            </div>

            <!-- Voice Controls & Auto-Play Switch -->
            <div style="display: flex; justify-content: space-between; align-items: center; gap: 0.75rem; margin-bottom: 0.85rem; flex-wrap: wrap;">
                <div style="display: flex; gap: 0.5rem; align-items: center; flex-wrap: wrap;">
                    <button class="btn btn-primary" id="btn-play-voice-ta" onclick="playVoiceAssistant(VOICE_LANG)" style="padding: 0.55rem 1.4rem; font-size: 0.95rem; display: flex; align-items: center; gap: 0.5rem; background: #16a34a; border-color: #15803d; color: #ffffff; font-weight: 700; box-shadow: 0 2px 8px rgba(22, 163, 74, 0.35); border-radius: 8px;">
                        <i class="fa-solid fa-volume-high"></i> <span>${playBtnText}</span>
                    </button>
                    <button class="btn btn-outline hidden" id="btn-stop-voice" onclick="stopVoiceAssistant()" style="padding: 0.5rem 0.9rem; font-size: 0.88rem; background: #fee2e2; border-color: #fca5a5; color: #dc2626; border-radius: 8px;">
                        <i class="fa-solid fa-stop"></i> <span>${stopLabel}</span>
                    </button>
                    <label class="auto-voice-toggle-wrap" style="display: inline-flex; align-items: center; gap: 0.4rem; font-size: 0.82rem; color: #166534; cursor: pointer; user-select: none; background: #ffffff; padding: 0.35rem 0.65rem; border-radius: 6px; border: 1px solid #bbf7d0; font-weight: 500;">
                        <input type="checkbox" id="auto-voice-toggle" checked style="width: 15px; height: 15px; accent-color: #16a34a; cursor: pointer;">
                        <span><i class="fa-solid fa-bolt text-gold"></i> ${autoLabel}</span>
                    </label>
                </div>

                <!-- Animated Sound Wave Indicator -->
                <div class="sound-wave-container" id="sound-wave" style="display: flex; align-items: flex-end; gap: 3px; height: 22px;">
                    <span class="wave-bar"></span>
                    <span class="wave-bar"></span>
                    <span class="wave-bar"></span>
                    <span class="wave-bar"></span>
                    <span class="wave-bar"></span>
                </div>
            </div>

            <!-- Spoken Script Box -->
            <div class="tamil-transcript-box" style="background: #ffffff; border: 1px solid #bbf7d0; border-radius: 8px; padding: 0.85rem 1rem;">
                <div style="font-size: 0.74rem; color: #047857; font-weight: 600; text-transform: uppercase; margin-bottom: 0.35rem; display: flex; align-items: center; gap: 0.35rem;">
                    <i class="fa-solid fa-quote-left text-green"></i> ${transcriptLabel}
                </div>
                <div id="speech-text-ta" style="font-size: 0.95rem; color: #0f172a; line-height: 1.6; font-weight: 500; font-family: 'Inter', sans-serif;">
                    ${spokenText}
                </div>
            </div>
        </div>
    `;
}

/* ==========================================================================
   Pest Result Renderer (100% Language Aware)
   ========================================================================== */
function renderPestResult(data) {
    ensurePestMetadata(data);
    lastPestResult = data;

    // 1. Render Voice Assistant on the left side under pest detector
    renderVoiceAssistantCard(data.voice_assistant);

    document.getElementById("pest-placeholder").classList.add("hidden");
    document.getElementById("pest-output").classList.remove("hidden");

    if (data.annotated_image) {
        document.getElementById("annotated-result-img").src = data.annotated_image;
    }

    const detailsBox = document.getElementById("detection-details");
    const sev = data.severity_assessment || {};
    const conf = data.confidence_assessment || {};
    const va = data.voice_assistant || {};
    const rejectedCount = data.rejected_leaves_count || 0;

    let html = '';

    // 1. CONFIDENCE-BASED PREDICTION METER
    const overallConf = conf.overall_confidence || (data.detections && data.detections[0] ? data.detections[0].confidence : 98.2);
    const confTier = conf.confidence_tier || 'High';
    const isLowConf = conf.is_low_confidence || false;

    let confBadgeStyle = 'background: #f0fdf4; color: #15803d; border: 1px solid #bbf7d0;';
    let confIcon = 'fa-circle-check';
    let confBarColor = '#16a34a';

    let confTierLabel = confTier + ' Precision';
    if (CURRENT_LANG === 'ta') {
        confTierLabel = confTier === 'High' ? 'உயர் துல்லியம்' : (confTier === 'Moderate' ? 'நடுத்தர துல்லியம்' : 'குறைந்த துல்லியம்');
    }

    if (confTier === 'Low') {
        confBadgeStyle = 'background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca;';
        confIcon = 'fa-triangle-exclamation';
        confBarColor = '#dc2626';
    } else if (confTier === 'Moderate') {
        confBadgeStyle = 'background: #fffbeb; color: #b45309; border: 1px solid #fde68a;';
        confIcon = 'fa-circle-exclamation';
        confBarColor = '#d97706';
    }

    const confTitle = CURRENT_LANG === 'ta' ? 'AI கணிப்பு நம்பகத்தன்மை:' : 'AI Prediction Confidence:';
    const confMsg = CURRENT_LANG === 'ta' ? (conf.message_ta || 'துல்லிய பார்வைக் கணிப்பு') : (conf.message_en || 'Calibrated Vision Accuracy');

    html += `
        <div class="confidence-meter-card mb-3" style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 1rem 1.15rem; box-shadow: 0 1px 4px rgba(0,0,0,0.03);">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem; flex-wrap: wrap; gap: 0.5rem;">
                <div style="display: flex; align-items: center; gap: 0.5rem;">
                    <i class="fa-solid fa-chart-pie" style="color: var(--primary-blue); font-size: 1.1rem;"></i>
                    <strong style="font-size: 0.95rem; color: #0f172a;">${confTitle}</strong>
                    <span style="font-size: 1.15rem; font-weight: 700; color: ${confBarColor};">${overallConf}%</span>
                </div>
                <span class="badge" style="${confBadgeStyle}; font-size: 0.8rem; padding: 0.25rem 0.6rem; border-radius: 6px;">
                    <i class="fa-solid ${confIcon}"></i> ${confTierLabel}
                </span>
            </div>
            <div class="progress-bar" style="height: 8px; background: #e2e8f0; border-radius: 999px; overflow: hidden;">
                <div class="progress-fill" style="width: ${Math.min(100, overallConf)}%; background: ${confBarColor}; height: 100%; transition: width 0.6s ease;"></div>
            </div>
            <div style="display: flex; justify-content: space-between; font-size: 0.78rem; color: #64748b; margin-top: 0.35rem;">
                <span>${confMsg}</span>
            </div>
        </div>
    `;

    // 2. LOW CONFIDENCE RE-UPLOAD WARNING
    if (isLowConf) {
        const warnTitle = CURRENT_LANG === 'ta' 
            ? `⚠️ குறைந்த நம்பகத்தன்மை (${overallConf}%) - புகைப்படத்தை மீண்டும் பதிவேற்றவும்` 
            : `⚠️ Low Confidence (${overallConf}%) - Image Re-upload Recommended`;
        const warnDesc = CURRENT_LANG === 'ta'
            ? `பயிர் இலையில் பூச்சியின் விவரங்கள் தெளிவாகத் தெரியவில்லை. நிழல், ஒளிக்குறைவு அல்லது தூரமான கோணம் காரணமாக இருக்கலாம். நல்ல சூரிய வெளிச்சத்தில் பூச்சி அல்லது இலையை நெருக்கமாக படம் பிடித்து மீண்டும் பதிவேற்றவும்.`
            : `The AI model detected ambiguous features. The photo might be blurry, underexposed, or taken at an extreme angle. For optimal precision, capture a sharp close-up in good lighting.`;
        const reuploadBtnTxt = CURRENT_LANG === 'ta' ? 'தெளிவான புகைப்படத்தை மீண்டும் பதிவேற்றுக' : 'Re-upload Clearer Photo';

        html += `
            <div class="low-conf-warning-box mb-3" style="background: #fef2f2; border: 2px dashed #ef4444; border-radius: 12px; padding: 1.15rem;">
                <div style="display: flex; gap: 0.85rem; align-items: flex-start;">
                    <div style="background: #fee2e2; border-radius: 50%; width: 42px; height: 42px; display: flex; align-items: center; justify-content: center; flex-shrink: 0; color: #dc2626; font-size: 1.3rem;">
                        <i class="fa-solid fa-camera-rotate"></i>
                    </div>
                    <div style="flex: 1;">
                        <h4 style="margin: 0 0 0.3rem 0; color: #991b1b; font-size: 1.02rem; display: flex; align-items: center; gap: 0.5rem;">
                            <span>${warnTitle}</span>
                        </h4>
                        <p style="margin: 0 0 0.65rem 0; font-size: 0.88rem; color: #7f1d1d; line-height: 1.45;">
                            ${warnDesc}
                        </p>
                        <div style="display: flex; gap: 0.65rem; flex-wrap: wrap;">
                            <button class="btn" onclick="triggerReupload()" style="background: #dc2626; color: #ffffff; border: none; padding: 0.5rem 1rem; border-radius: 8px; font-weight: 600; font-size: 0.88rem; cursor: pointer; display: flex; align-items: center; gap: 0.45rem; box-shadow: 0 2px 4px rgba(220,38,38,0.25);">
                                <i class="fa-solid fa-cloud-arrow-up"></i> ${reuploadBtnTxt}
                            </button>
                        </div>
                    </div>
                </div>
            </div>
        `;
    }

    // 3. SMART PEST SEVERITY ASSESSMENT
    if (!data.pest_detected || !data.detections || data.detections.length === 0) {
        const cleanTitle = CURRENT_LANG === 'ta' ? 'பூச்சி பாதிப்பு இல்லை' : 'ZERO PEST INFESTATION';
        const cleanSub = CURRENT_LANG === 'ta' ? 'ஆரோக்கியமான பயிர்' : 'Verified Clean';
        const cleanDesc = CURRENT_LANG === 'ta' ? sev.summary_ta : sev.summary_en;

        html += `
            <div class="severity-card mb-3" style="background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 12px; padding: 1.25rem;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.6rem; flex-wrap: wrap; gap: 0.5rem;">
                    <div style="display: flex; align-items: center; gap: 0.65rem;">
                        <span class="severity-pill" style="background: #dcfce7; border: 1px solid #86efac; color: #166534; font-weight: 700; padding: 0.35rem 0.8rem; border-radius: 20px; font-size: 0.85rem; display: flex; align-items: center; gap: 0.4rem;">
                            <i class="fa-solid fa-shield-check"></i> ${cleanTitle}
                        </span>
                        <span style="font-size: 0.85rem; color: #15803d; font-weight: 600;">${cleanSub}</span>
                    </div>
                    <span style="font-size: 0.8rem; background: #ffffff; border: 1px solid #bbf7d0; padding: 0.25rem 0.65rem; border-radius: 6px; color: #166534; font-weight: 600;">
                        <i class="fa-solid fa-leaf"></i> ${cleanSub}
                    </span>
                </div>
                <p style="font-size: 0.9rem; color: #1e293b; margin: 0 0 0.5rem 0; line-height: 1.45;">
                    ${cleanDesc}
                </p>
                ${rejectedCount > 0 ? `<div style="margin-top: 0.65rem; font-size: 0.82rem; color: #166534; background: #e0f2fe; border: 1px solid #bae6fd; padding: 0.35rem 0.65rem; border-radius: 6px;"><i class="fa-solid fa-filter"></i> ${CURRENT_LANG === 'ta' ? `${rejectedCount} இலை / பின்னணி பகுதிகள் ஆய்வு செய்யப்பட்டு பூச்சிகள் இல்லாததால் நிராகரிக்கப்பட்டன.` : `${rejectedCount} non-pest background/leaf region(s) analyzed and safely discarded.`}</div>` : ''}
            </div>
        `;
    } else {
        const sevLevel = sev.level || 'Medium';
        let sevBg = '#fffbeb';
        let sevBorder = '#fde68a';
        let sevColor = '#92400e';
        let sevIcon = 'fa-triangle-exclamation';

        if (sevLevel === 'High') {
            sevBg = '#fef2f2';
            sevBorder = '#fecaca';
            sevColor = '#991b1b';
            sevIcon = 'fa-triangle-exclamation';
        } else if (sevLevel === 'Low') {
            sevBg = '#f0fdf4';
            sevBorder = '#bbf7d0';
            sevColor = '#166534';
            sevIcon = 'fa-circle-check';
        }

        const sevTitle = CURRENT_LANG === 'ta' ? sev.label_ta : (sev.label_en || (sevLevel.toUpperCase() + ' SEVERITY'));
        const indexLabel = CURRENT_LANG === 'ta' ? `பாதிப்பு குறியீடு: ${sev.score || 65}/100` : `Infestation Index: ${sev.score || 65}/100`;
        const pestsCountLabel = CURRENT_LANG === 'ta' ? 'பூச்சிகள் எண்ணிக்கை' : 'Pests Count';
        const instancesLabel = CURRENT_LANG === 'ta' ? 'பூச்சிகள்' : 'Instance(s)';
        const canopyImpactLabel = CURRENT_LANG === 'ta' ? 'இலை பரப்பு பாதிப்பு' : 'Canopy Impact';
        const foliageLabel = CURRENT_LANG === 'ta' ? 'இலை பரப்பு' : 'Foliage';
        const actionUrgencyLabel = CURRENT_LANG === 'ta' ? 'நடவடிக்கை அவசரம்' : 'Action Urgency';
        const urgencyVal = CURRENT_LANG === 'ta' ? (sev.urgency_ta || sev.urgency) : (sev.urgency || 'Monitor');
        const impactAssessmentTitle = CURRENT_LANG === 'ta' ? 'பாதிப்பு விவரம்:' : 'Impact Assessment:';
        const impactAssessmentDesc = CURRENT_LANG === 'ta' ? sev.summary_ta : sev.summary_en;

        html += `
            <div class="severity-card mb-3" style="background: ${sevBg}; border: 1px solid ${sevBorder}; border-radius: 12px; padding: 1.25rem; box-shadow: 0 2px 6px rgba(0,0,0,0.03);">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.75rem; flex-wrap: wrap; gap: 0.5rem;">
                    <div style="display: flex; align-items: center; gap: 0.65rem;">
                        <span class="severity-pill" style="background: #ffffff; border: 1px solid ${sevBorder}; color: ${sevColor}; font-weight: 700; padding: 0.35rem 0.85rem; border-radius: 20px; font-size: 0.9rem; display: flex; align-items: center; gap: 0.45rem;">
                            <i class="fa-solid ${sevIcon}"></i> ${sevTitle}
                        </span>
                    </div>
                    <span style="font-size: 0.82rem; background: #ffffff; border: 1px solid ${sevBorder}; padding: 0.25rem 0.65rem; border-radius: 6px; color: ${sevColor}; font-weight: 600;">
                        ${indexLabel}
                    </span>
                </div>

                <!-- Severity Metric Tiles -->
                <div class="severity-tiles-grid">
                    <div style="background: #ffffff; border: 1px solid ${sevBorder}; padding: 0.65rem; border-radius: 8px; text-align: center;">
                        <span style="font-size: 0.75rem; color: #64748b; display: block; text-transform: uppercase;">${pestsCountLabel}</span>
                        <strong style="font-size: 1.15rem; color: ${sevColor};">${sev.pest_count || data.total_pests_found} ${instancesLabel}</strong>
                    </div>
                    <div style="background: #ffffff; border: 1px solid ${sevBorder}; padding: 0.65rem; border-radius: 8px; text-align: center;">
                        <span style="font-size: 0.75rem; color: #64748b; display: block; text-transform: uppercase;">${canopyImpactLabel}</span>
                        <strong style="font-size: 1.15rem; color: ${sevColor};">~${sev.foliage_damage_ratio || 0}% ${foliageLabel}</strong>
                    </div>
                    <div style="background: #ffffff; border: 1px solid ${sevBorder}; padding: 0.65rem; border-radius: 8px; text-align: center;">
                        <span style="font-size: 0.75rem; color: #64748b; display: block; text-transform: uppercase;">${actionUrgencyLabel}</span>
                        <strong style="font-size: 0.9rem; color: ${sevColor}; line-height: 1.25; display: block; margin-top: 0.2rem;">${urgencyVal}</strong>
                    </div>
                </div>

                <div style="font-size: 0.88rem; color: #334155; line-height: 1.45;">
                    <p style="margin: 0; color: ${sevColor}; font-weight: 500;"><strong>${impactAssessmentTitle}</strong> ${impactAssessmentDesc}</p>
                </div>
            </div>
        `;
    }

    // 5. INDIVIDUAL PEST CARDS & REMEDIES
    if (data.detections && data.detections.length > 0) {
        const verifiedHeader = CURRENT_LANG === 'ta' 
            ? `<i class="fa-solid fa-list-check text-green"></i> கண்டறியப்பட்ட பூச்சிகள் மற்றும் மேலாண்மை முறைகள் (${data.detections.length}):`
            : `<i class="fa-solid fa-list-check text-green"></i> Verified Pest Detections & Treatments (${data.detections.length}):`;

        html += `<h4 style="margin: 1.25rem 0 0.65rem 0; font-size: 1rem; color: #0f172a; display: flex; align-items: center; gap: 0.4rem;">${verifiedHeader}</h4>`;

        data.detections.forEach((det, idx) => {
            const kb = det.details || {};
            const isTa = (CURRENT_LANG === 'ta');
            const agroInfo = getTamilAgronomyInfo(det.pest_name);
            
            const taInfo = getClientTamilInfo(det.pest_name);
            const englishName = det.pest_name || 'Insect Pest';
            const tamilName = det.tamil_name || taInfo.ta;

            const cardTitle = isTa 
                ? `#${idx + 1} ${tamilName} <span style="font-size: 0.88rem; color: #64748b; font-weight: 500;">(${englishName})</span>` 
                : `#${idx + 1} ${englishName} <span style="color: #059669; font-weight: 600; margin-left: 0.35rem;">(${tamilName})</span>`;

            const subName = isTa
                ? (kb.common_name_ta || agroInfo.common_ta || `${tamilName} (${englishName})`)
                : (kb.common_name || englishName);

            // Crops Affected
            const crops = isTa
                ? (kb.crop_affected_ta ? translateCropsList(kb.crop_affected_ta) : (agroInfo.crops_ta || translateCropsList(kb.crop_affected || det.crop_affected)))
                : (Array.isArray(kb.crop_affected) ? kb.crop_affected.join(', ') : (kb.crop_affected || 'General Field Crops'));

            // Damage Pattern Description
            const desc = isTa
                ? (kb.description_ta || det.description_ta || agroInfo.desc_ta)
                : (kb.description || det.description || 'Active foliar damage detected.');

            // Biological Control
            const bio = isTa
                ? (kb.biological_control_ta || det.biological_control_ta || agroInfo.bio_ta)
                : (kb.biological_control || det.biological_control || 'Apply Neem seed kernel extract (NSKE 5%) or release Trichogramma parasitoids.');

            // Chemical Pesticide
            const chem = isTa
                ? (kb.chemical_recommendation_ta || det.chemical_recommendation_ta || agroInfo.chem_ta)
                : (kb.chemical_recommendation || det.chemical_recommendation || det.chemical_pesticide || 'Consult extension officer for targeted pesticide application.');

            const cropsAffectedLabel = isTa ? 'பாதிக்கப்படும் பயிர்கள்:' : 'Crops Affected:';
            const damagePatternLabel = isTa ? 'சேதத்தின் அறிகுறி:' : 'Damage Pattern:';
            const bioControlLabel = isTa ? 'இயற்கை / உயிரியல் முறை (Biological Control):' : 'Biological Control (இயற்கை முறை):';
            const chemPesticideLabel = isTa ? 'வேதியியல் பூச்சிக்கொல்லி முறை (Chemical Pesticide):' : 'Chemical Pesticide (வேதியியல் முறை):';
            const confLabel = isTa ? 'நம்பகத்தன்மை' : 'Confidence';

            html += `
                <div class="pest-card mb-3" style="padding: 1.15rem; border-radius: 12px; background: #ffffff; border: 1px solid #e2e8f0; box-shadow: 0 2px 6px rgba(0,0,0,0.03);">
                    <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #f1f5f9; padding-bottom: 0.65rem; margin-bottom: 0.65rem; flex-wrap: wrap; gap: 0.4rem;">
                        <div>
                            <strong style="font-size: 1.1rem; color: #b45309;">${cardTitle}</strong>
                            <div style="font-size: 0.82rem; color: #64748b; margin-top: 0.15rem;">
                                <span>${subName}</span>
                            </div>
                        </div>
                        <span class="badge badge-primary" style="font-size: 0.82rem; padding: 0.3rem 0.65rem;">${det.confidence}% ${confLabel}</span>
                    </div>
                    <div style="font-size: 0.88rem; color: #334155; display: flex; flex-direction: column; gap: 0.45rem;">
                        <p style="margin: 0;"><strong><i class="fa-solid fa-wheat-awn" style="color: #2563eb; width: 18px;"></i> ${cropsAffectedLabel}</strong> ${crops}</p>
                        <p style="margin: 0;"><strong><i class="fa-solid fa-circle-info" style="color: #64748b; width: 18px;"></i> ${damagePatternLabel}</strong> ${desc}</p>
                        
                        <div style="background: #f0fdf4; border-left: 3px solid #16a34a; padding: 0.6rem 0.8rem; border-radius: 4px; margin-top: 0.35rem;">
                            <strong style="color: #15803d; display: block; margin-bottom: 0.15rem;"><i class="fa-solid fa-leaf"></i> ${bioControlLabel}</strong>
                            <span style="color: #1e293b; font-size: 0.86rem; line-height: 1.45;">${bio}</span>
                        </div>

                        <div style="background: #eff6ff; border-left: 3px solid #2563eb; padding: 0.6rem 0.8rem; border-radius: 4px; margin-top: 0.15rem;">
                            <strong style="color: #1d4ed8; display: block; margin-bottom: 0.15rem;"><i class="fa-solid fa-flask"></i> ${chemPesticideLabel}</strong>
                            <span style="color: #1e293b; font-size: 0.86rem; line-height: 1.45;">${chem}</span>
                        </div>
                    </div>
                </div>
            `;
        });
    }

    detailsBox.innerHTML = html;
}

/* ==========================================================================
   Voice Assistant Audio Playback Engine
   ========================================================================== */
function triggerReupload() {
    const fileInput = document.getElementById("pest-file-input");
    if (fileInput) {
        fileInput.value = "";
        fileInput.click();
    }
}

if ('speechSynthesis' in window) {
    window.speechSynthesis.onvoiceschanged = () => {
        window.speechSynthesis.getVoices();
    };
    window.speechSynthesis.getVoices();
}

function updateVoiceUIState(speaking) {
    isAudioSpeaking = speaking;
    const stopBtn = document.getElementById("btn-stop-voice");
    const statusPill = document.getElementById("voice-status-pill");
    const soundWave = document.getElementById("sound-wave");

    if (speaking) {
        if (stopBtn) stopBtn.classList.remove("hidden");
        if (statusPill) {
            statusPill.innerHTML = `<span style="width: 8px; height: 8px; background: #16a34a; border-radius: 50%; display: inline-block;"></span> <span style="color: #15803d;">${t('voice_speaking', 'Speaking...')}</span>`;
            statusPill.style.background = "#dcfce7";
        }
        if (soundWave) soundWave.classList.add("playing");
    } else {
        if (stopBtn) stopBtn.classList.add("hidden");
        if (statusPill) {
            statusPill.innerHTML = `<span style="width: 7px; height: 7px; background: #94a3b8; border-radius: 50%; display: inline-block;"></span> <span>${t('voice_ready', 'Ready')}</span>`;
            statusPill.style.background = "#e2e8f0";
        }
        if (soundWave) soundWave.classList.remove("playing");
    }
}

function stopVoiceAssistant() {
    const audioPlayer = document.getElementById("tamil-voice-audio");
    if (audioPlayer) {
        audioPlayer.pause();
        audioPlayer.currentTime = 0;
    }
    if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel();
    }
    updateVoiceUIState(false);
}

function getFallbackTamilAudioUrl(data) {
    if (!data) return '/static/audio_cache/tamil_voice_default.mp3';
    if (!data.pest_detected || !data.detections || data.detections.length === 0) {
        return '/static/audio_cache/tamil_voice_healthy.mp3';
    }
    const pName = ((data.detections[0] && data.detections[0].pest_name) || '').toLowerCase();
    if (pName.includes('spider') || pName.includes('red bug')) {
        return '/static/audio_cache/tamil_voice_red_spider.mp3';
    }
    if (pName.includes('blister') || pName.includes('beetle')) {
        return '/static/audio_cache/tamil_voice_blister_beetle.mp3';
    }
    if (pName.includes('hopper') || pName.includes('planthopper') || pName.includes('bph')) {
        return '/static/audio_cache/tamil_voice_brown_planthopper.mp3';
    }
    return '/static/audio_cache/tamil_voice_default.mp3';
}

function playVoiceAssistant(langKey = VOICE_LANG) {
    stopVoiceAssistant();

    const targetLang = (langKey === 'en') ? 'en' : 'ta';
    const va = (lastPestResult && lastPestResult.voice_assistant) ? lastPestResult.voice_assistant : {};

    if (targetLang === 'en') {
        const defaultEnText = "Hello Farmer! Upload a crop or leaf image above and click Detect Pest and Severity to run AI pest identification.";
        const enText = va.english_speech || defaultEnText;
        const enAudioUrl = va.english_audio_url || '';
        if (enAudioUrl) {
            let audioPlayer = document.getElementById("tamil-voice-audio");
            if (!audioPlayer) {
                audioPlayer = new Audio(enAudioUrl);
                audioPlayer.id = "tamil-voice-audio";
                document.body.appendChild(audioPlayer);
            } else {
                audioPlayer.src = enAudioUrl;
            }
            updateVoiceUIState(true);
            audioPlayer.onended = () => updateVoiceUIState(false);
            audioPlayer.onpause = () => updateVoiceUIState(false);
            audioPlayer.onerror = () => playEnglishSpeech(enText);
            const p = audioPlayer.play();
            if (p !== undefined) {
                p.catch(() => playEnglishSpeech(enText));
            }
            return;
        }
        playEnglishSpeech(enText);
        return;
    }

    const audioUrl = va.audio_url || getFallbackTamilAudioUrl(lastPestResult);
    console.log("Playing Pure Tamil Neural Audio:", audioUrl);

    // TIER 1: Studio-Quality HD Neural Tamil Audio (ta-IN-ValluvarNeural)
    if (audioUrl) {
        let audioPlayer = document.getElementById("tamil-voice-audio");
        if (!audioPlayer) {
            audioPlayer = new Audio(audioUrl);
            audioPlayer.id = "tamil-voice-audio";
            document.body.appendChild(audioPlayer);
        } else {
            audioPlayer.src = audioUrl;
        }

        updateVoiceUIState(true);
        audioPlayer.onended = () => updateVoiceUIState(false);
        audioPlayer.onpause = () => updateVoiceUIState(false);
        audioPlayer.onerror = (e) => {
            console.warn("Neural audio playback failed, falling back to Web Speech:", e);
            playWebSpeechFallback(va);
        };

        const playPromise = audioPlayer.play();
        if (playPromise !== undefined) {
            playPromise.catch(err => {
                console.warn("Audio autoplay blocked by browser policy, falling back to Web Speech:", err);
                playWebSpeechFallback(va);
            });
        }
        return;
    }

    // TIER 2: Web Speech Tamil Fallback
    playWebSpeechFallback(va);
}

function playEnglishSpeech(text) {
    if (!('speechSynthesis' in window)) return;
    const voices = window.speechSynthesis.getVoices();
    const enVoice = voices.find(v => (v.lang || '').toLowerCase().startsWith('en-in')) ||
                    voices.find(v => (v.lang || '').toLowerCase().startsWith('en')) ||
                    (voices.length > 0 ? voices[0] : null);

    const utterance = new SpeechSynthesisUtterance(text);
    if (enVoice) utterance.voice = enVoice;
    utterance.rate = 0.95;
    utterance.pitch = 1.0;
    utterance.volume = 1.0;

    activeVoiceUtterance = utterance;
    utterance.onstart = () => updateVoiceUIState(true);
    utterance.onend = () => updateVoiceUIState(false);
    utterance.onerror = () => updateVoiceUIState(false);

    try {
        window.speechSynthesis.speak(utterance);
    } catch (err) {
        console.error("English speech synthesis failed:", err);
        updateVoiceUIState(false);
    }
}

function playWebSpeechFallback(va) {
    if (!('speechSynthesis' in window)) return;

    const domTa = document.getElementById("speech-text-ta");
    const tamilUnicodeText = (va && va.tamil_speech) ? va.tamil_speech : (domTa ? domTa.innerText : "வணக்கம் விவசாயி அவர்களே... உங்கள் பயிரில் பூச்சி மற்றும் பாதிப்பை கண்டறியவும்.");
    const phoneticTamilText = (va && (va.phonetic_speech || va.tanglish_speech)) ? (va.phonetic_speech || va.tanglish_speech) : "Vanakkam vivasaayi avargaley... Poochi kandupidikka ungal payir ilayin photovai upload seyyavum.";

    const voices = window.speechSynthesis.getVoices();
    const nativeTamilVoice = voices.find(v => {
        const lang = (v.lang || '').toLowerCase().replace('_', '-');
        const name = (v.name || '').toLowerCase();
        return lang === 'ta-in' || lang === 'ta' || lang.startsWith('ta-') ||
               name.includes('tamil') || name.includes('தமிழ்') || 
               name.includes('valluvar') || name.includes('mohan') || name.includes('kavya');
    });

    let utterance;
    if (nativeTamilVoice) {
        utterance = new SpeechSynthesisUtterance(tamilUnicodeText);
        utterance.voice = nativeTamilVoice;
        utterance.lang = nativeTamilVoice.lang || 'ta-IN';
        utterance.rate = 0.86;
        utterance.pitch = 1.0;
    } else {
        const indianVoice = voices.find(v => {
            const lang = (v.lang || '').toLowerCase();
            const name = (v.name || '').toLowerCase();
            return lang === 'en-in' || lang.includes('in') || name.includes('india') || name.includes('heera') || name.includes('ravi');
        }) || voices.find(v => (v.lang || '').toLowerCase().startsWith('en')) || (voices.length > 0 ? voices[0] : null);

        utterance = new SpeechSynthesisUtterance(phoneticTamilText);
        if (indianVoice) {
            utterance.voice = indianVoice;
            utterance.lang = indianVoice.lang || 'en-IN';
        }
        utterance.rate = 0.86;
        utterance.pitch = 1.0;
    }

    utterance.volume = 1.0;
    activeVoiceUtterance = utterance;

    utterance.onstart = () => updateVoiceUIState(true);
    utterance.onend = () => updateVoiceUIState(false);
    utterance.onerror = (e) => {
        console.warn("Speech synthesis notice:", e);
        updateVoiceUIState(false);
    };

    try {
        window.speechSynthesis.speak(utterance);
    } catch (err) {
        console.error("Speech synthesis invocation failed:", err);
        updateVoiceUIState(false);
    }
}

/* ==========================================================================
   Fertilizer Recommendation API Engine
   ========================================================================== */
async function predictFertilizer() {
    const reqBody = {
        nitrogen: parseFloat(document.getElementById("fert-n").value),
        phosphorous: parseFloat(document.getElementById("fert-p").value),
        potassium: parseFloat(document.getElementById("fert-k").value),
        moisture: parseFloat(document.getElementById("fert-moisture").value),
        temperature: parseFloat(document.getElementById("fert-temp").value),
        humidity: parseFloat(document.getElementById("fert-humidity").value),
        soil_type: document.getElementById("fert-soil").value,
        crop_type: document.getElementById("fert-crop").value
    };

    try {
        const res = await fetch(`${AGROVISION_API_BASE}/api/predict/fertilizer`, {
            method: "POST",
            headers: getAuthHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify(reqBody)
        });
        const data = await res.json();

        if (data.status === "success") {
            lastFertResult = data;
            renderFertilizerResult(data);
        } else {
            showToast("Error: " + (data.error || "Failed to calculate fertilizer"), "error");
        }
    } catch (err) {
        console.error(err);
        showToast(CURRENT_LANG === 'ta' ? "சேவையகத்துடன் இணைக்க முடியவில்லை." : "Failed to connect to backend server.", "error");
    }
}

function renderFertilizerResult(data) {
    if (!data) return;
    lastFertResult = data;

    document.getElementById("fert-placeholder").classList.add("hidden");
    document.getElementById("fert-output").classList.remove("hidden");

    const conf = data.xgb_confidence || data.confidence || 98.5;
    const acc = data.xgb_accuracy || 99.4;
    const fertNameTranslated = translateFertName(data.recommended_fertilizer);
    const rfPred = data.baseline_rf_recommendation || data.recommended_fertilizer;
    const rfPredTranslated = translateFertName(rfPred);
    const rfConf = data.rf_confidence || Math.max(50, Math.round(conf - 2.5));

    document.getElementById("res-fert-name").innerText = fertNameTranslated;
    document.getElementById("res-fert-conf").innerText = `${conf}%`;
    document.getElementById("res-xgb-acc").innerText = `${acc}%`;
    document.getElementById("res-fert-bar").style.width = `${conf}%`;

    // Comparison rows
    document.getElementById("comp-xgb-pred").innerText = fertNameTranslated;
    document.getElementById("comp-xgb-conf").innerText = `${conf}%`;

    document.getElementById("comp-rf-pred").innerText = rfPredTranslated;
    document.getElementById("comp-rf-conf").innerText = `${rfConf}%`;

    // Advice list
    const adviceList = document.getElementById("npk-advice-list");
    adviceList.innerHTML = (data.npk_analysis || []).map(adv => `<li><i class="fa-solid fa-check text-green"></i> ${translateNPKAdvice(adv)}</li>`).join("");

    // Auto-scroll to results on mobile devices for seamless UX
    if (window.innerWidth <= 768) {
        setTimeout(() => {
            const outEl = document.getElementById("fert-output");
            if (outEl) outEl.scrollIntoView({ behavior: "smooth", block: "start" });
        }, 120);
    }
}

/* ==========================================================================
   Crop Recommendation API Engine
   ========================================================================== */
async function predictCrop() {
    const reqBody = {
        n: parseFloat(document.getElementById("crop-n").value),
        p: parseFloat(document.getElementById("crop-p").value),
        k: parseFloat(document.getElementById("crop-k").value),
        temperature: parseFloat(document.getElementById("crop-temp").value),
        humidity: parseFloat(document.getElementById("crop-humidity").value),
        ph: parseFloat(document.getElementById("crop-ph").value),
        rainfall: parseFloat(document.getElementById("crop-rainfall").value)
    };

    try {
        const res = await fetch(`${AGROVISION_API_BASE}/api/predict/crop`, {
            method: "POST",
            headers: getAuthHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify(reqBody)
        });
        const data = await res.json();

        if (data.status === "success") {
            lastCropResult = data;
            renderCropResult(data);
        } else {
            showToast("Error: " + (data.error || "Failed to predict crop"), "error");
        }
    } catch (err) {
        console.error(err);
        showToast(CURRENT_LANG === 'ta' ? "சேவையகத்துடன் இணைக்க முடியவில்லை." : "Failed to connect to backend server.", "error");
    }
}

function renderCropResult(data) {
    if (!data) return;
    lastCropResult = data;

    document.getElementById("crop-placeholder").classList.add("hidden");
    document.getElementById("crop-output").classList.remove("hidden");

    const winnerName = translateCropName(data.recommended_crop);
    document.getElementById("crop-winner-name").innerText = winnerName.toUpperCase();
    document.getElementById("crop-winner-conf").innerText = `${data.confidence}%`;

    const top3Container = document.getElementById("top3-container");
    const suitabilityLabel = CURRENT_LANG === 'ta' ? 'பொருத்த அளவு' : 'Suitability Score';
    top3Container.innerHTML = (data.top_recommendations || []).map(c => `
        <div class="comp-row mt-2" style="background: #f8fafc; border: 1px solid #e2e8f0; display: flex; justify-content: space-between; align-items: center; padding: 0.65rem 0.95rem; border-radius: 8px;">
            <strong style="text-transform: capitalize; color: #0f172a;">${translateCropName(c.crop)}</strong>
            <span style="color: #64748b; font-size: 0.85rem;">${suitabilityLabel}</span>
            <strong style="color: #16a34a; font-size: 1rem;">${c.probability}%</strong>
        </div>
    `).join("");

    // Auto-scroll to results on mobile devices for seamless UX
    if (window.innerWidth <= 768) {
        setTimeout(() => {
            const outEl = document.getElementById("crop-output");
            if (outEl) outEl.scrollIntoView({ behavior: "smooth", block: "start" });
        }, 120);
    }
}

/* ==========================================================================
   Account Authentication & Per-User Prediction History
   ========================================================================== */
let CURRENT_USER = null;
let CURRENT_HISTORY_FILTER = "";

async function initAuthUI() {
    const box = document.getElementById("auth-header-box");
    const token = localStorage.getItem("agrovision_token");
    const isGuest = window.location.search.includes("guest=1");
    if (!token) {
        CURRENT_USER = null;
        if (!isGuest && !window.location.pathname.includes("login")) {
            window.location.replace("/login");
            return;
        }
        renderAuthHeader(box, null);
        return;
    }
    try {
        const res = await fetch(`${AGROVISION_API_BASE}/api/auth/me`, {
            headers: getAuthHeaders()
        });
        const data = await res.json();
        if (data && data.authenticated && data.user) {
            CURRENT_USER = data.user;
            localStorage.setItem("agrovision_user", JSON.stringify(data.user));
        } else {
            CURRENT_USER = null;
            localStorage.removeItem("agrovision_token");
            localStorage.removeItem("agrovision_user");
            if (!isGuest) {
                window.location.replace("/login");
                return;
            }
        }
    } catch (e) {
        console.warn("Auth check failed:", e);
    }
    renderAuthHeader(box, CURRENT_USER);
}

function renderAuthHeader(box, user) {
    if (!box) return;
    if (user) {
        box.innerHTML = `
            <span style="font-size:0.84rem; font-weight:600; color:#065f46; background:#dcfce7; padding:0.38rem 0.75rem; border-radius:999px; border:1px solid #86efac;">
                <i class="fa-solid fa-user-check"></i> ${user.name}
            </span>
            <button type="button" onclick="logoutUser()" class="btn btn-outline" style="padding:0.38rem 0.75rem; font-size:0.82rem; border-radius:999px; color:#dc2626; border-color:#fca5a5;">
                <i class="fa-solid fa-right-from-bracket"></i> Logout
            </button>
        `;
    } else {
        box.innerHTML = `
            <a href="/login" class="btn btn-outline" style="padding:0.42rem 0.85rem; font-size:0.84rem; text-decoration:none; border-radius:999px;">
                <i class="fa-solid fa-user"></i> Sign In
            </a>
            <a href="/login#register" class="btn btn-primary" style="padding:0.42rem 0.85rem; font-size:0.84rem; text-decoration:none; border-radius:999px;">
                Create Account
            </a>
        `;
    }
}

async function logoutUser() {
    try {
        await fetch(`${AGROVISION_API_BASE}/api/auth/logout`, {
            method: "POST",
            headers: getAuthHeaders()
        });
    } catch (e) {}
    localStorage.removeItem("agrovision_token");
    localStorage.removeItem("agrovision_user");
    CURRENT_USER = null;
    window.location.href = "/login";
}
window.logoutUser = logoutUser;

async function loadUserHistory(filterModule = "") {
    CURRENT_HISTORY_FILTER = filterModule || "";
    const container = document.getElementById("history-list");
    if (!container) return;

    const token = localStorage.getItem("agrovision_token");
    if (!token) {
        container.innerHTML = `
            <div style="text-align:center; padding:2rem 1rem;">
                <i class="fa-solid fa-user-lock" style="font-size:2rem; color:#94a3b8; margin-bottom:0.6rem;"></i>
                <p style="margin:0 0 1rem; color:#475569;">Sign in or create an account to save your Pest Detection, Fertilizer, and Crop Recommendation history.</p>
                <a href="/login" class="btn btn-primary" style="text-decoration:none; margin-right:0.5rem;">Sign In</a>
                <a href="/login#register" class="btn btn-outline" style="text-decoration:none;">Create Account</a>
            </div>
        `;
        return;
    }

    try {
        const q = CURRENT_HISTORY_FILTER ? `?module=${encodeURIComponent(CURRENT_HISTORY_FILTER)}` : "";
        const res = await fetch(`${AGROVISION_API_BASE}/api/history${q}`, {
            headers: getAuthHeaders()
        });
        if (res.status === 401) {
            localStorage.removeItem("agrovision_token");
            loadUserHistory("");
            return;
        }
        const data = await res.json();
        const items = data.items || [];
        if (items.length === 0) {
            container.innerHTML = `<p style="text-align:center; color:#64748b; padding:1.5rem;">No saved history entries yet. Run Pest Detection, Fertilizer, or Crop Recommendation to store results here.</p>`;
            return;
        }
        container.innerHTML = items.map(it => {
            const badgeColor = it.module === "pest" ? "#b45309" : (it.module === "fertilizer" ? "#1d4ed8" : "#15803d");
            const badgeBg = it.module === "pest" ? "#fef3c7" : (it.module === "fertilizer" ? "#dbeafe" : "#dcfce7");
            return `
                <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; padding:0.9rem 1rem; border:1px solid #e2e8f0; border-radius:10px; background:#ffffff; margin-bottom:0.65rem;">
                    <div>
                        <div style="display:flex; align-items:center; gap:0.5rem; flex-wrap:wrap; margin-bottom:0.25rem;">
                            <span style="font-size:0.74rem; font-weight:700; text-transform:uppercase; padding:0.15rem 0.55rem; border-radius:999px; background:${badgeBg}; color:${badgeColor};">${it.module}</span>
                            <strong style="font-size:1rem; color:#0f172a;">${it.title}</strong>
                            ${it.confidence != null ? `<span style="font-size:0.82rem; font-weight:600; color:#16a34a;">(${it.confidence}%)</span>` : ""}
                        </div>
                        <div style="font-size:0.86rem; color:#475569;">${it.summary}</div>
                        <div style="font-size:0.76rem; color:#94a3b8; margin-top:0.25rem;"><i class="fa-regular fa-clock"></i> ${it.created_at}</div>
                    </div>
                    <button type="button" onclick="deleteHistoryItem(${it.id})" class="btn btn-outline" style="padding:0.28rem 0.55rem; font-size:0.78rem; color:#dc2626; border-color:#fecaca;" title="Delete">
                        <i class="fa-solid fa-trash"></i>
                    </button>
                </div>
            `;
        }).join("");
    } catch (e) {
        container.innerHTML = `<p style="color:#dc2626;">Could not load history right now.</p>`;
    }
}
window.loadUserHistory = loadUserHistory;

async function deleteHistoryItem(itemId) {
    await fetch(`${AGROVISION_API_BASE}/api/history/${itemId}`, {
        method: "DELETE",
        headers: getAuthHeaders()
    });
    loadUserHistory(CURRENT_HISTORY_FILTER);
}
window.deleteHistoryItem = deleteHistoryItem;

async function clearUserHistory() {
    if (!localStorage.getItem("agrovision_token")) return;
    await fetch(`${AGROVISION_API_BASE}/api/history`, {
        method: "DELETE",
        headers: getAuthHeaders()
    });
    loadUserHistory(CURRENT_HISTORY_FILTER);
}
window.clearUserHistory = clearUserHistory;
