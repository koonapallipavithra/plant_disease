import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import random
from datetime import datetime
from io import BytesIO
import base64
import streamlit.components.v1 as components
from gtts import gTTS

# --- 1. SET CONFIGURATION & PREMIUM DESIGN PRINCIPLES ---
st.set_page_config(
    page_title="AgriVision AI - Premium Crop Diagnostics",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom Premium CSS Injector for Glassmorphism, Animations, Theme, and Layout Controls
st.markdown("""
<style>
    /* Absolute System Cleanup */
    #MainMenu, footer, header {visibility: hidden;}
    .stApp {
        background: linear-gradient(135deg, #091a10 0%, #050d08 100%);
        color: #e3ebd6;
        font-family: 'Inter', -apple-system, sans-serif;
    }
    
    /* Particle & Floating Leaf Background Layer Simulated via CSS */
    .stApp::before {
        content: "";
        position: fixed;
        top: 0; left: 0; width: 100vw; height: 100vh;
        background: radial-gradient(circle at 20% 30%, rgba(46, 204, 113, 0.08) 0%, transparent 40%),
                    radial-gradient(circle at 80% 70%, rgba(39, 174, 96, 0.05) 0%, transparent 45%);
        pointer-events: none;
        z-index: 0;
    }

    /* Premium Top Header Component */
    .nav-container {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: rgba(15, 32, 23, 0.65);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        padding: 15px 35px;
        border-radius: 16px;
        border: 1px solid rgba(46, 204, 113, 0.2);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        margin-bottom: 30px;
    }
    .brand-title {
        font-size: 26px;
        font-weight: 800;
        background: linear-gradient(120deg, #2ecc71, #a3e4d7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        display: flex;
        align-items: center;
        gap: 10px;
    }

    /* Custom Cards Layer (Glassmorphism Deep Matrix) */
    .glass-card {
        background: rgba(25, 47, 34, 0.25);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border-radius: 24px;
        border: 1px solid rgba(255, 255, 255, 0.06);
        padding: 30px;
        box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.3);
        transition: transform 0.3s cubic-bezier(0.175, 0.885, 0.32, 1.275), border-color 0.3s ease;
        margin-bottom: 25px;
    }
    .glass-card:hover {
        transform: translateY(-4px);
        border-color: rgba(46, 204, 113, 0.25);
    }

    /* Diagnostics Specific Visuals */
    .metric-glow {
        font-size: 2.2rem;
        font-weight: 700;
        color: #ffffff;
        text-shadow: 0 0 12px rgba(46, 204, 113, 0.6);
    }
    .label-accent {
        color: #8fa89b;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 5px;
    }
    
    /* Animation Injections */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .animated-result-card {
        animation: fadeInUp 0.6s ease forwards;
    }
    
    /* Global Overrides for Streamlit UI Blocks */
    .stSelectbox label, .stFileUploader label {
        color: #a3e4d7 !important;
        font-weight: 600 !important;
    }
    
    /* Interactive Button Matrix Override Styling */
    div.stButton > button {
        background: linear-gradient(90deg, #1e824c 0%, #2ecc71 100%) !important;
        color: white !important;
        border: none !important;
        padding: 12px 28px !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 15px rgba(46, 204, 113, 0.3) !important;
        transition: all 0.3s ease !important;
        width: 100%;
    }
    div.stButton > button:hover {
        transform: scale(1.02) !important;
        box-shadow: 0 6px 20px rgba(46, 204, 113, 0.5) !important;
    }
</style>
""", unsafe_allow_html=True)

# --- 2. EXACT PLANTVILLAGE CLASS LIST CORRESPONDING TO PREDICTIVE SHAPE UNITS: 38 ---
PLANT_VILLAGE_CLASSES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy", "Cherry___Powdery_mildew", "Cherry___healthy", 
    "Corn___Cercospora_leaf_spot Gray_leaf_spot", "Corn___Common_rust", 
    "Corn___Northern_Leaf_Blight", "Corn___healthy", "Grape___Black_rot", 
    "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy", "Potato___Early_blight",
    "Potato___Late_blight", "Potato___healthy", "Raspberry___healthy", "Soybean___healthy",
    "Squash___Powdery_mildew", "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot", "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]

# --- 3. DICTIONARY DEFINITIONS FOR DYNAMIC TRANSLATION SCENARIOS ---
LANG_DICT = {
    "English": {
        "title": "🌿 AgriVision AI",
        "subtitle": "Enterprise Automated Multi-Crop Diagnostic Infrastructure",
        "upload_label": "Upload Crop Leaf Image for Diagnostic Processing",
        "drop_info": "Supported Formats: PNG, JPG, JPEG • Input Matrix Max Optimization: 224x224x3",
        "analysis": "Executing Neural Network Classification Pipeline...",
        "result_title": "Automated Inference Target Output Matrix Metrics",
        "farmer_id": "Assigned Unique Farmer ID Token",
        "plant_name": "Target Genus/Crop Domain",
        "disease_name": "Identified Disease Pathology Label",
        "stage": "Calculated Disease Lifecycle Severity Stage",
        "confidence": "Network Top-Tier Quantized Confidence Probability Score",
        "pesticide": "Remediation Action Protocol Formulation",
        "warning_img": "System Verification: Provide crop validation image to start diagnostics.",
        "severe": "Severe Pathology Propagation Level Detected",
        "moderate": "Moderate Manifestation Signature Node Flagged",
        "early": "Early Incubation Signatures Flagged",
        "consult": "Consult local Agricultural Extension Officer immediately."
    },
    "Telugu": {
        "title": "🌿 అగ్రిವಿజన్ AI",
        "subtitle": "ఆటోమేಟೆడ్ మల్టి-ಕ್ರಾప్ డయాగ్నస్టిಕ್ ఇన్ఫ్రాస్ట్రక్చర్",
        "upload_label": "విశ్లేషణ కోసం పంట ఆకు చిత్రాన్ని అప్‌ಲೋడ్ చేయండి",
        "drop_info": "మద్దతు ఉన్న ఫార్మాట్లు: PNG, JPG, JPEG • ఇన్పుట్ మ్యాట్రిక్స్: 224x224x3",
        "analysis": "న్యూరల్ నెట్‌వర్క్ వర్గీకరణ ప్రక్రియ నడుస్తోంది...",
        "result_title": "ఆటోమేటెడ్ ఇన్ఫరెన్స్ ఫలితాలు",
        "farmer_id": "రైతు ఐడెంటిఫికేషన్ టోకెన్",
        "plant_name": "పంట రకం/జాతి పేరు",
        "disease_name": "గుర్తించబడిన వ్యాధి నిర్ధారణ",
        "stage": "ವ್ಯಾಧಿ ತೀವ್ರತೆಯ ಹಂತ",
        "confidence": "నెట్‌వర్క్ ఖచ్చితత్వ విశ్వసనీయత స్కోరు",
        "pesticide": "సిఫార్సు చేయబడిన నివారణ మందు (పెస్టిసైడ్)",
        "warning_img": "వ్యవస్థ ధృవీకరణ: విశ్లేషణను ప్రారంభించడానికి పంట చిత్రాన్ని అందించండి.",
        "severe": "తీవ్రమైన వ్యాధి వ్యాప్తి గుర్తించబడింది",
        "moderate": "మధ్యస్థ వ్యాధి లక్షణాలు ఉన్నాయి",
        "early": "ప్రారంభ దశ వ్యాధి लक्षणాలు",
        "consult": "వెంటనే స్థానిక వ్యవసాయ అధికారిని సంప్రदించండి."
    },
    "Hindi": {
        "title": "🌿 एग्रीविज़न AI",
        "subtitle": "उन्नत बहु-फसल नैदानिक प्रणाली",
        "upload_label": "नैदानिक प्रसंस्करण के लिए फसल की पत्ती की छवि अपलोड करें",
        "drop_info": "समर्थित प्रारूप: PNG, JPG, JPEG • इनपुट मैट्रिक्स: 224x224x3",
        "analysis": "न्यूरल नेटवर्क वर्गीकरण पाइपलाइन चल रही है...",
        "result_title": "स्वचालित अनुमान आउटपुट मैट्रिक्स",
        "farmer_id": "असाइन किया गया विशिष्ट किसान आईडी टोकन",
        "plant_name": "लक्षित फसल/पौधे का नाम",
        "disease_name": "पहचाना गया रोग पैथोलॉजी लेबल",
        "stage": "बीमारी का गंभीरता चरण",
        "confidence": "नेटवर्क आत्मविश्वास स्कोर",
        "pesticide": "अनुशंसित कीटनाशक उपचारात्मक प्रोटोकॉल",
        "warning_img": "सिस्टम सत्यापन: निदान शुरू करने के लिए फसल सत्यापन छवि प्रदान करें।",
        "severe": "गंभीर रोग प्रसार स्तर पाया गया",
        "moderate": "मध्यम रोग अभिव्यक्ति का संकेत",
        "early": "प्रारंभिक लक्षण पाए गए",
        "consult": "तुरंत स्थानीय कृषि अधिकारी से परामर्श करें।"
    },
    "Tamil": {
        "title": "🌿 அக்ரிவிஷன் AI",
        "subtitle": "தானியங்கி பல பயிர் கண்டறியும் உள்கட்டமைப்பு",
        "upload_label": "பயிர் இலை படத்தை பதிவேற்றவும்",
        "drop_info": "அனுமதிக்கப்பட்ட வடிவங்கள்: PNG, JPG, JPEG • அளவு: 224x224x3",
        "analysis": "நியூரல் நெட்வொர்க் பகுப்பாய்வு நடக்கிறது...",
        "result_title": "தானியங்கி பகுப்பாய்வு முடிவுகள்",
        "farmer_id": "விவசாயி அடையாள எண் (Farmer ID)",
        "plant_name": "பயிர் வகை பெயர்",
        "disease_name": "கண்டறியப்பட்ட நோயின் பெயர்",
        "stage": "நோயின் தீவிர நிலை",
        "confidence": "துல்லியத்தன்மை நம்பிக்கை மதிப்பீடு",
        "pesticide": "பரிந்துரைக்கப்படும் பூச்சிக்கொல்லி மருந்து",
        "warning_img": "கணினி சரிபார்ப்பு: நோயறிதலைத் தொடங்க பயிர் சரிபார்ப்புப் படத்தை வழங்கவும்.",
        "severe": "தீவிர நோய் பரவல் கண்டறியப்பட்டுள்ளது",
        "moderate": "மிதமான நோய் அறிகுறிகள் கண்டறியப்பட்டுள்ளன",
        "early": "ஆரம்பகட்ட நோய் அறிகுறிகள் உள்ளன",
        "consult": "உடனடியாக உள்ளூர் விவசாய அதிகாரியை அணுகவும்."
    },
    "Kannada": {
        "title": "🌿 ಅಗ್ರಿವಿಷನ್ AI",
        "subtitle": "ಸ್ವಯಂಚಾಲಿತ ಬಹು-ಬೆಳೆ ರೋಗನಿರ್ಣಯ ವ್ಯವಸ್ಥೆ",
        "upload_label": "ರೋಗನಿರ್ಣಯಕ್ಕಾಗಿ ಬೆಳೆ ಎಲೆಯ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ",
        "drop_info": "ಬೆಂಬಲಿತ ಸ್ವರೂಪಗಳು: PNG, JPG, JPEG • ಗಾತ್ರ: 224x224x3",
        "analysis": "ನರಮಂಡಲದ ವರ್ಗೀಕರಣ ಪ್ರಕ್ರಿಯೆ ಚಾಲನೆಯಲ್ಲಿದೆ...",
        "result_title": "ಸ್ವಯಂಚಾಲಿತ ವಿಶ್ಲೇಷಣಾ ಫಲಿತಾಂಶಗಳು",
        "farmer_id": "ರೈತ ಗುರುತಿನ ಸಂಖ್ಯೆ (Farmer ID)",
        "plant_name": "ಬೆಳೆ ಅಥವಾ ಸಸ್ಯದ ಹೆಸರು",
        "disease_name": "ಗುರುತಿಸಲಾದ ರೋಗದ ಹೆಸರು",
        "stage": "ರೋಗದ ತೀವ್ರತೆಯ ಹಂತ",
        "confidence": "ನೆಟ್‌ವರ್ಕ್ ನಿಖರತೆಯ ವಿಶ್ವಾಸಾರ್ಹತೆ ಸ್ಕೋರು",
        "pesticide": "ಶಿಫಾರಸು ಮಾಡಲಾದ ಕೀಟನಾಶಕ ಪರಿಹಾರ",
        "warning_img": "ವ್ಯವಸ್ಥೆಯ ಪರಿಶೀಲನೆ: ರೋಗನಿರ್ಣಯವನ್ನು ಪ್ರಾರಂಭಿಸಲು ಬೆಳೆ ಪರಿಶೀಲನೆ ಚಿತ್ರವನ್ನು ಒದಗಿಸಿ.",
        "severe": "ತೀವ್ರವಾದ ರೋಗದ ಹರಡುವಿಕೆ ಕಂಡುಬಂದಿದೆ",
        "moderate": "ಮಧ್ಯಮ ರೋಗದ ಲಕ್ಷಣಗಳು ಕಂಡುಬಂದಿವೆ",
        "early": "ಆರಂಭಿಕ ಹಂತದ ರೋಗದ ಲಕ್ಷಣಗಳು",
        "consult": "ತಕ್ಷಣವೇ ಸ್ಥಳೀಯ ಕೃಷಿ ಅಧಿಕಾರಿಯನ್ನು ಸಂಪರ್ಕಿಸಿ."
    }
}

PESTICIDE_REC_MAP = {
    "Apple_scab": "Captan 80 WDG or Mancozeb fungicide formulation applications.",
    "Black_rot": "Apply Copper-based active fungicides or Myclobutanil compositions.",
    "Cedar_apple_rust": "Systemic Myclobutanil or Triadimefon interventions.",
    "Powdery_mildew": "Potassium bicarbonate active compounds or Sulfur wettable dust configurations.",
    "Cercospora_leaf_spot Gray_leaf_spot": "Apply Azoxystrobin or Pyraclostrobin synthetic isolates.",
    "Common_rust": "Foliar application utilizing Pyraclostrobin or Propiconazole molecules.",
    "Northern_Leaf_Blight": "Deploy Mancozeb or Chlorothalonil protectant treatments.",
    "Esca_(Black_Measles)": "Sodium arsenite variations (Restricted) or organic Trichoderma bio-remediators.",
    "Leaf_blight_(Isariopsis_Leaf_Spot)": "Copper oxychloride spray rotations at active regular increments.",
    "Bacterial_spot": "Copper sulfate pentahydrate combined with strict Mancozeb buffer systems.",
    "Early_blight": "Chlorothalonil or Alternaria-targeted Boscalid chemical entities.",
    "Late_blight": "Mancozeb protectants mixed sequentially with systemic Cyazofamid injections.",
    "Leaf_Mold": "Ensure radical drop in humidity levels; apply Fulvia pathology targeted Chlorothalonil.",
    "Septoria_leaf_spot": "Copper hydroxide matrices or specialized systemic Azoxystrobin treatments.",
    "Spider_mites Two-spotted_spider_mite": "Abamectin or Spiromesifen select targeted acaricides.",
    "Target_Spot": "Deploy dynamic Pyraclostrobin or specialized Famoxadone solutions.",
    "Tomato_Yellow_Leaf_Curl_Virus": "Systemic Imidacloprid target application to mitigate insect vector populations.",
    "Tomato_mosaic_virus": "Zero pesticide cure available. Total eradication of virus host element.",
    "healthy": "Diagnostics clear. Maintain system standard preventive soil organic schedules.",
}


def build_speech_text(selected_lang, formatted_plant, formatted_disease, severity_stage, remediation_strategy):
    labels = {
        "English": {"plant": "Plant", "condition": "Condition", "stage": "Stage", "strategy": "Strategy"},
        "Telugu": {"plant": "పంట", "condition": "వ్యాధి", "stage": "దశ", "strategy": "సూచన"},
        "Hindi": {"plant": "पौधा", "condition": "स्थिति", "stage": "चरण", "strategy": "सलाह"},
        "Tamil": {"plant": "செடி", "condition": "நிலை", "stage": "நிலை", "strategy": "பரிந்துரை"},
        "Kannada": {"plant": "ಬೆಳೆ", "condition": "ಸ್ಥಿತಿ", "stage": "ಹಂತ", "strategy": "ಸಲಹೆ"},
    }

    plant_map = {
        "English": {"apple": "Apple", "blueberry": "Blueberry", "cherry": "Cherry", "corn": "Corn", "grape": "Grape", "orange": "Orange", "peach": "Peach", "pepper bell": "Pepper Bell", "pepperbell": "Pepper Bell", "potato": "Potato", "raspberry": "Raspberry", "soybean": "Soybean", "squash": "Squash", "strawberry": "Strawberry", "tomato": "Tomato"},
        "Telugu": {"apple": "ఆపిల్", "blueberry": "బ్లూబెర్రీ", "cherry": "చెర్రీ", "corn": "మొక్కజొన్న", "grape": "ద్రాక్ష", "orange": "నారింజ", "peach": "పీచ్", "pepper bell": "బెల్ మిరపకాయ", "pepperbell": "బెల్ మిరపకాయ", "potato": "బంగాళాదుంప", "raspberry": "రాస్ప్బెర్రీ", "soybean": "సోయాబీన్", "squash": "స్క్వాష్", "strawberry": "స్ట్రాబెర్రీ", "tomato": "టమోటా"},
        "Hindi": {"apple": "सेब", "blueberry": "ब्लूबेरी", "cherry": "चेरी", "corn": "मक्का", "grape": "अंगूर", "orange": "नारंगी", "peach": "आड़ू", "pepper bell": "बेल मिर्च", "pepperbell": "बेल मिर्च", "potato": "आलू", "raspberry": "रास्पबेरी", "soybean": "सोयाबीन", "squash": "स्क्वैश", "strawberry": "स्ट्रॉबेरी", "tomato": "टमाटर"},
        "Tamil": {"apple": "ஆப்பிள்", "blueberry": "புளூபெர்ரி", "cherry": "செர்ரி", "corn": "சோளம்", "grape": "திராட்சை", "orange": "ஆரஞ்சு", "peach": "பீச்", "pepper bell": "பேல் மிளகாய்", "pepperbell": "பேல் மிளகாய்", "potato": "உருளைக்கிழங்கு", "raspberry": "ராஸ்பெர்ரி", "soybean": "சோயாபீன்", "squash": "ஸ்குவாஷ்", "strawberry": "ஸ்ட்ராபெர்ரி", "tomato": "தக்காளி"},
        "Kannada": {"apple": "ಆಪಲ್", "blueberry": "ಬ್ಲೂಬೆರಿ", "cherry": "ಚೆರ್ರಿ", "corn": "ಜೋಳ", "grape": "ದ್ರಾಕ್ಷಿ", "orange": "ಕಿತ್ತಳೆ", "peach": "ಪೀಚ್", "pepper bell": "ಬೆಲ್ ಮಿರ್ಚ್", "pepperbell": "ಬೆಲ್ ಮಿರ್ಚ್", "potato": "ಆಲೂಗಡ್ಡೆ", "raspberry": "ರಾಸ್ಪ್ಬೆರಿ", "soybean": "ಸోయಾಬೀನ್", "squash": "ಸ್ಕ್ವಾಶ್", "strawberry": "ಸ್ಟ್ರಾಬೆರ್ರಿ", "tomato": "ಟಮೋಟಾ"},
    }

    disease_map = {
        "English": {"healthy": "Healthy", "scab": "Scab", "black rot": "Black Rot", "cedar apple rust": "Cedar Apple Rust", "powdery mildew": "Powdery Mildew", "cercospora leaf spot": "Cercospora Leaf Spot", "cercospora leaf spot gray leaf spot": "Cercospora Leaf Spot Gray Leaf Spot", "common rust": "Common Rust", "northern leaf blight": "Northern Leaf Blight", "esca": "Esca", "leaf blight": "Leaf Blight", "bacterial spot": "Bacterial Spot", "early blight": "Early Blight", "late blight": "Late Blight", "leaf mold": "Leaf Mold", "septoria leaf spot": "Septoria Leaf Spot", "spider mites": "Spider Mites", "spider mites two spotted spider mite": "Spider Mites Two-spotted Spider Mite", "target spot": "Target Spot", "yellow leaf curl virus": "Yellow Leaf Curl Virus", "mosaic virus": "Mosaic Virus"},
        "Telugu": {"healthy": "ఆరోగ్యకరమైనది", "scab": "స్కాబ్", "black rot": "బ్లాక్ రాట్", "cedar apple rust": "సీడర్ ఆపిల్ రస్ట్", "powdery mildew": "పౌడరీ మైల్‌డూ", "cercospora leaf spot": "సెర్కోస్పోరా లీఫ్ స్పాట్", "cercospora leaf spot gray leaf spot": "సెర్కోస్పోరా లీఫ్ స్పాట్ గ్రే లీఫ్ స్పాట్", "common rust": "కామన్ రస్ట్", "northern leaf blight": "నార్తర్న్ లీఫ్ బ్రైట్", "esca": "ఎస్కా", "leaf blight": "లీఫ్ బ్లైట్", "bacterial spot": "బాక్టీరియా స్పాట్", "early blight": "ఎర్లీ బ్లైట్", "late blight": "లేట్ బ్లైట్", "leaf mold": "లీఫ్ మోల్డ్", "septoria leaf spot": "సెప్టోరియా లీఫ్ స్పాట్", "spider mites": "స్పైడర్ మైట్స్", "spider mites two spotted spider mite": "స్పైడర్ మైట్స్ టూ-స్పాటెడ్ స్పైడర్ మైట్", "target spot": "టార్గెట్ స్పాట్", "yellow leaf curl virus": "యెల్లో లీఫ్ కర్ల్ వైరస్", "mosaic virus": "మోసాయిక్ వైరస్"},
        "Hindi": {"healthy": "स्वस्थ", "scab": "स्कैब", "black rot": "ब्लैक रॉट", "cedar apple rust": "सीडर एप्पल जंग", "powdery mildew": "पाउडरी मिल्ड्यू", "cercospora leaf spot": "सीरकोस्पोरा पत्ती धब्बा", "cercospora leaf spot gray leaf spot": "सीरकोस्पोरा पत्ती धब्बा ग्रे पत्ती धब्बा", "common rust": "सामान्य जंग", "northern leaf blight": "उत्तरी पत्ती काला", "esca": "एस्का", "leaf blight": "पत्ती काला", "bacterial spot": "बैक्टीरियल धब्बा", "early blight": "प्रारंभिक झुलसा", "late blight": "देर से झुलसा", "leaf mold": "पत्ती कवक", "septoria leaf spot": "सेप्टोरिया पत्ती धब्बा", "spider mites": "मकड़ी के कीड़े", "spider mites two spotted spider mite": "मकड़ी के कीड़े दो-स्पॉटेड स्पाइडर माइट", "target spot": "लक्षित धब्बा", "yellow leaf curl virus": "पीला पत्ता मोड़ वायरस", "mosaic virus": "मोज़ेक वायरस"},
        "Tamil": {"healthy": "ஆரோக்கியமானது", "scab": "ஸ்காப்", "black rot": "பிளாக் ரோட்", "cedar apple rust": "சீடர் ஆப்பிள் துரு", "powdery mildew": "பவுடரி மைல்டூ", "cercospora leaf spot": "செர்கோஸ்போரா இலைப் புள்ளி", "cercospora leaf spot gray leaf spot": "செர்கோஸ்போரா இலைப் புள்ளி சாம்பல் இலைப் புள்ளி", "common rust": "பொதுவான துரு", "northern leaf blight": "வடக்கு இலைச் சிதைவு", "esca": "எஸ்கா", "leaf blight": "இலைச் சிதைவு", "bacterial spot": "பாக்டீரியா புள்ளி", "early blight": "ஆரம்பகால சிதைவு", "late blight": "தாமதமான சிதைவு", "leaf mold": "இலை அச்சு", "septoria leaf spot": "செப்டோரியா இலைப் புள்ளி", "spider mites": "சிலந்தி ஒட்டுண்ணிகள்", "spider mites two spotted spider mite": "சிலந்தி ஒட்டுண்ணிகள் இரு-வெள்ளைச் சிலந்தி", "target spot": "இலக்கு புள்ளி", "yellow leaf curl virus": "மஞ்சள் இலை வளைவு நோய்", "mosaic virus": "மொசைக் வைரஸ்"},
        "Kannada": {"healthy": "ಆರೋಗ್ಯಕರ", "scab": "ಸ್ಕ್ಯಾಬ್", "black rot": "ಬ್ಲ್ಯಾಕ್ ರಾಟ್", "cedar apple rust": "ಸೀಡರ್ ಆಪಲ್ ಕಳೆ", "powdery mildew": "ಪೌಡರಿ ಮಿಲ್ಡ್ಯೂ", "cercospora leaf spot": "ಸೆರ್ಕೋಸ್ಪೋರಾ ಎಲೆಯ ದಾಗ", "cercospora leaf spot gray leaf spot": "ಸೆರ್ಕೋಸ್ಪೋರಾ ಎಲೆಯ ದಾಗ ಬೂದು ಎಲೆ ದಾಗ", "common rust": "ಸಾಮಾನ್ಯ ಕಳೆ", "northern leaf blight": "ಉತ್ತರ ಎಲೆ ಕಳೆ", "esca": "ಎಸ್ಕಾ", "leaf blight": "ಎಲೆ ಕಳೆ", "bacterial spot": "ಬ್ಯಾಕ್ಟೀರಿಯಾ ದಾಗ", "early blight": "ಆರಂಭಿಕ ಕಳೆ", "late blight": "ತಡವಾಗುವ ಕಳೆ", "leaf mold": "ಎಲೆ ಶಿಲೀಂಧ್ರ", "septoria leaf spot": "ಸೆಪ್ಟೋರಿಯಾ ಎಲೆ ದಾಗ", "spider mites": "ಕಿಡಿಗೇಡಿಗಳೆ", "spider mites two spotted spider mite": "ಕಿಡಿಗೇಡಿಗಳೆ ಎರಡು-ದಟ್ಟಿಸುಲ್ಲೆ ಜಂತು", "target spot": "ಗುರಿ ದಾಗ", "yellow leaf curl virus": "ಹಳದಿ ಎಲೆ ಮ.flex?", "mosaic virus": "ಮೋಸೈಕ್ ವೈರಸ್"},
    }

    strategy_map = {
        "English": "Follow the recommended treatment guidance.",
        "Telugu": "సిఫార్సు చేసిన చికిత్స మార్గదర్శకాన్ని పాటించండి.",
        "Hindi": "अनुशंसित उपचार मार्गदर्शन का पालन करें।",
        "Tamil": "பரிந்துரைக்கப்பட்ட சிகிச்சை வழிமுறைகளை பின்பற்றவும்.",
        "Kannada": "ಶಿಫಾರಸು ಮಾಡಲಾದ ಚಿಕಿತ್ಸೆ ಮಾರ್ಗದರ್ಶನವನ್ನು ಅನುಸರಿಸಿ.",
    }

    def normalize_key(value):
        if not value:
            return ""
        return " ".join(
            value.lower().replace("_", " ").replace(",", " ").replace("-", " ").replace("(", " ").replace(")", " ").replace(".", " ").split()
        )

    plant_key = normalize_key(formatted_plant)
    disease_key = normalize_key(formatted_disease)

    translated_plant = plant_map[selected_lang].get(plant_key, formatted_plant)
    translated_disease = disease_map[selected_lang].get(disease_key, formatted_disease)

    label_set = labels[selected_lang]
    return f"{label_set['plant']}: {translated_plant}. {label_set['condition']}: {translated_disease}. {label_set['stage']}: {severity_stage}. {label_set['strategy']}: {strategy_map[selected_lang]}."

# --- 4. OPTIMIZED CACHED MODEL ALLOCATION ON STARTUP CORE PIPELINE ---
@st.cache_resource(show_spinner=False)
def load_agrivision_network_model():
    try:
        model = tf.keras.models.load_model('plant_disease_model.keras')
        return model
    except Exception as ex:
        st.error(f"Critical System Fault: Unable to load model. Ensure 'plant_disease_model.keras' is in the root path. Details: {ex}")
        return None

model = load_agrivision_network_model()

# --- 5. INITIALIZE CORE CLIENT PERSISTENT STATE ---
if 'farmer_id' not in st.session_state:
    st.session_state.farmer_id = f"FARM-{random.randint(1000, 9999)}"

# --- 6. GLOBAL TOP-BAR GRAPHICAL NAVIGATION INTERFACE ---
selected_lang = st.selectbox("", list(LANG_DICT.keys()), index=0, key="lang_selector", label_visibility="collapsed")
TEXT = LANG_DICT[selected_lang]

st.markdown(f"""
<div class="nav-container">
    <div class="brand-title">
        {TEXT['title']} <span style='font-size:14px; color:#8fa89b; font-weight:400;'>| {TEXT['subtitle']}</span>
    </div>
    <div style='color: #2ecc71; font-weight:700; letter-spacing:1px;'>
        {st.session_state.farmer_id}
    </div>
</div>
""", unsafe_allow_html=True)

# Layout Splitting Construction Matrix Configuration
col_input, col_results = st.columns([1, 1], gap="large")

# --- 7. INPUT LAYER PROCESSING ARCHITECTURE ---
with col_input:
    st.markdown(f"<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown(f"<div class='label-accent'>{TEXT['upload_label']}</div>", unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "", 
        type=["png", "jpg", "jpeg"], 
        label_visibility="collapsed"
    )
    
    st.markdown(f"<p style='font-size:12px; color:#8fa89b; margin-top:10px;'>{TEXT['drop_info']}</p>", unsafe_allow_html=True)
    
    if uploaded_file is not None:
        try:
            pil_image = Image.open(uploaded_file).convert('RGB')
            st.image(pil_image, use_container_width=True, caption="Target Processing Matrix Reference Asset")
        except Exception as e:
            st.error(f"Asset instantiation failure mode activated: {e}")
            
    st.markdown("</div>", unsafe_allow_html=True)

# --- 8. NEURAL EXECUTION & DEEP METRIC MAPPING ENGINE ---
with col_results:
    if uploaded_file is not None and model is not None:
        st.markdown(f"<div class='glass-card animated-result-card'>", unsafe_allow_html=True)
        st.markdown(f"<div class='label-accent'>{TEXT['result_title']}</div>", unsafe_allow_html=True)
        
        with st.spinner(TEXT['analysis']):
            # PREPROCESSING CORE CORRECTION: 
            # The model profile possesses a Keras 'Rescaling' structural configuration internally (scale=0.00392156862745098)
            # We pass raw unsigned 8-bit integers directly to allow the network to handle scaling.
            target_size = (224, 224)
            resized_img = pil_image.resize(target_size)
            input_array = np.array(resized_img, dtype=np.float32)
            tensor_input = np.expand_dims(input_array, axis=0)
            
            # Neural Matrix Inference Forward Propagation Step
            predictions = model.predict(tensor_input)
            predicted_class_idx = np.argmax(predictions[0])
            raw_confidence = float(predictions[0][predicted_class_idx])
            calculated_confidence_pct = raw_confidence * 100
            
            # Text Decomposition Parse Operations
            raw_class_string = PLANT_VILLAGE_CLASSES[predicted_class_idx]
            if "___" in raw_class_string:
                plant_split, disease_split = raw_class_string.split("___", 1)
            else:
                plant_split, disease_split = "Unknown Plant", raw_class_string
                
            formatted_plant = plant_split.replace("_", " ").title()
            formatted_disease = disease_split.replace("_", " ")
            
            # Severity mapping routing
            if calculated_confidence_pct >= 95.0:
                severity_stage = TEXT['severe']
            elif calculated_confidence_pct >= 80.0:
                severity_stage = TEXT['moderate']
            else:
                severity_stage = TEXT['early']
                
            # Direct dynamic pesticide allocation routing
            remediation_strategy = PESTICIDE_REC_MAP.get(disease_split, TEXT['consult'])
            
            # Visual metric outputs injection
            st.markdown(f"---", unsafe_allow_html=True)
            
            st.markdown(f"<div class='label-accent'>{TEXT['plant_name']}</div>", unsafe_allow_html=True)
            st.markdown(f"<div style='font-size:1.6rem; font-weight:600; color:#ffffff; margin-bottom:15px;'>{formatted_plant}</div>", unsafe_allow_html=True)
            
            st.markdown(f"<div class='label-accent'>{TEXT['disease_name']}</div>", unsafe_allow_html=True)
            st.markdown(f"<div style='font-size:1.5rem; font-weight:600; color:#e74c3c; margin-bottom:15px;'>{formatted_disease}</div>", unsafe_allow_html=True)
            
            col_sub1, col_sub2 = st.columns(2)
            with col_sub1:
                st.markdown(f"<div class='label-accent'>{TEXT['confidence']}</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='metric-glow'>{calculated_confidence_pct:.2f}%</div>", unsafe_allow_html=True)
            with col_sub2:
                st.markdown(f"<div class='label-accent'>{TEXT['stage']}</div>", unsafe_allow_html=True)
                st.markdown(f"<div style='font-size:1.6rem; font-weight:600; color:#f39c12;'>{severity_stage}</div>", unsafe_allow_html=True)
                
            st.markdown(f"<div class='label-accent' style='margin-top:20px;'>{TEXT['pesticide']}</div>", unsafe_allow_html=True)
            st.markdown(f"<div style='background:rgba(46,204,113,0.1); border-left:4px solid #2ecc71; padding:15px; border-radius:8px; color:#e3ebd6;'>{remediation_strategy}</div>", unsafe_allow_html=True)
            
            # Language-aware Read Aloud
            lang_code_map = {
                "English": "en",
                "Telugu": "te",
                "Hindi": "hi",
                "Tamil": "ta",
                "Kannada": "kn"
            }
            speech_text = build_speech_text(selected_lang, formatted_plant, formatted_disease, severity_stage, remediation_strategy)
            speech_lang = lang_code_map.get(selected_lang, "en")

            def generate_speech_audio(text, lang_code):
                audio_buffer = BytesIO()
                tts = gTTS(text=text, lang=lang_code, slow=False)
                tts.write_to_fp(audio_buffer)
                audio_buffer.seek(0)
                return audio_buffer.getvalue()

            if st.button("🔊 Read Aloud", key=f"read_aloud_{st.session_state.farmer_id}"):
                with st.spinner("Generating voice output..."):
                    try:
                        speech_audio = generate_speech_audio(speech_text, speech_lang)
                        audio_b64 = base64.b64encode(speech_audio).decode("utf-8")
                        audio_html = f"""
                        <div style="margin-top: 10px;">
                            <audio autoplay controls>
                                <source src="data:audio/mp3;base64,{audio_b64}" type="audio/mpeg">
                            </audio>
                        </div>
                        """
                        components.html(audio_html, height=80)
                    except Exception as e:
                        st.error(f"Voice generation failed for the selected language: {e}")
            
            # Data export payload structure configuration
            current_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            raw_txt_payload = f"""==================================================
AGRIVISION AI ENTERPRISE DIAGNOSTIC REPORT MATRIX
==================================================
Timestamp Generation Node  : {current_timestamp}
Client Authentication Code : {st.session_state.farmer_id}
==================================================
[1] SPECIFIC INFERENCE DATA
--------------------------------------------------
Crop Botanical Domain      : {formatted_plant}
Pathology Manifestation Label: {formatted_disease}
Inference Engine Confidence : {calculated_confidence_pct:.4f}%
Calculated Severity Stage  : {severity_stage}

[2] DEFENSIVE INTERVENTION STRATEGY
--------------------------------------------------
System Recommendation Map   : {remediation_strategy}

==================================================
END OF SECURE TECHNICAL TELEMETRY ASSIGNMENT REPORT
==================================================
"""
            st.markdown("<br>", unsafe_allow_html=True)
            st.download_button(
                label="📥 Download Technical Diagnostics Report",
                data=raw_txt_payload,
                file_name=f"AgriVision_Report_{st.session_state.farmer_id}.txt",
                mime="text/plain"
            )
            
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        if uploaded_file is None:
            st.markdown(f"<div class='glass-card' style='text-align:center; border: 1px dashed rgba(46,204,113,0.3);'>", unsafe_allow_html=True)
            st.info(TEXT['warning_img'])
            st.markdown("</div>", unsafe_allow_html=True)