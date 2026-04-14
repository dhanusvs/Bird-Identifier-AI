import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import json
import os

# --- Page Configuration & Professional Styling ---
st.set_page_config(page_title="BirdSense AI", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
    <style>
    header {visibility: hidden;}
    footer {visibility: hidden;}
    .stApp { top: -60px; }
    .main { background-color: #f5f7f9; }
    .bird-card { border-radius: 15px; padding: 20px; background: white; border: 1px solid #e0e0e0; }
    
    /* IUCN Badge Styling */
    .badge {
        padding: 5px 12px;
        border-radius: 20px;
        color: white;
        font-weight: bold;
        display: inline-block;
        font-size: 14px;
        margin-top: 5px;
    }
    .status-vu { background-color: #d32f2f; } /* Red for Vulnerable */
    .status-nt { background-color: #f57c00; } /* Orange for Near Threatened */
    .status-lc { background-color: #2e7d32; } /* Green for Least Concern */
    </style>
    """, unsafe_allow_html=True)

# --- Load Resources ---
@st.cache_resource
def load_resources():
    with open('models/classes.txt', 'r') as f:
        classes = [line.strip() for line in f.readlines()]
    with open('birds_metadata.json', 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = models.mobilenet_v3_large()
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, 25) 
    model.load_state_dict(torch.load('models/bird_model.pth', map_location=device))
    model.to(device).eval()
    return model, device, classes, metadata

model, device, classes, metadata = load_resources()

# --- Sidebar Controls ---
with st.sidebar:
    st.title("Settings")
    lang = st.radio("Language / ഭാഷ", ("English", "Malayalam"))
    st.divider()
    uploaded_file = st.file_uploader("Upload Bird Image", type=["jpg", "jpeg", "png"])
    THRESHOLD = 0.45 

# --- Main Interface ---
st.title("🦜 BirdSense AI")

if uploaded_file:
    col1, col2 = st.columns([1, 1.2], gap="large")
    image = Image.open(uploaded_file).convert('RGB')
    
    with col1:
        st.markdown('<div class="bird-card">', unsafe_allow_html=True)
        st.image(image, use_container_width=True, caption="Uploaded Image")
        st.markdown('</div>', unsafe_allow_html=True)

    # Prediction Logic
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    img_tensor = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)
        probabilities = F.softmax(output, dim=1)[0]
        confidence, predicted = torch.max(probabilities, 0)
        species = classes[predicted.item()]
        conf_score = confidence.item()

    with col2:
        if species == "Unknown" or conf_score < THRESHOLD:
            st.error("⚠️ Identification Failed" if lang == "English" else "⚠️ തിരിച്ചറിയാൻ കഴിഞ്ഞില്ല")
        else:
            st.success(f"Identification Successful ({conf_score*100:.1f}%)")
            st.header(species.replace('-', ' '))
            
            if species in metadata:
                info = metadata[species]
                st.markdown(f"**Scientific Name:** *{info.get('scientific_name', 'N/A')}*")
                
                # Dynamic IUCN Status Badge
                status = info.get('iucn_status', 'Least Concern (LC)')
                if "Vulnerable" in status:
                    badge_class = "status-vu"
                elif "Near Threatened" in status:
                    badge_class = "status-nt"
                else:
                    badge_class = "status-lc"

                st.markdown(f'<div class="badge {badge_class}">IUCN Status: {status}</div>', unsafe_allow_html=True)
                st.divider()

                # --- NEW: Navigable Sample Gallery ---
                st.subheader("Verification Samples" if lang == "English" else "സമാന ചിത്രങ്ങൾ")
                
                # Fetching 3 sample images from the validation folder
                val_path = f"data/validation/{species}/"
                if os.path.exists(val_path):
                    sample_files = [f for f in os.listdir(val_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:3]
                    
                    # Create a tab-based navigation (cleaner than raw arrows for local Streamlit)
                    tabs = st.tabs(["Sample 1", "Sample 2", "Sample 3"])
                    for i, sample in enumerate(sample_files):
                        with tabs[i]:
                            sample_img = Image.open(os.path.join(val_path, sample))
                            # Fullscreen is natively supported by clicking the 'expand' icon on the image top-right
                            st.image(sample_img, use_container_width=True)
                
                st.write(info.get('en' if lang == "English" else 'ml', ""))
                
                # Audio Section
                audio_path = os.path.join("assets/audio", f"{species}.mp3")
                if os.path.exists(audio_path):
                    st.audio(audio_path)