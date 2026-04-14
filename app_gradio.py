import gradio as gr
import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import json
import os

# --- Setup & Load Resources ---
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

def predict_bird(input_img, language):
    if input_img is None:
        return "Please upload an image.", None, None

    # Preprocessing
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    img = Image.fromarray(input_img).convert('RGB')
    img_tensor = preprocess(img).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = F.softmax(output, dim=1)[0]
        confidence, predicted = torch.max(probabilities, 0)
        
    conf_score = confidence.item()
    
    # --- Threshold Check ---
    if conf_score < 0.45:
        msg = "## ⚠️ Identification Failed\nSorry, I cannot identify this bird with certainty." if language == "English" else "## ⚠️ തിരിച്ചറിയാൻ കഴിഞ്ഞില്ല\nക്ഷമിക്കണം, ഈ പക്ഷിയെ എനിക്ക് തിരിച്ചറിയാൻ കഴിയുന്നില്ല."
        return msg, [], None

    species = classes[predicted.item()]
    info = metadata.get(species, {})
    
    # --- Dynamic Sample Loading (Fix for the Gallery) ---
    # This looks into your data/validation folder directly
    species_val_dir = os.path.join("data/validation", species)
    gallery_images = []
    
    if os.path.exists(species_val_dir):
        # Get all image files in that species folder
        files = [f for f in os.listdir(species_val_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        # Sort and take top 4 for a nice grid
        files.sort()
        for f in files[:4]:
            full_path = os.path.join(species_val_dir, f)
            gallery_images.append(full_path)

    # Prepare Display Text
    description = info.get('en' if language == "English" else 'ml', "No description available.")
    res_text = f"## {species.replace('-', ' ')}\n**Confidence:** {conf_score*100:.2f}%\n\n{description}"
    
    audio_path = os.path.join("assets/audio", f"{species}.mp3")
    audio_output = audio_path if os.path.exists(audio_path) else None
    
    return res_text, gallery_images, audio_output
# --- Gradio UI Layout ---
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🦜 BirdSense AI ")
    gr.Markdown("Identify bird species using Computer Vision .")
    
    with gr.Row():
        with gr.Column():
            input_image = gr.Image()
            lang_toggle = gr.Radio(["English", "Malayalam"], value="English", label="Language")
            identify_btn = gr.Button("Identify Bird", variant="primary")
            
        with gr.Column():
            output_info = gr.Markdown(label="Result")
            output_gallery = output_gallery = gr.Gallery(label="Reference Samples", 
                show_label=True, 
                columns=[2], 
                rows=[2],
                 object_fit="contain", 
                height="auto")
            output_audio = gr.Audio(label="Bird Call", type="filepath")

    identify_btn.click(
        fn=predict_bird, 
        inputs=[input_image, lang_toggle], 
        outputs=[output_info, output_gallery, output_audio]
    )

demo.launch()