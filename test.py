import torch
from torchvision import transforms, models
from PIL import Image

def predict_bird(image_path):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    
    # Load class names
    with open('models/classes.txt', 'r') as f:
        classes = [line.strip() for line in f.readlines()]

    # Load Model
    model = models.mobilenet_v3_large()
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, 25)
    model.load_state_dict(torch.load('models/bird_model.pth'))
    model.to(device)
    model.eval()

    # Preprocess Image
    img = Image.open(image_path).convert('RGB')
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    img_tensor = preprocess(img).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        output = model(img_tensor)
        _, predicted = torch.max(output, 1)
        return classes[predicted.item()]

# Example usage:
# print(f"Detected Bird: {predict_bird('test_image.jpg')}")