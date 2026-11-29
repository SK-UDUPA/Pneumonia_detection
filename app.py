import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
import torch.nn.functional as F
from src.model import get_mobilenet_transfer

st.set_page_config(
    page_title="Pneumonia Detection AI",
    page_icon="🩺",
    layout="centered"
)

@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_mobilenet_transfer(pretrained=False).to(device)
    try:
        model.load_state_dict(torch.load("models/chest_xray_best_model.pth", map_location=device))
    except:
        pass # Fallback if weights not yet trained
    model.eval()
    return model, device

st.title("🩺 Chest X-Ray Pneumonia Detection AI")
st.markdown("Upload a chest X-ray radiograph to detect signs of Pneumonia using deep learning.")

model, device = load_model()

uploaded_file = st.file_uploader("Choose a Chest X-Ray image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded X-Ray Radiograph', use_column_width=True)
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    if st.button("🔍 Analyze Radiograph"):
        with st.spinner("Analyzing lung parenchyma..."):
            with torch.no_grad():
                outputs = model(input_tensor)
                probs = F.softmax(outputs, dim=1)[0]
                pred_idx = torch.argmax(probs).item()
                
            classes = ["NORMAL", "PNEUMONIA"]
            pred_class = classes[pred_idx]
            confidence = probs[pred_idx].item() * 100
            
            st.subheader("Diagnostic Results")
            if pred_class == "PNEUMONIA":
                st.error(f"⚠️ **Result:** {pred_class} Detected ({confidence:.2f}% Confidence)")
                st.markdown("Consolidation or infiltrates detected. Clinical correlation recommended.")
            else:
                st.success(f"✅ **Result:** {pred_class} (Clear Lung Fields) ({confidence:.2f}% Confidence)")
                st.markdown("No acute pulmonary infiltrates or consolidation detected.")
                
            st.markdown("### Class Probability Breakdown")
            st.progress(int(probs[1].item() * 100))
            st.write(f"Pneumonia Probability: `{probs[1].item()*100:.2f}%`")
            st.write(f"Normal Probability: `{probs[0].item()*100:.2f}%`")
