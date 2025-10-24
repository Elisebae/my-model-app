import torch
import streamlit as st
from huggingface_hub import hf_hub_download

st.title("Demo Model PyTorch dari Hugging Face Model Hub")

# Ambil model dari repo model Hugging Face
model_path = hf_hub_download(repo_id="username/namamodelmu", filename="model.pth")

# Load model
class SimpleModel(torch.nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.linear = torch.nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)

model = SimpleModel()
model.load_state_dict(torch.load(model_path, map_location='cpu'))
model.eval()

# UI
input_val = st.number_input("Masukkan nilai input:")
if st.button("Prediksi"):
    input_tensor = torch.tensor([[input_val]], dtype=torch.float32)
    with torch.no_grad():
        output = model(input_tensor)
    st.success(f"Hasil prediksi: {output.item():.4f}")
