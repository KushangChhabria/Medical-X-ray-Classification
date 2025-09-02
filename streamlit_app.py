import os, io
import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms
from src.model import build_model
from src.gradcam import GradCAM

st.set_page_config(page_title='X-ray Classifier + Grad-CAM', layout='wide')

st.title('🩺 Chest X-ray Classification (Pneumonia vs Normal)')
st.caption('ResNet/ViT + Grad-CAM • Educational demo (not for clinical use)')

with st.sidebar:
    st.header('Model Settings')
    arch = st.selectbox('Architecture', ['resnet50', 'resnet18', 'vit_b_16'], index=0)
    ckpt_path = st.text_input('Checkpoint path (.pth)', value='models/kaggle_resnet50_best.pth')
    use_pretrained = st.checkbox('Use ImageNet pretrained if no checkpoint', value=True)
    img_size = st.number_input('Image size', min_value=128, max_value=512, value=224, step=32)
    run_infer = st.button('Run Inference')

uploaded = st.file_uploader('Upload a chest X-ray image (PNG/JPG)', type=['png', 'jpg', 'jpeg'])

def load_model(arch, ckpt_path, img_size, use_pretrained=True):
    model = build_model(arch, num_classes=2, pretrained=use_pretrained)
    if os.path.isfile(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location='cpu')
        sd = ckpt.get('state_dict', ckpt)
        model.load_state_dict(sd, strict=False)
        st.success(f'Loaded weights from: {ckpt_path}')
    else:
        st.warning('Checkpoint not found. Using ImageNet-pretrained weights for demo. Predictions may be meaningless.')
    return model

def prep_image(pil, img_size):
    tfm = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    return tfm(pil).unsqueeze(0)

def colorize(cam: np.ndarray, image: Image.Image, alpha=0.35):
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    cam_uint8 = (cam * 255).astype('uint8')
    heatmap = Image.fromarray(cam_uint8).resize(image.size, resample=Image.BILINEAR)
    cmap = cm.get_cmap('jet')
    heatmap = np.array(heatmap)
    heatmap = (cmap(heatmap/255.0)[:, :, :3] * 255).astype('uint8')
    overlay = Image.fromarray((alpha*heatmap + (1-alpha)*np.array(image.convert('RGB'))).astype('uint8'))
    return overlay

col1, col2 = st.columns(2)

with col1:
    if uploaded is not None:
        img = Image.open(uploaded).convert('RGB')
        st.image(img, caption='Input X-ray', use_column_width=True)
    else:
        st.info('Upload an image to begin.')

with col2:
    if run_infer and uploaded is not None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = load_model(arch, ckpt_path, img_size, use_pretrained=use_pretrained).to(device).eval()
        x = prep_image(img, img_size).to(device)

        with torch.no_grad():
            logits = model(x)
            probs = F.softmax(logits, dim=1).cpu().numpy().ravel()
        classes = ['NORMAL', 'PNEUMONIA']
        st.subheader('Predictions')
        st.write({cls: float(p) for cls, p in zip(classes, probs)})

        # Grad-CAM target layer for ResNet
        target_layer = 'layer4' if arch.startswith('resnet') else 'encoder.layers.encoder_layer_11' if arch.startswith('vit') else None
        if target_layer is not None and arch.startswith('resnet'):
            cam = GradCAM(model, target_layer)(x)
            overlay = colorize(cam, img)
            st.subheader('Grad-CAM')
            st.image(overlay, use_column_width=True)
        else:
            st.info('Grad-CAM currently shown for ResNet only.')

st.markdown('---')
st.caption('Tip: Train a quick baseline with `python src/train.py ...` then point the checkpoint path above to your saved `.pth`.')
