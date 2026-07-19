"""
Week 5 — Gradio Demo App for HuggingFace Spaces
=================================================
Upload a meme (image + caption) and see predictions from all three models
(text-only, image-only, fusion), plus SHAP/Grad-CAM explanations.

DEPLOYMENT STEPS:
1. Create a HuggingFace account at huggingface.co (free)
2. Go to huggingface.co/new-space
   - Space name: e.g. "mami-misogyny-detector"
   - License: choose one (e.g. MIT)
   - SDK: Gradio
   - Hardware: CPU basic (free tier — sufficient for inference)
3. Download your 3 checkpoints from Drive to your local machine:
   - best_roberta_mami_subtaskA.pt
   - best_image_mlp.pt
   - best_fusion_mlp.pt
4. Clone the new Space repo locally:
   git clone https://huggingface.co/spaces/<your-username>/mami-misogyny-detector
5. Copy this file into that folder as app.py
6. Copy the requirements.txt (below) into the same folder
7. Copy your 3 .pt checkpoint files into a subfolder called checkpoints/
8. From inside the folder:
   git add .
   git commit -m "Initial demo"
   git push
9. HuggingFace will auto-build and deploy — takes a few minutes.
   Your public URL will be: huggingface.co/spaces/<your-username>/mami-misogyny-detector

IMPORTANT — CONTENT WARNING:
This model classifies misogynistic content, which by necessity means the
training data includes offensive material. The demo below includes a
visible content warning for visitors, and does NOT include a built-in
example gallery of dataset images (to avoid displaying offensive content
by default) — users upload their own images only.
"""

import os
import torch
import torch.nn as nn
import numpy as np
import gradio as gr
from PIL import Image
from transformers import RobertaTokenizerFast, RobertaModel
import clip
import shap

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CHECKPOINT_DIR = 'checkpoints'
MAX_LEN = 128
CLIP_DIM = 512


# ── Model definitions (must match training exactly) ──────────────────────────
class RoBERTaClassifier(nn.Module):
    def __init__(self, model_name='roberta-base', num_classes=2, dropout=0.3):
        super().__init__()
        self.roberta = RobertaModel.from_pretrained(model_name)
        hidden = self.roberta.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden, 256), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(256, num_classes)
        )
    def forward(self, input_ids, attention_mask):
        out = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        return self.classifier(cls)
    def get_cls_embedding(self, input_ids, attention_mask):
        with torch.no_grad():
            out = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :]


class ImageMLP(nn.Module):
    def __init__(self, input_dim=CLIP_DIM, num_classes=2, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, 256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):
        return self.net(x)


class FusionModel(nn.Module):
    def __init__(self, text_dim=768, img_dim=CLIP_DIM, num_classes=2, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(text_dim + img_dim),
            nn.Linear(text_dim + img_dim, 512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
    def forward(self, roberta_cls, clip_img):
        return self.net(torch.cat([roberta_cls, clip_img], dim=1))


# ── Load all models once at startup ───────────────────────────────────────────
print("Loading models... (this runs once when the Space starts)")

tokenizer = RobertaTokenizerFast.from_pretrained('roberta-base')
roberta_model = RoBERTaClassifier().to(DEVICE)
roberta_model.load_state_dict(torch.load(
    os.path.join(CHECKPOINT_DIR, 'best_roberta_mami_subtaskA.pt'), map_location=DEVICE))
roberta_model.eval()

clip_model, clip_preprocess = clip.load('ViT-B/32', device=DEVICE, jit=False)
clip_model = clip_model.float()
clip_model.eval()

image_mlp = ImageMLP().to(DEVICE)
image_mlp.load_state_dict(torch.load(
    os.path.join(CHECKPOINT_DIR, 'best_image_mlp.pt'), map_location=DEVICE))
image_mlp.eval()

fusion_model = FusionModel().to(DEVICE)
fusion_model.load_state_dict(torch.load(
    os.path.join(CHECKPOINT_DIR, 'best_fusion_mlp.pt'), map_location=DEVICE))
fusion_model.eval()

print("Models loaded.")


# ── SHAP setup (text explanation) ─────────────────────────────────────────────
def predict_proba_text(texts):
    enc = tokenizer(list(texts), max_length=MAX_LEN, padding='max_length',
                     truncation=True, return_tensors='pt')
    with torch.no_grad():
        logits = roberta_model(enc['input_ids'].to(DEVICE), enc['attention_mask'].to(DEVICE))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    return probs

masker = shap.maskers.Text(tokenizer=r"\W+")
shap_explainer = shap.Explainer(predict_proba_text, masker, output_names=['not_misogynous', 'misogynous'])


# ── Core prediction function ──────────────────────────────────────────────────
@torch.no_grad()
def predict(image, caption):
    if image is None or not caption or not caption.strip():
        return "Please provide both an image and a caption.", "", "", None

    pil_img = image.convert('RGB')

    # Text-only prediction
    enc = tokenizer([caption], max_length=MAX_LEN, padding='max_length',
                     truncation=True, return_tensors='pt')
    text_logits = roberta_model(enc['input_ids'].to(DEVICE), enc['attention_mask'].to(DEVICE))
    text_probs = torch.softmax(text_logits, dim=1)[0]
    text_cls_emb = roberta_model.get_cls_embedding(enc['input_ids'].to(DEVICE), enc['attention_mask'].to(DEVICE))

    # Image-only prediction
    img_tensor = clip_preprocess(pil_img).unsqueeze(0).to(DEVICE)
    img_features = clip_model.encode_image(img_tensor)
    img_features = img_features / img_features.norm(dim=-1, keepdim=True)
    img_features = img_features.float()
    img_logits = image_mlp(img_features)
    img_probs = torch.softmax(img_logits, dim=1)[0]

    # Fusion prediction
    fusion_logits = fusion_model(text_cls_emb, img_features)
    fusion_probs = torch.softmax(fusion_logits, dim=1)[0]

    def fmt(probs):
        return f"Misogynous: {probs[1].item()*100:.1f}%  |  Not misogynous: {probs[0].item()*100:.1f}%"

    text_result = fmt(text_probs)
    image_result = fmt(img_probs)
    fusion_result = fmt(fusion_probs)

    # SHAP explanation (top contributing words)
    try:
        shap_values = shap_explainer([caption], max_evals=100)
        exp = shap_values[0, :, 1]
        tokens = exp.data
        values = exp.values
        top_idx = np.argsort(-np.abs(values))[:5]
        top_words = [(tokens[i].strip(), round(float(values[i]), 3)) for i in top_idx if tokens[i].strip()]
        shap_summary = "Top contributing words (SHAP):\n" + "\n".join(
            f"  '{w}': {'pushes toward misogynous' if v > 0 else 'pushes toward not misogynous'} ({v:+.3f})"
            for w, v in top_words
        )
    except Exception as e:
        shap_summary = f"(SHAP explanation unavailable: {e})"

    return text_result, image_result, fusion_result, shap_summary


# ── Gradio interface ───────────────────────────────────────────────────────────
CONTENT_WARNING = """
⚠️ **Content Warning**: This tool detects misogynistic content in memes as part of an academic
research project (based on the SemEval-2022 MAMI dataset). It may return classifications
involving offensive or explicit material. This is a research demo, not a moderation tool —
predictions are not guaranteed to be accurate and should not be used for automated content
decisions without human review.
"""

with gr.Blocks(title="MAMI Multimodal Misogyny Detector") as demo:
    gr.Markdown("# Multimodal Misogyny Detector (MAMI)")
    gr.Markdown(CONTENT_WARNING)
    gr.Markdown(
        "Upload a meme image and enter its caption text. The model will classify it using "
        "three approaches: text-only (RoBERTa), image-only (CLIP), and a fusion of both."
    )

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Meme image")
            caption_input = gr.Textbox(label="Meme caption text", lines=3,
                                        placeholder="Enter the text shown on the meme...")
            submit_btn = gr.Button("Classify", variant="primary")

        with gr.Column():
            text_output = gr.Textbox(label="Text-only model (RoBERTa)")
            image_output = gr.Textbox(label="Image-only model (CLIP)")
            fusion_output = gr.Textbox(label="Fusion model (RoBERTa + CLIP)")
            shap_output = gr.Textbox(label="Text explanation (SHAP)", lines=6)

    submit_btn.click(
        fn=predict,
        inputs=[image_input, caption_input],
        outputs=[text_output, image_output, fusion_output, shap_output]
    )

    gr.Markdown(
        "---\n"
        "Built as part of a research portfolio project. Dataset: MAMI (SemEval-2022 Task 5, "
        "Fersini et al. 2022). Note: the image-only model's high performance is influenced by "
        "CLIP's ability to read caption text rendered directly on meme images — see project "
        "write-up for the full methodological discussion."
    )

if __name__ == "__main__":
    demo.launch()
