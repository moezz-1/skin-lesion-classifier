import glob
import numpy as np, torch, timm, gradio as gr
import torchvision.transforms as T
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NAMES = {
    "akiec": "Actinic keratoses (pre-cancerous)", "bcc": "Basal cell carcinoma (malignant)",
    "bkl": "Benign keratosis (benign)", "df": "Dermatofibroma (benign)",
    "mel": "Melanoma (malignant)", "nv": "Melanocytic nevi (benign)", "vasc": "Vascular lesions (benign)",
}
IMG = 224

model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=7)
state = torch.load("models/best_model.pth", map_location="cpu")
model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in state.items()})
model.eval()

tf = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def predict(image):
    if image is None:
        return None, None, "Please upload an image."
    img = image.convert("RGB").resize((IMG, IMG))
    x = tf(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), 1)[0].numpy()
    top = int(probs.argmax())
    with GradCAM(model=model, target_layers=[model.blocks[-1]]) as cam:
        heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(top)])[0]
    overlay = show_cam_on_image(np.array(img, dtype=np.float32) / 255.0, heat, use_rgb=True)
    labels = {f"{c} - {NAMES[c]}": float(p) for c, p in zip(CLASSES, probs)}
    msg = f"Prediction: {NAMES[CLASSES[top]]} ({probs[top]:.1%})."
    if CLASSES[top] in ("mel", "bcc", "akiec") or probs[4] >= 0.15:
        msg += " Suggestion: have this lesion checked by a dermatologist."
    return labels, overlay, msg + " (Research prototype, not a medical diagnosis.)"

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload a skin lesion image"),
    outputs=[gr.Label(num_top_classes=7, label="Class probabilities"),
             gr.Image(label="Grad-CAM"), gr.Textbox(label="Result")],
    examples=[[p] for p in sorted(glob.glob("examples/*.jpg"))] or None,
    title="Skin Lesion Classifier (HAM10000)",
    description="Screening aid only, not a diagnosis. هذه أداة مساعدة وليست بديلاً عن الطبيب.",
)

if __name__ == "__main__":
    demo.launch()
