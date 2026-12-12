# Skin Lesion Classifier (HAM10000) with Grad-CAM

Deep learning (EfficientNet-B0, transfer learning) that classifies a dermatoscopic image into 7 skin lesion types,
with confidence scores and a Grad-CAM heatmap. Screening aid only, not a medical diagnosis.

**Live demo:** (add the Hugging Face Space link here)

## Method
- Dataset: HAM10000 (10,015 images, 7 classes). Tschandl et al., Scientific Data, 2018. Non-commercial use.
- Split by `lesion_id` (stratified, group-aware) to avoid data leakage.
- Class imbalance handled with class-weighted cross-entropy and augmentation.
- Model chosen on validation balanced accuracy; test set used once.

## Test results
Balanced accuracy: 0.711 | Macro F1: 0.702

```
              precision    recall  f1-score   support

       akiec      0.487     0.559     0.521        34
         bcc      0.734     0.775     0.754        89
         bkl      0.703     0.619     0.658       168
          df      0.636     0.778     0.700         9
         mel      0.422     0.541     0.474       146
          nv      0.924     0.896     0.910       974
        vasc      1.000     0.810     0.895        21

    accuracy                          0.811      1441
   macro avg      0.701     0.711     0.702      1441
weighted avg      0.825     0.811     0.816      1441

```

![confusion matrix](results/confusion_matrix.png)
![gradcam](results/gradcam_melanoma.png)

## Run locally
```
pip install -r requirements.txt gradio
python app.py
```

## Limitations
Dermatoscopic images only, mostly lighter skin tones, two source centers; not validated on phone photos.
Rare classes (df, vasc) have few samples. Grad-CAM is a visual aid, not proof of reasoning.
