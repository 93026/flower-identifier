# Flower Identifier

Recognises 5 common garden flowers (**daisy**, **dandelion**, **roses**, **sunflowers**, **tulips**) using deep learning and transfer learning with **MobileNetV2**, built as a proof-of-concept *"snap and identify"* feature for a plant-nursery shopping app.

## Project Summary

> "A small CNN trained from scratch reached **64.6%** test accuracy. Using MobileNetV2 with transfer learning raised this to **88.7%**, with fine-tuning adding a further **1.1** percentage points (**89.8%**). Most remaining mistakes are between **roses and tulips** (and **dandelion/sunflowers vs. daisy**), often in photos with **tightly cropped petals, unusual lighting/monochrome tones, cluttered backgrounds, or look-alike buds**. By answering only when the model is at least **70%** confident, accuracy on answered photos rises to **94.5%**, while **11.6%** of photos get a polite `'not sure'`. The app ran live via Gradio (`app.py` / Colab share link) and its model card lists its limits."

## Data

- **Dataset:** TensorFlow Flowers (`tf_flowers`), 3,670 photos across 5 classes (`daisy`: 633, `dandelion`: 898, `roses`: 641, `sunflowers`: 699, `tulips`: 799).
- **Split:** Stratified 70% train (2,569) / 15% validation (550) / 15% test (551), `random_state=42`.
- **Source:** `http://download.tensorflow.org/example_images/flower_photos.tgz`
- **Citation:** The TensorFlow Team (2019). *Flowers*.
- **Licence:** Creative Commons Attribution 2.0 (**CC BY 2.0**). Photographer credits are included in `LICENSE.txt` inside the dataset archive. Raw photos are excluded from Git via `.gitignore`.

## Results

| Model | Test Accuracy | Test Loss | Best Val Accuracy |
| --- | --- | --- | --- |
| Baseline CNN (from scratch) | **64.6%** | 1.0108 | 64.0% |
| MobileNetV2 (transfer learning, frozen) | **88.7%** | 0.2967 | 89.3% |
| MobileNetV2 (transfer + fine-tuning) | **89.8%** | 0.2921 | 90.2% |

- **Chosen confidence threshold (`0.70`):** **88.4%** of test photos answered at **94.5%** accuracy; **11.6%** flagged as `"Not sure"`.
- **Real phone & edge-case tests:**
  - Sunflower photo: `sunflowers` (**100%**)
  - Car photo (non-flower): `roses` (**53%** -> rejected as `"Not sure"`)
  - Indoor digital camera screen: `tulips` (**89%** -> false positive edge case)

## Project Structure

```text
.
├── flower_classifier.ipynb       # Executed Colab notebook (Milestones 1–6)
├── notebooks/
│   └── flower_classifier.ipynb   # Notebook template
├── flower_model.keras            # Saved fine-tuned MobileNetV2 model (20.9 MB)
├── class_names.json              # Ordered 5 flower labels
├── app.py                        # Stand-alone Gradio web app (THRESHOLD = 0.70)
├── requirements.txt              # Python dependencies
├── MODEL_CARD.md                 # Responsible AI model card
├── README.md                     # Project overview and results
├── report.pdf                    # 7-section executive report
└── .gitignore                    # Excludes flower_photos/ from Git
```

## How to Run

### 1. Train & Evaluate in Google Colab
1. Open [flower_classifier.ipynb](flower_classifier.ipynb) in [Google Colab](https://colab.research.google.com/).
2. Enable a free GPU: **Runtime → Change runtime type → T4 GPU → Save**.
3. Click **Runtime → Run all**.

### 2. Run the Stand-Alone Gradio Web App
With `flower_model.keras` (20.9 MB) and `class_names.json` in the repository root:

```bash
pip install -r requirements.txt
python app.py
```

## Limitations & Responsible AI
See [MODEL_CARD.md](MODEL_CARD.md) for full details on scope, error analysis, CC BY 2.0 attribution, and safety disclaimers (never use for edibility, foraging, pet-safety, or medical decisions).
