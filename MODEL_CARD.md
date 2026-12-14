# Model Card: Flower Identifier

## Model Details
- **Architecture:** MobileNetV2 (`include_top=False`, ImageNet pre-trained weights) + `GlobalAveragePooling2D` + `Dropout(0.2)` + `Dense(5, softmax)`, with the top 30 base layers fine-tuned (`lr=1e-5`)
- **Input:** `224 × 224` RGB image (pixel values `0–255`; scaled internally to `[-1, 1]` via `Rescaling(1/127.5, offset=-1.0)`)
- **Output:** 5 class probabilities (`daisy`, `dandelion`, `roses`, `sunflowers`, `tulips`) with a confidence threshold (`THRESHOLD = 0.70`) returning `"Not sure"` for low-confidence inputs
- **Model file:** `flower_model.keras` (`20.9 MB`)
- **Date:** `2026-12-14`
- **Author:** Student Project (Flower Identifier Proof of Concept)

## Intended Use
- Identifying **5 common garden flowers** (`daisy`, `dandelion`, `roses`, `sunflowers`, `tulips`) from clear, well-lit close-up photos.
- Built as a **proof-of-concept** for a plant-nursery *"snap and identify"* shopping app feature.

## Not Intended For
- **Out-of-scope plants:** Cannot identify any flower or plant species outside the 5 trained classes.
- **Safety or medical decisions:** **Never** use this model to decide whether a plant is safe to eat, touch, forage, use medicinally, or give to pets/children.
- **Unfiltered automated decisions:** Predictions below the `0.70` confidence threshold must be rejected as `"Not sure"`, and even high-confidence outputs should be paired with user confirmation before purchase/action.

## Training Data
- **Dataset:** TensorFlow Flowers (`tf_flowers`), 3,670 user-contributed photos across 5 classes (`daisy`: 633, `dandelion`: 898, `roses`: 641, `sunflowers`: 699, `tulips`: 799).
- **Split:** Stratified 70% train (2,569) / 15% validation (550) / 15% test (551) with `random_state=42`.
- **Data quality checks:** 0 unreadable images; image sizes range from `159–640 px` wide by `159–441 px` tall (sampled 300 images). Exact MD5 duplicate check found 3 duplicate pairs overall, with 1 exact MD5 overlap between train and test.
- **Preprocessing & Augmentation:** Resized to `224 × 224`; training-only horizontal flip, ±10% rotation, ±10% zoom, and ±10% contrast.
- **Licence & Citation:**
  - The TensorFlow Team (2019). *Flowers*. `http://download.tensorflow.org/example_images/flower_photos.tgz`
  - Photos are licensed under **Creative Commons Attribution 2.0 (CC BY 2.0)**; individual photographer credits are listed in `LICENSE.txt` inside the dataset archive.

## Performance

| Model | Test Accuracy | Test Loss | Notes |
| --- | --- | --- | --- |
| Baseline CNN (from scratch) | **64.6%** | 1.0108 | 3-block Conv2D (93,893 params), 15 epochs (111.2s) |
| MobileNetV2 (frozen feature extraction) | **88.7%** | 0.2967 | Frozen ImageNet base + 5-class head, 10 epochs (83.6s) |
| MobileNetV2 (transfer + fine-tuning) | **89.8%** | 0.2921 | Top 30 layers fine-tuned at `lr=1e-5`, 5 epochs (51.4s) |

### Per-Class Test Metrics (Fine-Tuned MobileNetV2, 551 Test Photos)

| Class | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| `daisy` | 0.804 | 0.947 | 0.870 | 95 |
| `dandelion` | 0.968 | 0.904 | 0.935 | 135 |
| `roses` | 0.885 | 0.885 | 0.885 | 96 |
| `sunflowers` | 0.969 | 0.886 | 0.925 | 105 |
| `tulips` | 0.868 | 0.875 | 0.871 | 120 |
| **Macro avg / Overall** | **0.899** | **0.899** | **0.897** | **551** |

### Confidence Threshold Performance
- **Chosen threshold:** `0.70` (70%)
- **Answers given (coverage):** **88.4%** of test photos (**11.6%** receive `"Not sure"`)
- **Accuracy on answered photos:** **94.5%** (up from 89.8% at `0%` threshold)

## Known Limitations
- **Closed 5-class scope:** Because softmax always outputs probabilities summing to 100% over the 5 classes, out-of-scope flowers or non-flower photos are forced into one of the 5 labels unless rejected by the confidence threshold.
- **Error-analysis findings (56 mistakes / 551 test photos; top 12 high-confidence errors inspected):**
  - **Most confused classes:** `roses` ↔ `tulips` (18 confusions: 10 tulips predicted as roses, 8 roses predicted as tulips), plus `dandelion` → `daisy` (9) and `sunflowers` → `daisy` (8). `tulips` had the lowest recall (`87.5%`), while `daisy` had the lowest precision (`80.4%`).
  - **Failure patterns in top-12 confident mistakes:**
    - *Close-up crops, backlighting, or monochrome photos (5/12):* tightly cropped sunflower petals (`98%`, `93%`, `91%`), backlit silhouette (`96%`), black-and-white dandelion (`95%`) mistaken for `daisy`.
    - *Morphologically similar blooms/buds (4/12):* pale yellow dandelion vs. daisy (`98%`), closed pink rosebuds vs. tulips (`97%`), double-petaled fringed tulips vs. roses (`89%`), wide-open red/white tulips vs. roses (`97%`).
    - *Cluttered scenes / bouquets (2/12):* indoor cat beside a vase of tulips (`95%`), wrapped sunflower bouquet (`92%`).
    - *Non-plant / label mismatch (1/12):* floral-patterned porcelain teacup labeled `roses` predicted `tulips` (`91%`).
- **Real-world & out-of-scope test findings:**
  - **Phone sunflower photo:** predicted `sunflowers` at **100%** confidence (correct).
  - **Phone car photo (non-flower):** predicted `roses` at **53%** confidence — successfully caught and rejected as **`"Not sure"`** by the `0.70` threshold.
  - **Indoor digital camera screen edge case:** predicted `tulips` at **89%** confidence — not caught by the `0.70` threshold, showing that bright screens/rectangular indoor artifacts can still trigger confident false positives.
  - **Bundled out-of-scope checks (`sklearn.datasets`):** `flower.jpg` (dahlia, out-of-scope flower) predicted `roses` at **99.0%**, and `china.jpg` (building) predicted `roses` at **75.3%** — confirming that a confidence threshold alone cannot catch every out-of-scope input and an explicit `"other"` class is needed for production.

## Ethical Considerations
- **Photo attribution & licences:** All `tf_flowers` training photos are licensed under **CC BY 2.0**; photographer credits in `LICENSE.txt` must be preserved if any dataset photos are redistributed.
- **Privacy:** Photos uploaded by users in the web app may contain faces, bystanders, or private indoor/garden spaces. Do not store or log uploaded images without consent, and do not share temporary Gradio links publicly.

## How to Report Problems
- Open an issue in the project GitHub repository with the input description, predicted probabilities, and any reproducible notebook cell or `app.py` logs.
