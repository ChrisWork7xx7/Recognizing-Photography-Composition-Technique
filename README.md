# 📸 Recognizing Photography Composition Technique

A deep learning project that trains and evaluates multiple AI models to recognize photography composition techniques from images. The system benchmarks **ResNet18**, **Qwen2.5-VL-3B**, and **Groq API LLMs**, and combines ResNet18 image classification with Groq LLM explanations for a full analysis pipeline.

---

## 🧠 Project Overview

This project explores which model performs best at recognizing photography composition techniques such as Rule of Thirds, Leading Lines, Symmetry, and more.

Three approaches are tested and compared:

- **ResNet18** — Fine-tuned on ~750 labeled images for fast classification
- **Qwen2.5-VL-3B-Instruct** — Local vision-language model for zero-shot classification
- **Groq API (LLaMA-4-Scout 17B)** — `meta-llama/llama-4-scout-17b-16e-instruct` via Groq cloud for classification and explanation
- **ResNet18 + Groq API** — ResNet18 classifies the image, then LLaMA-4-Scout explains the result in natural language

---

## ⚙️ Requirements

### Google Colab GPU
> ⚠️ You **must** enable GPU before running the notebook.

1. In Colab, go to **Runtime → Change runtime type**
2. Set **Hardware accelerator** to **T4 GPU**
3. Click **Save**

### Groq API Key

The project uses the Groq API for LLM inference. A **free** Groq API key is required.

> ⚠️ **Note for graders:** A free Groq API key can be obtained at [https://console.groq.com](https://console.groq.com) in under 2 minutes. No credit card is required. The free tier is sufficient to run the demo system.

**How to get your Groq API key:**
1. Go to [https://console.groq.com](https://console.groq.com)
2. Sign up or log in (free, no credit card needed)
3. Go to **API Keys** in the left sidebar
4. Click **Create API Key**
5. Copy the key (starts with `gsk_...`)

> ⚠️ **Important — For full evaluation, 3 Groq accounts with 3 different API keys are recommended.**
>
> The Groq free plan has a daily token limit (500,000 TPD). Since this project evaluates 151 test images through the LLM, one account may not be enough to complete the full evaluation in a single run. We recommend:
> - Create **3 separate Groq accounts** using 3 different emails
> - Generate one API key from each account
> - The notebook handles key switching automatically when a limit is hit

**How to set your Groq API keys in the notebook:**

Find the Groq section and replace the placeholders with your keys:

```python
GROQ_API_KEYS = [
    "YOUR_GROQ_API_KEY_HERE",   # Account 1 (required)
    "YOUR_GROQ_API_KEY_HERE",   # Account 2 (optional, for full evaluation)
    "YOUR_GROQ_API_KEY_HERE"    # Account 3 (optional, for full evaluation)
]
```

The notebook will automatically switch to the next key when the daily limit is reached. If you only have one key, you can duplicate it in all three slots — evaluation will pause when the daily limit is hit and can be resumed the next day using the checkpoint system.

> 🔒 **Security Note:** Never share your API keys publicly or commit them to GitHub.

---

## 🚀 How to Run

### Step 1 — Open the notebook
Open `COMP646_FinalCode.ipynb` in Google Colab:
👉 [Open in Colab](https://colab.research.google.com/drive/11I7ypSaLEph-ufL7c1VM5Zej6-ji3c1N)

### Step 2 — Enable T4 GPU
Runtime → Change runtime type → T4 GPU → Save

### Step 3 — Mount Google Drive
The notebook will prompt you to mount your Google Drive to load the dataset.

### Step 4 — Set your Groq API Keys
Find the Groq section and paste your API key(s) into the `GROQ_API_KEYS` list.

### Step 5 — Run all cells
Go to **Runtime → Run all** and wait for all cells to finish.

This will:
- Load and preprocess the dataset (903 labeled images across 5 classes)
- Fine-tune ResNet18 on the training set (600 images)
- Evaluate all three models on the held-out test set (151 images)
- Display accuracy comparisons, confusion matrices, and training curves
- Launch the interactive demo system

---

## 🎮 How to Use the Demo

After running all cells, scroll to the **Demo section** at the bottom of the notebook.

You will have two options:

**Option 1 — Random Image**
- The demo randomly picks an image from the test set
- Shows the image, ResNet18 classification + confidence scores, and LLaMA-4-Scout explanation

**Option 2 — Choose a Folder**
- Select a specific composition category folder:
  - `diagonal` — Diagonal composition
  - `lines` — Leading Lines
  - `negative` — Negative Space
  - `symmetry` — Symmetry
  - `thirds` — Rule of Thirds
- The demo picks a random image from that folder and shows the full analysis

Each result includes:
- The **true label** of the image
- ResNet18's **predicted label** and **confidence scores** for all 5 classes
- LLaMA-4-Scout's **independent prediction** and **explanation**
- A **AGREE / DISAGREE** verdict between the two models
- A **photography improvement suggestion**

---

## 📁 Dataset

- **903 total images** across 5 photography composition categories
- **600 training images** + **150 validation images** (80/20 split per class)
- **151 held-out test images** (~30 per class)
- Categories: Diagonal, Leading Lines, Negative Space, Symmetry, Rule of Thirds
- All images manually labeled and curated

> The dataset is stored on Google Drive and loaded automatically when the notebook is run.

---

## 📊 Models Compared

| Model | Parameters | Type | Accuracy | Macro F1 |
|-------|-----------|------|----------|----------|
| ResNet18 (fine-tuned) | 11M | Supervised CNN | 66.23% | 66.04% |
| Qwen2.5-VL-3B-Instruct (zero-shot) | 3B | Local VLM | 44.37% | 35.00% |
| LLaMA-4-Scout via Groq (zero-shot) | 17B | Cloud VLM | **76.82%** | **75.94%** |

---

## 📝 Notes

- The notebook is designed to run fully on **Google Colab with T4 GPU (free tier)**
- Qwen2.5-VL-3B requires ~5GB VRAM — T4 GPU (15GB) is sufficient
- The Groq evaluation includes a **checkpoint system** — if interrupted, progress is saved and can be resumed
- ResNet18 training takes approximately **5 minutes** on a T4 GPU
- Full Groq evaluation of 151 images takes approximately **15-20 minutes** depending on API response times