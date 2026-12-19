# 🛡️ Cyberbullying Detection System using PyCaret & Gradio

An end-to-end Machine Learning classification project that detects cyberbullying on social media by combining **Natural Language Processing (NLP)** on post content with **user engagement and behavioral metrics**. Built using **PyCaret** (`pycaret-core==3.5.0`) for automated model benchmarking and **Gradio** for an interactive web UI.

---

## 📌 Project Overview
Detecting online harassment often requires more than analyzing text alone—context such as report counts, sentiment polarity, and user activity plays a major role. This project trains a supervised classification pipeline on a structured social media dataset (`cyberbullying_dataset_1000.csv`) to classify posts as bullying or non-bullying in real time.

## ✨ Key Features
* **Multimodal Feature Pipeline:** Combines raw text processing (`text_features=['text']`) with 9 behavioral, engagement, and toxicity metadata features.
* **Automated Model Selection:** Uses PyCaret's `compare_models()` and `evaluate_model()` with an 80/20 train-test split (`session_id=42`) to identify and validate the highest-performing classifier.
* **Interactive Gradio Web App:** Provides an easy-to-use dashboard with sliders and numeric inputs to simulate social media posts and generate instant predictions (`share=True` enabled for public demo links).

---

## 📊 Dataset & Input Features
The model is trained on `cyberbullying_dataset_1000.csv` after dropping non-predictive identifier columns (`post_id`, `user_id`).

| Feature | Type | Description |
| :--- | :--- | :--- |
| `text` | Text (NLP) | The raw content of the social media post |
| `post_length` | Numeric | Length of the post in words |
| `avg_sentiment` | Float (`-1.0` to `1.0`) | Sentiment polarity score of the post |
| `num_likes` | Integer | Total likes received on the post |
| `num_shares` | Integer | Total shares/reposts |
| `num_reports` | Integer | Number of times the post was flagged/reported |
| `user_posts` | Integer | Total historical posts by the author |
| `user_friends` | Integer | Total friends/connections of the author |
| `response_time` | Float | Response time in hours |
| `toxicity_score` | Float (`0.0` to `1.0`) | Pre-computed toxicity probability score |
| **`label`** | **Target** | **Ground truth classification (Bullying vs. Non-Bullying)** |

---

## 🛠️ Tech Stack
* **Python 3.x** (Developed in Google Colab)
* **PyCaret (`pycaret-core==3.5.0`)** – Data preprocessing, text vectorization, model comparison, and evaluation
* **Pandas** – Data manipulation and DataFrame formatting
* **Gradio** – Interactive web interface (`Monochrome` / `Soft` theme)

---

## 🚀 Getting Started

### 1. Installation
Install the required packages in your local environment or Google Colab:
```bash
pip install pycaret-core==3.5.0 gradio pandas
```

### 2. Run the Project
1. Place `cyberbullying_dataset_1000.csv` in your working directory (or `/content/` if running on Google Colab).
2. Run the notebook/script (`PYCARET_PROJECT.ipynb`) to:
   * Initialize the PyCaret environment (`setup()`).
   * Compare and train the best classification model (`compare_models()` & `create_model()`).
   * Launch the **Gradio** interface (`app.launch(share=True)`).

---

## 🧪 Sample Prediction
Testing the model on a sample negative post:
* **Input Text:** `"Why are you always so dumb?"`
* **Metadata:** `post_length=6`, `avg_sentiment=-0.80`, `num_reports=3`, `toxicity_score=0.83`
* **Output:** Flags the post via the trained PyCaret classifier (`prediction_label`).

---

## 🔮 Future Improvements
* Save the trained pipeline locally using `save_model(model, 'cyberbullying_model')` so the Gradio app can run without retraining.
* Auto-calculate `post_length`, `avg_sentiment`, and `toxicity_score` in the backend so users only need to type the post text.
* Add confidence probability scores (`prediction_score`) alongside the predicted label in the Gradio output.
