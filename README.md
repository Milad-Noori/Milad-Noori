<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./banner-light.svg">
  <img alt="AI Optimization and Python ML Inference Backend Simulation" src="./banner-dark.svg" width="100%">
</picture>

I am an **AI Engineer** and **Python Backend Developer** building applied machine learning systems from data pipelines to production APIs—spanning NLP, computer vision, recommender systems, and inference services. I focus on work that holds up outside clean notebooks: reproducible pipelines, defensive input handling, and low-latency backend deployment.

[LinkedIn](https://www.linkedin.com/in/milad-noori-3112a0263/) &nbsp;&nbsp; [Publications](#research--publications) &nbsp;&nbsp; [All repositories](https://github.com/Milad-Noori?tab=repositories) &nbsp;&nbsp; [Email](mailto:seyeadmiladnouri@gmail.com)

---

### Applied AI, NLP and computer vision

#### [Medicine AI Assistant](https://github.com/Milad-Noori/Medicine_ai_assisstant)
A Persian-language medicine-label reader designed for real phone photos rather than clean scanned benchmarks. Runs an OCR extraction stage, validates noisy and rotated text inputs, and generates structured Persian summaries with defensive error handling across the pipeline. **Python, OCR, NLP / LLM pipelines.**

#### [Real-Time Vehicle Motion Detection](https://github.com/Milad-Noori/Car_Motion-Detection)
Real-time video-stream analysis that detects and tracks moving vehicles frame by frame on local hardware. Focused on stable motion isolation under changing illumination and background noise without heavy cloud dependencies. **Python, OpenCV, Deep Learning.**

#### [Classified-Ads Recommendation System](https://github.com/Milad-Noori/Divar-Recom-system)
A personalized recommendation engine modeled after Divar, Iran's largest classifieds platform. Combines user interaction signals and listing attributes to rank relevant ads under sparse feedback and cold-start constraints. **Python, Machine Learning, Deep Learning, Pandas, scikit-learn.**

#### [SMS Spam Detection](https://github.com/Milad-Noori/Sms_spam-detection)
An automated NLP text classification pipeline over TF-IDF representations comparing classical ML classifiers for spam filtering, with explicit focus on keeping false positives low on legitimate messages. **Python, NLP, TF-IDF, scikit-learn.**

---

### Production experience

**Junior Machine Learning Engineer — ospiad.com** *(Mar 2026 – Present)*  
Designed and deployed a production AI chatbot serving live user queries through automated NLP-based response generation. Built and maintained end-to-end ML and NLP pipelines, supported model iteration and backend service integration, and optimized inference performance for scalable deployment.

---

### Research & publications

* **Review on Mouse Control Using Eye-Tracking: Integrating CNN and NLP for Intelligent Human-Computer Interaction** *(2025)* — *20th National Conference on Management and Humanities Research.* Reviews hybrid CNN and NLP architectures for intelligent human-computer interaction. [Paper on CIVILICA](https://civilica.com/doc/2238722/)
* **A Review of Ranking Methods for Semantic Search in Networks** *(2023)* — *9th National Interdisciplinary Research Conference in Management and Humanities.* Surveys ranking formulations and semantic retrieval methods in networked search. [Paper on CIVILICA](https://civilica.com/doc/2044019/)

---

### More work

| Project | What it does | Stack |
|---|---|---|
| **[Tehran House Price Prediction](https://github.com/Milad-Noori/house-price-prediction)** | Regression modeling pipeline (Linear Regression, Random Forest) predicting residential property prices across Tehran neighborhoods | Python, scikit-learn, Pandas |
| **[Diabetes Prediction](https://github.com/Milad-Noori/diabetes-prediction)** | Probabilistic medical classification pipeline evaluating Gaussian Naive Bayes on clinical tabular features | Python, scikit-learn, Pandas |

---

### Engineering roadmap

A stage counts as complete only when it ships working code with reproducible evaluation—not just notebooks.

| Stage | Engineering focus | Evidence it must produce | Status |
|---|---|---|---|
| **1. Core ML & NLP** | Classification, regression, recommendation engines, TF-IDF and neural pipelines | Clean training pipelines and held-out evaluation metrics | **In production** |
| **2. Computer Vision** | Real-time vehicle tracking, OCR on noisy real-world photos, CNN pipelines | Stable frame-by-frame tracking and defensive real-image validation | **Active** |
| **3. ML Backend & APIs** | FastAPI / Django / Flask REST services, schema validation, inference integration | Production endpoints with automated error handling and latency profiling | **In production** |
| **4. Scalable AI Serving** | Dynamic micro-batching, async inference queues, tail-latency optimization | Reproducible load benchmarks and p95 latency regression tests | **Active** |

---

### Tools

* **Language:** Python
* **AI & Deep Learning:** PyTorch, TensorFlow, OpenCV, scikit-learn, CNNs, NLP
* **Data & Scientific Computing:** NumPy, Pandas, Matplotlib, Seaborn
* **Backend & APIs:** FastAPI, Django, Flask, REST APIs
* **Tooling:** Git, GitHub, VS Code, PyCharm, Jupyter

---

### The banner is a simulation

The banner at the top is generated deterministically by [`banner.py`](./banner.py) from two NumPy simulations—one for ML optimization and one for backend inference serving:

1. **Ill-conditioned optimization (left):** Compares plain SGD and Adam on a curved canyon loss surface with an ~85:1 curvature ratio:

$$L(x, y) = 0.06\,(x - x^*)^2 + 5.20\,(y - 0.34\sin(1.25x))^2$$

   Because SGD's step size is capped by the steep canyon wall, it oscillates across the ridge and takes **>90 steps** to reach $L < 0.02$. Adam's adaptive second-moment scaling damps the cross-ridge oscillation and converges in **68 steps**.

2. **Dynamic-batch inference backend (right):** Simulates 800 Poisson-arriving API requests ($\lambda = 40\text{ req/s}$, `seed=42`) hitting a single ML worker with forward-pass time $t_{\text{inf}}(B) = 18 + 4.2\,B\text{ ms}$. Across the 700 steady-state requests, single-request serving ($B=1$) hits **p50 = 66 ms / p95 = 248 ms**, while dynamic micro-batching ($B \le 4$, max wait 10 ms, avg $B = 1.47$) drops tail latency to **p50 = 31 ms / p95 = 51 ms** (**−80% p95**).

Run `python banner.py` to regenerate both `banner-dark.svg` and `banner-light.svg`.

---

### Working together

B.Sc. in Computer Engineering (GPA 16.73/20 — 3.35/4.00), Harvard CS50x Puzzle Day 2025, DeepLearning.AI & Stanford ML certifications. Open to collaboration and opportunities in **AI Engineering, Machine Learning, NLP, and Python Backend Development**.

[LinkedIn](https://www.linkedin.com/in/milad-noori-3112a0263/) or [email](mailto:seyeadmiladnouri@gmail.com) is the best way to reach me.
