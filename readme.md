```markdown
# Plant disease identification using RAG-LLM
**A Novel State-of-the-art Retrieval-Augmented Generation Pipeline for Plant Disease Identification**

This repository contains a specialized RAG pipeline designed to identify plant diseases by retrieving visual context from multiple knowledge bases (**Plant-Doc** and **PlantVillage**) and reasoning over them using **Llama-3.3-70B**.

## 🌟 Key Features
* **Dual-Knowledge Base Retrieval:** Merged context from local field-captured data (`Plant-Doc`) and laboratory-standardized data (`PlantVillage`).
* **Visual Vector Search:** Uses `CLIP-ViT-Large-Patch14` for high-dimensional image embeddings and `FAISS` for efficient similarity search.
* **Dynamic Prompting Strategy:** * **Context-Rich Mode:** Automatically utilizes a "few-shot" approach when high-quality visual neighbors are retrieved.
    * **Zero-Shot Fallback:** Leverages Llama 3.3's internal knowledge when retrieval confidence for a specific species is low.
* **High-Reasoning LLM:** Integrated with **Groq API** for near-instant inference using the `llama-3.3-70b-versatile` model.

---

## 📂 Project Structure
```text
.
├── main.py                 # Core RAG pipeline logic
├── requirements.txt        # Python dependencies
├── .env                    # API Keys (Excluded from Git)
├── models/                 # FAISS indices and metadata
│   ├── plant-doc_train_full_kb.index
│   ├── plant-doc_train_full_index_to_info.json
│   ├── plant-doc_train_labels.json
│   └── ... (PlantVillage files)
└── data/
    └── test/               # Local test images organized by subfolders

```

---

## 🚀 Getting Started

### 1. Prerequisites

* Python 3.9+
* A **Groq API Key** (Get one at [console.groq.com](https://console.groq.com/))
* Pre-built FAISS indices placed in the `models/` directory.

### 2. Installation

```bash
# Clone the repository
git clone https://github.com/DebangshuChakraborty/plant-disease-identification-using-RAG-LLM.git
cd plant-disease-identification-using-RAG-LLM

# Install dependencies
pip install -r requirements.txt

```

### 3. Configuration

Create a `.env` file in the root directory and add your API key:

```text
GROQ_API_KEY=your_actual_groq_api_key_here

```

### 4. Running the Evaluation

Execute the main script to run the RAG evaluation:

```bash
python main.py

```

---

## 📊 Technical Workflow

1. **Embedding:** The query image is processed by the CLIP Vision Transformer to generate a 768-dimensional vector.
2. **Retrieval:** FAISS performs a similarity search across both KB1 and KB2 to find the top 100 neighbors.
3. **Species Filtering:** The system filters retrieved items to ensure the context matches the specific plant species (e.g., "Tomato").
4. **Prompting:** A dynamic system/user prompt is constructed based on the count of relevant visual examples found.
5. **Generation:** The LLM acts as a pure classifier, returning only the predicted disease name.

---

## 📝 Note on Large Files

The `.index` files in the `models/` folder are excluded from the main repository due to size constraints. Users should ensure these files are generated locally or downloaded from a provided source before running `main.py`.

---

## ⚖️ License & Intellectual Property
Copyright (c) 2026 Debangshu Chakraborty. All rights reserved.

This source code is part of an ongoing Ph.D. research work and is intended for publication. It is provided here for transparency, peer review, and academic reproducibility only.

View-Only Access: You are permitted to view and audit this code.

No Functional Use: Permission is NOT granted to run, execute, or use this code for any personal, academic, or commercial projects.

No Derivatives: You may not modify, adapt, or build upon this code.

No Redistribution: You may not redistribute this code or host it on other platforms.

By accessing this repository, you acknowledge that the logic, methodology, and implementation are the intellectual property of the author. For licensing inquiries or collaboration requests, please contact debangshuchakraborty25@gmail.com.

