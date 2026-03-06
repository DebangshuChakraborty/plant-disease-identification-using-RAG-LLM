# Copyright (c) 2026 Debangshu Chakraborty. All rights reserved.
# Provided for academic review/reproducibility only. No unauthorized use permitted.

# ==============================================================================
# Plant disease identification using RAG-LLM
# ==============================================================================


# --- 2. Imports ---
import os
import json
import re
import time
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import faiss
from datasets import load_dataset
from transformers import CLIPProcessor, CLIPModel
from groq import Groq
from dotenv import load_dotenv
from tqdm.auto import tqdm
from difflib import SequenceMatcher
from PIL import Image
from sentence_transformers import CrossEncoder

# --- 3. API Configuration ---
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if GROQ_API_KEY is None or "YOUR_GROQ_API_KEY_HERE" in GROQ_API_KEY:
    raise ValueError("Groq API Key not found. Please create the file and add your key.")
else:
    groq_client = Groq(api_key=GROQ_API_KEY)
    print("✅ Groq client configured successfully.")

# --- 4. Model and Dataset Configuration ---
RETRIEVAL_MODEL_ID = "openai/clip-vit-large-patch14"
GENERATION_MODEL_ID = "llama-3.3-70b-versatile" # Using the powerful model is key for the fallback

# --- 5. RAG Parameters ---
MAX_TEST_SAMPLES = 20
NUM_SHOTS = 5
NUM_CANDIDATES_TO_RETRIEVE = 100

# --- 6. File Paths for DUAL Knowledge Bases ---
# Knowledge Base 1 (Local Plant-Doc)
KB1_FAISS_PATH = "models/plant-doc_train_full_kb.index"
KB1_INFO_PATH = "models/plant-doc_train_full_index_to_info.json"
KB1_LABELS_PATH = "models/plant-doc_train_labels.json" # We'll save the labels list here

# Knowledge Base 2 (PlantVillage)
KB2_FAISS_PATH = "models/Plant-Diseases-PlantVillage-Dataset_full_kb.index"
KB2_INFO_PATH = "models/Plant-Diseases-PlantVillage-Dataset_full_index_to_info.json"

# --- 7. Device Setup ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Using device: {DEVICE}")

# ==============================================================================
# Helper Functions
# ==============================================================================
def normalize_text(t: str) -> str:
    if t is None: return ""
    t = str(t).lower().replace('_', ' ').replace('(', '').replace(')', '')
    t = re.sub(r'[^a-z0-9\s]', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip()
    return t

def best_match_candidate(pred_text: str, candidates: list):
    norm_pred = normalize_text(pred_text)
    best_score, best_candidate = -1.0, None
    for c in candidates:
        norm_c = normalize_text(c)
        if len(norm_c) > 3 and norm_c in norm_pred:
             return c, 1.0 # Prioritize substring matches
        score = SequenceMatcher(None, norm_pred, norm_c).ratio()
        if score > best_score:
            best_score, best_candidate = score, c
    return best_candidate, best_score

def embed_images(image_batch, model, processor):
    inputs = processor(images=image_batch, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        image_features = model.get_image_features(**inputs)
    return image_features.cpu().numpy()

print("✅ Helper functions defined.")


# ==============================================================================
# Build KB1 if it doesn't exist (from './plant-doc/train')
# This section is assumed to be correct and is condensed for brevity.
# Ensure your local files are built correctly before running the evaluation.
# ==============================================================================
if not (os.path.exists(KB1_FAISS_PATH) and os.path.exists(KB1_INFO_PATH) and os.path.exists(KB1_LABELS_PATH)):
    print(f"⏳ Knowledge base 1 not found. Please run the build script first.")
else:
    print(f"✅ Knowledge base 1 files found.")


# ==============================================================================
# Run RAG Evaluation with DYNAMIC PROMPTING
# ==============================================================================

print("\n⚙️ Loading models and DUAL knowledge bases for inference...")

retrieval_model = CLIPModel.from_pretrained(RETRIEVAL_MODEL_ID).to(DEVICE)
processor = CLIPProcessor.from_pretrained(RETRIEVAL_MODEL_ID)

index1 = faiss.read_index(KB1_FAISS_PATH)
with open(KB1_INFO_PATH, 'r') as f: info1 = json.load(f)
with open(KB1_LABELS_PATH, 'r') as f: kb1_labels_list = json.load(f)
kb1_map = {int(k): v for k, v in info1.items()}
print(f"✅ Loaded KB1 (Plant-Doc) with {index1.ntotal} vectors.")

index2 = faiss.read_index(KB2_FAISS_PATH)
with open(KB2_INFO_PATH, 'r') as f: info2 = json.load(f)
kb2_map = {int(k): v for k, v in info2.items()}
kb2_dataset_info = load_dataset("BrandonFors/Plant-Diseases-PlantVillage-Dataset", split='train')
kb2_labels_list = kb2_dataset_info.features["label"].names
del kb2_dataset_info
print(f"✅ Loaded KB2 (PlantVillage) with {index2.ntotal} vectors.")

print("Loading test data from local folder './data/test/'...")
image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
data_dir = Path("./data/test")
local_dataset = []
for image_path in tqdm(data_dir.rglob('*'), desc="Scanning local test images"):
    if image_path.suffix.lower() in image_extensions:
        local_dataset.append({"image": Image.open(image_path).convert("RGB"), "label": image_path.parent.name})
print(f"✅ Loaded {len(local_dataset)} test images.")

unique_labels = set(item['label'] for item in local_dataset)
disease_candidates = sorted([label.replace('___', ' ').replace('_', ' ') for label in unique_labels])
print(f"Found {len(disease_candidates)} unique disease candidates.")

random.seed(42)
random.shuffle(local_dataset)
# test_subset = local_dataset[:MAX_TEST_SAMPLES]
test_subset = local_dataset

print("\n🚀 Starting cross-dataset RAG evaluation with DYNAMIC PROMPTING...")
results = []
cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

for item in tqdm(test_subset, desc="Running RAG Queries"):
    query_image = item["image"]
    true_label_full = item["label"]
    true_disease = true_label_full.replace('___', ' ').replace('_', ' ')
    query_plant_name = true_label_full.split('___')[0].lower().replace('_', ' ')

    query_embedding = embed_images([query_image], retrieval_model, processor)
    faiss.normalize_L2(query_embedding)
    
    scores1, indices1 = index1.search(query_embedding, NUM_CANDIDATES_TO_RETRIEVE)
    scores2, indices2 = index2.search(query_embedding, NUM_CANDIDATES_TO_RETRIEVE)

    all_retrieved_items = []
    for score, idx in zip(scores1[0], indices1[0]):
        all_retrieved_items.append({'score': score, 'label': kb1_labels_list[kb1_map[int(idx)]['label_id']]})
    for score, idx in zip(scores2[0], indices2[0]):
        all_retrieved_items.append({'score': score, 'label': kb2_labels_list[kb2_map[int(idx)]['label_id']]})
    
    all_retrieved_items.sort(key=lambda x: x['score'], reverse=True)

    # REVISED LOGIC: Filter for relevant species first
    relevant_context_examples = []
    seen_labels = set()
    for retrieved in all_retrieved_items:
        retrieved_label = retrieved['label']
        retrieved_plant = retrieved_label.split('___')[0].lower().replace('_', ' ')
        
        if query_plant_name in retrieved_plant:
            clean_label = retrieved_label.replace('___', ' ').replace('_', ' ')
            if clean_label not in seen_labels:
                relevant_context_examples.append(clean_label)
                seen_labels.add(clean_label)

    relevant_disease_candidates = sorted([d for d in disease_candidates if normalize_text(d).startswith(normalize_text(query_plant_name))])
    candidate_list_str = ", ".join(f"'{d}'" for d in relevant_disease_candidates)

    # DYNAMIC PROMPT SELECTION
    # If we found at least 2 good examples, use the context-based prompt.
    if len(relevant_context_examples) >= 2:
        context_str = ", ".join(f"'{d}'" for d in relevant_context_examples[:NUM_SHOTS])
        system_prompt = (
            "You are an expert plant pathologist. Your task is to select the single most likely disease from a candidate list, "
            "relying heavily on the high-quality visual context provided. Your response MUST BE ONLY the full name of the disease and nothing else."
        )
        user_prompt = (
            f"Context from visually similar '{query_plant_name}' plants: {context_str}. "
            f"From the following candidate list, which is the most likely diagnosis for the new leaf? "
            f"Candidates: {candidate_list_str}."
        )
    else:
        # Fallback prompt if context is poor
        context_str = "No relevant visual context found."
        system_prompt = (
            "You are an expert plant pathologist acting as a pure classifier. The visual context provided was unreliable. "
            "Your task is to identify the most likely condition for the specified plant from the given list of candidates based on your general knowledge. "
            "Your response MUST BE ONLY the full name of the disease/condition and nothing else."
        )
        user_prompt = (
            f"The visual context was not helpful. What is the most likely diagnosis for a '{query_plant_name}' leaf "
            f"from the following list of possibilities? Candidates: {candidate_list_str}."
        )

    try:
        chat_completion = groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model=GENERATION_MODEL_ID,
            temperature=0.0,
            max_tokens=100,
        )
        response_text = chat_completion.choices[0].message.content.strip().replace('.', '')
        predicted_disease, _ = best_match_candidate(response_text, disease_candidates)
    except Exception as e:
        print(f"An API error occurred: {e}")
        response_text, predicted_disease = f"API_ERROR: {e}", "ERROR"

    is_correct = (normalize_text(predicted_disease) == normalize_text(true_disease))
    was_in_context = normalize_text(true_disease) in [normalize_text(e) for e in relevant_context_examples]

    print(f"\n  Ground Truth   : {true_disease}")
    print(f"  Query Plant    : {query_plant_name}")
    print(f"  Context Sent   : {context_str}")
    print(f"  LLM Response   : '{response_text}'")
    print(f"  Predicted      : {predicted_disease}")
    print(f"  Correct        : {'✅ Yes' if is_correct else '❌ No'}")
    print(f"  In Context     : {'✅ Yes' if was_in_context else '❌ No'}")
    print("-" * 25)

    results.append({
        "Ground Truth": true_disease, "Predicted": predicted_disease,
        "Groq Output": response_text, "Correct": "✅ Yes" if is_correct else "❌ No",
        "In Context": "✅ Yes" if was_in_context else "❌ No", "Context": context_str
    })
    time.sleep(1.0) # Increased delay for the larger model

print("✅ Evaluation complete.")

# ==============================================================================
# Report Results
# ==============================================================================
df = pd.DataFrame(results)
accuracy = (df['Correct'] == '✅ Yes').sum() / len(df) if not df.empty else 0.0

pd.set_option('display.max_rows', 100)
pd.set_option('display.max_colwidth', None)

print("\n\n--- Groq RAG Cross-Dataset Evaluation Results ---")
print(f"Knowledge Base: Merged from './plant-doc/train' and PlantVillage")
print(f"Test Set: Local PC Directory './data/test'")
print("-" * 50)
print(df[["Ground Truth", "Predicted", "Correct", "In Context", "Context", "Groq Output"]])

print("\n--- Final Summary ---")
print(f"Samples tested: {len(df)}")
print(f"Correct predictions: {(df['Correct'] == '✅ Yes').sum()}")
print(f"Accuracy: {accuracy:.2%}")


# Copyright (c) 2026 Debangshu Chakraborty. All rights reserved.
# Provided for academic review/reproducibility only. No unauthorized use permitted.