# enhanced_evaluation_with_questions.py

import os
import pandas as pd
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_openai import AzureOpenAIEmbeddings
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import warnings
import re
import PyPDF2
import time
warnings.filterwarnings('ignore')

# ==================== PDF Processing Functions ====================
def extract_pdf_content(pdf_path):
    """Extract text content from PDF"""
    with open(pdf_path, 'rb') as file:
        pdf_reader = PyPDF2.PdfReader(file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def parse_bullet_points(text):
    """Parse bullet-pointed text into a list"""
    items = []
    bullet_items = re.split(r'[-•]\s*', text)
    
    for item in bullet_items:
        item = item.strip().rstrip('.')
        if not item or len(item) < 3:
            continue
        
        and_parts = re.split(r'\s+and\s+', item, flags=re.IGNORECASE)
        
        for part in and_parts:
            comma_parts = re.split(r'[,;]\s*', part)
            
            for subitem in comma_parts:
                subitem = subitem.strip().lower()
                if len(subitem) >= 3:
                    subitem = re.sub(r'\s+(that|which|may|can|often|sometimes|usually)\s+.*', '', subitem)
                    subitem = re.sub(r'\s*\([^)]*\)\s*', '', subitem)
                    subitem = subitem.strip()
                    
                    if subitem:
                        items.append(subitem)
    
    return items

def calculate_symptom_weight(symptom):
    """Calculate symptom weight based on severity keywords"""
    weight = 1.0
    if any(keyword in symptom for keyword in ['severe', 'chronic', 'persistent', 'blood', 'fever','recent']):
        weight = 2.0
    elif any(keyword in symptom for keyword in ['mild', 'occasional', 'sometimes']):
        weight = 0.5
    return weight

def parse_disease_data_from_pdf(pdf_content):
    """Parse complete disease information from PDF"""
    diseases_data = []
    disease_info = {}
    
    disease_sections = re.split(r'Disease Name:\s*([^\n]+)', pdf_content)[1:]
    
    for i in range(0, len(disease_sections), 2):
        if i + 1 < len(disease_sections):
            disease_name = disease_sections[i].strip()
            disease_content = disease_sections[i + 1]
            
            disease_info[disease_name] = {
                'symptoms': [],
                'risk_factors': [],
                'threshold_values': [],
                'diagnostic_criteria': ''
            }
            
            symptoms_match = re.search(
                r'Symptoms:\s*-\s*(.*?)(?=Risk Factors:|Diagnostic Criteria:|$)',
                disease_content, re.DOTALL
            )
            if symptoms_match:
                symptoms_text = symptoms_match.group(1).strip()
                symptoms = parse_bullet_points(symptoms_text)
                disease_info[disease_name]['symptoms'] = symptoms
                
                for symptom in symptoms:
                    weight = calculate_symptom_weight(symptom)
                    diseases_data.append({
                        'disease': disease_name,
                        'symptom': symptom,
                        'weight': weight,
                        'evidence_source': 'PDF Medical Guidelines'
                    })
    
    return diseases_data, disease_info

def create_dataframe_from_pdf(pdf_path):
    """Create dataframe and disease info dictionary from PDF content"""
    pdf_content = extract_pdf_content(pdf_path)
    diseases_data, disease_info = parse_disease_data_from_pdf(pdf_content)
    df = pd.DataFrame(diseases_data)
    return df, disease_info

# ==================== Symptom Tracker with Question Logic ====================
class EnhancedSymptomTracker:
    def __init__(self):
        self.positive_symptoms = set()
        self.negative_symptoms = set()
        self.asked_symptoms = set()
        self.disease_scores = {}
        self.matched_symptoms = {}
        self.disease_confidence = {}
        self.disease_negative_impact = {}
        self.conversation_history = []
        self.question_count = 0
    
    def add_positive_symptom(self, symptom):
        """Add a symptom that the user has"""
        self.positive_symptoms.add(symptom)
        self.asked_symptoms.add(symptom)
    
    def add_negative_symptom(self, symptom):
        """Add a symptom that the user doesn't have"""
        self.negative_symptoms.add(symptom)
        self.asked_symptoms.add(symptom)
        self.apply_negative_symptom_impact(symptom)
    
    def apply_negative_symptom_impact(self, denied_symptom):
        """Reduce confidence for diseases that have the denied symptom"""
        # This will be populated during diagnosis
        pass
    
    def has_been_asked(self, symptom):
        """Check if we've already asked about this symptom"""
        return symptom in self.asked_symptoms
    
    def get_all_positive_symptoms(self):
        """Get all symptoms the user has"""
        return list(self.positive_symptoms)
    
    def calculate_disease_confidence(self, disease, base_score, matched_symptom_count, df_grouped):
        """Calculate confidence for a specific disease with softer scaling"""
        # Base confidence from matched symptom relevance
        base_confidence = 1 - np.exp(-0.15 * base_score)
        
        # Symptom count influence
        symptom_factor = min(np.log1p(matched_symptom_count) / 4.0, 0.5)
        
        # Negative symptom penalty
        negative_impact = self.disease_negative_impact.get(disease, 0)
        negative_factor = min(0.15 * negative_impact, 0.6)
        
        # Combine with dampening
        raw_conf = base_confidence + symptom_factor - negative_factor
        
        # Apply overall soft cap
        confidence = min(raw_conf * 0.9, 0.95)
        confidence = max(confidence, 0.0)
        
        return confidence

# ==================== Diagnostic System with Question Simulation ====================
class ConversationalDiagnosticSystem:
    def __init__(self, pdf_path):
        """Initialize the diagnostic system"""
        print("📄 Initializing Diagnostic System...")
        
        self.df, self.disease_info = create_dataframe_from_pdf(pdf_path)
        print(f"✅ Loaded {len(self.df)} symptom entries from PDF")
        
        # Load embedding model
        os.environ["AZURE_OPENAI_API_KEY"] = "YOUR_AZURE_OPENAI_API_KEY"  # Replace with your actual key
        os.environ["AZURE_OPENAI_EMBEDDING_ENDPOINT"] = "YOUR_AZURE_OPENAI_EMBEDDING_ENDPOINT"  # Replace with your actual endpoint 
        
    
        self.embedding_model = AzureOpenAIEmbeddings(
        azure_endpoint=os.environ["AZURE_OPENAI_EMBEDDING_ENDPOINT"],
        azure_deployment="text-embedding-ada-002",  # replace with your deployed embedding model name
        api_version="2024-06-01"
        )
        
        self._process_symptoms()
                # --- PRECOMPUTE STATIC DISEASE MATRICES (no behavior change) ---
        self.disease_mats = {}          # disease -> np.array of shape (n_symptoms, dim)
        self.disease_means = {}         # disease -> np.array of shape (1, dim)
        self.disease_symptom_texts = {} # disease -> list[str], canonical symptom texts

        for _, row in self.df_grouped.iterrows():
            disease = row["disease"]
            embs = np.vstack(row["symptom_embedding"])            # same vstack you did every turn
            self.disease_mats[disease] = embs                     # reuse later as-is
            self.disease_means[disease] = np.mean(embs, axis=0, keepdims=True)  # same mean as before
            self.disease_symptom_texts[disease] = row["symptom_clean"]


        # Build a lookup dictionary for faster access
        self.symptom_embeddings = {}

        for _, row in self.df.iterrows():
            symptom_clean = row["symptom_clean"]
            emb = np.array(row["symptom_embedding"])
            self.symptom_embeddings[symptom_clean] = emb

        
    def _process_symptoms(self):
        """Process symptoms and create embeddings"""
        print("📄 Processing symptoms and creating embeddings...")
        
        self.df["symptom_clean"] = self.df["symptom"].apply(lambda x: x.strip().lower())
        
        symptoms_list = self.df["symptom_clean"].tolist()
        embeddings = self.embedding_model.embed_documents(symptoms_list)
        self.df["symptom_embedding"] = list(embeddings)
        
        self.df_grouped = self.df.groupby("disease").agg({
            "symptom_clean": list,
            "symptom_embedding": list,
            "weight": list,
            "evidence_source": lambda x: ", ".join(set(x))
        }).reset_index()
        
        print(f"✅ Processed {len(self.df_grouped)} diseases")
    
    def normalize_symptoms(self, symptoms_list):
        """Normalize symptoms using comprehensive synonym mapping"""
        symptom_synonyms = {
            'fever': ['high temperature', 'pyrexia', 'feeling hot', 'hot and sweating'],
            'headache': ['head pain', 'head is throbbing', 'aching head', 'head hurts'],
            'cough': ['coughing', 'persistent cough', 'dry cough', 'coughing a lot'],
            'fatigue': ['tiredness', 'exhaustion', 'feeling tired', 'tired'],
            'nausea': ['feeling sick', 'queasy', 'feeling like vomiting', 'sick to my stomach'],
            'vomiting': ['throwing up', 'vomit', 'being sick'],
            'diarrhea': ['loose stools', 'watery stools', 'loose motions'],
            'jaundice': ['yellow eyes', 'yellowing of eyes', 'yellow skin', 'skin turning yellow'],
            'chills': ['feeling cold', 'cold and shivering', 'shivering'],
            'muscle pain': ['myalgia', 'body aches', 'muscle aches', 'aches all over', 'myalgias'],
            'joint pain': ['aching joints', 'arthritis pain'],
            'chest pain': ['pain in chest', 'chest discomfort'],
            'shortness of breath': ['short of breath', 'difficulty breathing', 'dyspnea'],
            'weight loss': ['losing weight', 'unintentional weight loss'],
            'night sweats': ['sweating at night'],
            'abdominal pain': ['stomach pain', 'belly pain', 'cramping in stomach'],
            'back pain': ['lower back pain', 'pain shooting to my back', 'pain radiating to back'],
            'loss of appetite': ['not feeling hungry', 'no appetite', 'anorexia'],
        }
        
        normalized = []
        for symptom in symptoms_list:
            symptom_lower = symptom.lower().strip()
            
            found_standard = False
            for standard_term, synonyms in symptom_synonyms.items():
                if symptom_lower == standard_term or symptom_lower in synonyms:
                    if standard_term not in normalized:
                        normalized.append(standard_term)
                    found_standard = True
                    break
            
            if not found_standard and symptom_lower not in normalized:
                normalized.append(symptom_lower)
                
        return normalized
    
    def enhanced_diagnose(self, symptom_tracker, threshold=0.55):
        """
        HYBRID diagnosis (optimized, same logic):
        - Local: cosine(patient_positive_symptom, disease_symptom)
        - Global: cosine(encode(' '.join(positives)), mean(disease_symptom_embeddings))
        """
        disease_scores = {}
        matched_symptoms = {}

        # --- Encode all patient positives ONCE (same embeddings, fewer calls) ---
        pos_symptoms = list(symptom_tracker.positive_symptoms)
        if pos_symptoms:
            pos_embs = np.asarray(
                self.embedding_model.embed_documents(pos_symptoms)
            )
 # always a NumPy array
        else:
            # Empty array with same embedding dimension
            first_dim = next(iter(self.disease_means.values())).shape[1]
            pos_embs = np.empty((0, first_dim))

        # --- 1) Local (per-symptom) similarity scoring (vectorized) ---
        for disease, disease_symptom_embs in self.disease_mats.items():
            total_score = 0.0

            if pos_embs.size > 0:
                # cosine for all patient symptoms vs all disease symptoms, at once
                sim_matrix = cosine_similarity(pos_embs, disease_symptom_embs)            # (S, N_sym)
                best_idx = np.argmax(sim_matrix, axis=1)                                  # (S,)
                best_sim = sim_matrix[np.arange(sim_matrix.shape[0]), best_idx]           # (S,)

                disease_symptom_texts = self.disease_symptom_texts[disease]
                for s_idx, sim in enumerate(best_sim):
                    sim_val = float(sim)
                    if sim_val >= threshold:
                        canon = disease_symptom_texts[int(best_idx[s_idx])]
                        matched_symptoms.setdefault(disease, [])
                        if canon not in matched_symptoms[disease]:
                            matched_symptoms[disease].append(canon)
                        total_score += sim_val

            disease_scores[disease] = total_score

        # --- 2) Global (patient combined text vs disease mean) — original definition preserved ---
        if pos_symptoms:
            combined_text = " ".join(sorted(pos_symptoms))  # determinism only; same content
            patient_emb = np.asarray(
                self.embedding_model.embed_query(combined_text)
            ).reshape(1, -1)

            for disease, disease_mean_emb in self.disease_means.items():
                global_sim = float(cosine_similarity(patient_emb, disease_mean_emb)[0][0])
                local_score = disease_scores.get(disease, 0.0)
                disease_scores[disease] = 0.7 * global_sim + 0.3 * local_score

        # --- 3) Write back to tracker so downstream confidence uses fresh state ---
        symptom_tracker.disease_scores = disease_scores
        symptom_tracker.matched_symptoms = matched_symptoms

        # --- 4) Rank and return ---
        ranked_diseases = sorted(disease_scores.items(), key=lambda x: x[1], reverse=True)
        return ranked_diseases, matched_symptoms

    
    def select_next_question(self, symptom_tracker):
        """Select the most relevant symptom to ask about next"""
        top_diseases = [disease for disease, _ in sorted(
            symptom_tracker.disease_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:3]]
        
        if not top_diseases:
            top_diseases = self.df_grouped['disease'].tolist()[:5]
        
        # Collect candidate symptoms from top diseases
        candidate_symptoms = {}
        for disease in top_diseases:
            disease_row = self.df_grouped[self.df_grouped['disease'] == disease]
            if not disease_row.empty:
                symptoms = disease_row.iloc[0]['symptom_clean']
                weights = disease_row.iloc[0]['weight']
                
                for symptom, weight in zip(symptoms, weights):
                    if not symptom_tracker.has_been_asked(symptom):
                        if symptom not in candidate_symptoms:
                            candidate_symptoms[symptom] = 0
                        candidate_symptoms[symptom] += weight
        
        if not candidate_symptoms:
            return None
        
        # Select symptom with highest cumulative weight
        best_symptom = max(candidate_symptoms.items(), key=lambda x: x[1])[0]
        return best_symptom
    
    def should_continue_diagnosis(self, symptom_tracker, question_count, 
                              min_questions, min_symptoms, 
                              confidence_threshold, max_questions):
        """
        Enhanced decision making that properly uses ablation parameters.
        Returns True if the diagnostic loop should continue.
        """
        # Stop if we've hit the maximum questions
        if question_count >= max_questions:
            return False
        
        # Always ask at least min_questions first
        if question_count < min_questions:
            return True

        disease_scores = symptom_tracker.disease_scores
        matched_symptoms = symptom_tracker.matched_symptoms

        # If no disease score yet, continue asking
        if not disease_scores:
            return True

        # Check if we have enough confirmed symptoms
        max_symptoms = max(len(symptoms) for symptoms in matched_symptoms.values()) if matched_symptoms else 0
        if max_symptoms < min_symptoms:
            return True

        # Calculate confidence dynamically
        confidence = self.calculate_overall_confidence(symptom_tracker)

        # If overall confidence is below threshold, continue
        if confidence < confidence_threshold:
            return True

        # ✅ If none of the above conditions require continuing, stop here
        return False

    
    def calculate_overall_confidence(self, symptom_tracker):
        """Calculate overall diagnostic confidence"""
        disease_scores = symptom_tracker.disease_scores
        matched_symptoms = symptom_tracker.matched_symptoms
        
        if not disease_scores:
            return 0.0
        
        top_disease, top_score = max(disease_scores.items(), key=lambda x: x[1])
        symptom_count = len(matched_symptoms.get(top_disease, []))
        
        sorted_scores = sorted(disease_scores.values(), reverse=True)
        if len(sorted_scores) > 1 and sorted_scores[1] > 0:
            margin = (sorted_scores[0] - sorted_scores[1]) / sorted_scores[0]
        else:
            margin = 1.0
        
        negative_impact = symptom_tracker.disease_negative_impact.get(top_disease, 0)
        negative_penalty = min(negative_impact * 0.05, 0.5)
        
        confidence = (symptom_count * 0.10) + (margin * 0.25) + (top_score * 0.12) - negative_penalty
        confidence = np.tanh(confidence) * 0.9
        
        return confidence

# ==================== Testing System with Question Simulation ====================
class ConversationalDiagnosticTester:
    def __init__(self, diagnostic_system, patient_cases, 
                 min_questions, min_symptoms, 
                 confidence_threshold, max_questions,
                 similarity_threshold):
        """Initialize the testing system"""
        self.diagnostic_system = diagnostic_system
        self.patient_cases = patient_cases
        self.results = []
        self.min_questions = min_questions
        self.min_symptoms = min_symptoms
        self.confidence_threshold = confidence_threshold
        self.max_questions = max_questions
        self.similarity_threshold = similarity_threshold
        
    def simulate_conversation(self, case):
        """Simulate a conversational diagnostic session for a patient case"""
        true_disease = case['disease']
        patient_symptoms_raw = case['symptoms']
        
        # Normalize patient symptoms
        patient_symptoms = self.diagnostic_system.normalize_symptoms(patient_symptoms_raw)
        patient_symptoms_set = set(patient_symptoms)
        
        # Initialize symptom tracker
        symptom_tracker = EnhancedSymptomTracker()
        
        # Start only with a small subset of symptoms (simulate partial knowledge)
        initial_symptoms = patient_symptoms[:max(1, self.min_symptoms // 2)]
        for symptom in initial_symptoms:
            symptom_tracker.add_positive_symptom(symptom)

        
        # Initial diagnosis
        ranked_diseases, matched_symptoms = self.diagnostic_system.enhanced_diagnose(
            symptom_tracker, 
            threshold=self.similarity_threshold
        )
        
        question_count = 0
        questions_asked = []
        
        # Conversational loop
        while self.diagnostic_system.should_continue_diagnosis(
            symptom_tracker, question_count,
            min_questions=self.min_questions,
            min_symptoms=self.min_symptoms,
            confidence_threshold=self.confidence_threshold,
            max_questions=self.max_questions
        ):
            # Select next symptom to ask about
            next_symptom = self.diagnostic_system.select_next_question(symptom_tracker)
            
            if next_symptom is None:
                break
            
            # Simulate patient response
            if next_symptom in patient_symptoms_set:
                # Patient has this symptom
                symptom_tracker.add_positive_symptom(next_symptom)
                response = "yes"
            else:
                # Patient doesn't have this symptom
                symptom_tracker.add_negative_symptom(next_symptom)
                response = "no"
            
            questions_asked.append({
                'symptom': next_symptom,
                'response': response
            })
            
            # Re-run diagnosis with updated information
            ranked_diseases, matched_symptoms = self.diagnostic_system.enhanced_diagnose(
                symptom_tracker,
                threshold=self.similarity_threshold
            )
            
            question_count += 1
        
        # Final results
        top_1 = ranked_diseases[0][0] if ranked_diseases else None
        top_3 = [disease for disease, _ in ranked_diseases[:3]]
        
        is_top_1_correct = top_1 == true_disease
        is_top_3_correct = true_disease in top_3
        
        # Calculate extra symptoms (symptoms matched but not in patient's list)
        matched_for_true_disease = matched_symptoms.get(true_disease, [])
        extra_symptoms = [s for s in matched_for_true_disease if s not in patient_symptoms_set]
        
        result = {
            'true_disease': true_disease,
            'patient_symptoms': patient_symptoms,
            'predictions': ranked_diseases,
            'top_1': top_1,
            'top_3': top_3,
            'is_top_1_correct': is_top_1_correct,
            'is_top_3_correct': is_top_3_correct,
            'questions_asked': questions_asked,
            'question_count': question_count,
            'positive_symptoms': list(symptom_tracker.positive_symptoms),
            'negative_symptoms': list(symptom_tracker.negative_symptoms),
            'matched_symptoms': matched_for_true_disease,
            'extra_symptoms': extra_symptoms,
            'extra_symptom_count': len(extra_symptoms),
            'confidence_score': ranked_diseases[0][1] if ranked_diseases else 0
        }
        
        return result
    
    def run_all_tests(self):
        """Run diagnostic tests on all patient cases"""
        print(f"🔄 Running diagnostic tests with parameters:")
        print(f"   • min_questions={self.min_questions}")
        print(f"   • min_symptoms={self.min_symptoms}")
        print(f"   • confidence_threshold={self.confidence_threshold}")
        print(f"   • max_questions={self.max_questions}")
        print(f"   • similarity_threshold={self.similarity_threshold}")
        
        self.results = []
        for i, case in enumerate(self.patient_cases):
            result = self.simulate_conversation(case)
            self.results.append(result)
            
            if (i + 1) % 10 == 0:
                print(f"   Processed {i+1}/{len(self.patient_cases)} cases...")
        
        print(f"✅ Completed testing on {len(self.patient_cases)} cases")
        return self.results
    
    def calculate_metrics(self):
        """Calculate comprehensive evaluation metrics"""
        if not self.results:
            print("❌ No test results available. Run tests first.")
            return {}
        
        # Basic accuracy metrics
        top_1_correct = sum(1 for r in self.results if r['is_top_1_correct'])
        top_3_correct = sum(1 for r in self.results if r['is_top_3_correct'])
        total_cases = len(self.results)
        
        top_1_accuracy = top_1_correct / total_cases
        top_3_accuracy = top_3_correct / total_cases
        
        # Multi-class metrics
        y_true = [r['true_disease'] for r in self.results]
        y_pred = [r['top_1'] if r['top_1'] is not None else 'Unknown' for r in self.results]
        
        precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
        recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        
        # Question statistics
        avg_questions = np.mean([r['question_count'] for r in self.results])
        
        metrics = {
            'total_cases': total_cases,
            'top_1_correct': top_1_correct,
            'top_3_correct': top_3_correct,
            'top_1_accuracy': top_1_accuracy,
            'top_3_accuracy': top_3_accuracy,
            'precision_macro': precision,
            'recall_macro': recall,
            'f1_macro': f1,
            'avg_questions_asked': avg_questions,
            # 'disease_metrics': self._calculate_per_disease_metrics()
        }
        
        return metrics
    
    def calculate_scer(self):
        """
        Calculate per-case Symptom Co-confirmation Error Rate (SCER)
        and print the overall average across all patient cases.
        SCER per case = (# confirmed symptoms not in ground truth) / (# confirmed symptoms) × 100
        """
        if not self.results:
            print("❌ No test results available. Run tests first.")
            return 0.0

        scer_values = []

        for result in self.results:
            true_symptoms = set(result["patient_symptoms"])
            confirmed_symptoms = set(result["positive_symptoms"])

            if not confirmed_symptoms:
                continue

            false_confirmed = confirmed_symptoms - true_symptoms
            scer = len(false_confirmed) / len(confirmed_symptoms) * 100
            scer_values.append(scer)

        avg_scer = np.mean(scer_values) if scer_values else 0.0

        print("\n" + "=" * 80)
        print("🔍 SYMPTOM CO-CONFIRMATION ERROR ANALYSIS (SCER)")
        print("=" * 80)
        print(f"Average per-case SCER: {avg_scer:.2f}%")

        return avg_scer


    
    def print_detailed_results(self, metrics):
        """Print comprehensive test results"""
        print("\n" + "="*80)
        print("📊 CONVERSATIONAL DIAGNOSTIC SYSTEM EVALUATION RESULTS")
        print("="*80)
        
        print(f"\n🎯 OVERALL PERFORMANCE:")
        print(f"   • Total Test Cases: {metrics['total_cases']}")
        print(f"   • Top-1 Accuracy: {metrics['top_1_accuracy']:.1%} ({metrics['top_1_correct']}/{metrics['total_cases']})")
        print(f"   • Top-3 Accuracy: {metrics['top_3_accuracy']:.1%} ({metrics['top_3_correct']}/{metrics['total_cases']})")
        
        print(f"\n📈 CLASSIFICATION METRICS:")
        print(f"   • Precision (Macro): {metrics['precision_macro']:.3f}")
        print(f"   • Recall (Macro): {metrics['recall_macro']:.3f}")
        print(f"   • F1-Score (Macro): {metrics['f1_macro']:.3f}")
        
        print(f"\n💬 CONVERSATION STATISTICS:")
        print(f"   • Average Questions Asked: {metrics['avg_questions_asked']:.2f}")
        

# ==================== Ablation Study Runner ====================
def run_ablation_study(pdf_path, json_path):
    print("\n" + "="*80)
    print("🔬 ABLATION STUDY: Decision Logic Thresholds (with SCER)")
    print("="*80)

    with open(json_path, 'r') as f:
        patient_cases = json.load(f)
    print(f"✅ Loaded {len(patient_cases)} patient cases")

    # Ablation configurations
    ablation_configs = [
        {'name': 'Baseline',  'min_questions': 10, 'min_symptoms': 8, 'confidence': 0.00, 'max_questions': 20, 'similarity_threshold': 0.55},
        {'name': 'MaxQ=10',   'min_questions': 10, 'min_symptoms': 8, 'confidence': 0.00, 'max_questions': 10, 'similarity_threshold': 0.55},
        {'name': 'MaxQ=15',   'min_questions': 10, 'min_symptoms': 8, 'confidence': 0.00, 'max_questions': 15, 'similarity_threshold': 0.55},
        {'name': 'MinS=2',    'min_questions': 10, 'min_symptoms': 2, 'confidence': 0.00, 'max_questions': 20, 'similarity_threshold': 0.55},
        {'name': 'MinS=4',    'min_questions': 10, 'min_symptoms': 4, 'confidence': 0.00, 'max_questions': 20, 'similarity_threshold': 0.55},
        {'name': 'MinS=6',    'min_questions': 10, 'min_symptoms': 6, 'confidence': 0.00, 'max_questions': 20, 'similarity_threshold': 0.55},
        {'name': 'Sim=0.45',  'min_questions': 10, 'min_symptoms': 8, 'confidence': 0.00, 'max_questions': 20, 'similarity_threshold': 0.45},
        {'name': 'Sim=0.65',  'min_questions': 10, 'min_symptoms': 8, 'confidence': 0.00, 'max_questions': 20, 'similarity_threshold': 0.65},
        {'name': 'Sim=0.75',  'min_questions': 10, 'min_symptoms': 8, 'confidence': 0.00, 'max_questions': 20, 'similarity_threshold': 0.75},
        {'name': 'Sim=0.85',  'min_questions': 10, 'min_symptoms': 8, 'confidence': 0.00, 'max_questions': 20, 'similarity_threshold': 0.85},
    ]

    ablation_results = []

    for config in ablation_configs:
        print(f"\n{'='*60}")
        print(f"Testing Configuration: {config['name']}")
        print(f"{'='*60}")

        # ⏱️ Start timing
        start_time = time.time()

        # Build & run system
        diagnostic_system = ConversationalDiagnosticSystem(pdf_path)

        tester = ConversationalDiagnosticTester(
            diagnostic_system,
            patient_cases,
            min_questions=config['min_questions'],
            min_symptoms=config['min_symptoms'],
            confidence_threshold=config['confidence'],
            max_questions=config['max_questions'],
            similarity_threshold=config['similarity_threshold']
        )

        _ = tester.run_all_tests()
        metrics = tester.calculate_metrics()
        avg_scer = tester.calculate_scer()

        # ⏱️ End timing
        end_time = time.time()
        avg_latency = (end_time - start_time) / len(patient_cases)

        ablation_results.append({
            'config_name': config['name'],
            'min_questions': config['min_questions'],
            'min_symptoms': config['min_symptoms'],
            'confidence_threshold': config['confidence'],
            'max_questions': config['max_questions'],
            'similarity_threshold': config['similarity_threshold'],
            'top_1_accuracy': metrics['top_1_accuracy'],
            'top_3_accuracy': metrics['top_3_accuracy'],
            'precision': metrics['precision_macro'],
            'recall': metrics['recall_macro'],
            'f1_score': metrics['f1_macro'],
            'avg_questions': metrics['avg_questions_asked'],
            'avg_latency_seconds': avg_latency
        })

    # Display ablation results with SCER column
    print("\n" + "="*100)
    print("📊 ABLATION STUDY RESULTS SUMMARY (with SCER)")
    print("="*100)

    df = pd.DataFrame(ablation_results)
    # Choose a clear column order for display
    cols = [
        'config_name', 'min_questions', 'min_symptoms', 'confidence_threshold',
        'max_questions', 'similarity_threshold',
        'top_1_accuracy', 'top_3_accuracy', 'precision', 'recall', 'f1_score',
        'avg_questions', 'avg_latency_seconds'
    ]
    df = df[cols]
    print("\n" + df.to_string(index=False))

    # Save results
    df.to_csv("ablation_study_results_with_scer.csv", index=False)
    print("\n✅ Saved results to 'ablation_study_results_with_scer.csv'")

    return ablation_results


# ==================== Cross-Validation with Multiple Thresholds ====================
def run_threshold_cv_sweep(pdf_path, json_path, n_folds=5):
    """Run cross-validation sweep across similarity thresholds"""
    print("\n" + "="*80)
    print("🔬 CROSS-VALIDATION THRESHOLD SWEEP")
    print("="*80)
    
    # Load system and data
    diagnostic_system = ConversationalDiagnosticSystem(pdf_path)
    
    with open(json_path, 'r') as f:
        patient_cases = json.load(f)
    print(f"✅ Loaded {len(patient_cases)} patient cases")
    
    thresholds = np.arange(0.50, 1.01, 0.05)
    threshold_results = []
    
    for threshold in thresholds:
        print(f"\n{'='*60}")
        print(f"Testing Similarity Threshold = {threshold:.2f}")
        print(f"{'='*60}")
        
        # Run cross-validation for this threshold
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        patient_cases_array = np.array(patient_cases, dtype=object)
        
        fold_metrics = []
        
        for fold_idx, (train_idx, test_idx) in enumerate(kf.split(patient_cases_array)):
            print(f"   Processing Fold {fold_idx + 1}/{n_folds}...")
            
            test_cases = patient_cases_array[test_idx].tolist()
            
            tester = ConversationalDiagnosticTester(
                diagnostic_system, 
                test_cases,
                min_questions=10,
                min_symptoms=8,
                confidence_threshold=00.00,
                max_questions=20,
                similarity_threshold=threshold
            )
            
            results = tester.run_all_tests()
            metrics = tester.calculate_metrics()
            
            fold_metrics.append(metrics)
        
        # Calculate average metrics across folds
        avg_top1 = np.mean([m['top_1_accuracy'] for m in fold_metrics])
        avg_top3 = np.mean([m['top_3_accuracy'] for m in fold_metrics])
        avg_precision = np.mean([m['precision_macro'] for m in fold_metrics])
        avg_recall = np.mean([m['recall_macro'] for m in fold_metrics])
        avg_f1 = np.mean([m['f1_macro'] for m in fold_metrics])
        avg_questions = np.mean([m['avg_questions_asked'] for m in fold_metrics])
        
        threshold_results.append({
            'Threshold': round(threshold, 2),
            'Top-1 Accuracy': round(avg_top1, 3),
            'Top-3 Accuracy': round(avg_top3, 3),
            'Precision': round(avg_precision, 3),
            'Recall': round(avg_recall, 3),
            'F1': round(avg_f1, 3),
            'Avg Questions': round(avg_questions, 2),
        })
    
    # Display results
    print("\n" + "="*100)
    print("📊 THRESHOLD CROSS-VALIDATION RESULTS")
    print("="*100)
    
    df = pd.DataFrame(threshold_results)
    print("\n" + df.to_string(index=False))
    
    # Save results
    df.to_csv("threshold_cv_results_conversational.csv", index=False)
    print("\n✅ Saved results to 'threshold_cv_results_conversational.csv'")
    
    return threshold_results

# ==================== Hybrid Scoring Ablation Study ====================
def run_scoring_ablation(pdf_path, json_path):
    """
    Ablation on (global vs local) scoring weights inside enhanced_diagnose().
    This directly affects disease ranking → accuracy.
    """
    print("\n" + "="*80)
    print("🔬 ABLATION: Global vs Local Similarity Weighting")
    print("="*80)

    with open(json_path, 'r') as f:
        patient_cases = json.load(f)

    configs = [
        {"name": "Local_Only", "G": 0.0, "L": 1.0},
        {"name": "Global_Only", "G": 1.0, "L": 0.0},
        {"name": "Hybrid_70_30", "G": 0.7, "L": 0.3},   # your default
        {"name": "Hybrid_50_50", "G": 0.5, "L": 0.5},
    ]

    results_list = []

    # Monkey patch target line inside the diagnostic class
    original_method = ConversationalDiagnosticSystem.enhanced_diagnose

    for cfg in configs:
        print(f"\n--- Testing {cfg['name']}  (G={cfg['G']}  L={cfg['L']}) ---")

        def patched_diagnose(self, symptom_tracker, threshold=0.55):
            # Copy-paste your enhanced_diagnose, but modify only the final scoring line
            disease_scores = {}
            matched_symptoms = {}

            pos_symptoms = list(symptom_tracker.positive_symptoms)
            if pos_symptoms:
                pos_embs = np.asarray(
                    self.embedding_model.embed_documents(pos_symptoms)
                )
            else:
                first_dim = next(iter(self.disease_means.values())).shape[1]
                pos_embs = np.empty((0, first_dim))

            # Local scoring (same as your code)
            for disease, disease_symptom_embs in self.disease_mats.items():
                total_score = 0.0
                if pos_embs.size > 0:
                    sim_matrix = cosine_similarity(pos_embs, disease_symptom_embs)
                    best_idx = np.argmax(sim_matrix, axis=1)
                    best_sim = sim_matrix[np.arange(sim_matrix.shape[0]), best_idx]
                    disease_symptom_texts = self.disease_symptom_texts[disease]

                    for s_idx, sim in enumerate(best_sim):
                        if float(sim) >= threshold:
                            canon = disease_symptom_texts[int(best_idx[s_idx])]
                            matched_symptoms.setdefault(disease, [])
                            if canon not in matched_symptoms[disease]:
                                matched_symptoms[disease].append(canon)
                            total_score += float(sim)

                disease_scores[disease] = total_score

            # Global scoring (same as your code)
            if pos_symptoms:
                combined_text = " ".join(sorted(pos_symptoms))
                patient_emb = np.asarray(
                    self.embedding_model.embed_query(combined_text)
                ).reshape(1, -1)

                for disease, disease_mean_emb in self.disease_means.items():
                    global_sim = float(cosine_similarity(patient_emb, disease_mean_emb)[0][0])
                    local_score = disease_scores[disease]

                    # >>> ONLY THIS LINE IS DIFFERENT <<<
                    disease_scores[disease] = cfg["G"] * global_sim + cfg["L"] * local_score

            symptom_tracker.disease_scores = disease_scores
            symptom_tracker.matched_symptoms = matched_symptoms

            ranked = sorted(disease_scores.items(), key=lambda x: x[1], reverse=True)
            return ranked, matched_symptoms

        # Patch method
        ConversationalDiagnosticSystem.enhanced_diagnose = patched_diagnose

        # Build system & test
        diagnostic_system = ConversationalDiagnosticSystem(pdf_path)
        tester = ConversationalDiagnosticTester(
            diagnostic_system,
            patient_cases,
            min_questions=10,
            min_symptoms=8,
            confidence_threshold=0.0,
            max_questions=20,
            similarity_threshold=0.55,
        )

        tester.run_all_tests()
        metrics = tester.calculate_metrics()

        results_list.append({
            "name": cfg["name"],
            "G_weight": cfg["G"],
            "L_weight": cfg["L"],
            "top_1_accuracy": metrics["top_1_accuracy"],
            "top_3_accuracy": metrics["top_3_accuracy"],
            "precision": metrics["precision_macro"],
            "recall": metrics["recall_macro"],
            "f1_score": metrics["f1_macro"],
            "avg_questions": metrics["avg_questions_asked"],
        })

    # Restore original function
    ConversationalDiagnosticSystem.enhanced_diagnose = original_method

    # Print summary
    print("\n" + "="*100)
    print("📊 SCORING WEIGHT ABLATION SUMMARY")
    print("="*100)

    df = pd.DataFrame(results_list)
    print(df.to_string(index=False))

    df.to_csv("ablation_scoring_weights.csv", index=False)
    print("\n✅ Saved results to ablation_scoring_weights.csv")

    return results_list

# ==================== Main Execution ====================
def main():
    """Main execution function"""
    PDF_PATH = "knowledge_base.pdf"
    JSON_PATH = "patient_cases.json"
    
    print("🏥 ENHANCED CONVERSATIONAL MEDICAL DIAGNOSTIC EVALUATION")
    print("="*80)
    
    # Option 1: Run single configuration test
    print("\n" + "="*60)
    print("Option 1: Single Configuration Test")
    print("="*60)
    
    diagnostic_system = ConversationalDiagnosticSystem(PDF_PATH)
    
    with open(JSON_PATH, 'r') as f:
        patient_cases = json.load(f)
    print(f"✅ Loaded {len(patient_cases)} patient cases")
    
    # Run with baseline configuration
    tester = ConversationalDiagnosticTester(
        diagnostic_system, 
        patient_cases,
        min_questions=10,
        min_symptoms=8,
        confidence_threshold=00.00,
        max_questions=20,
        similarity_threshold=0.55
    )
    
    results = tester.run_all_tests()
    metrics = tester.calculate_metrics()
    tester.print_detailed_results(metrics)
    
    # Option 2: Run ablation study
    print("\n" + "="*60)
    print("Option 2: Ablation Study")
    print("="*60)
    ablation_results = run_ablation_study(PDF_PATH, JSON_PATH)

    print("\n" + "="*60)
    print("Option 3: Scoring Weight Ablation")
    print("="*60)
    run_scoring_ablation(PDF_PATH, JSON_PATH)

    

    # Option 3: Run threshold CV sweep
    # print("\n" + "="*60)
    # print("Option 3: Threshold Cross-Validation Sweep")
    # print("="*60)
    # threshold_results = run_threshold_cv_sweep(PDF_PATH, JSON_PATH, n_folds=5)

if __name__ == "__main__":
    main()