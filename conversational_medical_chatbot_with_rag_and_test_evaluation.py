import os
import pandas as pd
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain_openai import AzureChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import numpy as np
import re
import PyPDF2
import json
import pandas as pd
import numpy as np
import torch
from sentence_transformers import util
from dotenv import load_dotenv
SYSTEM_READY = False
load_dotenv()
def visualize_disease_symptom_attribution(symptom_tracker, df_grouped, embedding_model):
    """
    Create a disease–symptom heatmap showing how much each user symptom
    contributes to each disease based on embedding similarity.
    """

    user_symptoms = symptom_tracker.get_all_positive_symptoms()
    if not user_symptoms:
        print("⚠️ No symptoms to visualize yet.")
        return

    symptom_embeds = embedding_model.encode(user_symptoms, convert_to_tensor=True)

    if not symptom_tracker.disease_scores:
        print("⚠️ No disease scores found.")
        return

    top_diseases = [d for d, _ in sorted(symptom_tracker.disease_scores.items(), key=lambda x: x[1], reverse=True)[:5]]

    heatmap_data = []
    for disease in top_diseases:
        row = df_grouped[df_grouped['disease'] == disease]
        if row.empty:
            continue

        disease_sym_embeds = row.iloc[0]['symptom_embedding']

        disease_vector = np.mean(disease_sym_embeds, axis=0, keepdims=True)

        sims = util.cos_sim(symptom_embeds, torch.tensor(disease_vector)).cpu().numpy().flatten()
        heatmap_data.append(sims)

    if not heatmap_data:
        print("⚠️ No heatmap data could be created.")
        return

    heatmap_df = pd.DataFrame(
        np.array(heatmap_data).T,
        index=user_symptoms,
        columns=top_diseases
    )

    



# PDF processing
def extract_pdf_content(pdf_path):
    """Extract text content from PDF"""
    with open(pdf_path, 'rb') as file:
        pdf_reader = PyPDF2.PdfReader(file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def parse_disease_data_from_pdf(pdf_content):
    """Parse complete disease information from PDF including symptoms, risk factors, and threshold values"""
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
            
            risk_factors_match = re.search(
                r'Risk Factors:\s*-\s*(.*?)(?=Diagnostic Criteria:|Threshold Values:|$)',
                disease_content, re.DOTALL
            )
            if risk_factors_match:
                risk_factors_text = risk_factors_match.group(1).strip()
                risk_factors = parse_bullet_points(risk_factors_text)
                disease_info[disease_name]['risk_factors'] = risk_factors
            
            diagnostic_match = re.search(
                r'Diagnostic Criteria:\s*-\s*(.*?)(?=Threshold Values:|Basic Management:|$)',
                disease_content, re.DOTALL
            )
            if diagnostic_match:
                disease_info[disease_name]['diagnostic_criteria'] = diagnostic_match.group(1).strip()
            
            threshold_match = re.search(
                r'Threshold Values:\s*(?:-\s*)?(.*?)(?=Basic Management:|When to Seek|$)',
                disease_content, re.DOTALL
            )
            if threshold_match:
                threshold_text = threshold_match.group(1).strip()
                thresholds = parse_threshold_values(threshold_text)
                disease_info[disease_name]['threshold_values'] = thresholds
    
    return diseases_data, disease_info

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

def parse_threshold_values(text):
    """Parse threshold values with their test names and criteria"""
    thresholds = []
    
    if 'N/A' in text or text.strip() == '-N/A':
        return [{'test_name': 'N/A', 'threshold': 'N/A', 'full_text': 'N/A'}]
    
    lines = re.split(r'[\n-]\s*', text)
    
    for line in lines:
        line = line.strip()
        if not line or len(line) < 5:
            continue
        
        colon_match = re.match(r'([^:]+):\s*(.+)', line)
        if colon_match:
            test_name = colon_match.group(1).strip()
            threshold = colon_match.group(2).strip()
            thresholds.append({
                'test_name': test_name,
                'threshold': threshold,
                'full_text': line
            })
        else:
            thresholds.append({
                'test_name': 'General',
                'threshold': line,
                'full_text': line
            })
    
    return thresholds

def calculate_symptom_weight(symptom):
    """Calculate symptom weight based on severity keywords"""
    weight = 1.0
    if any(keyword in symptom for keyword in ['severe', 'chronic', 'persistent', 'blood', 'fever','recent']):
        weight = 2.0
    elif any(keyword in symptom for keyword in ['mild', 'occasional', 'sometimes']):
        weight = 0.5
    return weight

# Disease data
def create_dataframe_from_pdf(pdf_path):
    """Create dataframe and disease info dictionary from PDF content"""
    pdf_content = extract_pdf_content(pdf_path)
    diseases_data, disease_info = parse_disease_data_from_pdf(pdf_content)
    df = pd.DataFrame(diseases_data)
    return df, disease_info

DISEASE_INFO = {}

# RAG setup
def setup_rag_system_local(pdf_path):
    """Set up RAG system with local sentence-transformer embeddings"""
    try:
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        splits = text_splitter.split_documents(documents)
        
        from langchain_community.embeddings import SentenceTransformerEmbeddings
        embeddings = SentenceTransformerEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
        
        vectorstore = FAISS.from_documents(splits, embeddings)
        return vectorstore
        
    except Exception as e:
        print(f"Local RAG system setup failed: {e}")
        return None

# RAG query processing
def enhance_query_with_rag(user_query, vectorstore, llm):
    """Enhance user query with relevant context from PDF"""
    if vectorstore is None:
        return ""
    
    try:
        relevant_docs = vectorstore.similarity_search(user_query, k=3)
        context = "\n".join([doc.page_content for doc in relevant_docs])
        
        enhanced_prompt = PromptTemplate(
            input_variables=["query", "context"],
            template="""
            Based on the following medical context from authoritative sources:
            
            {context}
            
            User Query: {query}
            
            Extract relevant medical symptoms mentioned in the query, considering the medical context provided.
            Return symptoms as a comma-separated list.
            """
        )
        
        chain = LLMChain(llm=llm, prompt=enhanced_prompt)
        return chain.run(query=user_query, context=context)
    except Exception as e:
        print(f"RAG enhancement failed: {e}")
        return ""

# System setup
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")

pdf_path = "knowledge_base.pdf"

print("Loading PDF and extracting disease data...")
try:
    df, DISEASE_INFO = create_dataframe_from_pdf(pdf_path)
    print(f"✅ Successfully loaded {len(df)} symptom entries")
    print(f"✅ Extracted information for {len(DISEASE_INFO)} diseases")
except Exception as e:
    print(f"❌ Error loading PDF: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print("\nSetting up RAG system...")
try:
    vectorstore = setup_rag_system_local(pdf_path)
    print("✅ RAG system setup complete!")
except Exception as e:
    print(f"⚠️ RAG system setup failed: {e}")
    vectorstore = None

# Azure OpenAI setup
print("\nInitializing Azure OpenAI LLM...")
try:
    llm = AzureChatOpenAI(
        azure_deployment="medicalChatbot",  
        api_version="2024-06-01",  
        temperature=0.3,
        max_tokens=512,
        model='gpt-4o',
        max_retries=2
    )
    print("✅ LLM initialized successfully")
except Exception as e:
    print(f"❌ Error initializing LLM: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

symptom_extraction_prompt = PromptTemplate(
    input_variables=["user_query", "rag_context"],
    template="""
You are a friendly, experienced doctor having a conversation with a patient.

Medical Context: {rag_context}

Patient says: {user_query}

As a doctor, extract ONLY the medical symptoms the patient has mentioned. 
Be precise and use medical terminology when appropriate.
Return symptoms as a comma-separated list.
If no symptoms are mentioned, return "none".

Examples:
- "I have fever and my head hurts" -> "fever, headache"
- "Yes, I have joint pain" -> "joint pain"
- "I feel really tired lately" -> "fatigue"
- "No, I don't have that" -> "none"
"""
)

symptom_chain = LLMChain(llm=llm, prompt=symptom_extraction_prompt)

followup_symptom_prompt = PromptTemplate(
    input_variables=["question", "answer", "symptoms", "top_diseases", "rag_context"],
    template="""
You are a friendly doctor analyzing a patient's response to your question.

Your Question: {question}
Patient's Answer: {answer}
Patient's Current Symptoms: {symptoms}
Suspected Conditions: {top_diseases}

Based on the patient's response, determine what NEW symptoms they've mentioned.

RULES:
1. If patient says "yes" to your question about a symptom, extract that symptom from your question
2. If patient says "no", return "none"
3. If patient mentions additional symptoms, extract those too
4. Be conversational and understanding

Examples:
- Your question: "Are you experiencing any joint pain?" Patient: "Yes" -> "joint pain"
- Your question: "Do you have muscle aches?" Patient: "Yes, especially in my legs" -> "muscle pain"
- Your question: "Any nausea?" Patient: "No" -> "none"
- Patient: "Actually, I also have been vomiting" -> "vomiting"

Return new symptoms as comma-separated list, or "none" if no new symptoms.
"""
)

followup_symptom_chain = LLMChain(llm=llm, prompt=followup_symptom_prompt)

normalization_prompt = PromptTemplate(
    input_variables=["raw_symptoms"],
    template="""
You are a doctor standardizing symptoms for medical records.

Patient mentioned: {raw_symptoms}

Convert these to standard medical terms.

Return ONLY a comma-separated list of standardized medical terms.
"""
)
normalize_chain = LLMChain(llm=llm, prompt=normalization_prompt)

question_generation_prompt = PromptTemplate(
    input_variables=["current_symptoms", "top_diseases", "available_symptoms", "conversation_context"],
    template="""
You are an experienced, friendly doctor conducting a diagnostic interview.

PATIENT'S CURRENT SYMPTOMS: {current_symptoms}
SUSPECTED CONDITIONS: {top_diseases}
AVAILABLE SYMPTOMS TO ASK ABOUT: {available_symptoms}
CONVERSATION CONTEXT: {conversation_context}

Your task:
1. Generate ONE thoughtful, conversational question about a symptom from the available list
2. Choose the most medically relevant symptom to ask about
3. Provide clear medical justification for why this question is important

Format your response as:
QUESTION: [Your conversational question]
SYMPTOM: [The exact symptom you're asking about]
JUSTIFICATION: [Medical reasoning in friendly, understandable terms]

Be warm, professional, and explain why this question helps with diagnosis.
Make the question natural and conversational, not robotic.

Examples:
QUESTION: I'd like to ask about your urination - have you noticed any blood in your urine recently?
SYMPTOM: hematuria
JUSTIFICATION: Blood in urine can be an important early sign of several conditions I'm considering based on your other symptoms. It helps me narrow down the diagnosis and determine the urgency of your condition.
"""
)

question_generation_chain = LLMChain(llm=llm, prompt=question_generation_prompt)

def validate_symptom_against_pdf(symptom, top_diseases, df_grouped):
    """Check if the symptom exists in PDF data for any of the top diseases"""
    for disease in top_diseases:
        disease_row = df_grouped[df_grouped['disease'] == disease]
        if not disease_row.empty:
            disease_symptoms = disease_row.iloc[0]['symptom_clean']
            if symptom in disease_symptoms:
                return True, disease
    return False, None

conversation_memory = ConversationBufferMemory(
    memory_key="chat_history",
    input_key="user_input",
    output_key="assistant_response"
)

# Symptom embeddings
print("\nLoading embedding model...")
try:
    embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    print("✅ Embedding model loaded")
except Exception as e:
    print(f"❌ Error loading embedding model: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print("\nProcessing symptoms and creating embeddings...")
try:
    if len(df) == 0:
        print("❌ No data in dataframe!")
        exit(1)
        
    df["symptom_clean"] = df["symptom"].apply(lambda x: x.strip().lower())
    print(f"✅ Cleaned {len(df)} symptoms")
    
    print("Creating embeddings (this may take a moment)...")
    symptoms_list = df["symptom_clean"].tolist()
    embeddings = []
    batch_size = 100
    
    for i in range(0, len(symptoms_list), batch_size):
        batch = symptoms_list[i:i+batch_size]
        batch_embeddings = embedding_model.encode(batch, convert_to_numpy=True)
        embeddings.extend(batch_embeddings)
        print(f"   Processed {min(i+batch_size, len(symptoms_list))}/{len(symptoms_list)} symptoms...")
    
    df["symptom_embedding"] = embeddings
    print("✅ Created embeddings for all symptoms")
    
    print("\nGrouping symptoms by disease...")
    df_grouped = df.groupby("disease").agg({
        "symptom_clean": list,
        "symptom_embedding": list,
        "weight": list,
        "evidence_source": lambda x: ", ".join(set(x))
    }).reset_index()
    
    print(f"✅ Grouped into {len(df_grouped)} diseases")
    
except Exception as e:
    print(f"❌ Error processing symptoms: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# Symptom tracking
class SymptomTracker:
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
        print(f"✓ Patient confirmed: {symptom}")
    
    def add_negative_symptom(self, symptom):
        """Add a symptom that the user doesn't have"""
        self.negative_symptoms.add(symptom)
        self.asked_symptoms.add(symptom)
        print(f"✗ Patient denied: {symptom}")
        
        self.apply_negative_symptom_impact(symptom)
    
    def apply_negative_symptom_impact(self, denied_symptom):
        """Reduce confidence for diseases that have the denied symptom"""
        global df_grouped
        
        print(f"📉 Analyzing impact of denied symptom: {denied_symptom}")
        
        for _, row in df_grouped.iterrows():
            disease = row["disease"]
            symptoms = row["symptom_clean"]
            weights = row["weight"]
            
            if denied_symptom in symptoms:
                symptom_index = symptoms.index(denied_symptom)
                symptom_weight = weights[symptom_index]
                
                negative_impact = symptom_weight * 0.8
                
                if disease not in self.disease_negative_impact:
                    self.disease_negative_impact[disease] = 0
                self.disease_negative_impact[disease] += negative_impact
                
                print(f"   📊 {disease}: -{negative_impact:.2f} confidence penalty")
    
    def has_been_asked(self, symptom):
        """Check if we've already asked about this symptom"""
        return symptom in self.asked_symptoms
    
    def get_all_positive_symptoms(self):
        """Get all symptoms the user has"""
        return list(self.positive_symptoms)
    
    def add_to_conversation(self, question, answer, justification):
        """Add to conversation history"""
        self.conversation_history.append({
            'question': question,
            'answer': answer,
            'justification': justification,
            'question_number': self.question_count
        })
        self.question_count += 1
    
    def calculate_disease_confidence(self, disease, base_score, matched_symptom_count):
        """Calculate confidence for a specific disease with softer scaling"""
        base_confidence = 1 - np.exp(-0.15 * base_score)
        
        symptom_factor = min(np.log1p(matched_symptom_count) / 4.0, 0.5)
        
        negative_impact = self.disease_negative_impact.get(disease, 0)
        negative_factor = min(0.15 * negative_impact, 0.6)
        
        raw_conf = base_confidence + symptom_factor - negative_factor
        
        confidence = min(raw_conf * 0.9, 0.95)
        confidence = max(confidence, 0.0)
        
        return confidence, negative_impact

    
    def get_disease_confidence_details(self, disease, base_score, matched_symptom_count):
        """Get detailed confidence breakdown for a disease"""
        confidence, negative_impact = self.calculate_disease_confidence(disease, base_score, matched_symptom_count)
        
        return {
            'confidence': confidence,
            'base_score': base_score,
            'matched_symptoms': matched_symptom_count,
            'negative_impact': negative_impact,
            'denied_symptoms': len([s for s in self.negative_symptoms if self._symptom_belongs_to_disease(s, disease)])
        }
    
    def _symptom_belongs_to_disease(self, symptom, disease):
        """Check if a symptom belongs to a specific disease"""
        global df_grouped
        disease_row = df_grouped[df_grouped['disease'] == disease]
        if not disease_row.empty:
            return symptom in disease_row.iloc[0]['symptom_clean']
        return False

# Test tracking
class EnhancedSymptomTracker(SymptomTracker):
    def __init__(self):
        super().__init__()
        self.test_results = {}
        self.diseases_ruled_out_by_tests = set()
        self.test_conversation_history = []
        self.risk_factors_checked = {}
    
    def add_test_result(self, disease, test_name, result, interpretation):
        """Track test results for each disease"""
        if disease not in self.test_results:
            self.test_results[disease] = {}
        self.test_results[disease][test_name] = {
            'result': result,
            'interpretation': interpretation
        }
        
    def rule_out_disease(self, disease, reason):
        """Rule out a disease based on test results"""
        self.diseases_ruled_out_by_tests.add(disease)
        print(f"❌ {disease} ruled out: {reason}")
        
    def add_test_conversation(self, disease, test_name, question, answer, interpretation):
        """Track test-related conversation"""
        self.test_conversation_history.append({
            'disease': disease,
            'test_name': test_name,
            'question': question,
            'answer': answer,
            'interpretation': interpretation
        })
    
    def add_risk_factor(self, disease, risk_factor):
        """Track risk factors for diseases"""
        if disease not in self.risk_factors_checked:
            self.risk_factors_checked[disease] = []
        self.risk_factors_checked[disease].append(risk_factor)

# Symptom matching
    
    
    
    



                
            
            





def enhanced_diagnose(user_input_text, df_grouped, model, symptom_tracker, threshold_sentence=0.55):
    """
    HYBRID diagnosis:
    Combines local (symptom-level) similarity with global (contextual) similarity.
    """
    disease_scores = {}
    matched_symptoms = {}

    for _, row in df_grouped.iterrows():
        disease = row["disease"]
        disease_symptom_embs = np.vstack(row["symptom_embedding"])
        disease_symptom_texts = row["symptom_clean"]

        total_score = 0.0

        for symptom_text in symptom_tracker.positive_symptoms:
            symptom_emb = model.encode(symptom_text, convert_to_numpy=True).reshape(1, -1)

            sim_scores = cosine_similarity(symptom_emb, disease_symptom_embs)[0]
            best_idx = int(np.argmax(sim_scores))
            best_sim = float(sim_scores[best_idx])

            if best_sim >= threshold_sentence:
                matched_symptoms.setdefault(disease, [])
                if disease_symptom_texts[best_idx] not in matched_symptoms[disease]:
                    matched_symptoms[disease].append(disease_symptom_texts[best_idx])
                total_score += best_sim

        disease_scores[disease] = total_score

    if symptom_tracker.positive_symptoms:
        combined_text = " ".join(sorted(symptom_tracker.positive_symptoms))
        patient_emb = model.encode(combined_text, convert_to_numpy=True).reshape(1, -1)

        for _, row in df_grouped.iterrows():
            disease = row["disease"]
            disease_embs = np.vstack(row["symptom_embedding"])
            disease_mean_emb = np.mean(disease_embs, axis=0, keepdims=True)
            global_sim = float(cosine_similarity(patient_emb, disease_mean_emb)[0][0])

            local_score = disease_scores.get(disease, 0.0)
            disease_scores[disease] = 0.7 * global_sim + 0.3 * local_score

    symptom_tracker.disease_scores = disease_scores
    symptom_tracker.matched_symptoms = matched_symptoms

    ranked_diseases = sorted(disease_scores.items(), key=lambda x: x[1], reverse=True)
    return ranked_diseases, matched_symptoms



# Question generation
def generate_llm_question(symptom_tracker, df_grouped):
    """Generate question using LLM with medical justification"""
    
    current_symptoms = symptom_tracker.get_all_positive_symptoms()
    top_diseases = [disease for disease, _ in sorted(symptom_tracker.disease_scores.items(), key=lambda x: x[1], reverse=True)[:3]]
    
    available_symptoms = set()
    for disease in top_diseases:
        disease_row = df_grouped[df_grouped['disease'] == disease]
        if not disease_row.empty:
            disease_symptoms = disease_row.iloc[0]['symptom_clean']
            for symptom in disease_symptoms:
                if not symptom_tracker.has_been_asked(symptom):
                    available_symptoms.add(symptom)
    
    if not available_symptoms:
        for _, row in df_grouped.iterrows():
            for symptom in row['symptom_clean']:
                if not symptom_tracker.has_been_asked(symptom):
                    available_symptoms.add(symptom)
    
    if not available_symptoms:
        return None, None, None
    
    conversation_context = "This is the beginning of our consultation."
    if symptom_tracker.conversation_history:
        recent_history = symptom_tracker.conversation_history[-2:]
        conversation_context = " ".join([f"Previous: {h['question']} -> {h['answer']}" for h in recent_history])
    
    try:
        response = question_generation_chain.run(
            current_symptoms=", ".join(current_symptoms) if current_symptoms else "None reported yet",
            top_diseases=", ".join(top_diseases) if top_diseases else "Gathering initial information",
            available_symptoms=", ".join(list(available_symptoms)[:10]),
            conversation_context=conversation_context
        )
        
        lines = response.strip().split('\n')
        question = None
        symptom = None
        justification = None
        
        for line in lines:
            if line.startswith('QUESTION:'):
                question = line.replace('QUESTION:', '').strip()
            elif line.startswith('SYMPTOM:'):
                symptom = line.replace('SYMPTOM:', '').strip()
            elif line.startswith('JUSTIFICATION:'):
                justification = line.replace('JUSTIFICATION:', '').strip()
        
        if symptom and top_diseases:
            is_valid, disease_found = validate_symptom_against_pdf(symptom, top_diseases, df_grouped)
            if not is_valid:
                all_diseases = df_grouped['disease'].tolist()
                is_valid, disease_found = validate_symptom_against_pdf(symptom, all_diseases, df_grouped)
                
        
        return question, symptom, justification
        
    except Exception as e:
        print(f"Error generating LLM question: {e}")
        return None, None, None

# Test questions
test_question_generation_prompt = PromptTemplate(
    input_variables=["disease", "test_name", "threshold", "test_type"],
    template="""
You are a friendly doctor asking about medical test results.

Disease being evaluated: {disease}
Test: {test_name}
Threshold for diagnosis: {threshold}
Test type: {test_type}

Generate a warm, conversational question asking if the patient has had this test done recently.
If they have, ask them to provide the actual test value (with units).
Make it natural and easy to understand. If it's a complex test, briefly explain what it is.

Format your response as:
QUESTION: [Your conversational question asking if they've had the test AND for the specific value/result]
EXPLANATION: [Brief, friendly explanation if needed]

Examples:
- For CBC/Blood count: "Have you had a recent blood test done? If so, what was your platelet count or hemoglobin level (with the units, like g/dL or K/uL)?"
- For specialized tests: "Have you had a chest X-ray recently? If yes, what were the findings? It's an imaging test that helps us see your lungs."
- For lab values: "Have you had your creatinine level checked? If so, what was the value (in mg/dL)?"
- For symptoms as tests: "Have you been experiencing this symptom for more than 2 weeks? If yes, when did it start?"
"""
)

test_question_chain = LLMChain(llm=llm, prompt=test_question_generation_prompt)

# Test result interpretation
test_interpretation_prompt = PromptTemplate(
    input_variables=["disease", "test_name", "threshold", "patient_response"],
    template="""
You are a friendly doctor interpreting a patient's test results.

Disease being evaluated: {disease}
Test: {test_name}
Threshold for diagnosis: {threshold}
Patient's response: {patient_response}

Analyze if the patient's response meets the threshold criteria.

Return your analysis in this format:
STATUS: [MEETS_THRESHOLD/BELOW_THRESHOLD/UNCLEAR/NOT_DONE]
EXPLANATION: [Brief, friendly explanation]

Guidelines:
- MEETS_THRESHOLD: Patient's value meets the criteria for this disease
- BELOW_THRESHOLD: Patient's value rules out this disease
- UNCLEAR: Cannot determine from the response
- NOT_DONE: Patient hasn't had this test

Examples:
- Threshold: "< 150,000 platelets", Patient: "120,000" → MEETS_THRESHOLD
- Threshold: "≥ 4 ng/mL", Patient: "2.5" → BELOW_THRESHOLD
- Patient: "I don't remember" → UNCLEAR
- Patient: "No, I haven't had that test" → NOT_DONE
"""
)

test_interpretation_chain = LLMChain(llm=llm, prompt=test_interpretation_prompt)

# Test evaluation
def evaluate_test_thresholds_phase2(symptom_tracker, ranked_diseases):
    """Phase 2: Ask about diagnostic test results for top diseases using extracted threshold values"""
    
    print("\n" + "="*70)
    print("📋 PHASE 2: DIAGNOSTIC TEST EVALUATION")
    print("="*70)
    print("\n👨‍⚕️ Doctor: Now I'd like to ask about any recent medical tests you may have had.")
    print("This will help me confirm or rule out certain conditions.\n")
    
    diseases_to_evaluate = [disease for disease, _ in ranked_diseases[:3]]
    final_candidates = []
    
    for disease in diseases_to_evaluate:
        if disease in symptom_tracker.diseases_ruled_out_by_tests:
            continue
        
        if disease not in DISEASE_INFO:
            print(f"⚠️  No disease information found for {disease}")
            final_candidates.append(disease)
            continue
        
        disease_data = DISEASE_INFO[disease]
        threshold_values = disease_data.get('threshold_values', [])
        
        print(f"\n🔬 Evaluating: {disease}")
        
        if not threshold_values or (len(threshold_values) == 1 and threshold_values[0]['test_name'] == 'N/A'):
            print(f"   ℹ️  {disease} doesn't require specific diagnostic tests")
            final_candidates.append(disease)
            continue
        
        disease_still_possible = True
        tests_total = len(threshold_values)
        tests_negative = 0
        
        for threshold in threshold_values:
            test_name = threshold['test_name']
            threshold_value = threshold['threshold']
            full_text = threshold['full_text']
            
            if test_name == 'N/A' or test_name == 'General':
                continue
            
            test_type = "laboratory test"
            if any(word in test_name.lower() for word in ['x-ray', 'ct', 'mri', 'ultrasound', 'imaging']):
                test_type = "imaging test"
            elif any(word in test_name.lower() for word in ['spirometry', 'ekg', 'ecg']):
                test_type = "diagnostic procedure"
            
            try:
                question_response = test_question_chain.run(
                    disease=disease,
                    test_name=test_name,
                    threshold=threshold_value,
                    test_type=test_type
                )
                
                lines = question_response.strip().split('\n')
                question = ""
                explanation = ""
                
                for line in lines:
                    if line.startswith('QUESTION:'):
                        question = line.replace('QUESTION:', '').strip()
                    elif line.startswith('EXPLANATION:'):
                        explanation = line.replace('EXPLANATION:', '').strip()
                
                if explanation:
                    print(f"\n💡 {explanation}")
                
                print(f"\n👨‍⚕️ Doctor: {question}")
                patient_response = input("🗣️  Your response: ")
                
                interpretation_result = test_interpretation_chain.run(
                    disease=disease,
                    test_name=test_name,
                    threshold=threshold_value,
                    patient_response=patient_response
                )
                
                status = None
                explanation = ""
                
                for line in interpretation_result.strip().split('\n'):
                    if line.startswith('STATUS:'):
                        status = line.replace('STATUS:', '').strip()
                    elif line.startswith('EXPLANATION:'):
                        explanation = line.replace('EXPLANATION:', '').strip()
                
                print(f"   💡 {explanation}")
                
                symptom_tracker.add_test_conversation(
                    disease, test_name, question, patient_response, explanation
                )

                
                
                if status == "BELOW_THRESHOLD":
                    tests_negative += 1
                    symptom_tracker.add_test_result(disease, test_name, patient_response, "negative")
                    print(f"   ❌ Test result does not support {disease}")
                    if tests_negative == tests_total:
                        symptom_tracker.rule_out_disease(disease, explanation)
                        disease_still_possible = False
                        break
                elif status == "MEETS_THRESHOLD":
                    symptom_tracker.add_test_result(disease, test_name, patient_response, "positive")
                    print(f"   ✅ Test result supports {disease} diagnosis")
                elif status == "NOT_DONE":
                    print(f"   ℹ️  Test not performed - continuing evaluation")
                else:
                    print(f"   ❓ Unable to interpret test result clearly")
                    
            except Exception as e:
                print(f"Error processing test for {disease}: {e}")
                continue
        
        if disease_still_possible:
            final_candidates.append(disease)
    
    return final_candidates

# Risk factors
risk_factor_prompt = PromptTemplate(
    input_variables=["disease", "risk_factors", "patient_info"],
    template="""
You are a doctor evaluating risk factors for a disease.

Disease: {disease}
Risk factors for this disease: {risk_factors}
Patient information collected so far: {patient_info}

Generate 1-2 important questions about risk factors that haven't been addressed yet.
Make questions conversational and non-judgmental.

Format:
QUESTIONS: [Your questions, separated by |]
FACTORS: [The risk factors being asked about, separated by |]

Example:
QUESTIONS: Can you tell me about your family medical history, particularly any cases of diabetes or heart disease?|Do you smoke or have you smoked in the past?
FACTORS: family history|smoking
"""
)

risk_factor_chain = LLMChain(llm=llm, prompt=risk_factor_prompt)

# Confidence calculation
def calculate_confidence(symptom_tracker):
    """Calculate diagnostic confidence based on multiple factors including negative symptoms"""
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

def display_detailed_assessment(symptom_tracker, ranked_diseases, matched_symptoms):
    """Display detailed assessment with confidence breakdown for each disease"""
    print(f"\n📊 DETAILED DISEASE ASSESSMENT:")
    print("=" * 70)
    
    if not ranked_diseases:
        print("   No diseases identified yet. Continuing assessment...")
        return
    
    overall_confidence = calculate_confidence(symptom_tracker)
    print(f"🎯 Overall Diagnostic Confidence: {overall_confidence:.1%}")
    
    print(f"\n🔍 Top Conditions Analysis:")
    print("-" * 50)
    
    for i, (disease, base_score) in enumerate(ranked_diseases[:3], 1):
        symptoms_matched = matched_symptoms.get(disease, [])
        confidence_details = symptom_tracker.get_disease_confidence_details(
            disease, base_score, len(symptoms_matched)
        )
        
        print(f"\n{i}. {disease}")
        print(f"   📈 Base Score: {base_score:.2f}")
        print(f"   🎯 Confidence: {confidence_details['confidence']:.1%}")
        print(f"   ✅ Similar Symptoms ({len(symptoms_matched)}): {', '.join(symptoms_matched) if symptoms_matched else 'None'}")
        
        denied_for_disease = [s for s in symptom_tracker.negative_symptoms 
                            if symptom_tracker._symptom_belongs_to_disease(s, disease)]
        if denied_for_disease:
            print(f"   ❌ Denied Symptoms ({len(denied_for_disease)}): {', '.join(denied_for_disease)}")
            print(f"   📉 Negative Impact: -{confidence_details['negative_impact']:.2f}")
        else:
            print(f"   ❌ Denied Symptoms: None")
        
        print(f"   🧮 Weight Calculation:")
        print(f"      • Matched symptoms bonus: +{len(symptoms_matched) * 0.15:.2f}")
        print(f"      • Base score factor: +{base_score * 0.1:.2f}")
        if confidence_details['negative_impact'] > 0:
            print(f"      • Denial penalty: -{confidence_details['negative_impact'] * 0.1:.2f}")
        print(f"      • Final confidence: {confidence_details['confidence']:.1%}")

def should_continue_diagnosis(symptom_tracker, question_count, min_questions=10, min_symptoms=4):
    """Enhanced decision making including confidence considerations""" 
    
    if question_count < min_questions:
        return True
    
    disease_scores = symptom_tracker.disease_scores
    matched_symptoms = symptom_tracker.matched_symptoms
    
    if not disease_scores:
        return True
    
    max_symptoms = max(len(symptoms) for symptoms in matched_symptoms.values()) if matched_symptoms else 0
    if max_symptoms < min_symptoms:
        return True
    
    confidence = calculate_confidence(symptom_tracker)
    if confidence < 0.70:  
        return True
    
    top_disease = max(disease_scores.items(), key=lambda x: x[1])[0]
    top_disease_confidence = symptom_tracker.calculate_disease_confidence(
        top_disease, 
        disease_scores[top_disease], 
        len(matched_symptoms.get(top_disease, []))
    )[0]
    
    if top_disease_confidence < 0.7:
        return True
    
    if len(disease_scores) > 1:
        sorted_diseases = sorted(disease_scores.items(), key=lambda x: x[1], reverse=True)
        top_conf = symptom_tracker.calculate_disease_confidence(
            sorted_diseases[0][0], sorted_diseases[0][1], 
            len(matched_symptoms.get(sorted_diseases[0][0], []))
        )[0]
        second_conf = symptom_tracker.calculate_disease_confidence(
            sorted_diseases[1][0], sorted_diseases[1][1], 
            len(matched_symptoms.get(sorted_diseases[1][0], []))
        )[0]
        
    
    if question_count >= 20:
        return False
    
    return False

def normalize_symptoms(symptoms_list):
    """Normalize and deduplicate symptoms"""
    normalized = []
    
    term_mapping = {
        'blood in urine': 'hematuria',
        'difficulty urinating': 'urinary retention',
        'frequent urination': 'urinary frequency',
        'urinary urgency': 'urgency',
        'lower back pain': 'back pain',
        'unintentional weight loss': 'weight loss',
        'tiredness': 'fatigue',
        'pelvic discomfort': 'pelvic pain',
    }
    
    for symptom in symptoms_list:
        symptom_lower = symptom.lower().strip()
        mapped_symptom = term_mapping.get(symptom_lower, symptom_lower)
        if mapped_symptom not in normalized:
            normalized.append(mapped_symptom)
    
    return normalized

# Final diagnosis
final_diagnosis_prompt = PromptTemplate(
    input_variables=["symptoms", "initial_diseases", "test_results", "ruled_out_diseases", "disease_info"],
    template="""
You are an experienced doctor providing a final diagnosis.

Patient's symptoms: {symptoms}
Initial suspected conditions: {initial_diseases}
Test results collected: {test_results}
Conditions ruled out by tests: {ruled_out_diseases}
Disease information: {disease_info}

Based on both symptoms and test results, provide:
1. The most likely diagnosis with confidence level
2. Explanation of why this diagnosis fits best
3. Relevant risk factors to consider
4. Recommended next steps
5. When to seek immediate care

Be warm, professional, and thorough.
"""
)

final_diagnosis_chain = LLMChain(llm=llm, prompt=final_diagnosis_prompt)

# Conversation session
def enhanced_multi_turn_session_with_tests():
    symptom_tracker = EnhancedSymptomTracker()
    
    last_question = None
    last_symptom_asked = None
    last_justification = None
    question_count = 0
    max_questions = 20

    print("🏥 ENHANCED MEDICAL DIAGNOSTIC SYSTEM WITH TEST EVALUATION")
    print("=" * 70)
    print("Hello! I'm your AI medical assistant. I'll help you understand")
    print("your symptoms and may ask about any recent medical tests.")
    print("=" * 70)

    phase1_complete = False
    
    while not phase1_complete:
        if question_count == 0:
            user_query = input(f"\n👨‍⚕️ Doctor: Can you tell me about the symptoms you're experiencing? ")
        else:
            user_query = input(f"\n🗣️  Your response: ")
            
        if user_query.lower() == 'exit':
            print("\n👨‍⚕️ Doctor: Thank you for your time. Please consult with a healthcare professional.")
            return

        rag_context = "No additional context available"
        if vectorstore:
            try:
                docs = vectorstore.similarity_search(user_query, k=2)
                rag_context = "\n".join(d.page_content for d in docs)
            except Exception:
                pass

        if last_question and last_symptom_asked:
            top_names = [d for d, _ in symptom_tracker.disease_scores.items()][:3] if symptom_tracker.disease_scores else []
            extracted_symptoms = followup_symptom_chain.run(
                question=last_question,
                answer=user_query,
                symptoms=", ".join(symptom_tracker.get_all_positive_symptoms()),
                top_diseases=", ".join(top_names),
                rag_context=rag_context
            )
            
            user_answer_lower = user_query.lower().strip()
            if user_answer_lower in ['yes', 'y', 'yeah', 'yep', 'sure', 'definitely']:
                symptom_tracker.add_positive_symptom(last_symptom_asked)
                new_symptoms = [last_symptom_asked]
            elif user_answer_lower in ['no', 'n', 'nope', 'not really', 'nah']:
                symptom_tracker.add_negative_symptom(last_symptom_asked)
                new_symptoms = []
            else:
                if extracted_symptoms.strip().lower() in ["none", "no symptoms", ""]:
                    new_symptoms = []
                else:
                    normalized_output = normalize_chain.run(raw_symptoms=extracted_symptoms)
                    new_symptoms = [
                        s.strip().lower()
                        for s in re.split(r"[,\n]+", normalized_output)
                        if s.strip()
                    ]
                    new_symptoms = normalize_symptoms(new_symptoms)
                    
                    for symptom in new_symptoms:
                        symptom_tracker.add_positive_symptom(symptom)
            
            symptom_tracker.add_to_conversation(last_question, user_query, last_justification)
        else:
            extracted_symptoms = symptom_chain.run(
                user_query=user_query,
                rag_context=rag_context
            )
            
            if extracted_symptoms.strip().lower() in ["none", "no symptoms", ""]:
                new_symptoms = []
            else:
                normalized_output = normalize_chain.run(raw_symptoms=extracted_symptoms)
                new_symptoms = [
                    s.strip().lower()
                    for s in re.split(r"[,\n]+", extracted_symptoms + "," + normalized_output)
                    if s.strip()
                ]
                new_symptoms = normalize_symptoms(new_symptoms)
                
                for symptom in new_symptoms:
                    symptom_tracker.add_positive_symptom(symptom)

        all_text = " ".join(new_symptoms) if new_symptoms else user_query
        ranked_diseases, matched_symptoms = enhanced_diagnose(
            all_text, df_grouped, embedding_model, symptom_tracker
        )
        
        question_count += 1
        
        display_detailed_assessment(symptom_tracker, ranked_diseases, matched_symptoms)
        
        if should_continue_diagnosis(symptom_tracker, question_count) and question_count < max_questions:
            print(f"\n🤔 Let me think about what to ask next...")
            next_question, next_symptom, justification = generate_llm_question(symptom_tracker, df_grouped)
            
            if next_question and next_symptom and justification:
                print(f"\n💡 Medical Reasoning:")
                print(f"   {justification}")
                print(f"\n👨‍⚕️ Doctor: {next_question}")
                
                last_question = next_question
                last_symptom_asked = next_symptom
                last_justification = justification
                continue
            else:
                print("\n👨‍⚕️ Doctor: I think I have enough information about your symptoms.")

                phase1_complete = True
        else:
            phase1_complete = True
    
    print("\n" + "="*70)
    print("📊 PHASE 1 COMPLETE - INITIAL DIAGNOSIS")
    print("="*70)

    try:
        print("\n📊 Visualizing Symptom-to-Disease Influence Map...")
        visualize_disease_symptom_attribution(symptom_tracker, df_grouped, embedding_model)
    except Exception as e:
        print(f"⚠️ Failed to visualize attribution map: {e}")
    
    if ranked_diseases:
        print("\n👨‍⚕️ Doctor: Based on your symptoms, here are the most likely conditions:")
        print("\n🏥 TOP 3 POSSIBLE CONDITIONS:")
        print("-" * 50)
        
        for i, (disease, score) in enumerate(ranked_diseases[:3], 1):
            symptoms_matched = matched_symptoms.get(disease, [])
            confidence_details = symptom_tracker.get_disease_confidence_details(
                disease, score, len(symptoms_matched)
            )
            
            print(f"\n{i}. {disease}")
            print(f"   📊 Likelihood Score: {score:.2f}")
            print(f"   🎯 Confidence: {confidence_details['confidence']:.1%}")
            print(f"   ✅ Matching Symptoms: {', '.join(symptoms_matched) if symptoms_matched else 'None'}")
            
            if disease in DISEASE_INFO:
                risk_factors = DISEASE_INFO[disease].get('risk_factors', [])
                if risk_factors:
                    print(f"   ⚠️  Common Risk Factors: {', '.join(risk_factors[:3])}")
    else:
        print("\n👨‍⚕️ Doctor: I need more information to determine possible conditions.")
    print(f"   • Symptoms Confirmed: {symptom_tracker.get_all_positive_symptoms()}")
    
    print("\n" + "-"*70)
    proceed = input("\n👨‍⚕️ Doctor: To confirm or rule out these conditions, I'd like to ask about any recent medical tests you may have had. Would you like to continue? (yes/no): ")
    
    if proceed.lower() not in ['yes', 'y', 'yeah', 'yep', 'sure']:
        print("\n👨‍⚕️ Doctor: No problem! Please consult with a healthcare professional for proper diagnosis.")
        print("Based on our conversation, the most likely conditions are:")
        for i, (disease, _) in enumerate(ranked_diseases[:3], 1):
            print(f"{i}. {disease}")
        return
    
    print("\n" + "="*70)
    print("📋 PHASE 2: DIAGNOSTIC TEST EVALUATION")
    print("="*70)
    print("\n👨‍⚕️ Doctor: Great! Let me ask about specific tests that can help confirm or rule out these conditions.")
    
    final_candidates = evaluate_test_thresholds_phase2(symptom_tracker, ranked_diseases)
    print(final_candidates)
    print("\n" + "="*70)
    print("📋 FINAL DIAGNOSIS AFTER TEST EVALUATION")
    print("="*70)
    
    if final_candidates:
        disease_info_str = json.dumps({
            disease: DISEASE_INFO.get(disease, {})
            for disease in final_candidates[:3]
        }, indent=2)
        
        test_results_summary = json.dumps(symptom_tracker.test_results, indent=2)
        ruled_out_summary = list(symptom_tracker.diseases_ruled_out_by_tests)
        
        final_diagnosis = final_diagnosis_chain.run(
            symptoms=", ".join(symptom_tracker.get_all_positive_symptoms()),
            initial_diseases=", ".join([d for d, _ in ranked_diseases[:3]]),
            test_results=test_results_summary,
            ruled_out_diseases=", ".join(ruled_out_summary) if ruled_out_summary else "None",
            disease_info=disease_info_str
        )
        
        print(f"\n👨‍⚕️ Doctor: {final_diagnosis}")
        
        most_likely = final_candidates[0]
        print(f"\n🎯 Most Likely Diagnosis: {most_likely}")
        
        print(f"\n📊 Supporting Evidence:")
        print(f"   • Matching symptoms: {', '.join(matched_symptoms.get(most_likely, []))}")
        if most_likely in symptom_tracker.test_results:
            print(f"   • Supporting test results:")
            for test_name, result in symptom_tracker.test_results[most_likely].items():
                print(f"     - {test_name}: {result['result']}")
        
        if most_likely in DISEASE_INFO:
            risk_factors = DISEASE_INFO[most_likely].get('risk_factors', [])
            if risk_factors:
                print(f"\n⚠️  Risk Factors to Consider:")
                for rf in risk_factors[:5]:
                    print(f"   • {rf}")
    else:
        print("\n👨‍⚕️ Doctor: Based on your symptoms and test results, I couldn't identify")
        print("a specific condition with high confidence. This could mean:")
        print("• Your symptoms may be related to a condition not in my knowledge base")
        print("• Additional tests may be needed for a definitive diagnosis")
        print("• Your symptoms might be related to multiple conditions")
    
    # Consultation summary
    print(f"\n📝 Consultation Summary:")
    print("=" * 50)
    print(f"   • Phase 1 - Symptom Questions: {question_count}")
    print(f"   • Symptoms Confirmed: {len(symptom_tracker.get_all_positive_symptoms())}")
    print(f"   • Symptoms Denied: {len(symptom_tracker.negative_symptoms)}")
    print(f"   • Initial Top 3 Diagnoses: {', '.join([d for d, _ in ranked_diseases[:3]])}")
    print(f"   • Phase 2 - Tests Discussed: {len(symptom_tracker.test_conversation_history)}")
    print(f"   • Diseases Ruled Out by Tests: {len(symptom_tracker.diseases_ruled_out_by_tests)}")
    
    if symptom_tracker.diseases_ruled_out_by_tests:
        print(f"\n❌ Conditions Ruled Out by Test Results:")
        for disease in symptom_tracker.diseases_ruled_out_by_tests:
            print(f"   • {disease}")

SYSTEM_READY = True

# Main
if __name__ == "__main__":
    try:
        print("🏥 ENHANCED CONVERSATIONAL MEDICAL DIAGNOSTIC SYSTEM")
        print("=" * 70)
        print("🤖 Features:")
        print("• LLM-powered conversational question generation")
        print("• Medical justification for each question")
        print("• PDF-based symptom validation")
        print("• Friendly, doctor-like interaction")
        print("• Comprehensive consultation summaries")
        print("=" * 70)
        print("\n⚠️  SAFETY NOTICE & MEDICAL DISCLAIMER:")
        print("This AI assessment is for educational purposes only.")
        print("Always consult with qualified healthcare professionals for:")
        print("• Proper medical diagnosis and treatment")
        print("• Interpretation of test results")
        print("• Medical decisions")
        
        
        if len(df) == 0:
            print("❌ Error: No medical data loaded from PDF")
            exit(1)
        
        print("\n🚀 System ready! Starting consultation...")
        
        enhanced_multi_turn_session_with_tests()
        
    except KeyboardInterrupt:
        print("\n\n👋 Doctor: Consultation interrupted. Take care!")
    except Exception as e:
        print(f"\n❌ System error: {e}")
        print("Please check your configuration and try again.")
    finally:
        print("\n🏥 Thank you for using the Medical Diagnostic Assistant!")
        print("Remember: Always consult with healthcare professionals for medical advice.")
        print("\n© 2025 Maliha Tabassum. All rights reserved.")



