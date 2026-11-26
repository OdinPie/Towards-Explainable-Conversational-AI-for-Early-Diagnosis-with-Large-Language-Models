# Towards Explainable Conversational AI for Early Diagnosis with Large Language Models

This folder contains the LLM-based medical diagnostic chatbot system described in the accompanying manuscript, along with scripts for evaluating it. The evaluation workflow includes LLM-based diagnostic evaluation using two embedding models (All-MiniLM-L6-v2 and text-embedding-ada-002), traditional machine learning baselines, physician survey analysis, and performance visualization.

## 1. Setup

Open a terminal in this folder and run:

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Script-by-script file requirements and outputs

### conversational_medical_chatbot_with_rag_and_test_evaluation.py
Purpose: Runs an interactive, terminal-based medical chatbot that uses retrieval-augmented generation (RAG) over a PDF knowledge base. It gathers symptoms through a multi-turn conversation, suggests possible conditions, and can ask about diagnostic tests before producing a consultation summary. This is an educational prototype, not a medical diagnostic tool.

Required input files and configuration:
- `knowledge_base.pdf` — used both to extract disease and symptom information and to build the local FAISS retrieval index. 
- Azure OpenAI credentials in a `.env` file:

  ```dotenv
  AZURE_OPENAI_API_KEY=your-api-key
  AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
  ```

- An Azure OpenAI deployment named `medicalChatbot`, as configured in the script.

Run:

```powershell
python conversational_medical_chatbot_with_rag_and_test_evaluation.py
```

The script downloads/loads the `sentence-transformers/all-MiniLM-L6-v2` embedding model as needed and runs the conversation in the terminal. It does not write a consultation result file.

Dependencies: The packages used by this script, including LangChain, `langchain-community`, `langchain-openai`, `langchain-text-splitters`, `faiss-cpu`, `sentence-transformers`, `torch`, `scikit-learn`, `PyPDF2`, and `python-dotenv`, are already listed in `requirements.txt`. Install them with the setup command above.

### evaluation_allminiLM.py
Purpose: Runs the full LLM-based diagnostic evaluation using All-MiniLM-L6-v2 as the local sentence-transformer embedding model. Performs 5-fold cross-validation across all ablation configurations, varying parameters including minimum symptoms, maximum questions, similarity threshold, and scoring weights, to assess their individual effect on diagnostic accuracy and conversational behaviour.

Required input files:
- knowledge_base.pdf
- patient_cases.json

Run:

```powershell
python evaluation_allminiLM.py
```

Creates:
- ablation_scoring_weights.csv

### ml_evaluation.py
Purpose: Evaluates five traditional machine learning classifiers (Naive Bayes, Logistic Regression, SVM, Random Forest, KNN) as baselines for comparison against the LLM-based system. Features are extracted using both TF-IDF and CountVectorizer representations, allowing direct comparison of feature extraction methods alongside classifier performance.

Required input files:
- knowledge_base.pdf
- patient_cases.json

Run:

```powershell
python ml_evaluation.py
```

Creates:
- vectorizer_comparison.csv

### evaluation_ada.py
Purpose: Replicates the LLM-based diagnostic evaluation pipeline using OpenAI's text-embedding-ada-002 model via Azure OpenAI as the embedding backend. Produces ablation results under the same configuration space as evaluation_allminiLM.py, enabling a direct comparison between local and API-based embedding models on diagnostic accuracy and parameter sensitivity.

Required input files:
- knowledge_base.pdf
- patient_cases.json

Run:

```powershell
python evaluation_ada.py
```

Creates:
- ablation_study_results_with_scer.csv
- threshold_cv_results_conversational.csv
- ablation_scoring_weights.csv

Note:
- This script uses Azure OpenAI settings inside the file, so those values must be configured before running it.


### physician_demographics_and_table.py
Purpose: Processes physician survey response data to generate demographic visualizations and a structured summary table. Produces pie charts for specialty and experience distributions, a Likert-scale chart summarising physician ratings of the diagnostic system, and an aggregated summary spreadsheet for reporting in the manuscript.

Required input files:
- physician_survey_responses.xlsx

Run:

```powershell
python physician_demographics_and_table.py
```

Creates:
- physician_specialty_pie.png
- physician_specialty_pie.svg
- physician_experience_pie.png
- physician_likert_chart.png
- physician_likert_chart.svg
- physician_experience_pie.svg
- physician_survey_summary_table.xlsx

- ![Placeholder for physician_specialty_pie.png](./figures/physician_specialty_pie.png)
- ![Placeholder for physician_experience_pie.png](./figures/physician_experience_pie.png)
- ![Placeholder for physician_experience_pie.png](./figures/physician_likert_chart.png)

### plot_visualization.py
Purpose: Generates publication-ready performance comparison figures from hard-coded evaluation results. Produces bar charts comparing traditional ML models against each other and against the LLM-based system across accuracy, precision, recall, and F1-score, as well as a standalone LLM performance visualization with error bars.

Required input files:
- No external data files are required; it uses hard-coded values.

Run:

```powershell
python plot_visualization.py
```

Creates:
- ML_LLM_Performance_Comparison.png
- ML_LLM_Performance.png

- ![Placeholder for ML_LLM_Performance_Comparison.png](./figures/ML_LLM_Performance.png)
- ![Placeholder for ML_Performance.png](./figures/ML_Comparison.png)
- ![Placeholder for LLM_Performance.png](./figures/LLM_Performance.png)


## 3. Notes

- Run the scripts from this folder so that all relative file paths resolve correctly.
- If a script fails with a file-not-found error, check that the required input file exists in the same directory.
- If you are using evaluation_ada.py, make sure the Azure OpenAI configuration inside the script is set correctly before execution.
