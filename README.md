# Medical Chatbot Evaluation Scripts

This folder contains the scripts used for the medical chatbot evaluation workflow.

## 1. Setup

Open a terminal in this folder and run:

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Script-by-script file requirements and outputs

### evaluation_allminiLM.py
Purpose: LLM system evaluation file using local sentence-transformer embeddings.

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
Purpose: baseline machine-learning evaluation using bag-of-words features.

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
Purpose: LLM-style evaluation pipeline using Azure OpenAI embeddings.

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
Purpose: creates physician demographic visualizations and a summary table from the survey spreadsheet.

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
Purpose: used for ML method comparison, ML vs LLM performance visualization, and LLM performance visualization.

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
