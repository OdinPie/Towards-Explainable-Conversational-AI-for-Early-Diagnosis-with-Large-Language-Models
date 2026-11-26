import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# TF-IDF results
tfidf_data = {
    'Model': ['Naive Bayes', 'Logistic Regression', 'SVM', 'Random Forest', 'KNN'],
    'Accuracy': [0.893, 0.893, 0.893, 0.476, 0.202],
    'Precision': [0.903, 0.906, 0.903, 0.514, 0.114],
    'Recall': [0.893, 0.893, 0.893, 0.476, 0.202],
    'F1-Score': [0.878, 0.880, 0.878, 0.441, 0.130]
}

# CountVectorizer results
count_data = {
    'Model': ['Naive Bayes', 'Logistic Regression', 'SVM', 'Random Forest', 'KNN'],
    'Accuracy': [0.857, 0.429, 0.262, 0.357, 0.143],
    'Precision': [0.870, 0.530, 0.407, 0.564, 0.052],
    'Recall': [0.857, 0.429, 0.262, 0.357, 0.143],
    'F1-Score': [0.836, 0.391, 0.235, 0.347, 0.070]
}

tfidf_df = pd.DataFrame(tfidf_data)
count_df = pd.DataFrame(count_data)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
x = np.arange(len(tfidf_df['Model']))
width = 0.2

plt.bar(x - 1.5*width, tfidf_df['Accuracy'], width, label='Accuracy')
plt.bar(x - 0.5*width, tfidf_df['Precision'], width, label='Precision')
plt.bar(x + 0.5*width, tfidf_df['Recall'], width, label='Recall')
plt.bar(x + 1.5*width, tfidf_df['F1-Score'], width, label='F1-Score')

plt.xlabel('Models')
plt.ylabel('Performance')
plt.title('ML Model Performance with TF-IDF')
plt.xticks(x, tfidf_df['Model'], rotation=45)
plt.legend()
plt.ylim(0, 1)

plt.subplot(1, 2, 2)
x = np.arange(len(count_df['Model']))
width = 0.2

plt.bar(x - 1.5*width, count_df['Accuracy'], width, label='Accuracy')
plt.bar(x - 0.5*width, count_df['Precision'], width, label='Precision')
plt.bar(x + 0.5*width, count_df['Recall'], width, label='Recall')
plt.bar(x + 1.5*width, count_df['F1-Score'], width, label='F1-Score')

plt.xlabel('Models')
plt.ylabel('Performance')
plt.title('ML Model Performance with CountVectorizer')
plt.xticks(x, count_df['Model'], rotation=45)
plt.legend()
plt.ylim(0, 1)

plt.tight_layout()
plt.savefig('ML_LLM_Performance_Comparison.png', dpi=300)
plt.show()

# LLM accuracy comparison
import matplotlib.pyplot as plt




models = [

    "Naive Bayes with TF-IDF",

    "Naive Bayes with CountVectorizer",

    "LLM (Top-1 Accuracy)",

    "LLM (Top-3 Accuracy)"

]



accuracy = [0.89,0.85,0.90, 1.00]




colors = ['#69a3c9', '#ffb06a', '#b394e5', '#76c072']




plt.figure(figsize=(7.78, 4.67))



bars = plt.bar(

    models,

    accuracy,

    color=colors,

    edgecolor='black',

    linewidth=0.8,

    width=0.6

)




plt.title("Accuracy Comparison: ML Models vs LLM",

          fontsize=14,

          fontweight='bold')



plt.ylabel("Accuracy", fontsize=11)




plt.xticks(rotation=20, ha='right', fontsize=9)




plt.ylim(0, 1.12)




for bar, value in zip(bars, accuracy):

    plt.text(

        bar.get_x() + bar.get_width() / 2,

        value + 0.02,

        f"{value:.3f}",

        ha='center',

        va='bottom',

        fontsize=10

    )



plt.tight_layout()
plt.savefig('ML_LLM_Performance.png', dpi=300)
plt.show()


import matplotlib.pyplot as plt

import numpy as np




metrics = [

    "Top-1 Accuracy",

    "Top-3 Accuracy",

    "Precision",

    "Recall",

    "F1-Score"

]



values = [90.3, 100.0, 85.8, 88.0, 86.1]




errors = [9.5, 0.0, 10.5, 9.4, 10.4] 




colors = [

    "#5b9be0",

    "#82d97c",

    "#ffb86b",

    "#b392e3",

    "#ff7f83"

]




plt.figure(figsize=(7.4, 3.98))



bars = plt.bar(

    metrics,

    values,

    color=colors,

    edgecolor='black',

    linewidth=0.8,

    yerr=errors,

    capsize=5,

    error_kw=dict(ecolor='black', lw=1.2)

)




plt.title(

    "Cross-Validation Performance Metrics",

    fontsize=13,

    fontweight='bold'

)

plt.ylabel("Performance (%)")




plt.ylim(0, 120)




plt.grid(axis='y', linestyle='--', alpha=0.3)




plt.xticks(rotation=30, ha='right', fontsize=9)




for bar, value in zip(bars, values):

    plt.text(

        bar.get_x() + bar.get_width() / 2,

        value + 2,

        f"{value:.1f}%",

        ha='center',

        va='bottom',

        fontsize=9,

        fontweight='bold'

    )




ax = plt.gca()

ax.spines['top'].set_visible(False)

ax.spines['right'].set_visible(False)



plt.tight_layout()
plt.savefig('LLM_Performance.png', dpi=300)
plt.show()