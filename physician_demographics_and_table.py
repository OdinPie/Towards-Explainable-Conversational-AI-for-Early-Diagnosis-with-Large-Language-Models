

import re
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SPREADSHEET_PATH = "physician_survey_responses.xlsx"
df = pd.read_excel(SPREADSHEET_PATH)

# ============================================================
# FIGURE 1: SPECIALTY DISTRIBUTION (PIE CHART)
# ============================================================
specialty = df.iloc[:, 0].astype(str).str.strip().replace("nan", np.nan)
n_specialty = specialty.notna().sum()
spec_counts = specialty.value_counts().sort_values(ascending=False)

colors1 = ["#2166ac", "#67a9cf", "#92c5de", "#d1e5f0", "#f7f7f7"]
fig1, ax1 = plt.subplots(figsize=(6, 6))
wedges, texts, autotexts = ax1.pie(
    spec_counts.values,
    labels=spec_counts.index,
    autopct=lambda p: f"{p:.1f}%",
    colors=colors1[: len(spec_counts)],
    startangle=90,
    wedgeprops={"edgecolor": "white", "linewidth": 1},
)
for t in autotexts:
    t.set_fontsize(9)
    t.set_color("black")
ax1.set_title(f"Specialty Distribution (n={n_specialty})", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("physician_specialty_pie.png", dpi=300, bbox_inches="tight")
plt.savefig("physician_specialty_pie.svg", bbox_inches="tight")
plt.close(fig1)

# ============================================================
# FIGURE 2: CLINICAL EXPERIENCE DISTRIBUTION (PIE CHART)
# ============================================================
experience = df.iloc[:, 1].astype(str).str.strip()
n_experience = len(experience)
exp_counts = experience.value_counts().sort_values(ascending=False)

colors2 = ["#b2182b", "#ef8a62", "#fddbc7"]
fig2, ax2 = plt.subplots(figsize=(6, 6))
wedges, texts, autotexts = ax2.pie(
    exp_counts.values,
    labels=exp_counts.index,
    autopct=lambda p: f"{p:.1f}%",
    colors=colors2[: len(exp_counts)],
    startangle=90,
    wedgeprops={"edgecolor": "white", "linewidth": 1},
)
for t in autotexts:
    t.set_fontsize(9)
    t.set_color("black")
ax2.set_title(f"Clinical Experience Distribution (n={n_experience})", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("physician_experience_pie.png", dpi=300, bbox_inches="tight")
plt.savefig("physician_experience_pie.svg", bbox_inches="tight")
plt.close(fig2)

print(f"Figures saved. Specialty n={n_specialty}, Experience n={n_experience}")


# ============================================================
# FIGURE 3: Likert Diverging Stacked Bar Chart
# ============================================================

LIKERT_COL_START = 2   # first Likert question column (0-indexed) -> "Q1"
LIKERT_COL_COUNT = 18  # number of Likert items (Q1..Q18)
 
# ---------- 1. LOAD DATA & RENAME LIKERT COLUMNS BY POSITION ----------
df = pd.read_excel(SPREADSHEET_PATH)
 
likert_items = [f"Q{i}" for i in range(1, LIKERT_COL_COUNT + 1)]
rename_map = {df.columns[LIKERT_COL_START + i]: likert_items[i] for i in range(LIKERT_COL_COUNT)}
df = df.rename(columns=rename_map)
 
print("=== Mapped columns ===")
for orig, short in rename_map.items():
    print(f"{short}: {orig.splitlines()[0][:70]}...")
 
# ---------- 2. PARSE "N — label" STRINGS INTO NUMBERS ----------
def to_score(val):
    if pd.isna(val):
        return np.nan
    m = re.match(r"\s*(\d)", str(val))
    return int(m.group(1)) if m else np.nan
 
for item in likert_items:
    df[item] = df[item].apply(to_score)
 
item_titles = {
    "Q1": "Relevance of follow-up questions",
    "Q2": "Confirmed vs. denied symptom distinction",
    "Q3": "Multi-turn conversation coherence",
    "Q4": "Progressive, meaningful questioning",
    "Q5": "Usefulness of symptom display",
    "Q6": "Usefulness of top-3 disease + confidence display",
    "Q7": "Logic/justification of explanations",
    "Q8": "Symptom registration & retention accuracy",
    "Q9": "Plausibility of top disease predictions",
    "Q10": "Appropriateness of recommended tests",
    "Q11": "Incorporation of test results into diagnosis",
    "Q12": "Reasonableness of final diagnosis",
    "Q13": "Appropriateness of management recommendations",
    "Q14": "Avoidance of unsafe/misleading recommendations",
    "Q15": "Trustworthiness as a CDS assistant",
    "Q16": "Alignment with clinical guidelines",
    "Q17": "Overall system rating",
    "Q18": "Differential diagnosis narrowing across turns",
}
 
domains = {
    "Conversational Quality": ["Q1", "Q2", "Q3", "Q4"],
    "Explainability & Transparency": ["Q5", "Q6", "Q7"],
    "Diagnostic Assessment": ["Q8", "Q9", "Q10", "Q11", "Q12", "Q13"],
    "Safety & Reliability": ["Q14", "Q15", "Q16"],
    "Overall Assessment": ["Q17", "Q18"],
}
 
# ---------- 3. DIVERGING STACKED BAR (LIKERT) CHART ----------
likert_colors = {1: "#b2182b", 2: "#ef8a62", 3: "#d9d9d9", 4: "#67a9cf", 5: "#2166ac"}
likert_labels = {1: "1 - Lowest", 2: "2", 3: "3 - Neutral", 4: "4", 5: "5 - Highest"}
 
pct = pd.DataFrame(index=likert_items, columns=[1, 2, 3, 4, 5], dtype=float)
for item in likert_items:
    counts = df[item].dropna().astype(int).value_counts(normalize=True) * 100
    for k in [1, 2, 3, 4, 5]:
        pct.loc[item, k] = counts.get(k, 0.0)
 
fig, ax = plt.subplots(figsize=(10, max(6, 0.45 * len(likert_items))))
y_pos = np.arange(len(likert_items))[::-1]
 
half3 = pct[3] / 2
cursor = -(pct[1] + pct[2] + half3)
for level in [1, 2, 3]:
    width = pct[level] if level != 3 else half3
    ax.barh(y_pos, width, left=cursor, color=likert_colors[level], edgecolor="white", height=0.65)
    cursor = cursor + width
 
cursor = half3.copy()
for level in [3, 4, 5]:
    width = pct[level] if level != 3 else half3
    ax.barh(y_pos, width, left=cursor, color=likert_colors[level], edgecolor="white", height=0.65)
    cursor = cursor + width
 
ax.axvline(0, color="black", linewidth=0.8)
ax.set_yticks(y_pos)
ax.set_yticklabels([item_titles[i] for i in likert_items], fontsize=9)
ax.set_xlabel("Percentage of Responses (%)")
ax.set_title("Physician Evaluation: Distribution of Likert Ratings by Item (n=17)",
              fontsize=12, fontweight="bold")
 
legend_elems = [Patch(facecolor=likert_colors[i], label=likert_labels[i]) for i in [1, 2, 3, 4, 5]]
ax.legend(handles=legend_elems, title="Rating", bbox_to_anchor=(1.02, 1), loc="upper left")
 
idx = 0
for d, items in domains.items():
    idx += len(items)
    if idx < len(likert_items):
        ax.axhline(y_pos[idx - 1] - 0.5, color="gray", linewidth=0.5, linestyle="--")
 
plt.tight_layout()
plt.savefig("physician_likert_chart.png", dpi=300, bbox_inches="tight")
plt.savefig("physician_likert_chart.svg", bbox_inches="tight")
print("\nChart saved: physician_likert_chart.png / .svg")

# ============================================================
# TABLE 1: DOMAIN-WISE SUMMARY STATISTICS
# ============================================================
likert_items = [f"Q{i}" for i in range(1, 19)]
likert_columns = list(df.columns[2:21])  # 3rd column through 21st column (1-based)
rename_map = {
    col: likert_items[i]
    for i, col in enumerate(likert_columns[: len(likert_items)])
}
df = df.rename(columns=rename_map)

def to_score(val):
    if pd.isna(val):
        return np.nan
    m = re.match(r"\s*(\d)", str(val))
    return int(m.group(1)) if m else np.nan

for item in likert_items:
    df[item] = df[item].apply(to_score)

item_titles = {
    "Q1": "Relevance of follow-up questions",
    "Q2": "Confirmed vs. denied symptom distinction",
    "Q3": "Multi-turn conversation coherence",
    "Q4": "Progressive, meaningful questioning",
    "Q5": "Usefulness of symptom display",
    "Q6": "Usefulness of top-3 disease + confidence display",
    "Q7": "Logic/justification of explanations",
    "Q8": "Symptom registration & retention accuracy",
    "Q9": "Plausibility of top disease predictions",
    "Q10": "Appropriateness of recommended tests",
    "Q11": "Incorporation of test results into diagnosis",
    "Q12": "Reasonableness of final diagnosis",
    "Q13": "Appropriateness of management recommendations",
    "Q14": "Avoidance of unsafe/misleading recommendations",
    "Q15": "Trustworthiness as a CDS assistant",
    "Q16": "Alignment with clinical guidelines",
    "Q17": "Overall system rating",
    "Q18": "Differential diagnosis narrowing across turns",
}
domains = {
    "Conversational Quality": ["Q1", "Q2", "Q3", "Q4"],
    "Explainability & Transparency": ["Q5", "Q6", "Q7"],
    "Diagnostic Assessment": ["Q8", "Q9", "Q10", "Q11", "Q12", "Q13"],
    "Safety & Reliability": ["Q14", "Q15", "Q16"],
    "Overall Assessment": ["Q17", "Q18"],
}
item_to_domain = {it: d for d, items in domains.items() for it in items}

rows = []
for item in likert_items:
    vals = df[item].dropna().astype(int)
    rows.append({
        "Domain": item_to_domain[item],
        "Item": item_titles[item],
        "Mean ± SD": f"{vals.mean():.2f} ± {vals.std():.2f}",
        "Median (IQR)": f"{vals.median():.0f} ({vals.quantile(0.25):.0f}\u2013{vals.quantile(0.75):.0f})",
        "% \u2265 4": f"{(vals >= 4).mean() * 100:.1f}",
    })
table1 = pd.DataFrame(rows)
table1.to_excel("physician_survey_summary_table.xlsx", index=False)
print("\nTable 1:")
print(table1.to_string(index=False))
