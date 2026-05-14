<div align="center">

# 🛍️ Customer Segmentation using K-Means Clustering

### Unsupervised Machine Learning · Mall Customers Dataset · Data Science Internship — Task 3

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Completed-22C55E?style=for-the-badge)]()

<br/>

> **Group customers into meaningful segments based on purchasing behaviour using K-Means clustering — enabling data-driven, personalised marketing strategies.**

<br/>

![Cluster Visualization](assets/fig3_clusters.png)

*Five distinct customer segments identified from Annual Income and Spending Score*

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [Methodology](#-methodology)
- [Results](#-results-customer-segments)
- [Visualizations](#-visualizations)
- [Installation & Usage](#-installation--usage)
- [Technologies Used](#-technologies-used)
- [Key Findings](#-key-findings)
- [Author](#-author)

---

## 🔍 Overview

Customer segmentation is the process of grouping customers based on shared characteristics to enable tailored marketing, improve customer experience, and drive business growth. This project applies **K-Means Clustering** — an unsupervised machine learning algorithm — to the popular [Mall Customers Dataset](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) from Kaggle.

The complete pipeline covers:

| Step | Description |
|------|-------------|
| **EDA** | Understand distributions, correlations, and gender breakdown |
| **Pre-processing** | Feature selection, renaming, scaling with `StandardScaler` |
| **Optimal K** | Elbow Method + Silhouette Analysis to determine K = 5 |
| **Clustering** | K-Means with `k-means++` initialization |
| **Visualisation** | 2D scatter plots, boxplots, heatmaps, and 3D cluster plot |
| **Profiling** | Business personas and marketing strategies per segment |

---

## 📁 Project Structure

```
customer-segmentation-kmeans/
│
├── 📓 Customer_Segmentation_KMeans.ipynb   # Main Google Colab notebook
├── 📊 Mall_Customers.csv                   # Raw dataset (input)
├── 📊 Mall_Customers_Segmented.csv         # Output with cluster labels
│
├── assets/                                 # All generated visualizations
│   ├── fig1_eda.png                        # EDA overview (6-panel)
│   ├── fig2_elbow_silhouette.png           # Optimal K analysis
│   ├── fig3_clusters.png                   # Main 2D cluster scatter plot
│   ├── fig4_profiles.png                   # Cluster profiles & sizes
│   ├── fig5_boxplots.png                   # Feature distributions per cluster
│   └── fig6_3d.png                         # 3D cluster visualization
│
├── report/
│   ├── Internship_Task3_Report.docx        # Full internship report (Word)
│   └── Internship_Task3_Report.pdf         # Submission-ready PDF
│
├── requirements.txt                        # Python dependencies
├── LICENSE                                 # MIT License
└── README.md                               # This file
```

---

## 📦 Dataset

**Source:** [Kaggle — Customer Segmentation Tutorial](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)

The dataset contains information on **200 mall customers** with the following features:

| Column | Type | Description |
|--------|------|-------------|
| `CustomerID` | Integer | Unique customer identifier |
| `Genre` | Categorical | Gender (Male / Female) |
| `Age` | Integer | Customer age in years (18–70) |
| `Annual_Income_(k$)` | Integer | Annual income in thousands USD (15–137) |
| `Spending_Score` | Integer | Mall-assigned score based on spending behaviour (1–100) |

**Quick Stats:**

```
Rows:    200    |  Missing Values: 0
Columns: 5      |  Gender Split: 56% Female, 44% Male
Age:     μ=38.9 |  Income: μ=60.6k   |  Spending Score: μ=50.2
```

---

## 🔬 Methodology

### 1. Exploratory Data Analysis
- Plotted distributions (histograms) of all numeric features
- Analyzed gender split via pie and count charts
- Computed a correlation heatmap — discovered weak negative correlation between Age and Spending Score
- Visualized Income vs. Spending Score to confirm natural cluster structure

### 2. Data Pre-Processing
```python
# Rename columns
df.rename(columns={
    'Annual_Income_(k$)': 'Annual_Income',
    'Genre': 'Gender'
}, inplace=True)

# Feature selection
features = ['Annual_Income', 'Spending_Score']
X = df[features].values

# Normalize: mean=0, std=1
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

> **Why scale?** K-Means uses Euclidean distance. Without scaling, Annual Income (range 15–137) would dominate Spending Score (range 1–100), producing biased clusters.

### 3. Finding Optimal K

Two methods are used in tandem:

**Elbow Method** — plots WCSS (Within-Cluster Sum of Squares) vs. K. The "elbow" where the curve flattens is the optimal K.

**Silhouette Analysis** — measures cluster cohesion and separation on a scale of −1 to +1. Higher is better.

```python
from sklearn.metrics import silhouette_score

wcss, sil_scores = [], []
for k in range(2, 11):
    km = KMeans(n_clusters=k, init='k-means++', n_init=10,
                max_iter=300, random_state=42)
    km.fit(X_scaled)
    wcss.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, km.labels_))

# Both methods converge on K = 5
```

✅ **Result: K = 5** confirmed by both methods.

### 4. K-Means Clustering

```python
from sklearn.cluster import KMeans

kmeans = KMeans(
    n_clusters=5,        # Optimal K
    init='k-means++',    # Smart centroid initialisation
    n_init=10,           # Run 10 times, keep best
    max_iter=300,        # Max iterations per run
    random_state=42      # Reproducibility
)

df['Cluster'] = kmeans.fit_predict(X_scaled)
```

**How K-Means works:**
1. **Init** — Place K centroids using `k-means++` (spread apart to avoid poor convergence)
2. **Assign** — Each point is assigned to its nearest centroid
3. **Update** — Recompute each centroid as the mean of its assigned points
4. **Repeat** — Until convergence (centroids stop moving)

---

## 📊 Results: Customer Segments

Five distinct customer segments were identified:

| # | Segment | Avg Income (k$) | Avg Spending Score | Avg Age | Size |
|---|---------|:-:|:-:|:-:|:-:|
| 🟠 **1** | **Moderate Customers** | 55.3 | 49.5 | 42.7 | ~40 |
| 🟢 **2** | **VIP Spenders** *(High Income, High Spend)* | 86.5 | 82.1 | 32.7 | ~40 |
| 🔵 **3** | **Impulsive Buyers** *(Low Income, High Spend)* | 25.7 | 79.4 | 25.3 | ~40 |
| 🔴 **4** | **Careful Spenders** *(High Income, Low Spend)* | 88.2 | 17.1 | 41.1 | ~40 |
| 🟣 **5** | **Budget Conscious** *(Low Income, Low Spend)* | 26.3 | 20.9 | 45.2 | ~40 |

### 💡 Marketing Recommendations

| Segment | Recommended Strategy |
|---------|----------------------|
| 🟠 Moderate Customers | Loyalty programmes, personalised mid-range offers |
| 🟢 VIP Spenders | Premium memberships, exclusive products, concierge service |
| 🔵 Impulsive Buyers | Flash sales, FOMO marketing, buy-now-pay-later options |
| 🔴 Careful Spenders | Trust-building campaigns, product demos, money-back guarantees |
| 🟣 Budget Conscious | Discount bundles, value-for-money deals, seasonal promotions |

> 🚀 **Biggest Opportunity:** Cluster 4 (Careful Spenders) — high income but low spending. Strong trust-building campaigns could convert this segment into top-tier revenue drivers.

---

## 📈 Visualizations

<details>
<summary><strong>Figure 1 — EDA Overview (click to expand)</strong></summary>

Includes: gender distribution, age/income/spending histograms, correlation heatmap, and scatter plot.

![EDA](assets/fig1_eda.png)

</details>

<details>
<summary><strong>Figure 2 — Elbow Method & Silhouette Analysis</strong></summary>

Both methods confirm K = 5 as the optimal number of clusters.

![Elbow Silhouette](assets/fig2_elbow_silhouette.png)

</details>

<details>
<summary><strong>Figure 3 — Main Cluster Scatter Plot ✨</strong></summary>

The primary segmentation result, annotated with cluster labels and centroids.

![Clusters](assets/fig3_clusters.png)

</details>

<details>
<summary><strong>Figure 4 — Cluster Profiles & Sizes</strong></summary>

Heatmap of average feature values per cluster + bar chart of segment sizes.

![Profiles](assets/fig4_profiles.png)

</details>

<details>
<summary><strong>Figure 5 — Feature Distribution by Cluster</strong></summary>

Boxplots showing spread, median, and outliers of Age, Income, and Spending Score per segment.

![Boxplots](assets/fig5_boxplots.png)

</details>

<details>
<summary><strong>Figure 6 — 3D Cluster Visualization (Bonus)</strong></summary>

3D scatter using Age + Annual Income + Spending Score reveals 6 sub-segments.

![3D](assets/fig6_3d.png)

</details>

---

## ⚙️ Installation & Usage

### Option A — Google Colab (Recommended)

1. Open the notebook directly in Google Colab:

   [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

2. Upload `Mall_Customers.csv` when prompted.

3. Run all cells (`Runtime → Run all`).

---

### Option B — Local Setup

**1. Clone the repository**
```bash
git clone https://github.com/junaidasim899/customer-segmentation-kmeans.git
cd customer-segmentation-kmeans
```

**2. Create a virtual environment**
```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Launch Jupyter Notebook**
```bash
jupyter notebook Customer_Segmentation_KMeans.ipynb
```

---

### `requirements.txt`
```
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
seaborn>=0.12.0
scikit-learn>=1.2.0
jupyter>=1.0.0
```

---

## 🧰 Technologies Used

| Technology | Version | Purpose |
|------------|---------|---------|
| ![Python](https://img.shields.io/badge/-Python-3776AB?logo=python&logoColor=white&style=flat) | 3.8+ | Core programming language |
| ![Pandas](https://img.shields.io/badge/-Pandas-150458?logo=pandas&logoColor=white&style=flat) | 1.5+ | Data manipulation & EDA |
| ![NumPy](https://img.shields.io/badge/-NumPy-013243?logo=numpy&logoColor=white&style=flat) | 1.23+ | Numerical operations |
| ![Matplotlib](https://img.shields.io/badge/-Matplotlib-11557C?style=flat) | 3.6+ | 2D & 3D plotting |
| ![Seaborn](https://img.shields.io/badge/-Seaborn-4C72B0?style=flat) | 0.12+ | Statistical visualizations |
| ![Scikit-Learn](https://img.shields.io/badge/-Scikit--Learn-F7931E?logo=scikit-learn&logoColor=white&style=flat) | 1.2+ | KMeans, StandardScaler, silhouette_score |
| ![Colab](https://img.shields.io/badge/-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white&style=flat) | — | Cloud notebook environment |

---

## 🔑 Key Findings

- **Zero missing values** — the dataset was clean with no imputation required.
- **K = 5** was robustly confirmed by both the Elbow Method and Silhouette Analysis (score ≈ 0.55).
- **VIP Spenders (Cluster 2)** are the highest-value customers — young (avg age ~33), high income, and high spending.
- **Careful Spenders (Cluster 4)** represent the greatest untapped potential — high income but very low spending score, suggesting reluctance rather than inability.
- **Impulsive Buyers (Cluster 3)** are young (avg age ~25) with low incomes but high spending scores — highly responsive to promotions.
- A **weak negative correlation** (−0.33) exists between Age and Spending Score — younger customers tend to spend more.
- The **3D analysis** (Age + Income + Spending) revealed 6 sub-segments, offering even finer-grained marketing opportunities.

---

## 👤 Author

<div align="center">

**Muhammad Junaid Asim**

*Data Science Intern*

[![Email](https://img.shields.io/badge/Email-Junaidasim899%40gmail.com-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:Junaidasim899@gmail.com)
[![Phone](https://img.shields.io/badge/Phone-%2B92%203107974444-25D366?style=for-the-badge&logo=whatsapp&logoColor=white)](tel:+923107974444)
[![GitHub](https://img.shields.io/badge/GitHub-junaidasim899-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/junaidasim899)

</div>

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

*Part of the Data Science Internship Programme — Task 3: Customer Segmentation*

⭐ **If you found this project helpful, consider giving it a star!** ⭐

</div>
