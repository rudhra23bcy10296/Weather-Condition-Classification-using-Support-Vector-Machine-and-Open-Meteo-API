# AI-ML Assignment 6: Weather Condition Classification using Support Vector Machine (SVM) and Open-Meteo API

![Python Version](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange.svg)
![Jupyter Notebook](https://img.shields.io/badge/Notebook-Assignment--6.ipynb-brightgreen.svg)
![License](https://img.shields.io/badge/Status-Completed-success.svg)

## 📌 1. Objective

The objective of this assignment is to develop an **SVM Classification model** with an **RBF (Radial Basis Function) kernel** to classify hourly meteorological observations collected from the **Open-Meteo Weather API** into two categories:
- **Warm**: Temperature $\ge 25^\circ\text{C}$
- **Cool**: Temperature $< 25^\circ\text{C}$

The project demonstrates end-to-end data fetching, preprocessing, feature scaling, non-linear classification, evaluation metrics analysis, and empirical observations inside a clean, reproducible Jupyter Notebook (`Assignment-6.ipynb`).

---

## 🔗 2. API Documentation Link

- **Data Source**: Open-Meteo Weather API (Free, No API Key Required)
- **API Documentation**: [https://open-meteo.com/](https://open-meteo.com/)
- **API Request URL**: `https://archive-api.open-meteo.com/v1/archive?latitude=28.6139&longitude=77.2090&start_date=2025-01-01&end_date=2025-12-31&hourly=temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m`

> [!NOTE]
> **No API key is needed** for Open-Meteo API. It allows direct, unauthenticated HTTP GET requests for open meteorological data.

---

## 🛠️ 3. Libraries Used

The project relies on standard data science and machine learning libraries:

| Library | Purpose |
| :--- | :--- |
| **`requests`** | Executing HTTP REST API calls to retrieve JSON weather observations. |
| **`pandas`** | Data manipulation, tabular parsing, and target variable transformation. |
| **`numpy`** | Numerical matrix operations and calculations. |
| **`scikit-learn`** | Data splitting (`train_test_split`), standardization (`StandardScaler`), SVM model (`SVC`), and evaluation metrics. |
| **`matplotlib` & `seaborn`** | Visualizing classification outputs and confusion matrix heatmaps. |

---

## 📐 4. Methodology

The machine learning workflow follows a systematic 5-task pipeline:

```mermaid
graph TD
    A[Open-Meteo API] -->|HTTP GET Request| B[Raw JSON Data]
    B -->|Pandas Dataframe| C[Data Preprocessing]
    C -->|Target Definition| D[Weather_Class: Warm vs Cool]
    D -->|80-20 Train-Test Split| E[StandardScaler]
    E -->|Normalized Features| F[SVM Classifier - RBF Kernel]
    F -->|Predictions| G[Evaluation & Confusion Matrix]
```

### Step 1: Data Collection and Understanding
- Hourly weather observations (8,760 samples) for latitude `28.6139` and longitude `77.2090` were fetched from the Open-Meteo Archive API.
- The raw JSON payload was converted into a structured Pandas DataFrame.
- **Input Features**: `relative_humidity_2m`, `surface_pressure`, `wind_speed_10m`, `temperature_2m`.
- **Target Variable**: `Weather_Class` mapped as `Warm` ($\ge 25^\circ\text{C}$) or `Cool` ($< 25^\circ\text{C}$).

### Step 2: Data Preprocessing
- Missing value verification via `.isnull().sum()`.
- Removal of non-predictive timestamp columns (`time`).
- Label Encoding target classes (`Cool`: 0, `Warm`: 1).
- Dataset partitioning into **80% training set (7,008 samples)** and **20% testing set (1,752 samples)** with stratification.
- Feature standardization using **`StandardScaler`** to transform attributes to zero mean ($\mu=0$) and unit variance ($\sigma=1$).

### Step 3: Model Development
- An SVM classifier (`sklearn.svm.SVC`) with an **RBF (Radial Basis Function)** kernel (`kernel='rbf'`, `C=1.0`, `gamma='scale'`) was constructed and fitted on scaled training data.

### Step 4: Model Evaluation
- Model performance was evaluated on un-seen test instances using standard quantitative metrics: Accuracy, Precision, Recall, F1-Score, and a Confusion Matrix.

---

## 📊 5. Results & Observations

### Evaluation Metrics

| Metric | Score | Percentage |
| :--- | :--- | :--- |
| **Accuracy** | `0.9943` | **99.43%** |
| **Precision** | `0.9913` | **99.13%** |
| **Recall** | `0.9990` | **99.90%** |
| **F1-Score** | `0.9952` | **99.52%** |

### Confusion Matrix

| | Predicted Cool (0) | Predicted Warm (1) | Total Actual |
| :--- | :---: | :---: | :---: |
| **Actual Cool (0)** | **713** (True Neg) | **9** (False Pos) | 722 |
| **Actual Warm (1)** | **1** (False Neg) | **1029** (True Pos) | 1030 |

### 🔍 Key Performance Observations
1. **Near-Perfect Classification Accuracy**: The SVM with an RBF kernel achieved **99.43% accuracy** on the test set, demonstrating the non-linear separability of temperature and meteorological boundary conditions.
2. **Balanced Precision & Recall**: The high F1-Score (**0.9952**) confirms that false positive and false negative misclassifications are minimal (only 1 false negative out of 1,030 actual warm instances).
3. **Crucial Role of Feature Scaling**: Feature standardization via `StandardScaler` prevented high-magnitude variables (surface pressure ~990 hPa) from overwhelming low-magnitude variables (wind speed ~5-15 km/h) in Euclidean distance metrics.

---

## 📝 6. Conclusion

In this assignment, we successfully developed a Support Vector Machine (SVM) classifier with an RBF kernel to predict weather conditions ('Warm' vs 'Cool') using real-world meteorological data fetched from the Open-Meteo API. Feature scaling via `StandardScaler` proved essential for optimal model performance, as SVM algorithms calculate Euclidean distances to construct optimal decision hyperplanes, making unscaled numerical ranges susceptible to feature dominance. An advantage of the SVM algorithm is its capability to map non-linear relationships into higher-dimensional feature spaces via kernel functions, enabling superior decision boundary formation. However, a key limitation of SVM is its computational complexity and memory usage on very large datasets ($O(n^2)$ to $O(n^3)$ training complexity), alongside limited interpretability compared to simple decision trees.

---

## 📁 Project Structure

```
c:/AI ML projects/ASSIGNMENT LIST/Assignment 6/
├── Assignment-6.ipynb    # Publication-ready Jupyter Notebook with code & visualizations
├── README.md             # Complete project documentation and submission report
└── confusion_matrix.png  # Generated Seaborn confusion matrix plot image
```

---
*Created for AI-ML Assignment 6 Submission.*
