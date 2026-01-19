 # Credit Card Fraud Detection using PyOD

## 📌 Project Overview
This project applies unsupervised learning techniques to detect fraudulent credit card transactions. The dataset is highly unbalanced (frauds account for only 0.17% of transactions). We compare two distinct anomaly detection methods:
1.  **KNN (K-Nearest Neighbors)** - Distance-based.
2.  **ABOD (Angle-Based Outlier Detection)** - Probabilistic/Angle-based.

## 🛠️ Technologies Used
* Python
* PyOD (Python Outlier Detection)
* Pandas & NumPy (Data Manipulation)
* Scikit-learn (PCA, Preprocessing)
* Matplotlib & Seaborn (Visualization)

## 📊 Key Results
| Model | Recall (Detection Rate) | AUPRC | Silhouette Score |
| :--- | :--- | :--- | :--- |
| **KNN** | **29%** | **0.0747** | **0.69** |
| **ABOD** | 0% | 0.0017 | N/A |

## 💡 Conclusion
The experiment demonstrates that **KNN** outperforms ABOD significantly on this dataset. The failure of ABOD is attributed to the **Curse of Dimensionality**, as the angle-based variance analysis becomes ineffective in the high-dimensional space (30 features) without aggressive dimensionality reduction.

## 📂 Dataset
Original dataset provided by Machine Learning Group - ULB on [Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud).
