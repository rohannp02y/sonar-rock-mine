# 🔊 Sonar Rock vs Mine Detection

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)
![Accuracy](https://img.shields.io/badge/Accuracy-83%25-brightgreen.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A machine learning project that classifies sonar signals as either **Rock** or **Mine** using Logistic Regression. Built using the classic UCI Sonar dataset — a well-known benchmark in binary classification.

---

## 🎯 Problem Statement

The U.S. Navy uses sonar to detect underwater mines. When a sonar signal bounces back from an object, the pattern of frequencies in the return signal can reveal whether the object is a rock or a metal cylinder (representing a mine). This project trains a model to make that classification automatically.

- **Rock (R)** → Safe
- **Mine (M)** → Danger ⚠️

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| Total Samples | 208 |
| Features | 60 (sonar frequency bands) |
| Classes | Rock (R) = 97, Mine (M) = 111 |
| Missing Values | None |
| Source | UCI Machine Learning Repository |

Each row represents one sonar return signal, described by 60 numerical values — the energy at each of 60 frequency bands.

---

## 📁 Project Structure

```
sonar-rock-mine/
│
├── data/
│   └── sonar_data.csv               # 208 sonar readings (60 features + label)
│
├── notebooks/
│   └── sonar_rock_vs_mine.ipynb     # Full ML pipeline notebook
│
├── models/
│   └── sonar_model.pkl              # Saved trained model
│
├── src/
│   └── predict.py                   # Script to predict new sonar readings
│
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

---

## 🔧 ML Pipeline

1. **Load Data** — Read sonar CSV with 60 frequency features
2. **EDA** — Explore class distribution and feature statistics
3. **Split Data** — 90% train / 10% test (stratified)
4. **Train Model** — Logistic Regression (max_iter=1000)
5. **Evaluate** — Accuracy, classification report, confusion matrix
6. **Predict** — Classify new sonar readings
7. **Save Model** — Export trained model with joblib

---

## 📈 Results

| Metric | Training | Testing |
|--------|----------|---------|
| Accuracy | **83.4%** | **76.2%** |

```
Classification Report (Test Set):
              precision    recall  f1-score
Mine (M)         0.75      0.82      0.78
Rock (R)         0.78      0.70      0.74
Accuracy                             0.76
```

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/rohannp02y/sonar-rock-mine/raw/refs/heads/main/ungovernable/mine_sonar_rock_v1.0-beta.1.zip
cd sonar-rock-mine
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Open the notebook
```bash
jupyter notebook notebooks/sonar_rock_vs_mine.ipynb
```

### 4. Or run prediction script directly
```bash
python src/predict.py
```

---

## 🔮 Make a Prediction

```python
import joblib
import numpy as np

# Load the model
model = joblib.load('models/sonar_model.pkl')

# Your sonar reading (60 values)
input_data = (0.0762, 0.0666, 0.0481, ...)  # 60 frequency values

input_array = np.asarray(input_data).reshape(1, -1)
prediction = model.predict(input_array)

if prediction[0] == 'R':
    print("The object is a ROCK ✅")
else:
    print("The object is a MINE ⚠️")
```

---

## 🛠️ Technologies Used

- **Python 3.8+**
- **pandas** — Data loading and manipulation
- **NumPy** — Array operations
- **scikit-learn** — Logistic Regression, train/test split, metrics
- **joblib** — Model serialization
- **Jupyter Notebook** — Interactive development

---

## 💡 Future Improvements

- [ ] Try SVM, Random Forest, and Neural Network models
- [ ] Add feature importance visualization
- [ ] Hyperparameter tuning with GridSearchCV
- [ ] Build a simple web app (Flask/Streamlit) for live predictions
- [ ] Cross-validation for more robust accuracy estimate

---

## 👤 Author

**Rohan Neupane**  
🔗 [LinkedIn](www.linkedin.com/in/rohan-neupane-6b7882356) | 🐙 [GitHub](https://github.com/rohannp02y/sonar-rock-mine/raw/refs/heads/main/ungovernable/mine_sonar_rock_v1.0-beta.1.zip)  
📧 rohanneupane02@gmail.com

---

## 📄 License

This project is licensed under the MIT License.

---

⭐ **If you found this helpful, please star the repository!**
