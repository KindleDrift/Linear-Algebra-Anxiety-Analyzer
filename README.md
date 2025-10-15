# Linear Algebra Anxiety Analyzer

Social Anxiety Level Analyzer - A comprehensive machine learning project implementing linear algebra concepts from scratch to predict anxiety levels based on demographic, lifestyle, and physiological features.

**Group Project** as part of Elementary Differential Equation and Linear Algebra (01076032) Coursework at KMITL (2025)

## 👥 Team Members

| Name | Student ID |
| ---- | ---------- |
| Phakapon Auyphorn | 67010671 |
| Phudith Janjaeng | 67010715 |
| Weeraphat Sawangjit | 67010854 |
| Siwakorn Titragol | 67010888 |

## 📊 Project Overview

This project demonstrates the practical application of linear algebra in machine learning by building anxiety prediction models using:
- **Matrix Operations**: Matrix multiplication, transpose, inverse
- **Linear Regression**: Normal Equation $(X^T X)^{-1} X^T y$
- **Model Evaluation**: Custom metrics implementation (MSE, RMSE, MAE, R²)

### 🎯 Objectives

1. **Predict anxiety levels (1-10)** based on 17 features
2. **Implement main functions** using NumPy

## 🗂️ Project Structure

```
Linear-Algebra-Anxiety-Analyzer/
│
├── notebooks/
│   ├── 0_data_parser.ipynb
│   └── 1_linear_regression_model.ipynb
|
├── data/
│   ├── enhanced_anxiety_dataset.csv
│   ├── family_anxiety_14_dataset.csv    
│   ├── features_matrix.csv              
│   ├── target_vector.csv                
│   └── processed_anxiety_dataset.csv  
│
├── artifacts/
│   ├── anxiety_regression.pkl 
│   └── anxiety_regression_metrics.json
│
├── app/
│   ├── main.py
│   └── static/templates/
│       └── index.html
|
├── get-data.ps1
├── get-data.sh
├── README.md
└── requirements.txt
```

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Jupyter Notebook/Lab
- pip or conda

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/KindleDrift/Linear-Algebra-Anxiety-Analyzer.git
cd Linear-Algebra-Anxiety-Analyzer
```

2. **Create Virtual Environment (Recommended)**
```bash
python -m venv venv
# Linux/MacOS
source venv/bin/activate
# Windows
.\venv\Scripts\activate.ps1
```

3. **Install dependencies:**
```bash
pip install numpy pandas matplotlib seaborn jupyter "fastapi[standard]"
# or
pip install -r requirements.txt
```

4. **Download datasets** (if not included):
```bash
# Linux/MacOS
./get-data.sh # or bash get-data.sh
# Windows
.\get-data.ps1
```

---

## 📚 Usage Guide

### Step 1: Data Preprocessing

Open and run `notebooks/0_data_parser.ipynb`:
- Loads and combines datasets (22,000 samples)
- Handles missing values and duplicates
- Encodes categorical variables
- Creates feature matrix (X) and target vector (y)
- Performs correlation analysis (Pearson)
- **Outputs**: `features_matrix.csv`, `target_vector.csv`

### Step 2: Model Training (Solve for Theta)

Open and run `notebooks/1_linear_regression_model.ipynb`:
- Implements Normal Equation: $θ = (X^T X)^{-1} X^T y$
- Splits data (70% train, 15% validation, 15% test)
- Evaluates with custom metrics (MSE, RMSE, MAE, R²)
- Visualizes predictions and residuals
- **Outputs**: `anxiety_regression.pkl`, `anxiety_regression_metrics.json`

### Step 3: Running FastAPI development server
Move into the `app/` directory and run `fastapi`
```bash
cd app
fastapi dev main.py
```

### Step 4: Testing the web application
In your preferred browser, open localhost on port 8000 (`127.0.0.1:8000`)

The API documentation can be found on `/docs`

## 🔬 Models & Methodology

### Model: Linear Regression

**Mathematical Foundation:**
- Minimize: $J(\theta) = \frac{1}{n}\sum(y - X\theta)^2$
- Solution: $\theta = (X^T X)^{-1} X^T y$

**Features:**
- 17 input features (demographic + lifestyle + health)
- Closed-form solution (no iterative training)

## 🛠️ Technologies Used

- **NumPy**: Matrix operations and linear algebra
- **Pandas**: Data manipulation and analysis
- **Matplotlib/Seaborn**: Visualization
- **FastAPI**: API and Web framework
- **Pydantic**: Data validation
- **Pickle**: Model serialization

## 📝 License

This project is licensed under MIT License
