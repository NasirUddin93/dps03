# Disease Prediction System (Diabetes Risk) 🏥

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Flask](https://img.shields.io/badge/Framework-Flask-green)
![ML](https://img.shields.io/badge/Model-Random%20Forest-orange)
![License](https://img.shields.io/badge/License-Educational-lightgrey)

A machine learning-based decision support tool designed to predict the likelihood of diabetes in patients. This system uses a **Random Forest Classifier** trained on the Pima Indians Diabetes Dataset and is deployed as a user-friendly web application.

---

## 📌 Project Overview
This project bridges the gap between raw clinical data and accessible health screening. While the underlying model is trained on **8 clinical features** for high accuracy, the web interface is optimized for usability, requiring only **3 primary inputs** (Age, Glucose, Blood Pressure).

**Key Features:**
* **Intelligent Imputation:** The backend automatically fills missing physiological data (Insulin, BMI, etc.) using dataset means, allowing a complex model to run with minimal user input.
* **Real-Time Analysis:** Instant risk stratification (High Risk / Low Risk) with confidence scores.
* **PDF Reports:** Automatically generates a downloadable clinical summary report.
* **Privacy First:** No patient data is permanently stored.

---

## 🛠️ Technology Stack
* **Backend:** Python, Flask
* **Machine Learning:** Scikit-learn (Random Forest), Pandas, NumPy
* **Frontend:** HTML5, Tailwind CSS (CDN)
* **Reporting:** ReportLab (PDF Generation), Pillow (Image Processing)

---

## 📂 Project Structure
```text
/dps03
│
├── app.py                 # Main Flask Application Controller
├── train_model.py         # ML Pipeline (Data Loading -> Training -> Saving)
│
├── data/
│   └── diabetes.csv       # Pima Indians Diabetes Dataset (Required)
│
├── model/                 # Serialized Model Files
│   ├── disease_model.pkl  # Trained Random Forest Model
│   └── feature_means.pkl  # Saved column averages for imputation
│
├── reports/               # Generated PDF Reports save here
├── static/
│   ├── images/
│   │   └── logo.jpg       # System Logo
│   └── css/
├── templates/             # HTML Frontend Views
└── requirements.txt       # Python Dependencies
```

## 🚀 Installation & Setup
1. Clone the Repository
```bash
git clone https://github.com/NasirUddin93/dps03.git
cd dps03
```

2. Install Dependencies
```bash
pip install -r requirements.txt
```
(If requirements.txt is missing, install manually: `pip install flask pandas numpy scikit-learn joblib reportlab pillow`)

3. Initialize the Model
Before running the app, you must train the model to generate the .pkl files.

```bash
python train_model.py
```
Output: ✅ Model and Feature Means saved successfully!

4. Run the Application
```bash
python app.py
```
Access the tool at: http://127.0.0.1:5000

## 🧪 Methodology
**Data Preprocessing:** Zero values in Glucose, BP, etc., are treated as missing and imputed.

**Training:** The model is trained on 80% of the dataset using a Random Forest Classifier (n_estimators=100).

**Deployment Logic:**
1. **User inputs:** Age, Glucose, BloodPressure.
2. **System imputes:** Insulin, BMI, SkinThickness, DPF, Pregnancies (using training set averages).
3. **Prediction:** The full 8-feature row is passed to the model.

## ⚠️ Disclaimer
This system is developed for educational and research purposes only. It is not a substitute for professional medical diagnosis.

**Author:** Nasir Uddin (ID: 243043)
**Supervisor:** Dr. Rashed Mazumder
**Program:** PMIT, Jahangirnagar University
