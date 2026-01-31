# 🧠 Hybrid Swarm-Optimized Software Defect Prediction System

## 📌 Project Overview
This project predicts **defect-prone software modules** using a **Hybrid Machine Learning framework**.
It combines:
- **Random Forest (Machine Learning)**
- **Particle Swarm Optimization (PSO)** for feature selection

The system helps software teams **identify risky parts of the code early**, so testing efforts can be focused efficiently.

---

## 🎯 Problem Statement
Large software systems contain many modules.  
Testing every module equally is time-consuming and costly.

👉 This project predicts **which software modules are more likely to contain defects**, helping testers prioritize their work.

---

## 🛠️ Technologies Used
- **Python 3**
- **Scikit-learn** – Machine Learning models
- **PySwarms** – Particle Swarm Optimization
- **Pandas / NumPy** – Data handling
- **Streamlit** – Web-based user interface

All tools and libraries used are **free and open-source**.

---

## 📊 Datasets Used
The project uses **NASA Software Defect Datasets**, which contain software metrics extracted from source code.

Sample datasets included:
- KC1
- JM1
- PC1
- CM1
- KC2

Each dataset contains:
- Software metrics (LOC, complexity, effort, etc.)
- A defect label indicating whether a module is defective

---

## ⚙️ How the System Works
1. Software metrics are given as input (CSV format)
2. PSO selects the most important metrics
3. A Random Forest model is trained
4. The model predicts whether a module is **Defective** or **Non-Defective**
5. Performance metrics and a simple explanation are shown to the user

---

## 🖥️ Application Features
- Select **sample datasets** or upload a **custom CSV**
- Choose between **Baseline** and **PSO-Optimized** models
- Clear performance metrics (Accuracy, Precision, Recall, F1-score)
- Simple explanation of results for easy understanding
- Clean and user-friendly interface

---

## ▶️ How to Run the Project

### 1️⃣ Create a virtual environment
```bash
python -m venv venv
2️⃣ Activate the virtual environment
Windows

venv\Scripts\activate
Linux / Mac

source venv/bin/activate
3️⃣ Install dependencies
pip install -r requirements.txt
4️⃣ Run the Streamlit application
streamlit run app/streamlit_app.py
📈 Output of the System
Prediction of defect-prone software modules

Model performance metrics

Easy-to-understand explanation of results

Helps prioritize high-risk modules for testing

🎓 Academic Relevance
This project demonstrates:

Practical use of Machine Learning in software engineering

Application of Swarm Intelligence for optimization

Real-world defect prediction using industry datasets

It is suitable for B.Tech / Engineering Major Projects.

🚀 Future Enhancements
Automatic metric extraction from source code

Support for more optimization algorithms

Deployment as a cloud-based service

Visualization of defect trends

👨‍🎓 Author
Batch 11 – B.Tech Major Project

Hybrid Swarm-Optimized ML Framework for Software Defect Prediction