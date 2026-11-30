# 🏡 House Price Prediction System

An end-to-end Machine Learning web application that predicts house prices based on property-related features. This project combines Machine Learning, Python, FastAPI, and React to provide an interactive platform for estimating property prices.

## 🚀 Project Overview

The **House Price Prediction System** uses a trained Machine Learning regression model to estimate house prices based on user-provided property information.

The application provides a user-friendly React frontend where users can enter property details and receive price predictions through a FastAPI backend.

The project demonstrates the complete Machine Learning workflow, from data preprocessing and model training to backend API development and frontend integration.

## ✨ Features

- 🏠 House price prediction using Machine Learning.
- 📊 Data preprocessing and exploratory data analysis.
- 🤖 Regression-based predictive modeling.
- ⚡ FastAPI backend for serving predictions.
- 💻 Interactive React frontend.
- 🔗 Frontend and backend API integration.
- 📈 Real-time prediction results.
- 📁 Organized dataset and trained model artifacts.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Frontend | React.js, Vite |
| Backend | Python, FastAPI |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Model | Linear Regression |
| Version Control | Git, GitHub |

## 📂 Project Structure

```text
House_price_prediction_system/
│
├── backend/
│   ├── API and backend logic
│   └── Model prediction services
│
├── frontend/
│   ├── React application
│   ├── Components
│   └── User interface
│
├── dataset/
│   └── Dataset files
│
├── finished/
│   └── backend/
│       └── artifacts/
│           └── Trained model artifacts
│
└── .gitignore
```

## ⚙️ How It Works

1. **Data Collection:** Load the house price dataset.
2. **Data Preprocessing:** Clean the dataset and handle missing values and outliers.
3. **Feature Engineering:** Prepare relevant property features for training.
4. **Model Training:** Train a regression model using Scikit-learn.
5. **Model Saving:** Save the trained model for future predictions.
6. **Backend Development:** Build REST APIs using FastAPI.
7. **Frontend Development:** Create an interactive interface using React.
8. **Prediction:** Send property details to the backend and display the predicted house price.

## 💻 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/anubhavpokharel/House_price_prediction_system.git

cd House_price_prediction_system
```

### 2. Backend Setup

Navigate to the backend directory:

```bash
cd backend
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment:

**Windows:**
```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the FastAPI server using your backend entry point:

```bash
uvicorn main:app --reload
```

### 3. Frontend Setup

Open another terminal and navigate to the frontend directory:

```bash
cd frontend
```

Install dependencies:

```bash
npm install
```

Start the React development server:

```bash
npm run dev
```

## 📡 API Documentation

FastAPI provides interactive API documentation.

Once the backend is running, visit:

```text
http://127.0.0.1:8000/docs
```

## 🎯 Learning Outcomes

Through this project, I explored:

- End-to-end Machine Learning development.
- Data preprocessing and feature engineering.
- Regression algorithms and predictive modeling.
- Building REST APIs with FastAPI.
- Integrating Machine Learning models with React.
- Connecting frontend applications with backend services.
- Deploying Machine Learning models into web applications.

## 🔮 Future Improvements

- Experiment with advanced regression algorithms.
- Improve prediction accuracy through hyperparameter tuning.
- Add interactive data visualizations.
- Implement user authentication.
- Deploy the application to a cloud platform.
- Improve model performance and scalability.

## 🎓 Acknowledgement

This project was developed as part of my learning journey with **LeroyAI Organization**.

I would like to acknowledge LeroyAI for providing the learning environment, guidance, and opportunity to explore practical applications of Machine Learning, AI Engineering, and full-stack development.

This project helped me strengthen my understanding of building and integrating Machine Learning models into real-world web applications.

## 👨‍💻 Author

**Anubhav Pokharel**

- GitHub: [@anubhavpokharel](https://github.com/anubhavpokharel)
- Project: [House Price Prediction System](https://github.com/anubhavpokharel/House_price_prediction_system)

---

⭐ If you find this project interesting, consider giving it a star!
