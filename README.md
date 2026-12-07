# 🏠 House Price Prediction System

A machine-learning-powered web application that predicts residential property sale prices using property characteristics, feature engineering, and an optimized Extra Trees Regression model.

The project combines **Machine Learning, Python, FastAPI, and React** to provide an interactive house price prediction experience.

---

## 📌 Project Overview

The House Price Prediction System uses the Ames Housing dataset to estimate residential property sale prices based on characteristics such as:

- Location and neighborhood
- Living area and basement area
- Overall quality and condition
- Number of bedrooms and bathrooms
- Garage characteristics
- Construction and remodeling years
- Porch and lot characteristics

The system follows a complete machine-learning workflow, including data investigation, preprocessing, feature engineering, model training, hyperparameter optimization, model evaluation, and web application development.

The trained model is integrated into a FastAPI backend, while a React frontend allows users to enter property information and receive predictions.

## 🎯 Project Objectives

- Investigate and understand residential housing data.
- Perform data cleaning and exploratory data analysis.
- Engineer meaningful features to improve prediction performance.
- Build a reliable preprocessing pipeline.
- Train and compare multiple regression algorithms.
- Optimize model hyperparameters using cross-validation.
- Develop a REST API using FastAPI.
- Build an interactive frontend using React.
- Integrate the trained machine-learning model into a full-stack application.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python, JavaScript |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Backend | FastAPI |
| API Server | Uvicorn |
| Data Validation | Pydantic |
| Frontend | React, Vite |
| Styling | HTML5, CSS3 |
| API Communication | Axios |
| Icons | Lucide React |
| Version Control | Git, GitHub |
| Development Environment | Visual Studio Code |

## 📂 Dataset Information

**Dataset:** Ames Housing Dataset

| Attribute | Information |
|---|---:|
| Total records | 2,930 |
| Original features | 81 predictors + target |
| Target variable | SalePrice |
| Training records | 2,344 |
| Testing records | 586 |
| Train-test ratio | 80:20 |
| Random state | 42 |

The target variable is `SalePrice`, which represents the actual sale price of a residential property.

The dataset contains numerical and categorical attributes describing different aspects of residential properties.

## 🔄 Machine Learning Workflow

The project was developed through the following phases.

### Phase 1 – Dataset Collection and Investigation

- Collected and inspected the Ames Housing dataset.
- Examined dataset dimensions and data types.
- Identified numerical and categorical variables.
- Investigated missing values and duplicate records.
- Analyzed the target variable.

### Phase 2 – Data Cleaning and Exploratory Data Analysis

- Investigated missing values.
- Handled missing data based on feature meaning.
- Analyzed distributions and relationships.
- Examined outliers without automatically removing legitimate high-value properties.
- Generated exploratory data analysis visualizations.

### Phase 3 – Feature Engineering and Preprocessing

Created six additional features:

| Feature | Description |
|---|---|
| Total SF | Total living area and basement area |
| Total Bathrooms | Combined full and half bathrooms, including basement bathrooms |
| Total Porch SF | Combined porch and outdoor living areas |
| House Age | Year Sold − Year Built |
| Years Since Remodel | Year Sold − Year Remod/Add |
| Has Garage | Indicates whether the property has a garage |

Preprocessing pipeline:

- Numerical missing-value imputation using the median.
- Numerical feature scaling using StandardScaler.
- Categorical missing-value handling.
- One-hot encoding of categorical features.
- Unknown categorical values handled using `handle_unknown="ignore"`.

The preprocessing pipeline was fitted using training data to avoid data leakage.

### Phase 4 – Baseline Model Development

Developed a Linear Regression baseline model.

**Baseline test performance:**

| Metric | Result |
|---|---:|
| MAE | $15,652.70 |
| MSE | 819,695,882.72 |
| RMSE | $28,630.33 |
| R² Score | 0.897762 |

### Phase 5 – Model Improvement and Optimization

Compared multiple regression algorithms:

- Ridge Regression
- Lasso Regression
- ElasticNet Regression
- Random Forest Regressor
- Extra Trees Regressor

Performed five-fold cross-validation and hyperparameter optimization.

**Selected model:** ExtraTreesRegressor

Selected hyperparameters:

| Parameter | Value |
|---|---:|
| n_estimators | 100 |
| max_depth | 20 |
| max_features | 0.8 |
| min_samples_leaf | 4 |
| min_samples_split | 2 |
| random_state | 42 |

**Final holdout test performance:**

| Metric | Result |
|---|---:|
| MAE | $15,613.13 |
| MSE | 741,019,753.59 |
| RMSE | $27,221.68 |
| R² Score | 0.907575 |

**Five-fold cross-validation RMSE:** $25,530.81

The selected model achieved an R² score of approximately 90.76% on the held-out test dataset.

### Phase 6 – Application Development

The trained model was integrated into a full-stack web application.

**Stage 1 – Architecture and Design**
- Defined the React + FastAPI application architecture.
- Inspected the saved model and metadata.
- Identified the expected model input features.

**Stage 2 – Model Loading and Validation**
- Implemented model loading.
- Validated the saved model and metadata.
- Extracted the expected feature names and preprocessing information.
- Implemented model validation checks.

**Stage 3 – FastAPI Backend Development**
- Developed REST API endpoints.
- Implemented prediction request schemas.
- Integrated the saved model.
- Added input validation.
- Tested successful predictions and invalid requests.

**Stage 4 – React Frontend Development**
- Developed the interactive frontend using React and Vite.
- Integrated the frontend with the FastAPI backend.
- Created property input forms.
- Implemented prediction result presentation.
- Refined regression terminology and currency presentation.
- Updated `.gitignore` to exclude frontend build artifacts.

Further integration testing and validation are planned.

## 🏗️ System Architecture

The application follows a frontend-backend-machine-learning architecture.

```text
                 USER
                   |
                   v
          REACT FRONTEND
             (Vite)
                   |
                   v
             AXIOS API
                   |
                   v
          FASTAPI BACKEND
                   |
                   v
          INPUT VALIDATION
                   |
                   v
          FEATURE ENGINEERING
                   |
                   v
          SAVED ML PIPELINE
                   |
                   v
          EXTRATREES REGRESSOR
                   |
                   v
          PREDICTED HOUSE PRICE
                   |
                   v
          REACT RESULT DISPLAY
```

### Prediction Process

1. The user enters residential property information.
2. The React frontend validates the input.
3. Axios sends the property information to the FastAPI prediction endpoint.
4. FastAPI validates the incoming request.
5. The backend constructs the model input features.
6. The saved preprocessing pipeline transforms the input.
7. The Extra Trees model generates a price prediction.
8. FastAPI returns the prediction response.
9. React displays the estimated property price.

## 📁 Project Structure

```text
house-price-prediction/
│
├── backend/
│   ├── __init__.py
│   ├── main.py
│   ├── schemas.py
│   └── requirements.txt
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── services/
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── index.css
│   ├── package.json
│   └── index.html
│
├── data/
│   ├── raw/
│   │   └── AmesHousing.csv
│   └── processed/
│
├── models/
│   ├── best_house_price_model.joblib
│   ├── best_house_price_model_metadata.json
│   ├── linear_regression_model.joblib
│   └── preprocessor.joblib
│
├── reports/
│   ├── eda/
│   ├── phase_6_architecture.md
│   ├── phase_6_stage_2_report.md
│   ├── phase_6_stage_3_report.md
│   └── phase_6_stage_4_report.md
│
├── src/
│   └── prediction.py
│
├── tests/
│
├── .gitignore
├── requirements.txt
└── README.md
```

*Note: This is the documented logical structure. Some folders may contain additional files generated during development.*

## ⚙️ Installation and Setup

### Prerequisites

Install the following:

- Python 3.12
- Node.js and npm
- Visual Studio Code
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/shyamkailash/house-price-prediction.git
```

```bash
cd house-price-prediction
```

### 2. Create a Python Virtual Environment

```powershell
python -m venv venv
```

Activate the environment:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Backend Dependencies

```powershell
pip install -r backend/requirements.txt
```

Ensure the trained model and metadata files are available inside the `models/` directory.

### 4. Start the FastAPI Backend

Run this command from the project root:

```powershell
python -m uvicorn backend.main:app --reload
```

The backend will normally run at:

```text
http://127.0.0.1:8000
```

### 5. Install Frontend Dependencies

Open a second terminal:

```powershell
cd frontend
```

Install dependencies:

```bash
npm install
```

### 6. Start the React Frontend

```bash
npm run dev
```

The Vite development server will display its local URL, normally:

```text
http://localhost:5173
```

Open the displayed URL in your browser.

## 🔌 API Endpoints

The FastAPI backend exposes the following endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API root |
| GET | `/api/health` | Health check |
| GET | `/api/model-info` | Model information |
| POST | `/api/predict` | Generate house price prediction |

### API Documentation

Once the backend is running, access the interactive Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

The exact request and response schemas are defined in `backend/schemas.py` and `backend/main.py`.

## 📊 Model Evaluation

The selected Extra Trees model achieved the following results on the held-out test set:

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error | $15,613.13 |
| Root Mean Squared Error | $27,221.68 |
| R² Score | 90.76% |

**Metric interpretation:**

- **MAE:** Average absolute difference between actual and predicted sale prices.
- **MSE:** Average squared prediction error.
- **RMSE:** Square root of the mean squared error, expressed in the target's currency.
- **R² Score:** Proportion of target variance explained by the regression model on the test set.

## ⚠️ Limitations

- The model is trained on the Ames Housing dataset, which represents residential properties in Ames, Iowa, USA.
- The model's predictions are based on the dataset's characteristics and US-dollar sale prices.
- Predictions should not be interpreted as actual property valuations in India or other housing markets.
- The model's performance on properties outside the training data distribution is not established.
- The application is an educational and predictive demonstration, not a professional property valuation service.
- The model has not been established as suitable for financial or real-estate investment decisions.

## 🚀 Future Enhancements

- Complete end-to-end integration testing.
- Strengthen cross-field input validation.
- Add prediction history with persistent storage.
- Add downloadable prediction reports.
- Implement user authentication.
- Add model monitoring and prediction analytics.
- Explore deployment using suitable cloud services.
- Evaluate the model on additional housing datasets.

## 👨‍💻 Author

**Shyam Kailash**

B.Tech – Artificial Intelligence and Machine Learning

Sri Shakthi Institute of Engineering and Technology, Coimbatore

**Areas of Interest:**
- Artificial Intelligence
- Machine Learning
- Full-Stack Development
- Data Science
- MLOps

## 📜 License

Choose and add an appropriate open-source license before distributing this repository.

## ⭐ Acknowledgements

- Ames Housing dataset contributors.
- Python and Scikit-learn communities.
- FastAPI documentation and community.
- React and Vite communities.

---

**House Price Prediction System**

*Combining Machine Learning and Full-Stack Development to build an interactive residential price prediction application.*
