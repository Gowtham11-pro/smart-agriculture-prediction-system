# smart-agriculture-prediction-system
An integrated cyber-physical farm management platform combining XGBoost macroeconomic market price forecasting with post-harvest biochemical spoilage diagnostics and an asynchronous AI chat assistant.
# Smart Agriculture Prediction System 🌿

An advanced, decoupled 3-tier cyber-physical ecosystem designed for smallholder farmers. This platform bridges **Macroeconomic Data Science** (predicting future market values) with **Post-Harvest Biophysics and Food Engineering** (simulating biological crop degradation thresholds), supported by an **Asynchronous NLP Advisory Assistant**.

---

## Key Features

### 1. Market Price Prediction Engine (Data Science Core)
* **Predictive Analytics:** Implements a high-performance **XGBoost Regressor** trained on **1,118,899 government market transaction records** fetched from the official **Agmarknet Portal**.
* **Feature Engineering:** Extracts cyclical temporal vectors (`Year`, `Month`, `Day`, `DayOfWeek`, `Quarter`, `WeekOfYear`) to map non-linear seasonal supply shocks.
* **Performance Metrics:** Achieved an **$R^2$ Score of 0.7460 (74.6% confidence accuracy)** and a Mean Absolute Error (MAE) of ₹834.43, outperforming standard Random Forest and Linear Regression benchmarks.

### 2. Smart Spoilage Predictor (Food Engineering Core)
* **Biophysical Simulation:** Ingests live thermodynamic constraints—**Ambient Temperature (°C)** and **Relative Humidity (% RH)**—to evaluate crop shelf life.
* **Mathematical Decay Core:** Utilizes an aggressive exponential decay function to model accelerated cellular respiration rates:
    $$\text{Estimated Days} = \text{Minimum Days} + (\text{Base Days} - \text{Minimum Days}) \times \left(\frac{\text{Condition Score}}{100}\right)^{1.5}$$
* **Pathogen Diagnostics:** Flags real-world microbiological risks such as *Aspergillus flavus* mold / toxic *Aflatoxin B1* production in dry grains, and autocatalytic *ethylene gas buildup* in perishables before physical decay visible.

### 3. Krishi Mitra AI (Conversational Intelligence)
* **Asynchronous Interface:** A lightweight, event-driven floating console deployed using asynchronous JavaScript `Fetch API` integrations.
* **Intent Parsing:** A rule-based keyword indexing script matching incoming string tokens with an agricultural knowledge base (`AGRI_KB`) for real-time pest and crop diagnostics.

---

##  Technology Stack & Architecture

* **Frontend Tier:** HTML5 Semantic Layouts, CSS3 Layout Grids, Asynchronous JavaScript (Vanilla JS).
* **Application Tier:** Python Flask, Flask-CORS (Cross-Origin Resource Sharing enablement).
* **Database & Storage:** MySQL Relational Schema, SQLAlchemy Engine, Joblib Binary Serializer.
* **Machine Learning Engine:** XGBoost Regressor, Scikit-Learn Statistics Modelers, Pandas Dataframes, NumPy Matrices.

---

##  Repository Structure

```text
├── agri_model.pkl          # Serialized pre-trained binary model weights (XGBoost)
├── app.py                  # Python Flask core backend REST API gateway service
├── agri_modules.js         # Asynchronous client network interface & Chatbot module
├── agri_price_predictor.py # Data pipeline training script (Ingestion -> XGBoost Train)
├── fast_import.py          # SQLAlchemy-driven bulk database pipeline manager
├── dashboard.html          # Main farmer command center analytics dashboard view
├── index.html              # Secure system entry login panel interface
├── market.html             # Market price interface and visual metric controllers
├── expense.html            # Financial inflation control asset tracking layout
├── check_labels.py         # Testing script for LabelEncoder vocabulary boundaries
└── README.md               # Repository documentation file
