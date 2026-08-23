# Car Price Prediction

A machine learning application for predicting car prices based on various vehicle-related features.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Features

- Data preprocessing and cleaning
- Feature engineering
- Exploratory data analysis
- Categorical feature encoding
- Machine learning model training
- Model evaluation
- Car price prediction through a Streamlit interface
- Saved model for making predictions

## Machine Learning

The project uses a regression pipeline consisting of:

- StandardScaler for feature scaling
- PolynomialFeatures for feature transformation
- Ridge Regression for price prediction

The trained model and feature list are saved using Joblib.

## Dataset

The dataset contains vehicle-related information such as:

- Make
- Model
- Year
- Engine HP
- Engine Cylinders
- Transmission Type
- Market Category
- MSRP

## Project Structure

The project contains the following main components:

- **app.py** – Streamlit application for car price prediction
- **main.py** – Main project functionality
- **model_train.py** – Model training and evaluation
- **image_features.py** – Feature-related processing
- **data.csv** – Original dataset
- **preprocessed_data.csv** – Preprocessed dataset
- **car_price_model.pkl** – Saved trained model
- **model_features.pkl** – Saved feature information
- **EDA visualizations** – Visualizations generated during exploratory data analysis

## How to Run

1. Clone the repository.
2. Open the project folder in VS Code or any Python IDE.
3. Install the required dependencies.
4. Run the Streamlit application using:

```bash
streamlit run app.py
