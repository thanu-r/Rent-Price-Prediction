# Rent Price Prediction Project

This project is a simple Streamlit web app for:

- exploring rent market trends with interactive visualizations
- training a machine learning model on a Kaggle housing-rent dataset
- predicting monthly rent from listing details

## Dataset

- Original source: Kaggle `House Rent Prediction Dataset`
- Kaggle page: `https://www.kaggle.com/datasets/iamsouravbanerjee/house-rent-prediction-dataset`
- Local file added to this project: `data/House_Rent_Dataset.csv`

## What the app includes

- analytics dashboard with rent distribution, average rent by city, size vs rent, BHK comparison, and correlation heatmap
- prediction form for city, locality, BHK, size, bathrooms, floor, furnishing, tenant type, and contact type
- dataset explorer tab for a quick table preview

## Project structure

```text
Rent Price Prediction/
├── app.py
├── data/
│   └── House_Rent_Dataset.csv
├── requirements.txt
└── src/
    └── rent_price_prediction/
        ├── __init__.py
        ├── data.py
        └── model.py
```

## Run locally

1. Create a virtual environment
2. Install dependencies
3. Start the app

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

After launch, open:

`http://localhost:8501`

Alternative:

```powershell
streamlit run streamlit_app.py
```

## Model details

- target: `Rent`
- model: `RandomForestRegressor`
- preprocessing:
  - numeric imputation
  - categorical imputation
  - one-hot encoding
  - engineered floor and listing-age features

## Notes

- I used the Kaggle rent dataset instead of a house sale-price dataset because your project goal is rent price prediction.
- The app trains the model automatically when it starts, so no separate training step is required.
- `app.py` is now a launcher so you can run the project with `python app.py`.
