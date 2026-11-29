# ER Wait Time Analysis and Prediction

Analyzes 5,000 emergency room visits across five hospitals and predicts a new patient's total wait using only what is known when they arrive. A Gradient Boosting model reaches a mean error of 11.5 minutes (R² 0.94 on held out visits), which helps ER managers plan staff for busy hours.

## Live Demo

https://mq-er-wait-time-prediction.streamlit.app/

## Tech Stack

Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit, Jupyter Notebook

## Getting Started

```bash
git clone https://github.com/Qasim00760/er-wait-time-prediction.git
cd er-wait-time-prediction
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501 and trains the model on first load from `data/er_visits.csv`. The full analysis, model comparison and leakage check are in `notebooks/er_wait_time_analysis.ipynb`.

The three stage times are left out of the model because they add up to the total wait, and outcome and satisfaction are recorded after the visit. Including them gives R² 0.998 on paper but a model that could never be used for a new patient.

Data source: [ER Wait Time](https://www.kaggle.com/datasets/rivalytics/er-wait-time) on Kaggle.

## Environment Variables

None. The project does not use API keys or secrets. `.env.example` is included and explains this.

## Screenshots

![Streamlit app predicting the wait for a new arrival](docs/screenshots/app.png)

## Project Structure

```
app.py          Streamlit app
src/            analysis, features, model training and evaluation
notebooks/      full analysis, model comparison and leakage check
data/           Kaggle dataset
reports/        exported tables and charts
```
