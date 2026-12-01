# Online Shopping Purchase Intention Prediction

A Machine Learning project using a Decision Tree Classifier to predict whether an e-commerce browsing session results in a purchase.

## Dataset
- UCI Online Shoppers Purchasing Intention Dataset (ID 468)
- 12,330 sessions, 17 input attributes and one target (`Revenue`)
- Source: https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
- Citation: Sakar, C. & Kastro, Y. (2018). https://doi.org/10.24432/C5F88Q

## Files
- `Online_Shopping_Purchase_Intention.ipynb`: complete analysis, training, evaluation, graphs and automatic report generation.
- `app.py`: Streamlit interface for interactive predictions.
- `requirements.txt`: Python dependencies.
- `README.md`: project instructions.

## Run the notebook
1. Install Python packages: `pip install -r requirements.txt`
2. Start Jupyter: `jupyter notebook`
3. Open `Online_Shopping_Purchase_Intention.ipynb` and run all cells from top to bottom.
4. The notebook fetches the dataset from UCI, saves graphs in `outputs/`, saves `decision_tree_purchase_model.joblib`, and creates `Online_Shopping_Purchase_Intention_Report.docx` with actual metrics and graphs.

Google Colab alternative: upload the notebook to Colab and use Runtime > Run all. Internet access is needed to fetch the dataset.

## Run the live app locally
1. Run the notebook first to create `decision_tree_purchase_model.joblib`, or let the app train it automatically with internet access.
2. Run: `streamlit run app.py`

## Deployment
Push `app.py`, `requirements.txt`, and (optionally) `decision_tree_purchase_model.joblib` to GitHub. Deploy the repository using Streamlit Community Cloud, selecting `app.py` as the main file. If the model file is not included, the app downloads the UCI dataset and trains the model on first launch.

## Methodology
- Stratified 80:20 train/test split
- OneHotEncoder for categorical features
- DecisionTreeClassifier with Gini criterion, max_depth=6, min_samples_leaf=20 and class_weight='balanced'
- Metrics: accuracy, balanced accuracy, precision, recall, F1, ROC-AUC and average precision
- Accuracy alone is not sufficient because purchase sessions are a minority class.

## Responsible use
The model is an educational demonstration trained on historical data. Predictions are not guarantees and should not be used as the sole basis for customer decisions. Do not enter personal or sensitive customer information.
