# Book Price Estimator

A scikit-learn training project that estimates a used book's resale price from its original price, age, and condition. The exported model powers price suggestions in the [Book Marketplace](https://github.com/George13137171/market).

## Train the model

From the repository root, run the following in PowerShell. Python 3.14 is recommended for the pinned dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

The script reads `book.csv`, prints the holdout mean absolute error (MAE), and writes or replaces `book_price_model.joblib` in the project directory.

## Dataset and model

Despite its extension, `book.csv` is tab-separated. It contains synthetic examples with columns `title`, `original_price`, `years`, `condition`, and `resale_price`.

- The split groups rows by title so the same title stays on one side of the training and holdout split.
- The pipeline one-hot encodes condition and fits a linear regression on condition, original price, and age. Title is used for grouping and is dropped during preprocessing.
- The reported MAE measures the average absolute error on held-out synthetic examples. Performance on real listings requires evaluation with real sales data.

## Use the exported model

Load the exported artifact in an environment with compatible package versions and call `predict` with a pandas DataFrame containing `original_price`, `years`, and `condition`. For the marketplace integration, place the artifact at `backend/book_price_model.joblib` in the marketplace repository and rebuild its backend container.

## Data dictionary

| Column | Role |
| --- | --- |
| `title` | Groups records of the same book for evaluation |
| `original_price` | Numeric input representing the original price |
| `years` | Numeric input representing the age of the book |
| `condition` | Categorical input describing its condition |
| `resale_price` | Training target |

## Training and evaluation workflow

1. Load the tab-separated file with pandas and inspect its shape, types, and missing values.
2. Use `GroupShuffleSplit` with a 20% holdout of title groups and random seed 42. The share of held-out rows can differ from 20% when titles have different numbers of rows.
3. Fit the preprocessing and regression steps together as a scikit-learn pipeline. Conditions are one-hot encoded, while both numeric inputs pass through unchanged.
4. Evaluate the held-out predictions with MAE, expressed in the same units as resale price.
5. Export the fitted pipeline with Joblib so inference uses the same preprocessing as training.

## Prediction example

```python
import joblib
import pandas as pd

model = joblib.load("book_price_model.joblib")
book = pd.DataFrame([
    {"original_price": 30.0, "years": 2, "condition": "good"}
])
print(float(model.predict(book)[0]))
```

## Limitations

The regression model learns the patterns present in the synthetic dataset. Market demand, rare editions, and seller behavior are outside its inputs. The marketplace API rounds the model output and floors negative predictions at zero before displaying an estimate.

| File | Purpose |
| --- | --- |
| `main.py` | Training, evaluation, and model export |
| `book.csv` | Tab-separated dataset |
| `book_price_model.joblib` | Fitted preprocessing and regression pipeline |
| `requirements.txt` | Pinned Python dependencies |
