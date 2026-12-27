# Medical Insurance Cost Prediction

An end-to-end machine learning project that estimates medical insurance charges from customer details using **Multiple Linear Regression**. The interactive application is built with **Gradio** and can be deployed as a Python web service.

> **Disclaimer:** Predictions are educational estimates from a public dataset. They are not official insurance quotes and should not be used as the sole basis for financial or medical decisions.

## Live Demo

- **Deployed application:** Add your Render URL here after deployment.
- **GitHub repository:** Add your repository URL here.

## Problem Statement

Insurance charges can vary based on customer characteristics. This project explores whether features such as age, BMI, smoking status, number of children, gender, and residential region can help estimate an individual's medical insurance charges.

- **Machine learning task:** Supervised regression
- **Target variable:** `charges`
- **Input features:** `age`, `sex`, `bmi`, `children`, `smoker`, `region`
- **Algorithm:** Multiple Linear Regression

## Dataset

The project uses the **Medical Cost Personal Dataset** published on Kaggle:

- Dataset: [Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance)
- Source file: `insurance.csv`
- Original dataset contains 1,338 records and 7 columns.

The app downloads the public dataset at startup using `kagglehub`.

## Data Preprocessing

1. Load the CSV dataset with Pandas.
2. Remove duplicate records.
3. Trim whitespace and normalize categorical text to lowercase.
4. Fill missing numeric values with the median and categorical values with the mode, if any are present.
5. Apply one-hot encoding to `sex`, `smoker`, and `region`.
6. Separate predictors (`X`) from the target (`y`).
7. Split the data into training and testing sets using an 80/20 split and `random_state=42`.

## Model

A `LinearRegression` model from Scikit-learn is trained on the training split. The deployed app repeats the same preprocessing and training workflow when it starts, then uses the trained model to predict charges for user-entered customer details.

## Evaluation

The model is evaluated on the held-out test set using:

| Metric | Meaning |
|---|---|
| MAE | Mean Absolute Error; average absolute prediction error |
| MSE | Mean Squared Error; average squared prediction error |
| RMSE | Root Mean Squared Error; error expressed in the target's units |
| R² Score | Proportion of target variation explained by the model |

The application displays the measured MAE, MSE, RMSE, and R² Score at runtime. Record the values from your successful run here if your project submission requires fixed results.

## Application Features

- Age input
- BMI input
- Number of children input
- Gender selection
- Smoking status selection
- Region selection
- Predicted insurance charge
- Model evaluation metrics

## Screenshots

Add your own screenshots to the `screenshots/` folder and update the filenames below if needed.

### Application interface
![Application interface](screenshots/app-interface.png)

### Prediction test case 1
![Prediction test case 1](screenshots/prediction-test-1.png)

### Prediction test case 2
![Prediction test case 2](screenshots/prediction-test-2.png)

### Model evaluation
![Model evaluation](screenshots/model-evaluation.png)

## Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/YOUR-USERNAME/medical-insurance-cost-prediction.git
cd medical-insurance-cost-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the application
python app.py
```

Open the local URL printed in the terminal.

## Deployment

This application is configured for deployment as a Render Python Web Service.

- **Build command:** `pip install -r requirements.txt`
- **Start command:** `python app.py`
- The app binds to `0.0.0.0` and uses the `PORT` environment variable supplied by the host.

See the [Render Web Services documentation](https://render.com/docs/web-services).

## Project Structure

```text
medical-insurance-cost-prediction/
├── app.py
├── requirements.txt
├── README.md
└── screenshots/
    ├── app-interface.png
    ├── prediction-test-1.png
    ├── prediction-test-2.png
    └── model-evaluation.png
```

## Limitations

- The dataset is relatively small and may not represent all populations or insurance markets.
- Linear Regression assumes a linear relationship between the input features and the target.
- Predictions are estimates and can be inaccurate for individual cases, especially where costs are affected by factors not included in the dataset.
- The model does not include all possible health, policy, provider, geographic, or economic variables.
- The app trains the model at startup and requires internet access to download the public dataset.
- This project is an educational demonstration, not a production insurance-pricing system.

## Tools & Technologies

Python, Pandas, NumPy, Scikit-learn, Gradio, KaggleHub, GitHub, Render.

## Author

Add your name and professional profile links here.
