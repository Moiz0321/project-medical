import os

import gradio as gr
import kagglehub
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Download the public Medical Cost Personal Dataset from Kaggle.
dataset_dir = kagglehub.dataset_download("mirichoi0218/insurance")
csv_path = os.path.join(dataset_dir, "insurance.csv")
df = pd.read_csv(csv_path)

# Basic preprocessing, consistent with the training workflow.
df = df.drop_duplicates().copy()

for column in df.select_dtypes(include="object").columns:
    df[column] = df[column].str.strip().str.lower()

for column in df.select_dtypes(include=np.number).columns:
    df[column] = df[column].fillna(df[column].median())

for column in df.select_dtypes(include="object").columns:
    if df[column].isna().any():
        df[column] = df[column].fillna(df[column].mode()[0])

# One-hot encode categorical features.
df_encoded = pd.get_dummies(
    df,
    columns=["sex", "smoker", "region"],
    drop_first=True,
    dtype=int
)

X = df_encoded.drop(columns=["charges"])
y = df_encoded["charges"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate on the held-out test set.
test_predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, test_predictions)
mse = mean_squared_error(y_test, test_predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, test_predictions)


def predict_insurance(age, bmi, children, gender, smoker, region):
    values = {
        "age": age,
        "bmi": bmi,
        "children": children,
        "sex": gender.lower(),
        "smoker": smoker.lower(),
        "region": region.lower(),
    }
    input_df = pd.DataFrame([values])

    # Use the same one-hot feature columns as the training data.
    # Do NOT use drop_first=True on a one-row input: that would drop
    # the only category present and encode every category as the baseline.
    input_encoded = pd.get_dummies(
        input_df,
        columns=["sex", "smoker", "region"],
        drop_first=False,
        dtype=int,
    )
    input_encoded = input_encoded.reindex(columns=X.columns, fill_value=0)

    prediction = float(model.predict(input_encoded)[0])
    return f"Estimated insurance charges: ${prediction:,.2f}"


with gr.Blocks(title="Medical Insurance Cost Prediction") as demo:
    gr.Markdown(
        """
        # Medical Insurance Cost Prediction
        Estimate medical insurance charges using a Multiple Linear Regression model.

        Enter the customer's details and select **Predict Insurance Cost**.
        """
    )

    with gr.Row():
        age = gr.Number(label="Age (years)", value=30, minimum=18, maximum=100, precision=0)
        bmi = gr.Number(label="BMI", value=25.5, minimum=10, maximum=60)

    with gr.Row():
        children = gr.Number(label="Number of children", value=1, minimum=0, maximum=10, precision=0)
        gender = gr.Dropdown(["female", "male"], value="male", label="Gender")

    with gr.Row():
        smoker = gr.Dropdown(["no", "yes"], value="no", label="Smoking status")
        region = gr.Dropdown(
            ["northeast", "northwest", "southeast", "southwest"],
            value="southeast",
            label="Region",
        )

    predict_button = gr.Button("Predict Insurance Cost", variant="primary")
    prediction_output = gr.Textbox(label="Prediction result", interactive=False)

    predict_button.click(
        fn=predict_insurance,
        inputs=[age, bmi, children, gender, smoker, region],
        outputs=prediction_output,
    )

    gr.Markdown("## Model evaluation (held-out test set)")
    gr.Markdown(
        f"""
        - **MAE:** ${mae:,.2f}
        - **MSE:** {mse:,.2f}
        - **RMSE:** ${rmse:,.2f}
        - **R² Score:** {r2:.4f}

        **Note:** This is an educational estimate based on a public dataset,
        not an official insurance quote or financial/medical advice.
        """
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    demo.launch(server_name="0.0.0.0", server_port=port, share=False)
