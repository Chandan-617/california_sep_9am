
from flask import Flask, request, render_template
import numpy as np
import joblib

app = Flask(__name__)

# Load ML model
obj = joblib.load('california.joblib')

model = obj['Model']
columns = obj['Columns']


@app.route('/')
def home():
    return render_template(
        'index.html',
        columns=columns,
        prediction=None,
        error=None
    )


@app.route('/predict', methods=['POST'])
def predict():

    try:
        input_data = []

        for col in columns:

            value = request.form.get(col)

            if value is None or value.strip() == "":
                raise ValueError(f"Please enter {col}")

            input_data.append(float(value))

        input_array = np.array(input_data).reshape(1, -1)

        prediction = model.predict(input_array)[0]

        return render_template(
            'index.html',
            columns=columns,
            prediction=round(float(prediction), 4),
            error=None
        )

    except Exception as e:

        return render_template(
            'index.html',
            columns=columns,
            prediction=None,
            error=str(e)
        )


if __name__ == '__main__':
    app.run(debug=True)
