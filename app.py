from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load Trained Model
with open("crop_model.pkl", "rb") as file:
    model = pickle.load(file)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Get Input Values
        N = float(request.form["N"])
        P = float(request.form["P"])
        K = float(request.form["K"])
        temperature = float(request.form["temperature"])
        humidity = float(request.form["humidity"])
        ph = float(request.form["ph"])
        rainfall = float(request.form["rainfall"])

        # Input Validation
        if N < 0 or P < 0 or K < 0:
            return render_template(
                "index.html",
                prediction_text="❌ N, P and K values cannot be negative."
            )

        if temperature < -20 or temperature > 60:
            return render_template(
                "index.html",
                prediction_text="❌ Temperature should be between -20°C and 60°C."
            )

        if humidity < 0 or humidity > 100:
            return render_template(
                "index.html",
                prediction_text="❌ Humidity should be between 0% and 100%."
            )

        if ph < 0 or ph > 14:
            return render_template(
                "index.html",
                prediction_text="❌ pH value should be between 0 and 14."
            )

        if rainfall < 0:
            return render_template(
                "index.html",
                prediction_text="❌ Rainfall cannot be negative."
            )

        # Prepare Data
        sample = np.array([[N, P, K, temperature, humidity, ph, rainfall]])

        # Prediction
        prediction = model.predict(sample)[0].title()

        # Confidence Score (Random Forest)
        confidence = None

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(sample)
            confidence = round(np.max(probability) * 100, 2)

        # Farming Tips
        crop_tips = {
            "Rice": "Maintain standing water and ensure regular irrigation.",
            "Maize": "Requires well-drained soil and moderate rainfall.",
            "Cotton": "Prefers warm temperatures and black soil.",
            "Sugarcane": "Needs plenty of water and fertile soil.",
            "Wheat": "Grow in cool weather with moderate irrigation.",
            "Coffee": "Requires shade and high rainfall.",
            "Jute": "Best grown in warm and humid climates.",
            "Mango": "Requires good sunlight and well-drained soil.",
            "Banana": "Needs rich organic soil and regular watering."
        }

        tip = crop_tips.get(
            prediction,
            "Follow proper irrigation and nutrient management for better yield."
        )

        return render_template(
            "index.html",
            prediction_text=f"🌾 Recommended Crop: {prediction}",
            confidence=confidence,
            tip=tip
        )

    except ValueError:
        return render_template(
            "index.html",
            prediction_text="❌ Please enter valid numeric values."
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"❌ Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)