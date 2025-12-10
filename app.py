from flask import Flask, render_template, request
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import datetime as dt

# ✅ GROQ + ENV SETUP
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ✅ LOAD TRAINED ML MODEL
model = joblib.load("best_total_model.pkl")

# ✅ FLASK APP
app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""
    ai_text = ""

    if request.method == "POST":

        # ✅ USER INPUT
        b = int(request.form["branch"])
        c = int(request.form["city"])
        ct = int(request.form["customer"])
        g = int(request.form["gender"])
        p = int(request.form["product"])
        unit = float(request.form["price"])
        qty = int(request.form["quantity"])
        rating = float(request.form["rating"])

        # ✅ DATAFRAME FOR PREDICTION
        data = pd.DataFrame([[b, c, ct, g, p, unit, qty, rating]],
            columns=["Branch","City","Customer_Type","Gender",
                     "Product_Line","Unit_Price","Quantity","Rating"])

        # ✅ ML PREDICTION
        pred = model.predict(data)[0]
        prediction = f"₹ {round(pred,2)}"

        # ✅ SALES TREND GRAPH
        dates = [dt.date.today() + dt.timedelta(days=i*5) for i in range(6)]

        trend_sales = [
            pred * 0.8,
            pred * 0.9,
            pred,
            pred * 1.05,
            pred * 1.10,
            pred * 1.15
        ]

        plt.figure()
        plt.plot(dates, trend_sales, marker="o")
        plt.title("Predicted Sales Trend")
        plt.xlabel("Date")
        plt.ylabel("Expected Sales")
        plt.xticks(rotation=30)
        plt.grid()
        plt.tight_layout()
        plt.savefig("static/graphs/predicted_trend.png")
        plt.close()

        # ✅ GROQ LLM AI SUGGESTION
        prompt = f"""
You are an inventory optimization expert.
Give 4 short bullet-point stock suggestions based on:

Branch={b}, City={c}, CustomerType={ct}, Gender={g},
ProductLine={p}, UnitPrice={unit}, Quantity={qty}, Rating={rating},
PredictedTotal={round(pred,2)}
"""

        try:
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}]
            )
            ai_text = response.choices[0].message.content

        except Exception as e:
            ai_text = "LLM Error: " + str(e)

    return render_template("index.html",
                           prediction=prediction,
                           ai_text=ai_text)

if __name__ == "__main__":
    app.run(debug=True)
