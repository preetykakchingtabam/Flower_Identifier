from flask import Flask, render_template, request
import os
from utils.predict import predict_flower

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
MODEL_PATH = "model/flower_model.h5"

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["file"]
        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            label, confidence = predict_flower(MODEL_PATH, filepath)
            return render_template(
                "index.html",
                uploaded_image=filepath,
                label=label,
                confidence=f"{confidence*100:.2f}%"
            )
    return render_template("index.html", uploaded_image=None)

if __name__ == "__main__":
    app.run(debug=True)
