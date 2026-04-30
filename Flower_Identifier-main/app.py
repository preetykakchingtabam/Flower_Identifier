# from flask import Flask, render_template, request
# import os
# from utils.predict import predict_flower

# app = Flask(__name__)

# UPLOAD_FOLDER = "static/uploads"
# MODEL_PATH = "model/flower_model.h5"

# # Ensure upload folder exists
# os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# @app.route("/", methods=["GET", "POST"])
# def index():
#     if request.method == "POST":
#         file = request.files["file"]
#         if file:
#             filepath = os.path.join(UPLOAD_FOLDER, file.filename)
#             file.save(filepath)

#             label, confidence = predict_flower(MODEL_PATH, filepath)
#             return render_template(
#                 "index.html",
#                 uploaded_image=filepath,
#                 label=label,
#                 confidence=f"{confidence*100:.2f}%"
#             )
#     return render_template("index.html", uploaded_image=None)

# if __name__ == "__main__":
#     app.run(debug=True)


from flask import Flask, render_template, request
import os
import webbrowser
from threading import Timer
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

# Function to launch the browser
def open_browser():
    webbrowser.open_new("http://127.0.0.1:5000")

if __name__ == "__main__":
    # Start a timer to open the browser after 1.5 seconds 
    # (Giving the Flask server time to boot up)
    Timer(1.5, open_browser).start()
    
    # Run the Flask app
    # Set use_reloader=False if you find it opens the browser window twice
    app.run(debug=True, use_reloader=False)