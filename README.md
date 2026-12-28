# Iris Prediction UI

Run these commands from this folder:

```bash
pip install -r requirement.txt
uvicorn main:app --reload
```

Open http://127.0.0.1:8000/ in your browser. Do not open the HTML directly for predictions: the interface needs the FastAPI backend.

Live app: https://iris-prediction-app-3ug1.onrender.com

The Render free instance can spin down when idle, so the first request after inactivity may take 50 seconds or more.

The UI calls POST /predict using four flower measurements, and displays the predicted species and all three model probabilities.

The original notebook saved the pipeline before fitting and later fitted it to already standardized inputs. This project includes a corrected pipeline trained on the raw Iris data with the notebook's original 80/20 split (random_state=43), using StandardScaler followed by LogisticRegression. The notebook and separately saved original model and scaler are included unchanged for reference. The corrected pipeline is serialized with scikit-learn 1.8.0.
