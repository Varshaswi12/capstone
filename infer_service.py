# infer_service.py
from flask import Flask, request, jsonify, render_template
import os, glob, pickle, numpy as np, pandas as pd

# Try import torch (optional)
USE_TORCH = True
try:
    import torch
    import torch.nn as nn

    class Seq2SeqLSTM(nn.Module):
        def __init__(self, input_size=1, hidden_size=64, num_layers=2, horizon=24):
            super().__init__()
            self.encoder = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
            self.decoder = nn.LSTM(1, hidden_size, num_layers, batch_first=True)
            self.fc = nn.Linear(hidden_size, 1)
            self.horizon = horizon

        def forward(self, x):
            _, (h, c) = self.encoder(x)
            dec_in = torch.zeros(x.size(0), 1, 1, device=x.device)
            outputs = []
            h_dec, c_dec = h, c
            for _ in range(self.horizon):
                out, (h_dec, c_dec) = self.decoder(dec_in, (h_dec, c_dec))
                pred = self.fc(out)
                outputs.append(pred)
                dec_in = pred
            return torch.cat(outputs, dim=1).squeeze(-1)
except Exception:
    USE_TORCH = False

MODEL_DIR = "models"
app = Flask(__name__, template_folder="templates")

def find_files(state, resolution):
    key = state.replace(" ", "_")
    model_file = os.path.join(MODEL_DIR, f"{key}_model.pt")
    meta_file = os.path.join(MODEL_DIR, f"{key}_meta.pkl")
    scaler_file = os.path.join(MODEL_DIR, f"scaler_{key}_res{resolution}.pkl")
    npz_pattern = os.path.join(MODEL_DIR, f"train_{key}_res{resolution}_lb*_h*.npz")
    npzs = glob.glob(npz_pattern)
    return (
        model_file if os.path.exists(model_file) else None,
        meta_file if os.path.exists(meta_file) else None,
        scaler_file if os.path.exists(scaler_file) else None,
        npzs[0] if npzs else None,
    )

def linear_forecast(last_readings, horizon):
    from sklearn.linear_model import LinearRegression
    arr = np.array(last_readings).reshape(-1, 1)
    x = np.arange(len(arr)).reshape(-1, 1)
    model = LinearRegression().fit(x, arr)
    next_x = np.arange(len(arr), len(arr) + horizon).reshape(-1, 1)
    preds = model.predict(next_x).reshape(-1)
    return preds, preds * 0.95, preds * 1.05

@app.route("/")
def home():
    return render_template("dashboard.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        state = data.get("state")
        resolution = data.get("resolution", "hour")
        last_ts = data.get("last_timestamp")
        last_readings = data.get("last_readings", [])
        horizon = int(data.get("horizon", 24))

        if not state or not last_ts or len(last_readings) == 0:
            return jsonify({"error": "Please provide state, last_timestamp, and last_readings"}), 400

        model_file, meta_file, scaler_file, _ = find_files(state, resolution)
        scaler = (
            pickle.load(open(scaler_file, "rb"))
            if scaler_file and os.path.exists(scaler_file)
            else None
        )

        if USE_TORCH and model_file and meta_file and os.path.exists(model_file):
            meta = pickle.load(open(meta_file, "rb"))
            lookback = meta["lookback"]
            model_h = meta["horizon"]
            use_h = min(model_h, horizon)
            arr = np.array(last_readings, dtype=float)

            if len(arr) < lookback:
                pad = np.full(lookback - len(arr), arr[-1] if len(arr) > 0 else 0.0)
                arr = np.concatenate([pad, arr])
            else:
                arr = arr[-lookback:]

            if scaler is not None:
                arr_s = scaler.transform(arr.reshape(-1, 1)).reshape(1, lookback, 1).astype("float32")
            else:
                arr_s = arr.reshape(1, lookback, 1).astype("float32")

            import torch
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = Seq2SeqLSTM(input_size=1, hidden_size=64, num_layers=2, horizon=model_h).to(device)
            model.load_state_dict(torch.load(model_file, map_location=device))
            model.eval()
            with torch.no_grad():
                x = torch.from_numpy(arr_s).to(device)
                pred_s = model(x).cpu().numpy().reshape(-1)

            if scaler is not None:
                pred = scaler.inverse_transform(pred_s.reshape(-1, 1)).reshape(-1)
            else:
                pred = pred_s

            preds = pred[:use_h]
            lower = preds * 0.95
            upper = preds * 1.05

        else:
            preds, lower, upper = linear_forecast(last_readings, horizon)
            use_h = len(preds)

        last = pd.to_datetime(last_ts)
        if resolution == "hour":
            step = pd.Timedelta(hours=1)
        elif resolution == "minute":
            step = pd.Timedelta(minutes=1)
        elif resolution == "day":
            step = pd.Timedelta(days=1)
        else:
            step = pd.Timedelta(hours=1)

        output = []
        for i in range(use_h):
            ts = last + step * (i + 1)
            output.append(
                {"ds": str(ts), "pred": float(preds[i]), "lower": float(lower[i]), "upper": float(upper[i])}
            )

        return jsonify({"predictions": output})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
