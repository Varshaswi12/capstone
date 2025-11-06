# train_models.py  (fixed shapes)
import os, glob, pickle, argparse
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

class Seq2SeqLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, horizon=24):
        super().__init__()
        self.encoder = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.decoder = nn.LSTM(1, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
        self.horizon = horizon
    def forward(self, x):
        # x: (B, lookback, 1)
        _, (h, c) = self.encoder(x)
        dec_in = torch.zeros(x.size(0), 1, 1, device=x.device)
        outputs = []
        h_dec, c_dec = h, c
        for t in range(self.horizon):
            out, (h_dec, c_dec) = self.decoder(dec_in, (h_dec, c_dec))
            pred = self.fc(out)
            outputs.append(pred)
            dec_in = pred
        return torch.cat(outputs, dim=1).squeeze(-1)  # (B, horizon)

def train_one(npz_path, epochs=10, batch_size=64, lr=1e-3, device=None):
    data = np.load(npz_path, allow_pickle=True)
    X = data['X'].astype('float32')  # shape (N, lookback)
    Y = data['Y'].astype('float32')  # shape (N, horizon)
    # --- Fix shapes: add channel dim to X so it becomes (N, lookback, 1)
    X = X[..., np.newaxis]  # now (N, lookback, 1)
    state_name = os.path.basename(npz_path).split("_")[1]
    lookback = X.shape[1]; horizon = Y.shape[1]
    n = len(X); split = int(n*0.8)
    X_tr, X_val = X[:split], X[split:]
    Y_tr, Y_val = Y[:split], Y[split:]
    # Create DataLoaders with correct shapes
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr)), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(Y_val)), batch_size=batch_size, shuffle=False)

    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    model = Seq2SeqLSTM(input_size=1, hidden_size=64, num_layers=2, horizon=horizon).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best_val = float("inf")
    for ep in range(1, epochs+1):
        model.train(); train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)            # pred shape (B, horizon)
            loss = loss_fn(pred, yb)
            loss.backward(); opt.step()
            train_loss += loss.item()*xb.size(0)
        train_loss /= len(train_loader.dataset)
        model.eval(); val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += loss_fn(model(xb), yb).item()*xb.size(0)
        val_loss /= len(val_loader.dataset)
        print(f"{state_name} Ep{ep}/{epochs} train={train_loss:.6f} val={val_loss:.6f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, f"{state_name}_model.pt"))
            with open(os.path.join(MODEL_DIR, f"{state_name}_meta.pkl"), "wb") as f:
                pickle.dump({"lookback": lookback, "horizon": horizon}, f)
    print("Saved model for", state_name)

def main(state=None, epochs=10):
    npzs = glob.glob(os.path.join(MODEL_DIR, "train_*_res*_lb*_h*.npz"))
    if state:
        npzs = [p for p in npzs if f"_{state.replace(' ','_')}_res" in p]
    if not npzs:
        print("No .npz found. Run prepare_all_states.py first.")
        return
    for p in npzs:
        try:
            train_one(p, epochs=epochs)
        except Exception as e:
            print("Error training", p, e)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", default=None)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    main(state=args.state, epochs=args.epochs)
