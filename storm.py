"""Forecast the Dst geomagnetic index 1 to 6 hours ahead from solar wind measured upstream of Earth.

Data: NASA OMNI2 hourly files (SPDF). Train 1995-2011, choose settings on 2012-2014, test 2015-2024.
"""
import concurrent.futures as cf
import json
import pathlib
import time
import urllib.request

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import torch
from torch import nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{}.dat"
# name: (column in the OMNI2 file, value that marks a missing measurement)
COLUMNS = {
    "b": (8, 999.9), "bx": (12, 999.9), "by": (15, 999.9), "bz": (16, 999.9),
    "temp": (22, 9999999.0), "density": (23, 999.9), "speed": (24, 9999.0),
    "pressure": (28, 99.99), "dst": (40, 99999),
}
LEADS = [1, 2, 3, 4, 5, 6]
WINDOW = 48
STORM = -50  # nT, the usual limit for a moderate storm
OUT = pathlib.Path("results")


def fetch(year, folder=pathlib.Path("data")):
    folder.mkdir(exist_ok=True)
    path = folder / f"omni2_{year}.dat"
    for attempt in range(6):
        if path.exists():
            break
        try:
            with urllib.request.urlopen(URL.format(year), timeout=60) as reply:
                path.write_bytes(reply.read())
        except OSError:
            if attempt == 5:
                raise
            time.sleep(15 * (attempt + 1))
    return path


def parse(path):
    raw = pd.read_csv(path, sep=r"\s+", header=None)
    day = pd.to_datetime(raw[0].astype(str) + raw[1].astype(str).str.zfill(3), format="%Y%j")
    frame = pd.DataFrame(index=day + pd.to_timedelta(raw[2], unit="h"))
    for name, (column, missing) in COLUMNS.items():
        values = raw[column].to_numpy(float)
        frame[name] = np.where(values >= missing, np.nan, values)
    return frame


def load(years):
    with cf.ThreadPoolExecutor(3) as pool:
        frame = pd.concat(pool.map(lambda y: parse(fetch(y)), years)).sort_index()
    frame = frame.asfreq("h")
    drivers = [c for c in frame if c != "dst"]
    # Short gaps are carried forward. Only past values are used, never later ones.
    frame[drivers] = frame[drivers].ffill(limit=6)
    # Electric field that drives storms: speed times southward magnetic field, in mV/m.
    frame["vbs"] = frame.speed * np.maximum(-frame.bz, 0) * 1e-3
    return frame


def tabular(frame):
    """Lags and running summaries that use only the current hour and earlier."""
    parts = {}
    for name in ["dst", "bz", "vbs", "speed", "density", "pressure", "b", "by"]:
        for lag in (0, 1, 2, 3, 6, 12, 24):
            parts[f"{name}_{lag}"] = frame[name].shift(lag)
    for name in ["vbs", "bz", "pressure", "dst"]:
        for hours in (3, 6, 12, 24, 48):
            window = frame[name].rolling(hours, min_periods=max(1, hours // 2))
            parts[f"{name}_mean{hours}"] = window.mean()
            parts[f"{name}_min{hours}"] = window.min()
    parts["dst_change3"] = frame.dst - frame.dst.shift(3)
    return pd.DataFrame(parts, index=frame.index)


def obrien_mcpherron(dst, vbs, pressure, steps):
    """Physics baseline (O'Brien and McPherron, 2000). Future solar wind is unknown, so it is held constant."""
    offset = 7.26 * np.sqrt(np.maximum(pressure, 0)) - 11.0
    star = dst - offset
    injection = np.where(vbs > 0.49, -4.4 * (vbs - 0.49), 0.0)
    decay = 2.40 * np.exp(9.74 / (4.69 + vbs))
    out = []
    for _ in range(steps):
        star = star + injection - star / decay
        out.append(star + offset)
    return np.stack(out, 1)


class StormNet(nn.Module):
    """LSTM that returns low, middle and high estimates (10, 50 and 90 percent) of the change in Dst."""

    def __init__(self, inputs, hidden=96):
        super().__init__()
        self.lstm = nn.LSTM(inputs, hidden, 2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden, len(LEADS) * 3)

    def forward(self, x):
        return self.head(self.lstm(x)[0][:, -1]).view(-1, len(LEADS), 3)


def pinball(pred, target, weight, levels=(0.1, 0.5, 0.9)):
    level = torch.tensor(levels, device=pred.device)
    error = target[..., None] - pred
    return (torch.maximum(level * error, (level - 1) * error).mean((1, 2)) * weight).mean()


def windows(frame, names, mean, std):
    values = ((frame[names] - mean) / std).to_numpy(np.float32)
    return np.lib.stride_tricks.sliding_window_view(values, WINDOW, axis=0).transpose(0, 2, 1)


def train_lstm(x, y, rows, epochs=12):
    """rows = {'train': ..., 'val': ...} are positions in x and y."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    net = StormNet(x.shape[2]).to(device)
    best, best_state = np.inf, None
    optim = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs)
    rng = np.random.default_rng(0)
    for epoch in range(epochs):
        net.train()
        order = rng.permutation(rows["train"])
        for start in range(0, len(order), 512):
            i = order[start:start + 512]
            target = torch.from_numpy(y[i]).to(device)
            # Storm hours are about 3 percent of the data, so large changes count for more.
            weight = 1 + target.abs().amax(1) / 10
            loss = pinball(net(torch.from_numpy(x[i].copy()).to(device)), target / 20, weight)
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optim.step()
        plan.step()
        score = rmse(run_lstm(net, x, rows["val"])[..., 1], y[rows["val"]])
        print(f"epoch {epoch} val rmse {score:.3f}", flush=True)
        if score < best:
            best, best_state = score, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net


@torch.no_grad()
def run_lstm(net, x, rows):
    net.eval()
    device = next(net.parameters()).device
    parts = [net(torch.from_numpy(x[rows[s:s + 4096]].copy()).to(device)).cpu() for s in range(0, len(rows), 4096)]
    return torch.cat(parts).numpy() * 20


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def onset_scores(pred, dst_now, future, level=STORM):
    """Quiet now: does Dst fall below the storm limit in the next 6 hours? Warn when the forecast falls below `level`."""
    quiet = dst_now > STORM
    truth, call = future[quiet].min(1) <= STORM, pred[quiet].min(1) <= level
    hit, miss = int((truth & call).sum()), int((truth & ~call).sum())
    false, right = int((~truth & call).sum()), int((~truth & ~call).sum())
    recall = hit / max(hit + miss, 1)
    return {"caught": hit, "missed": miss, "false_alarms": false, "recall": recall,
            "precision": hit / max(hit + false, 1), "tss": recall - false / max(false + right, 1)}


def best_level(pred, dst_now, future):
    """Models that aim for the average error are cautious, so the warning level is chosen on the validation years."""
    return max(range(-60, 1, 2), key=lambda level: onset_scores(pred, dst_now, future, level)["tss"])


def main():
    OUT.mkdir(exist_ok=True)
    frame = load(range(1995, 2025))
    features = tabular(frame)
    future = np.stack([frame.dst.shift(-lead) for lead in LEADS], 1)
    names = ["dst", "bz", "by", "b", "vbs", "speed", "density", "pressure"]
    fit = frame.index.year <= 2011
    mean, std = frame.loc[fit, names].mean(), frame.loc[fit, names].std()
    x = windows(frame, names, mean, std)
    # Position i in x covers hours i .. i+WINDOW-1, so the "now" hour is i+WINDOW-1.
    now = np.arange(WINDOW - 1, len(frame))
    ok = np.isfinite(x).all((1, 2)) & np.isfinite(future[now]).all(1)
    year = frame.index.year.to_numpy()[now]
    split = {"train": ok & (year <= 2011), "val": ok & (year >= 2012) & (year <= 2014), "test": ok & (year >= 2015)}
    rows = {k: np.flatnonzero(v) for k, v in split.items()}
    print({k: len(v) for k, v in rows.items()}, flush=True)

    dst_now = frame.dst.to_numpy()[now]
    change = (future[now] - dst_now[:, None]).astype(np.float32)
    # Forecasts are made for the validation and test years. The validation part only sets the warning level.
    val, test = rows["val"], rows["test"]
    both = np.concatenate([val, test])
    current = dst_now[both]
    pred = {"persistence": np.repeat(current[:, None], len(LEADS), 1)}
    physics = obrien_mcpherron(dst_now, frame.vbs.to_numpy()[now], frame.pressure.to_numpy()[now], len(LEADS))
    pred["physics"] = physics[both]

    table = features.to_numpy(np.float32)[now]
    weight = 1 + np.abs(change).max(1) / 10
    tree = []
    for k in range(len(LEADS)):
        model = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=63, min_child_samples=100,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.6, verbose=-1, seed=0)
        model.fit(table[rows["train"]], change[rows["train"], k], sample_weight=weight[rows["train"]],
                  eval_set=[(table[rows["val"]], change[rows["val"], k])], callbacks=[lgb.early_stopping(80, verbose=False)])
        tree.append(model.predict(table[both]) + current)
        print("lightgbm lead", LEADS[k], "trees", model.best_iteration_, flush=True)
    pred["lightgbm"] = np.stack(tree, 1)

    net = train_lstm(x, change, rows)
    quantile = run_lstm(net, x, both) + current[:, None, None]
    pred["lstm"] = quantile[..., 1]
    pred["average"] = (pred["lightgbm"] + pred["lstm"]) / 2

    levels = {name: best_level(p[:len(val)], dst_now[val], future[now][val]) for name, p in pred.items()}
    pred = {name: p[len(val):] for name, p in pred.items()}
    quantile, truth, current = quantile[len(val):], future[now][test], dst_now[test]
    storm = truth <= STORM
    result = {"hours": {k: len(v) for k, v in rows.items()}, "storm_hours_in_test": int((current <= STORM).sum()), "models": {}}
    for name, p in pred.items():
        result["models"][name] = {
            "rmse": {lead: round(rmse(p[:, k], truth[:, k]), 2) for k, lead in enumerate(LEADS)},
            "rmse_storm": {lead: round(rmse(p[storm[:, k], k], truth[storm[:, k], k]), 2) for k, lead in enumerate(LEADS)},
            "onset_within_6h": {k: round(v, 3) for k, v in onset_scores(p, current, truth).items()},
            "onset_with_tuned_level": {"level": levels[name]} | {k: round(v, 3) for k, v in onset_scores(p, current, truth, levels[name]).items()},
        }
    inside = (truth >= quantile[..., 0]) & (truth <= quantile[..., 2])
    result["lstm_80_percent_band"] = {"covers_all": round(float(inside.mean()), 3), "covers_storm": round(float(inside[storm].mean()), 3)}
    (OUT / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    torch.save(net.state_dict(), OUT / "lstm.pt")

    when = frame.index[now][test]
    figure, axes = plt.subplots(2, 1, figsize=(10, 7))
    for axis, (start, end, title) in zip(axes, [("2015-03-16", "2015-03-20", "St Patrick's Day storm, March 2015"),
                                                ("2024-05-10", "2024-05-13", "May 2024 storm")]):
        pick = (when >= start) & (when < end)
        shown = when[pick] + pd.Timedelta(hours=3)
        axis.fill_between(shown, quantile[pick, 2, 0], quantile[pick, 2, 2], color="#9ecae1", label="LSTM 80% band")
        axis.plot(shown, truth[pick, 2], "k", lw=2, label="measured")
        axis.plot(shown, pred["average"][pick, 2], color="#d94801", label="forecast made 3 h earlier")
        axis.plot(shown, pred["persistence"][pick, 2], ":", color="grey", label="persistence")
        axis.set(title=title, ylabel="Dst (nT)")
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(OUT / "storms.png", dpi=130)


if __name__ == "__main__":
    main()
