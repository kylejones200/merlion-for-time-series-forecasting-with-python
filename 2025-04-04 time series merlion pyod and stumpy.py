from pathlib import Path

import anomsmith as am
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.style.use(Path(__file__).with_name("article.mplstyle"))


def main() -> None:
    url = "https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/machine_temperature_system_failure.csv"
    df = pd.read_csv(url)
    df = df.rename(columns={df.columns[0]: "value"})
    df["time"] = np.arange(len(df))
    anomaly_threshold = df["value"].quantile(0.98)
    df["anomaly"] = (df["value"] > anomaly_threshold).astype(int)
    models = ["isolation_forest", "level_shift", "stumpy", "merlion", "alibi"]
    results = am.compare_models(
        df["value"].values,
        ground_truth=df["anomaly"].values,
        models=models,
        return_details=True,
    )
    print("Anomaly Detection Model Comparison:")
    print(results.summary)
    flagged = df[df["anomaly"] == 1]
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.plot(df["time"], df["value"], label="value")
    ax.scatter(
        flagged["time"], flagged["value"], color="black", s=10, label="ground truth"
    )
    ax.set(title="Machine Temperature with Ground-Truth Anomalies", xlabel="time", ylabel="value")
    ax.legend()
    plt.show()


if __name__ == "__main__":
    main()
