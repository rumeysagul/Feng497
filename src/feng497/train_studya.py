"""Study A model eğitimini ve yeni lif yerleşimlerindeki değerlendirmeyi yürüt."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .studya import MODEL_DIR, MODEL_FILE, REPORT_DIR, fit, load_dataset, predict

TEST_SIZE = 5
SPLIT_SEED = 42
BANDWIDTHS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def select_bandwidth(training):
    rows = []
    for bandwidth in (*BANDWIDTHS, None):
        errors = []
        for validation in training:
            others = [case for case in training if case.seed != validation.seed]
            predicted, _ = predict(fit(others, bandwidth), validation.features, validation.strain)
            errors.append(np.mean(np.abs(predicted - validation.separation)))
        rows.append({
            "model": "yerlesime_gore" if bandwidth is not None else "ortalama_egri",
            "bant_genisligi": bandwidth,
            "yerlesim_ortalama_MAE_yuzde_puan": float(np.mean(errors)),
        })
    best = min(rows[:-1], key=lambda row: row["yerlesim_ortalama_MAE_yuzde_puan"])
    return best["bant_genisligi"], pd.DataFrame(rows)


def evaluate(test, model, baseline):
    records = []
    summaries = []
    for case in test:
        predicted, support = predict(model, case.features, case.strain)
        mean_curve, _ = predict(baseline, case.features, case.strain)
        err_model = np.abs(case.separation - predicted)
        err_mean = np.abs(case.separation - mean_curve)
        separated = case.separation > 0
        records.append(pd.DataFrame({
            "seed": case.seed, "gerinim_pct": case.strain, "tamamlandi": case.ran_to_end,
            "ANSYS_yuzde": case.separation, "tahmin_yuzde": predicted,
            "ortalama_egri_yuzde": mean_curve, "bu_adima_ulasan_egitim_yerlesimi": support,
        }))
        summaries.append({
            "seed": case.seed, "kayitli_adim": len(case.strain), "ayrilma_gozlenen_adim": int(separated.sum()),
            "MAE_yuzde_puan": err_model.mean(), "ortalama_egri_MAE_yuzde_puan": err_mean.mean(),
            "ayrilma_sonrasi_MAE_yuzde_puan": err_model[separated].mean() if separated.any() else np.nan,
            "ortalama_egri_ayrilma_sonrasi_MAE_yuzde_puan": err_mean[separated].mean() if separated.any() else np.nan,
        })
    return pd.concat(records, ignore_index=True), pd.DataFrame(summaries)


def plot_test(path, details):
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8), sharex=True, sharey=True, layout="constrained")
    for (seed, group), ax in zip(details.groupby("seed"), axes.flat):
        for column, color, style, width, label in (
            ("ANSYS_yuzde", "#152e40", "-", 2.0, "ANSYS"),
            ("tahmin_yuzde", "#087c70", "--", 2.0, "Lif yerleşimine göre tahmin"),
            ("ortalama_egri_yuzde", "#a75934", ":", 1.7, "Ortalama eğri"),
        ):
            ax.plot(group["gerinim_pct"], group[column], linestyle=style, linewidth=width, color=color, label=label)
        label = f"Simülasyon {seed:02d}"
        if not group["tamamlandi"].iloc[0]:
            label += " (erken durdu)"
        ax.set_title(label, loc="left", fontsize=11)
        ax.set(xlim=(0, 0.92), ylim=(0, None))
        ax.grid(alpha=0.22)
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center left", frameon=False)
    fig.suptitle("Study A | Test simülasyonlarında lif–reçine ayrılması", fontsize=15, fontweight="bold")
    fig.supxlabel("Çekme gerinimi (%)")
    fig.supylabel("Tam ayrılmış arayüz yüzeyleri (%)")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def archive_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="feng497 train-studya",
                                     description="Lif yerleşimi ve çekme geriniminden arayüz ayrılmasını öğren.")
    parser.add_argument("--dataset", type=Path, required=True, help="StudyA_dataset.zip yolu")
    args = parser.parse_args(argv)
    try:
        cases = load_dataset(args.dataset)
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        parser.error(str(error))
    learning, holdout = train_test_split([case.seed for case in cases], test_size=TEST_SIZE, random_state=SPLIT_SEED)
    training = [case for case in cases if case.seed in learning]
    test = [case for case in cases if case.seed in holdout]

    bandwidth, cv = select_bandwidth(training)
    model = fit(training, bandwidth)
    details, results = evaluate(test, model, fit(training, None))
    model["training"] = {
        "dataset_sha256": archive_hash(args.dataset),
        "training_seeds": [case.seed for case in training],
        "test_seeds": [case.seed for case in test],
        "split_random_state": SPLIT_SEED,
        "training_steps": sum(len(case.strain) for case in training),
        "test_steps": len(details),
        "selection": "Sadece eğitimdeki lif yerleşimlerini tek tek ayırarak bant genişliğini seç.",
        "trained_utc": datetime.now(timezone.utc).isoformat(),
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MODEL_DIR) as staging:
        output = Path(staging)
        model_path = output / MODEL_FILE.name
        model_path.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        loaded = json.loads(model_path.read_text(encoding="utf-8"))
        for case in test:
            restored, _ = predict(loaded, case.features, case.strain)
            expected, _ = predict(model, case.features, case.strain)
            np.testing.assert_array_equal(restored, expected)
        cv.to_csv(output / "egitim_dogrulama.csv", index=False)
        results.to_csv(output / "test_sonuclari.csv", index=False)
        details.to_csv(output / "test_tahminleri.csv", index=False)
        plot_test(output / "test_ayrilma_egrileri.png", details)
        for path in output.iterdir():
            path.replace(MODEL_FILE if path == model_path else REPORT_DIR / path.name)
    print(f"Eğitim: {len(training)} simülasyon / {model['training']['training_steps']} adım")
    print(f"Test: {len(test)} simülasyon / {len(details)} adım")
    print(results.round(3).to_string(index=False))
    print(f"Ortalama test hatası: {results['MAE_yuzde_puan'].mean():.3f} yüzde puan")
    print(f"Model: {MODEL_FILE}")
    print(f"Rapor: {REPORT_DIR}")


if __name__ == "__main__":
    main()
