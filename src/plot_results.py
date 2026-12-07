from pathlib import Path
import argparse
import csv

import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results"
PLOT_DIR = RESULTS_DIR / "plots"

EXPERIMENTS = [
    ("pretrained_adam", "Предобученная InceptionV2 + Adam"),
    ("pretrained_adasmooth", "Предобученная InceptionV2 + AdaSmooth"),
    ("scratch_adam", "InceptionV2 с нуля + Adam"),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Строит общие графики Accuracy и Loss для трёх экспериментов."
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Только сохранить PNG, не открывать окна с графиками.",
    )
    return parser.parse_args()


def load_history(experiment):
    path = RESULTS_DIR / experiment / "history.csv"
    if not path.is_file():
        return None

    rows = []
    with open(path, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy",
        }
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                f"В файле {path} отсутствуют столбцы: "
                f"{sorted(required - set(reader.fieldnames or []))}"
            )

        for row in reader:
            if not row:
                continue
            rows.append(
                {
                    "epoch": int(row["epoch"]),
                    "train_loss": float(row["train_loss"]),
                    "train_accuracy": float(row["train_accuracy"]),
                    "val_loss": float(row["val_loss"]),
                    "val_accuracy": float(row["val_accuracy"]),
                }
            )

    if not rows:
        return None
    rows.sort(key=lambda item: item["epoch"])
    return rows


def generate_comparison_plots(show=True):
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    histories = {}
    for experiment, label in EXPERIMENTS:
        rows = load_history(experiment)
        if rows is None:
            print(f"Нет истории для {experiment}; эксперимент пропущен.")
        else:
            histories[experiment] = (label, rows)
            print(f"Загружено эпох для {experiment}: {len(rows)}")

    if not histories:
        raise FileNotFoundError(
            f"Не найдены history.csv в папках {RESULTS_DIR}. "
            "Сначала выполните хотя бы один обучающий запуск."
        )

    # Рисунок 1: Train/Validation Accuracy для всех доступных экспериментов.
    fig_accuracy, ax_accuracy = plt.subplots(figsize=(12, 7))

    for experiment, (label, rows) in histories.items():
        epochs = [row["epoch"] for row in rows]
        train_values = [row["train_accuracy"] * 100.0 for row in rows]
        val_values = [row["val_accuracy"] * 100.0 for row in rows]

        train_line, = ax_accuracy.plot(
            epochs,
            train_values,
            linewidth=2.0,
            linestyle="-",
            label=f"{label} — Train",
        )
        ax_accuracy.plot(
            epochs,
            val_values,
            linewidth=2.0,
            linestyle="--",
            color=train_line.get_color(),
            label=f"{label} — Validation",
        )

    ax_accuracy.set_title("Точность на обучающей и валидационной выборках")
    ax_accuracy.set_xlabel("Эпоха")
    ax_accuracy.set_ylabel("Accuracy, %")
    ax_accuracy.set_ylim(bottom=0)
    ax_accuracy.grid(True, linestyle=":", alpha=0.65)
    ax_accuracy.legend(loc="best", fontsize=9)
    fig_accuracy.tight_layout()

    accuracy_path = PLOT_DIR / "figure_1_accuracy.png"
    fig_accuracy.savefig(accuracy_path, dpi=300, bbox_inches="tight")
    print(f"Сохранён график Accuracy: {accuracy_path}")

    # Рисунок 2: Train/Validation Loss для всех доступных экспериментов.
    fig_loss, ax_loss = plt.subplots(figsize=(12, 7))

    for experiment, (label, rows) in histories.items():
        epochs = [row["epoch"] for row in rows]
        train_values = [row["train_loss"] for row in rows]
        val_values = [row["val_loss"] for row in rows]

        train_line, = ax_loss.plot(
            epochs,
            train_values,
            linewidth=2.0,
            linestyle="-",
            label=f"{label} — Train",
        )
        ax_loss.plot(
            epochs,
            val_values,
            linewidth=2.0,
            linestyle="--",
            color=train_line.get_color(),
            label=f"{label} — Validation",
        )

    ax_loss.set_title("Функция потерь на обучающей и валидационной выборках")
    ax_loss.set_xlabel("Эпоха")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_ylim(bottom=0)
    ax_loss.grid(True, linestyle=":", alpha=0.65)
    ax_loss.legend(loc="best", fontsize=9)
    fig_loss.tight_layout()

    loss_path = PLOT_DIR / "figure_2_loss.png"
    fig_loss.savefig(loss_path, dpi=300, bbox_inches="tight")
    print(f"Сохранён график Loss: {loss_path}")

    if show:
        plt.show()
    else:
        plt.close(fig_accuracy)
        plt.close(fig_loss)

    return accuracy_path, loss_path


def main():
    args = parse_args()
    generate_comparison_plots(show=not args.no_show)


if __name__ == "__main__":
    main()
