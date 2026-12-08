"""Evaluate a trained custom InceptionV2 checkpoint on the untouched test split.

Run from the project root (D:\\ML\\DogBreedClassification):
    python .\\src\\evaluate_custom.py --experiment pretrained_adasmooth

The script uses the project's own data_pipeline.py preprocessing for the test split.
It writes test metrics, predictions, confusion matrix, and real-image examples to
results/evaluation/<experiment>/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

# Set conservative CPU thread limits before importing TensorFlow.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import numpy as np
import tensorflow.compat.v1 as tf
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Compatibility shim used by the training script with TF 2.15 / TF-Slim.
from tensorflow.python.framework import ops
from tensorflow.python.framework import tensor as tensor_lib

if not hasattr(ops, "Tensor"):
    ops.Tensor = tensor_lib.Tensor

from data_pipeline import create_dataset, read_split
from models.inception_v2_custom import inception_v2_custom_classifier


tf.disable_eager_execution()

PROJECT_DIR = Path(__file__).resolve().parents[1]
NUM_CLASSES = 120


def parse_args():
    parser = argparse.ArgumentParser(
        description="Оценка собственной InceptionV2 на тестовой выборке Stanford Dogs."
    )
    parser.add_argument(
        "--experiment",
        required=True,
        choices=("pretrained_adam", "pretrained_adasmooth", "scratch_adam"),
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--batch-norm-decay", type=float, default=0.99)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--examples", type=int, default=6)
    return parser.parse_args()


def clean_class_name(path: str) -> str:
    folder = Path(path).parent.name
    # Stanford Dogs directory names usually look like n02085620-Chihuahua.
    folder = re.sub(r"^n\d+-", "", folder)
    folder = folder.replace("_", " ").replace("-", " ")
    return " ".join(part.capitalize() for part in folder.split())


def build_class_names(test_paths: np.ndarray, test_labels: np.ndarray) -> list[str]:
    names: list[str | None] = [None] * NUM_CLASSES
    for path, label in zip(test_paths, test_labels):
        idx = int(label)
        if names[idx] is None:
            names[idx] = clean_class_name(str(path))
    missing = [i for i, name in enumerate(names) if name is None]
    if missing:
        raise RuntimeError(
            "В тестовой выборке отсутствуют примеры классов: "
            + ", ".join(map(str, missing))
        )
    return [str(name) for name in names]


def make_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(matrix, (y_true.astype(np.int64), y_pred.astype(np.int64)), 1)
    return matrix


def calculate_metrics(matrix: np.ndarray) -> dict:
    true_positive = np.diag(matrix).astype(np.float64)
    false_positive = matrix.sum(axis=0).astype(np.float64) - true_positive
    false_negative = matrix.sum(axis=1).astype(np.float64) - true_positive

    precision = np.divide(
        true_positive,
        true_positive + false_positive,
        out=np.zeros_like(true_positive),
        where=(true_positive + false_positive) != 0,
    )
    recall = np.divide(
        true_positive,
        true_positive + false_negative,
        out=np.zeros_like(true_positive),
        where=(true_positive + false_negative) != 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )

    total = int(matrix.sum())
    correct = int(true_positive.sum())
    return {
        "samples": total,
        "correct": correct,
        "incorrect": total - correct,
        "accuracy": correct / total if total else 0.0,
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
    }


def save_confusion_matrix(matrix: np.ndarray, class_names: list[str], output_dir: Path):
    csv_path = output_dir / "confusion_matrix.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["True \\ Predicted", *class_names])
        for name, row in zip(class_names, matrix):
            writer.writerow([name, *row.tolist()])

    fig, ax = plt.subplots(figsize=(16, 14))
    image = ax.imshow(matrix, interpolation="nearest", aspect="auto", cmap="Blues")
    ax.set_title("Матрица ошибок InceptionV2 (120 классов)")
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    ticks = list(range(0, NUM_CLASSES, 10))
    if ticks[-1] != NUM_CLASSES - 1:
        ticks.append(NUM_CLASSES - 1)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([class_names[i] for i in ticks], rotation=75, ha="right", fontsize=7)
    ax.set_yticklabels([class_names[i] for i in ticks], fontsize=7)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Число изображений")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    pairs = np.argwhere(off_diagonal > 0)
    pairs = sorted(pairs, key=lambda pair: int(off_diagonal[tuple(pair)]), reverse=True)[:20]
    with (output_dir / "top_confusions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Истинная порода", "Предсказанная порода", "Число ошибок"])
        for true_idx, pred_idx in pairs:
            writer.writerow([class_names[int(true_idx)], class_names[int(pred_idx)], int(off_diagonal[true_idx, pred_idx])])


def save_examples(
    paths: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidence: np.ndarray,
    class_names: list[str],
    output_dir: Path,
    examples_per_group: int,
    seed: int,
):
    rng = np.random.default_rng(seed)
    correct_indices = np.flatnonzero(y_true == y_pred)
    incorrect_indices = np.flatnonzero(y_true != y_pred)

    def draw_group(indices: np.ndarray, filename: str, correct: bool, heading: str):
        if len(indices) == 0:
            print(f"Предупреждение: нет примеров для {heading.lower()}.")
            return
        count = min(examples_per_group, len(indices))
        chosen = np.sort(rng.choice(indices, size=count, replace=False))
        cols = 3
        rows = int(np.ceil(count / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(12, 4.2 * rows))
        axes = np.array(axes).reshape(-1)
        fig.suptitle(heading, fontsize=15, fontweight="bold")

        for ax, idx in zip(axes, chosen):
            image_path = Path(str(paths[int(idx)]))
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            ax.imshow(image)
            true_name = class_names[int(y_true[int(idx)])]
            pred_name = class_names[int(y_pred[int(idx)])]
            if correct:
                title = f"Верно: {pred_name}\nУверенность: {confidence[int(idx)] * 100:.1f}%"
            else:
                title = (
                    f"Истинная: {true_name}\n"
                    f"Предсказана: {pred_name}\n"
                    f"Уверенность: {confidence[int(idx)] * 100:.1f}%"
                )
            ax.set_title(title, fontsize=9, color="darkgreen" if correct else "darkred")
            ax.axis("off")

        for ax in axes[len(chosen):]:
            ax.axis("off")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(output_dir / filename, dpi=220, bbox_inches="tight")
        plt.close(fig)

    draw_group(
        correct_indices,
        "correct_examples.png",
        True,
        "Примеры правильной классификации",
    )
    draw_group(
        incorrect_indices,
        "incorrect_examples.png",
        False,
        "Примеры ошибочной классификации",
    )


def main():
    args = parse_args()
    if args.batch_size < 1 or args.threads < 1 or args.examples < 1:
        raise ValueError("batch-size, threads и examples должны быть положительными.")

    experiment = args.experiment
    checkpoint_prefix = PROJECT_DIR / "checkpoints" / experiment / "best_model"
    if not Path(str(checkpoint_prefix) + ".index").is_file():
        raise FileNotFoundError(
            f"Не найден лучший checkpoint: {checkpoint_prefix}.index\n"
            "Сначала убедитесь, что обучение данного эксперимента завершилось "
            "и best_model был сохранён."
        )

    test_paths, test_labels_from_csv = read_split("test")
    test_paths = np.asarray(test_paths, dtype=str)
    class_names = build_class_names(test_paths, np.asarray(test_labels_from_csv))

    tf.reset_default_graph()
    tf.set_random_seed(args.seed)

    test_dataset = create_dataset(
        "test",
        batch_size=args.batch_size,
        num_parallel_calls=1,
    )
    test_iterator = tf.data.make_initializable_iterator(test_dataset)
    test_images, test_labels = test_iterator.get_next()

    logits, _ = inception_v2_custom_classifier(
        test_images,
        num_classes=NUM_CLASSES,
        is_training=False,
        dropout_keep_prob=1.0,
        scope="InceptionV2",
        reuse=None,
        batch_norm_decay=args.batch_norm_decay,
    )
    probabilities_tensor = tf.nn.softmax(logits, axis=1)
    predictions_tensor = tf.argmax(logits, axis=1, output_type=tf.int32)

    saver = tf.train.Saver(var_list=tf.global_variables())
    initializer = tf.global_variables_initializer()
    session_config = tf.ConfigProto(
        intra_op_parallelism_threads=args.threads,
        inter_op_parallelism_threads=1,
        allow_soft_placement=True,
    )

    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    all_confidence: list[np.ndarray] = []

    print(f"Эксперимент: {experiment}")
    print(f"Checkpoint: {checkpoint_prefix}")
    print(f"Тестовых изображений: {len(test_paths)}")
    print(f"Размер batch: {args.batch_size}; потоки CPU: {args.threads}")

    with tf.Session(config=session_config) as session:
        session.run(initializer)
        saver.restore(session, str(checkpoint_prefix))
        session.run(test_iterator.initializer)

        processed = 0
        while True:
            try:
                batch_true, batch_pred, batch_prob = session.run(
                    [test_labels, predictions_tensor, probabilities_tensor]
                )
            except tf.errors.OutOfRangeError:
                break

            batch_confidence = np.max(batch_prob, axis=1)
            all_true.append(batch_true.astype(np.int32))
            all_pred.append(batch_pred.astype(np.int32))
            all_confidence.append(batch_confidence.astype(np.float32))
            processed += len(batch_true)

            if processed % 200 < args.batch_size:
                print(f"  Обработано изображений: {processed}/{len(test_paths)}")

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    confidence = np.concatenate(all_confidence)

    if len(y_true) != len(test_paths):
        raise RuntimeError(
            f"Несовпадение числа тестовых объектов: pipeline={len(y_true)}, "
            f"splits.csv={len(test_paths)}. Проверьте порядок и состав test split."
        )
    if not np.array_equal(y_true, np.asarray(test_labels_from_csv, dtype=np.int32)):
        raise RuntimeError(
            "Порядок или метки test split в tf.data не совпали с splits.csv; "
            "выводить примеры до проверки нельзя."
        )

    matrix = make_confusion_matrix(y_true, y_pred)
    metrics = calculate_metrics(matrix)
    metrics["experiment"] = experiment
    metrics["checkpoint"] = str(checkpoint_prefix.relative_to(PROJECT_DIR))
    metrics["selection_note"] = "best_model выбран по validation accuracy"
    metrics["class_count"] = NUM_CLASSES

    output_dir = PROJECT_DIR / "results" / "evaluation" / experiment
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["filepath", "true_label", "true_breed", "predicted_label", "predicted_breed", "confidence", "correct"])
        for path, true_idx, pred_idx, conf in zip(test_paths, y_true, y_pred, confidence):
            try:
                relative_path = Path(str(path)).resolve().relative_to(PROJECT_DIR).as_posix()
            except ValueError:
                relative_path = str(path)
            writer.writerow([
                relative_path,
                int(true_idx),
                class_names[int(true_idx)],
                int(pred_idx),
                class_names[int(pred_idx)],
                round(float(conf), 6),
                int(true_idx == pred_idx),
            ])

    save_confusion_matrix(matrix, class_names, output_dir)
    save_examples(
        test_paths,
        y_true,
        y_pred,
        confidence,
        class_names,
        output_dir,
        args.examples,
        args.seed,
    )

    with (output_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["breed", "precision", "recall", "f1", "support"])
        tp = np.diag(matrix).astype(np.float64)
        fp = matrix.sum(axis=0).astype(np.float64) - tp
        fn = matrix.sum(axis=1).astype(np.float64) - tp
        p = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) != 0)
        r = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) != 0)
        f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) != 0)
        support = matrix.sum(axis=1)
        for i in range(NUM_CLASSES):
            writer.writerow([class_names[i], round(float(p[i]), 6), round(float(r[i]), 6), round(float(f1[i]), 6), int(support[i])])

    print("\nИтоговые метрики на TEST:")
    print(f"  Accuracy:       {metrics['accuracy'] * 100:.2f}%")
    print(f"  Precision macro:{metrics['precision_macro'] * 100:7.2f}%")
    print(f"  Recall macro:   {metrics['recall_macro'] * 100:7.2f}%")
    print(f"  F1 macro:       {metrics['f1_macro'] * 100:7.2f}%")
    print(f"  Верных: {metrics['correct']} из {metrics['samples']}")
    print(f"\nРезультаты сохранены: {output_dir}")
    print("Файлы: test_metrics.json, predictions.csv, confusion_matrix.csv/png, "
          "top_confusions.csv, per_class_metrics.csv, correct_examples.png, incorrect_examples.png")


if __name__ == "__main__":
    main()
