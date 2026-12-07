from pathlib import Path
import argparse
import csv
import json
import shutil
import time

import numpy as np
import tensorflow.compat.v1 as tf

# Compatibility shim for TF-Slim with TensorFlow 2.15.
from tensorflow.python.framework import ops
from tensorflow.python.framework import tensor as tensor_lib

if not hasattr(ops, "Tensor"):
    ops.Tensor = tensor_lib.Tensor

from data_pipeline import create_dataset
from optimizers import build_adasmooth
from models.inception_v2_custom import inception_v2_custom_classifier


tf.disable_eager_execution()

PROJECT_DIR = Path(__file__).resolve().parents[1]
PRETRAINED_CHECKPOINT = PROJECT_DIR / "data" / "pretrained" / "inception_v2.ckpt"
NUM_CLASSES = 120
LOGITS_SCOPE = "InceptionV2/Logits/"
HISTORY_FIELDS = [
    "epoch",
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy",
    "train_steps",
    "val_steps",
    "seconds",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Обучение собственной реализации InceptionV2 на Stanford Dogs Dataset."
    )
    parser.add_argument(
        "--experiment",
        required=True,
        choices=("pretrained_adam", "pretrained_adasmooth", "scratch_adam"),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Целевое общее число эпох: 30 для pretrained и 150 для scratch по умолчанию.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--batch-norm-decay", type=float, default=0.99)
    parser.add_argument(
        "--max-train-steps",
        type=int,
        default=None,
        help="Ограничение числа обучающих batch на эпоху для пробного запуска.",
    )
    parser.add_argument(
        "--max-val-steps",
        type=int,
        default=None,
        help="Ограничение числа проверочных batch для пробного запуска.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="Сколько эпох ждать улучшения val_accuracy: 10 для pretrained, 15 для scratch по умолчанию.",
    )
    parser.add_argument(
        "--min-epochs",
        type=int,
        default=None,
        help="Минимум эпох до ранней остановки: 12 для pretrained, 30 для scratch по умолчанию.",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.0001,
        help="Минимальное увеличение val_accuracy, считающееся улучшением.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Продолжить обучение с checkpoints/<experiment>/last_model.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Удалить существующие результаты и checkpoints этого эксперимента и начать заново.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def make_restore_saver():
    """Создаёт Saver только для backbone, исключая старую голову ImageNet."""
    graph_variables = {v.op.name: v for v in tf.global_variables()}
    checkpoint_variables = dict(tf.train.list_variables(str(PRETRAINED_CHECKPOINT)))

    graph_backbone = {
        name: variable
        for name, variable in graph_variables.items()
        if not name.startswith(LOGITS_SCOPE) and name != "global_step"
    }
    checkpoint_backbone = {
        name: shape
        for name, shape in checkpoint_variables.items()
        if not name.startswith(LOGITS_SCOPE) and name != "global_step"
    }

    missing = sorted(set(checkpoint_backbone) - set(graph_backbone))
    unexpected = sorted(set(graph_backbone) - set(checkpoint_backbone))
    shape_errors = []

    for name in sorted(set(checkpoint_backbone).intersection(graph_backbone)):
        model_shape = graph_backbone[name].shape.as_list()
        checkpoint_shape = list(checkpoint_backbone[name])
        if model_shape != checkpoint_shape:
            shape_errors.append(
                f"{name}: checkpoint={checkpoint_shape}, model={model_shape}"
            )

    if missing or unexpected or shape_errors:
        raise RuntimeError(
            "Несовпадение переменных собственной InceptionV2 с checkpoint.\n"
            f"Отсутствуют в графе: {missing[:10]}\n"
            f"Лишние в графе: {unexpected[:10]}\n"
            f"Несовпадение размеров: {shape_errors[:10]}"
        )

    restore_map = {name: graph_backbone[name] for name in checkpoint_backbone}
    print(f"Переменных backbone для восстановления: {len(restore_map)}")
    return tf.train.Saver(var_list=restore_map)


def build_graph(args, learning_rate):
    tf.reset_default_graph()
    tf.set_random_seed(args.seed)
    np.random.seed(args.seed)

    train_dataset = create_dataset(
        "train",
        batch_size=args.batch_size,
        shuffle_buffer=2048,
        num_parallel_calls=2,
    )
    val_dataset = create_dataset(
        "val",
        batch_size=args.batch_size,
        num_parallel_calls=2,
    )

    train_iterator = tf.data.make_initializable_iterator(train_dataset)
    val_iterator = tf.data.make_initializable_iterator(val_dataset)
    train_images, train_labels = train_iterator.get_next()
    val_images, val_labels = val_iterator.get_next()

    global_step = tf.train.get_or_create_global_step()

    print("Построение собственной InceptionV2 для 120 классов...")

    # Первый вызов создаёт переменные модели и включает dropout/BatchNorm для обучения.
    train_logits, _ = inception_v2_custom_classifier(
        train_images,
        num_classes=NUM_CLASSES,
        is_training=True,
        dropout_keep_prob=0.8,
        scope="InceptionV2",
        reuse=None,
        batch_norm_decay=args.batch_norm_decay,
    )

    # Второй вызов использует те же переменные, но отключает dropout
    # и режим обновления статистик BatchNorm.
    val_logits, _ = inception_v2_custom_classifier(
        val_images,
        num_classes=NUM_CLASSES,
        is_training=False,
        dropout_keep_prob=1.0,
        scope="InceptionV2",
        reuse=True,
        batch_norm_decay=args.batch_norm_decay,
    )

    train_loss = tf.reduce_mean(
        tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=train_labels,
            logits=train_logits,
        ),
        name="train_cross_entropy",
    )
    val_loss = tf.reduce_mean(
        tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=val_labels,
            logits=val_logits,
        ),
        name="val_cross_entropy",
    )

    train_predictions = tf.argmax(train_logits, axis=1, output_type=tf.int32)
    val_predictions = tf.argmax(val_logits, axis=1, output_type=tf.int32)

    train_accuracy = tf.reduce_mean(
        tf.cast(tf.equal(train_predictions, train_labels), tf.float32)
    )
    val_accuracy = tf.reduce_mean(
        tf.cast(tf.equal(val_predictions, val_labels), tf.float32)
    )

    train_batch_size = tf.shape(train_labels)[0]
    val_batch_size = tf.shape(val_labels)[0]

    # Saver для восстановления backbone из официального checkpoint.
    # Создаётся до оптимизатора, чтобы в него не попали optimizer slots.
    restore_saver = None
    if args.experiment in ("pretrained_adam", "pretrained_adasmooth"):
        if not PRETRAINED_CHECKPOINT.is_file():
            raise FileNotFoundError(f"Не найден checkpoint: {PRETRAINED_CHECKPOINT}")
        restore_saver = make_restore_saver()

    trainable_variables = tf.trainable_variables()
    print(f"Обучаемых переменных: {len(trainable_variables)}")

    update_ops = tf.get_collection(tf.GraphKeys.UPDATE_OPS)
    sync_op = None

    if args.experiment == "pretrained_adasmooth":
        train_op, sync_op = build_adasmooth(
            train_loss,
            trainable_variables,
            learning_rate=learning_rate,
            beta1=0.5,
            beta2=0.99,
            epsilon=1e-6,
        )

        # Обновляем moving_mean/moving_variance BatchNorm на каждом train-шаге.
        with tf.control_dependencies(update_ops):
            train_op = tf.group(
                train_op,
                name="adasmooth_train_with_batch_norm_updates",
            )

        with tf.control_dependencies([train_op]):
            train_op = tf.assign_add(global_step, 1, name="increment_global_step")
    else:
        optimizer = tf.train.AdamOptimizer(learning_rate=learning_rate)
        with tf.control_dependencies(update_ops):
            train_op = optimizer.minimize(
                train_loss,
                global_step=global_step,
                var_list=trainable_variables,
            )

    # Один Saver сохраняет и веса сети, и состояния оптимизатора.
    # max_to_keep=0 отключает автоматическое удаление best_model при частых сохранениях last_model.
    full_saver = tf.train.Saver(max_to_keep=0)
    initializer = tf.global_variables_initializer()

    return {
        "train_iterator_init": train_iterator.initializer,
        "val_iterator_init": val_iterator.initializer,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "train_batch_size": train_batch_size,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "val_batch_size": val_batch_size,
        "train_op": train_op,
        "global_step": global_step,
        "sync_op": sync_op,
        "initializer": initializer,
        "restore_saver": restore_saver,
        "full_saver": full_saver,
    }


def run_training_epoch(session, graph, max_steps=None):
    session.run(graph["train_iterator_init"])
    weighted_loss = 0.0
    weighted_accuracy = 0.0
    total_examples = 0
    steps = 0

    while True:
        try:
            loss_value, accuracy_value, batch_count, _ = session.run(
                [
                    graph["train_loss"],
                    graph["train_accuracy"],
                    graph["train_batch_size"],
                    graph["train_op"],
                ]
            )
        except tf.errors.OutOfRangeError:
            break

        if not np.isfinite(loss_value):
            raise RuntimeError("В обучающей функции потерь обнаружены NaN или Inf.")

        weighted_loss += float(loss_value) * int(batch_count)
        weighted_accuracy += float(accuracy_value) * int(batch_count)
        total_examples += int(batch_count)
        steps += 1

        if steps % 10 == 0:
            print(
                f"  Batch: {steps}; "
                f"loss={weighted_loss / total_examples:.4f}; "
                f"accuracy={weighted_accuracy / total_examples:.4f}"
            )

        if max_steps is not None and steps >= max_steps:
            break

    if total_examples == 0:
        raise RuntimeError("Обучающая выборка не вернула ни одного batch.")

    return (
        weighted_loss / total_examples,
        weighted_accuracy / total_examples,
        steps,
    )


def run_validation(session, graph, max_steps=None):
    session.run(graph["val_iterator_init"])
    weighted_loss = 0.0
    weighted_accuracy = 0.0
    total_examples = 0
    steps = 0

    while True:
        try:
            loss_value, accuracy_value, batch_count = session.run(
                [
                    graph["val_loss"],
                    graph["val_accuracy"],
                    graph["val_batch_size"],
                ]
            )
        except tf.errors.OutOfRangeError:
            break

        if not np.isfinite(loss_value):
            raise RuntimeError("В валидационной функции потерь обнаружены NaN или Inf.")

        weighted_loss += float(loss_value) * int(batch_count)
        weighted_accuracy += float(accuracy_value) * int(batch_count)
        total_examples += int(batch_count)
        steps += 1

        if max_steps is not None and steps >= max_steps:
            break

    if total_examples == 0:
        raise RuntimeError("Валидационная выборка не вернула ни одного batch.")

    return (
        weighted_loss / total_examples,
        weighted_accuracy / total_examples,
        steps,
    )


def save_history(path, history):
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(history)


def load_history(path):
    if not path.is_file():
        return []

    rows = []
    with open(path, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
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
                    "train_steps": int(row["train_steps"]),
                    "val_steps": int(row["val_steps"]),
                    "seconds": float(row["seconds"]),
                }
            )

    rows.sort(key=lambda item: item["epoch"])
    epochs = [row["epoch"] for row in rows]
    if epochs and epochs != list(range(1, len(epochs) + 1)):
        raise RuntimeError(
            f"История эпох имеет пропуски или дубликаты: {epochs}. "
            "Проверьте history.csv перед продолжением обучения."
        )
    return rows


def check_resume_config(config_path, args, learning_rate):
    """Не позволяет случайно продолжить checkpoint с несовместимыми настройками."""
    if not config_path.is_file():
        print("Предупреждение: config.json не найден; совместимость настроек проверить нельзя.")
        return

    with open(config_path, "r", encoding="utf-8") as file:
        previous = json.load(file)

    current = {
        "experiment": args.experiment,
        "batch_size": args.batch_size,
        "learning_rate_used": learning_rate,
        "batch_norm_decay": args.batch_norm_decay,
        "seed": args.seed,
        "max_train_steps": args.max_train_steps,
        "max_val_steps": args.max_val_steps,
    }

    mismatches = []
    for key, current_value in current.items():
        old_value = previous.get(key)
        if old_value is None and key == "batch_norm_decay":
            print(
                "Предупреждение: в старом config.json нет batch_norm_decay; "
                "перед продолжением проверьте, что предыдущие эпохи обучались с 0.99."
            )
            continue
        if isinstance(current_value, float) and isinstance(old_value, (float, int)):
            same = np.isclose(current_value, float(old_value), rtol=0.0, atol=1e-12)
        else:
            same = current_value == old_value
        if not same:
            mismatches.append(f"{key}: ранее={old_value!r}, сейчас={current_value!r}")

    if mismatches:
        raise RuntimeError(
            "Нельзя продолжить checkpoint с изменёнными базовыми настройками:\n"
            + "\n".join(mismatches)
            + "\nИспользуйте прежние настройки или начните отдельный эксперимент."
        )


def save_json(path, payload):
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    temp_path.replace(path)


def main():
    args = parse_args()

    if args.epochs is None:
        args.epochs = 150 if args.experiment == "scratch_adam" else 30
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Число эпох и размер batch должны быть не меньше 1.")
    if args.max_train_steps is not None and args.max_train_steps < 1:
        raise ValueError("--max-train-steps должен быть не меньше 1.")
    if args.max_val_steps is not None and args.max_val_steps < 1:
        raise ValueError("--max-val-steps должен быть не меньше 1.")
    if not 0.0 < args.batch_norm_decay < 1.0:
        raise ValueError("--batch-norm-decay должен находиться между 0 и 1.")
    if args.min_delta < 0:
        raise ValueError("--min-delta не может быть отрицательным.")

    default_lr = 1e-5 if args.experiment == "pretrained_adasmooth" else 1e-4
    learning_rate = args.learning_rate if args.learning_rate is not None else default_lr
    if learning_rate <= 0:
        raise ValueError("Learning rate должен быть положительным.")

    default_patience = 15 if args.experiment == "scratch_adam" else 10
    default_min_epochs = 30 if args.experiment == "scratch_adam" else 12
    patience = args.patience if args.patience is not None else default_patience
    min_epochs = args.min_epochs if args.min_epochs is not None else default_min_epochs
    if patience < 1 or min_epochs < 1:
        raise ValueError("--patience и --min-epochs должны быть не меньше 1.")
    min_epochs = min(min_epochs, args.epochs)

    experiment_dir = PROJECT_DIR / "results" / args.experiment
    checkpoint_dir = PROJECT_DIR / "checkpoints" / args.experiment
    history_path = experiment_dir / "history.csv"
    config_path = experiment_dir / "config.json"
    best_metrics_path = experiment_dir / "best_metrics.json"
    last_checkpoint = checkpoint_dir / "last_model"
    best_checkpoint = checkpoint_dir / "best_model"

    if args.overwrite and args.resume:
        raise ValueError("Нельзя одновременно указывать --overwrite и --resume.")

    if args.overwrite:
        if experiment_dir.exists():
            shutil.rmtree(experiment_dir)
        if checkpoint_dir.exists():
            shutil.rmtree(checkpoint_dir)

    experiment_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        if not Path(str(last_checkpoint) + ".index").is_file():
            raise FileNotFoundError(
                f"Не найден last_model для продолжения: {last_checkpoint}.index"
            )
        if not history_path.is_file():
            raise FileNotFoundError(
                f"Не найдена история для продолжения: {history_path}"
            )
        check_resume_config(config_path, args, learning_rate)
        history = load_history(history_path)
        if not history:
            raise RuntimeError("history.csv пуст; продолжить обучение невозможно.")
        start_epoch = history[-1]["epoch"]
        if args.epochs <= start_epoch:
            raise ValueError(
                f"Целевое число эпох ({args.epochs}) должно быть больше уже выполненных ({start_epoch})."
            )
    else:
        if (history_path.exists() or Path(str(last_checkpoint) + ".index").exists()) and not args.overwrite:
            raise FileExistsError(
                "Для этого эксперимента уже есть история или checkpoint. "
                "Для продолжения добавьте --resume; для полного перезапуска — --overwrite."
            )
        history = []
        start_epoch = 0

    config = vars(args).copy()
    config.update(
        {
            "learning_rate_used": learning_rate,
            "early_stopping_patience_used": patience,
            "early_stopping_min_epochs_used": min_epochs,
            "resume_from_epoch": start_epoch,
        }
    )
    save_json(config_path, config)

    graph = build_graph(args, learning_rate)
    session_config = tf.ConfigProto(
        intra_op_parallelism_threads=4,
        inter_op_parallelism_threads=2,
        allow_soft_placement=True,
    )

    if history:
        best_row = max(history, key=lambda row: (row["val_accuracy"], -row["val_loss"]))
        best_val_accuracy = float(best_row["val_accuracy"])
        best_val_loss = float(best_row["val_loss"])
        best_epoch = int(best_row["epoch"])
        epochs_without_improvement = 0
        for row in reversed(history):
            if row["epoch"] == best_epoch:
                break
            if row["val_accuracy"] <= best_val_accuracy + args.min_delta:
                epochs_without_improvement += 1
            else:
                break
    else:
        best_val_accuracy = -float("inf")
        best_val_loss = float("inf")
        best_epoch = 0
        epochs_without_improvement = 0

    print("\nПараметры запуска:")
    print(f"  Эксперимент: {args.experiment}")
    print(f"  Целевое общее число эпох: {args.epochs}")
    print(f"  Уже выполнено эпох: {start_epoch}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  BatchNorm decay: {args.batch_norm_decay}")
    print(f"  Early stopping: patience={patience}, min_epochs={min_epochs}")
    print(f"  Ограничение train steps: {args.max_train_steps}")
    print(f"  Ограничение val steps: {args.max_val_steps}")
    if args.resume:
        print(f"  Продолжение с эпохи {start_epoch + 1}.")

    with tf.Session(config=session_config) as session:
        print("\nИнициализация переменных...")
        session.run(graph["initializer"])

        if args.resume:
            print("Восстановление последнего checkpoint вместе с состоянием оптимизатора...")
            graph["full_saver"].restore(session, str(last_checkpoint))

            # В предыдущей версии best_model выбирался по val_loss.
            # Если лучшая val_accuracy находится на последней завершённой эпохе,
            # текущий last_model является правильным кандидатом по новому критерию.
            if best_epoch == start_epoch:
                graph["full_saver"].save(session, str(best_checkpoint))
                save_json(
                    best_metrics_path,
                    {
                        "best_epoch": best_epoch,
                        "best_val_accuracy": best_val_accuracy,
                        "val_loss_at_best_accuracy": best_val_loss,
                        "selection_metric": "val_accuracy",
                    },
                )
                print(
                    "best_model обновлён по val_accuracy "
                    f"из последнего checkpoint (эпоха {best_epoch})."
                )
            elif not Path(str(best_checkpoint) + ".index").is_file():
                raise FileNotFoundError(
                    "Не найден best_model. Исторический checkpoint лучшей по accuracy эпохи "
                    "не может быть восстановлен из одного last_model."
                )
            else:
                print(
                    "Предупреждение: исторический best_model создан предыдущей версией "
                    "по val_loss. В истории лучшая val_accuracy была на эпохе "
                    f"{best_epoch}; предыдущая версия не сохраняла checkpoint каждой эпохи."
                )
        else:
            if graph["restore_saver"] is not None:
                print("Загрузка предобученных весов InceptionV2...")
                graph["restore_saver"].restore(session, str(PRETRAINED_CHECKPOINT))
            else:
                print("Эксперимент с нуля: предобученные веса не загружаются.")

            if graph["sync_op"] is not None:
                session.run(graph["sync_op"])
                print("Состояние AdaSmooth синхронизировано с весами модели.")

        for epoch in range(start_epoch + 1, args.epochs + 1):
            print(f"\n========== ЭПОХА {epoch}/{args.epochs} ==========")
            start_time = time.time()

            train_loss, train_acc, train_steps = run_training_epoch(
                session,
                graph,
                args.max_train_steps,
            )
            val_loss, val_acc, val_steps = run_validation(
                session,
                graph,
                args.max_val_steps,
            )

            elapsed = time.time() - start_time
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "train_steps": train_steps,
                "val_steps": val_steps,
                "seconds": round(elapsed, 2),
            }
            history.append(row)

            improved = val_acc > best_val_accuracy + args.min_delta
            if improved:
                best_val_accuracy = val_acc
                best_val_loss = val_loss
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            # Записываем историю до checkpoint: при прерывании last_model остаётся
            # контрольной точкой последней завершённой эпохи.
            save_history(history_path, history)

            if improved:
                graph["full_saver"].save(session, str(best_checkpoint))
                save_json(
                    best_metrics_path,
                    {
                        "best_epoch": best_epoch,
                        "best_val_accuracy": best_val_accuracy,
                        "val_loss_at_best_accuracy": best_val_loss,
                        "selection_metric": "val_accuracy",
                    },
                )
                print("Сохранена новая лучшая модель по Validation Accuracy.")

            graph["full_saver"].save(session, str(last_checkpoint))

            print(f"Train loss: {train_loss:.4f}; accuracy: {train_acc:.4f}")
            print(f"Val loss:   {val_loss:.4f}; accuracy: {val_acc:.4f}")
            print(f"Время эпохи: {elapsed:.1f} сек.")
            print(
                f"Лучшая Validation Accuracy: {best_val_accuracy:.4f} "
                f"(эпоха {best_epoch}); без улучшения: {epochs_without_improvement}."
            )

            if epoch >= min_epochs and epochs_without_improvement >= patience:
                print(
                    "\nРанняя остановка: Validation Accuracy не улучшалась "
                    f"{patience} эпох подряд."
                )
                break

    print("\nОбучение завершено.")
    print(f"История: {history_path}")
    print(f"Лучшая модель по val_accuracy: {best_checkpoint}")
    print(f"Последний checkpoint для продолжения: {last_checkpoint}")
    print(f"Метрики лучшей эпохи: {best_metrics_path}")
    print(f"Контрольные точки: {checkpoint_dir}")
    print("Для построения общих графиков запустите: python .\\src\\plot_results.py")


if __name__ == "__main__":
    main()
