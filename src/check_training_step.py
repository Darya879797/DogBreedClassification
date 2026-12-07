from pathlib import Path

import numpy as np
import tensorflow.compat.v1 as tf

# Compatibility shim for the installed TF-Slim version and TensorFlow 2.15.
from tensorflow.python.framework import ops
from tensorflow.python.framework import tensor as tensor_lib

if not hasattr(ops, "Tensor"):
    ops.Tensor = tensor_lib.Tensor

import tf_slim as slim

from nets import inception_v2
from data_pipeline import create_dataset
from optimizers import build_adasmooth


tf.disable_eager_execution()
tf.set_random_seed(42)
np.random.seed(42)

PROJECT_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_DIR / "data" / "pretrained" / "inception_v2.ckpt"

IMAGE_SIZE = 224
NUM_CLASSES = 120
LOGITS_SCOPE = "InceptionV2/Logits/"


def make_restore_saver():
    """Restore only the InceptionV2 backbone, leaving the 120-class head fresh."""
    graph_variables = {
        variable.op.name: variable for variable in tf.global_variables()
    }

    checkpoint_variables = dict(tf.train.list_variables(str(CHECKPOINT_PATH)))

    graph_backbone = {
        name: variable
        for name, variable in graph_variables.items()
        if not name.startswith(LOGITS_SCOPE)
    }
    checkpoint_backbone = {
        name: shape
        for name, shape in checkpoint_variables.items()
        if not name.startswith(LOGITS_SCOPE) and name != "global_step"
    }

    missing = sorted(set(checkpoint_backbone) - set(graph_backbone))
    unexpected = sorted(set(graph_backbone) - set(checkpoint_backbone))
    shape_errors = []

    for name in set(checkpoint_backbone).intersection(graph_backbone):
        model_shape = graph_backbone[name].shape.as_list()
        checkpoint_shape = list(checkpoint_backbone[name])
        if model_shape != checkpoint_shape:
            shape_errors.append(
                f"{name}: checkpoint={checkpoint_shape}, model={model_shape}"
            )

    if missing or unexpected or shape_errors:
        raise RuntimeError(
            "Несовпадение переменных InceptionV2 с checkpoint.\n"
            f"Отсутствуют в графе: {missing[:10]}\n"
            f"Лишние в графе: {unexpected[:10]}\n"
            f"Несовпадение размеров: {shape_errors[:10]}"
        )

    restore_map = {
        name: graph_backbone[name] for name in checkpoint_backbone
    }
    print(f"Переменных backbone для восстановления: {len(restore_map)}")
    return tf.train.Saver(var_list=restore_map)


def main():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Не найден checkpoint: {CHECKPOINT_PATH}")

    tf.reset_default_graph()
    tf.set_random_seed(42)

    # Fetch exactly one training batch. Batch size 1 keeps this first CPU test small.
    train_dataset = create_dataset(
        split="train",
        batch_size=4,
        shuffle_buffer=64,
        num_parallel_calls=1,
    )
    iterator = tf.data.make_one_shot_iterator(train_dataset)
    next_images, next_labels = iterator.get_next()

    # Placeholders let us reuse the same fetched image for before/after checks.
    images = tf.placeholder(
        tf.float32, shape=[None, IMAGE_SIZE, IMAGE_SIZE, 3], name="input_images"
    )
    labels = tf.placeholder(tf.int32, shape=[None], name="input_labels")

    print("Построение InceptionV2 для 120 классов...")
    with slim.arg_scope(
        inception_v2.inception_v2_arg_scope(
            batch_norm_updates_collections=None
        )
    ):
        logits, endpoints = inception_v2.inception_v2(
            images,
            num_classes=NUM_CLASSES,
            is_training=True,
            dropout_keep_prob=1.0,
            scope="InceptionV2",
        )

    loss = tf.reduce_mean(
        tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=labels, logits=logits
        ),
        name="cross_entropy_loss",
    )

    # Build the checkpoint saver before adding AdaSmooth state variables.
    restore_saver = make_restore_saver()

    trainable_variables = tf.trainable_variables()
    print(f"Обучаемых переменных: {len(trainable_variables)}")

    train_op, sync_op = build_adasmooth(
        loss,
        trainable_variables,
        learning_rate=0.00001,
        beta1=0.5,
        beta2=0.99,
        epsilon=1e-6,
    )

    # Inspect the new classification head to confirm that its weights update.
    head_variables = [
        variable
        for variable in trainable_variables
        if variable.op.name.startswith(LOGITS_SCOPE)
    ]
    if not head_variables:
        raise RuntimeError("Не найдены обучаемые переменные нового слоя Logits.")

    initializer = tf.global_variables_initializer()
    session_config = tf.ConfigProto(
        intra_op_parallelism_threads=4,
        inter_op_parallelism_threads=2,
        allow_soft_placement=True,
    )

    print("Инициализация сессии...")
    with tf.Session(config=session_config) as session:
        session.run(initializer)

        print("Загрузка предобученных весов InceptionV2...")
        restore_saver.restore(session, str(CHECKPOINT_PATH))

        # Must run after initialization and checkpoint restore.
        session.run(sync_op)
        print("Состояние AdaSmooth синхронизировано с весами модели.")

        print("Загрузка одного батча из train...")
        batch_images, batch_labels = session.run([next_images, next_labels])
        print("Форма изображений:", batch_images.shape)
        print("Метки:", batch_labels.tolist())
        print(
            "Диапазон пикселей:",
            float(np.min(batch_images)),
            "...",
            float(np.max(batch_images)),
        )

        feed = {images: batch_images, labels: batch_labels}

        print("Вычисление loss до шага обучения...")
        logits_before, loss_before = session.run([logits, loss], feed_dict=feed)
        if not np.isfinite(logits_before).all() or not np.isfinite(loss_before):
            raise RuntimeError("До обучения обнаружены NaN или Inf в выходе/loss.")

        head_before = session.run(head_variables)

        print("Выполнение одного шага AdaSmooth...")
        session.run(train_op, feed_dict=feed)

        head_after = session.run(head_variables)
        loss_after = session.run(loss, feed_dict=feed)

        max_head_change = max(
            float(np.max(np.abs(after - before)))
            for before, after in zip(head_before, head_after)
        )

        print("Размер logits:", logits_before.shape)
        print("Loss до шага:", float(loss_before))
        print("Loss после шага:", float(loss_after))
        print("Максимальное изменение параметров Logits:", max_head_change)

        if not np.isfinite(loss_after):
            raise RuntimeError("После шага обучения loss содержит NaN или Inf.")
        if max_head_change == 0.0:
            raise RuntimeError("Параметры классификационного слоя не изменились.")

    print("\nПроверка завершена успешно: InceptionV2 + AdaSmooth выполнили шаг обучения.")


if __name__ == "__main__":
    main()
