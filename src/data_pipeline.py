
import csv
from pathlib import Path

import numpy as np
import tensorflow.compat.v1 as tf

from preprocessing import inception_preprocessing


PROJECT_DIR = Path(__file__).resolve().parents[1]
SPLIT_FILE = PROJECT_DIR / "data" / "splits.csv"

IMAGE_SIZE = 224
NUM_CLASSES = 120
RANDOM_SEED = 42

NUM_PARALLEL_CALLS = 2


def read_split(split):
    """Читает пути изображений и метки из CSV."""

    if split not in ("train", "val", "test"):
        raise ValueError(f"Неизвестная выборка: {split}")

    paths = []
    labels = []

    with open(SPLIT_FILE, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row["split"] != split:
                continue

            image_path = (
                PROJECT_DIR / row["filepath"]
            ).resolve()

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            label = int(row["label"])

            if not 0 <= label < NUM_CLASSES:
                raise ValueError(
                    f"Недопустимая метка класса: {label}"
                )

            paths.append(image_path.as_posix())
            labels.append(label)

    if not paths:
        raise RuntimeError(
            f"Выборка {split} оказалась пустой."
        )

    return (
        np.asarray(paths, dtype=str),
        np.asarray(labels, dtype=np.int32)
    )


def preprocess_image(path, label, is_training):
    """Читает и обрабатывает одну фотографию."""

    image_bytes = tf.io.read_file(path)

    image = tf.image.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = inception_preprocessing.preprocess_image(
        image,
        IMAGE_SIZE,
        IMAGE_SIZE,
        is_training=is_training,
        bbox=None,
        fast_mode=True,
        add_image_summaries=False,
        crop_image=True
    )

    image.set_shape([IMAGE_SIZE, IMAGE_SIZE, 3])

    label = tf.cast(label, tf.int32)

    return image, label


def create_dataset(
    split,
    batch_size=4,
    shuffle_buffer=2048,
    num_parallel_calls=NUM_PARALLEL_CALLS
):
    """Создаёт tf.data.Dataset для заданной выборки."""

    if batch_size < 1:
        raise ValueError("batch_size должен быть положительным.")

    paths, labels = read_split(split)

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    is_training = split == "train"

    # Перемешивание применяется только к обучающей выборке.
    if is_training:

        dataset = dataset.shuffle(
            buffer_size=min(len(paths), shuffle_buffer),
            seed=RANDOM_SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        lambda path, label: preprocess_image(
            path,
            label,
            is_training
        ),
        num_parallel_calls=num_parallel_calls
    )

    dataset = dataset.batch(
        batch_size,
        drop_remainder=False
    )

    # Загружаем следующую партию заранее.
    dataset = dataset.prefetch(1)

    return dataset
