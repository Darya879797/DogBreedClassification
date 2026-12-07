
import csv
from pathlib import Path

import numpy as np
import tensorflow.compat.v1 as tf

from preprocessing import inception_preprocessing


tf.disable_eager_execution()

PROJECT_DIR = Path(__file__).resolve().parents[1]
SPLIT_FILE = PROJECT_DIR / "data" / "splits.csv"

IMAGE_SIZE = 224


def get_image_path(split):

    with open(SPLIT_FILE, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row["split"] == split:
                return PROJECT_DIR / row["filepath"]

    raise RuntimeError(f"Изображения для {split} не найдены.")


def check_split(split):

    tf.reset_default_graph()

    image_path = get_image_path(split)

    print(f"\nПроверяем выборку: {split}")
    print("Фотография:", image_path.name)

    image_data = tf.io.read_file(str(image_path))

    image = tf.image.decode_image(
        image_data,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    processed = inception_preprocessing.preprocess_image(
        image,
        IMAGE_SIZE,
        IMAGE_SIZE,
        is_training=(split == "train"),
        bbox=None,
        fast_mode=True,
        add_image_summaries=False,
        crop_image=True
    )

    processed.set_shape([IMAGE_SIZE, IMAGE_SIZE, 3])

    config = tf.ConfigProto(
        intra_op_parallelism_threads=4,
        inter_op_parallelism_threads=2
    )

    with tf.Session(config=config) as session:
        result = session.run(processed)

    print("Размер:", result.shape)
    print("Тип данных:", result.dtype)
    print("Минимум:", result.min())
    print("Максимум:", result.max())

    assert result.shape == (224, 224, 3)
    assert np.isfinite(result).all()
    assert result.min() >= -1.0001
    assert result.max() <= 1.0001

    print("Проверка пройдена!")


def main():

    check_split("train")
    check_split("val")
    check_split("test")

    print("\nПредобработка всех выборок работает правильно!")


if __name__ == "__main__":
    main()
