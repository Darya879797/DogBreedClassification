
import numpy as np
import tensorflow.compat.v1 as tf

from data_pipeline import create_dataset, read_split


tf.disable_eager_execution()

BATCH_SIZE = 4


def check_split(split):

    print(f"\nПроверяем выборку: {split}")

    paths, labels = read_split(split)

    print("Количество изображений:", len(paths))
    print("Количество меток:", len(labels))

    tf.reset_default_graph()

    dataset = create_dataset(
        split=split,
        batch_size=BATCH_SIZE
    )

    iterator = tf.data.make_initializable_iterator(
        dataset
    )

    images, batch_labels = iterator.get_next()

    config = tf.ConfigProto(
        intra_op_parallelism_threads=4,
        inter_op_parallelism_threads=2,
        allow_soft_placement=True
    )

    with tf.Session(config=config) as session:

        session.run(iterator.initializer)

        image_batch, label_batch = session.run(
            [images, batch_labels]
        )

    print("Размер изображений:", image_batch.shape)
    print("Размер меток:", label_batch.shape)

    print("Тип изображений:", image_batch.dtype)
    print("Минимум:", image_batch.min())
    print("Максимум:", image_batch.max())

    print("Метки:", label_batch.tolist())

    assert image_batch.shape == (
        BATCH_SIZE, 224, 224, 3
    )

    assert label_batch.shape == (BATCH_SIZE,)
    assert label_batch.min() >= 0
    assert label_batch.max() < 120

    assert np.isfinite(image_batch).all()

    print(f"Выборка {split} работает правильно!")


def main():

    for split in ("train", "val", "test"):
        check_split(split)

    print("\nЗагрузчик всех трёх выборок работает!")


if __name__ == "__main__":
    main()
