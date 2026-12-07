import tensorflow.compat.v1 as tf

from data_pipeline import create_dataset

tf.disable_eager_execution()


def main():
    tf.reset_default_graph()

    dataset = create_dataset(
        split="train",
        batch_size=4,
        shuffle_buffer=2048,
    )

    iterator = tf.data.make_one_shot_iterator(dataset)
    images, labels = iterator.get_next()

    config = tf.ConfigProto(
        intra_op_parallelism_threads=4,
        inter_op_parallelism_threads=2,
        allow_soft_placement=True,
    )

    all_labels = []

    with tf.Session(config=config) as session:
        print("Проверяем первые 20 батчей обучающей выборки...\n")

        for batch_number in range(1, 21):
            batch_images, batch_labels = session.run([images, labels])
            labels_list = batch_labels.tolist()
            all_labels.extend(labels_list)

            print(
                f"Батч {batch_number:02d}: "
                f"метки = {labels_list}; "
                f"размер изображений = {batch_images.shape}"
            )

    unique_labels = sorted(set(all_labels))

    print("\nИТОГ:")
    print("Всего проверено изображений:", len(all_labels))
    print("Количество разных классов:", len(unique_labels))
    print("Встреченные метки:", unique_labels)

    if len(unique_labels) > 1:
        print("\nПеремешивание работает: в выборке встречаются разные классы.")
    else:
        print(
            "\nВНИМАНИЕ: во всех проверенных батчах встретился только один класс. "
            "Нужно проверить разметку и перемешивание."
        )


if __name__ == "__main__":
    main()
