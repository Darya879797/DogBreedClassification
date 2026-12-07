import os
import numpy as np
import tensorflow.compat.v1 as tf

from tensorflow.python.framework import ops
from tensorflow.python.framework import tensor as tensor_lib

if not hasattr(ops, "Tensor"):
    ops.Tensor = tensor_lib.Tensor

tf.disable_eager_execution()

from models.inception_v2_custom import (
    inception_v2_custom_classifier
)


CHECKPOINT_PATH = os.path.join(
    "data",
    "pretrained",
    "inception_v2.ckpt"
)


def main():
    if not os.path.isfile(CHECKPOINT_PATH):
        raise FileNotFoundError(
            "Не найден checkpoint: " + CHECKPOINT_PATH
        )

    tf.reset_default_graph()
    tf.set_random_seed(42)

    # Вход: два изображения 224x224 RGB
    images = tf.placeholder(
        tf.float32,
        shape=[2, 224, 224, 3],
        name="input_images"
    )

    # Создаём полную сеть с классификатором
    logits, predictions = inception_v2_custom_classifier(
        images,
        num_classes=120,
        is_training=False,
        dropout_keep_prob=0.8
    )

    # Разделяем переменные базовой сети и классификатора
    all_variables = tf.global_variables()

    backbone_variables = [
        variable
        for variable in all_variables
        if not variable.op.name.startswith(
            "InceptionV2/Logits/"
        )
    ]

    classifier_variables = [
        variable
        for variable in all_variables
        if variable.op.name.startswith(
            "InceptionV2/Logits/"
        )
    ]

    # Восстанавливаем только базовую сеть.
    # Классификатор на 120 классов инициализируется заново.
    restore_map = {
        variable.op.name: variable
        for variable in backbone_variables
    }

    saver = tf.train.Saver(var_list=restore_map)

    init_op = tf.global_variables_initializer()

    # Тестовые изображения
    random_images = np.random.uniform(
        low=-1.0,
        high=1.0,
        size=(2, 224, 224, 3)
    ).astype(np.float32)

    with tf.Session() as session:

        # Инициализируем все переменные
        session.run(init_op)

        # Загружаем официальные предобученные веса backbone
        saver.restore(session, CHECKPOINT_PATH)

        print("\nПредобученные веса базовой сети загружены.")

        # Выполняем классификацию
        result_logits, result_predictions = session.run(
            [logits, predictions],
            feed_dict={images: random_images}
        )

    print("\n========== РЕЗУЛЬТАТ ПРОВЕРКИ ==========")

    print("Всего переменных:", len(all_variables))
    print("Переменных базовой сети:", len(backbone_variables))
    print("Переменных классификатора:", len(classifier_variables))

    print("\nРазмер входа:", random_images.shape)
    print("Размер logits:", result_logits.shape)
    print("Размер predictions:", result_predictions.shape)

    # Проверяем сумму вероятностей для каждого изображения
    probability_sums = np.sum(
        result_predictions,
        axis=1
    )

    print("\nСуммы вероятностей:", probability_sums)

    print(
        "Все значения конечны:",
        np.isfinite(result_predictions).all()
    )

    # Проверяем корректность выходных данных
    assert len(backbone_variables) == 275
    assert result_logits.shape == (2, 120)
    assert result_predictions.shape == (2, 120)

    assert np.isfinite(result_logits).all()
    assert np.isfinite(result_predictions).all()

    assert np.allclose(
        probability_sums,
        np.ones(2),
        atol=1e-5
    )

    print("\nКлассификатор InceptionV2 работает корректно!")


if __name__ == "__main__":
    main()