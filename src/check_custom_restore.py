import os
import numpy as np
import tensorflow.compat.v1 as tf

from tensorflow.python.framework import ops
from tensorflow.python.framework import tensor as tensor_lib

if not hasattr(ops, "Tensor"):
    ops.Tensor = tensor_lib.Tensor

tf.disable_eager_execution()

from models.inception_v2_custom import inception_v2_custom_base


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

    # Входное изображение
    images = tf.placeholder(
        tf.float32,
        shape=[1, 224, 224, 3],
        name="input_images"
    )

    # Строим собственную базовую InceptionV2
    output = inception_v2_custom_base(images)

    # Получаем все переменные базовой сети
    variables = tf.global_variables()

    # Формируем соответствие:
    # имя переменной в checkpoint -> переменная нашей сети
    restore_map = {
        variable.op.name: variable
        for variable in variables
    }

    # Создаём механизм загрузки весов
    saver = tf.train.Saver(var_list=restore_map)

    init_op = tf.global_variables_initializer()

    # Открываем checkpoint для независимой проверки значений
    reader = tf.train.load_checkpoint(CHECKPOINT_PATH)

    random_images = np.random.uniform(
        low=-1.0,
        high=1.0,
        size=(1, 224, 224, 3)
    ).astype(np.float32)

    with tf.Session() as session:

        # Инициализируем переменные
        session.run(init_op)

        # Загружаем предобученные значения
        saver.restore(session, CHECKPOINT_PATH)

        print("\nПредобученные веса загружены.")

        # Проверяем фактические значения каждой переменной
        restored_values = session.run(variables)

        mismatches = []

        for variable, restored_value in zip(
            variables,
            restored_values
        ):
            checkpoint_value = reader.get_tensor(
                variable.op.name
            )

            if not np.array_equal(
                restored_value,
                checkpoint_value
            ):
                mismatches.append(variable.op.name)

        print("Проверено переменных:", len(variables))
        print("Несовпадений значений:", len(mismatches))

        if mismatches:
            print("\nПеременные с несовпадающими значениями:")
            for name in mismatches:
                print(name)

        # Проверяем работу сети после восстановления весов
        result = session.run(
            output,
            feed_dict={images: random_images}
        )

    print("\nВход:", random_images.shape)
    print("Выход:", result.shape)
    print("Все значения конечны:", np.isfinite(result).all())

    assert not mismatches
    assert result.shape == (1, 7, 7, 1024)
    assert np.isfinite(result).all()

    print("\nПредобученные веса успешно восстановлены!")
    print("Проверка собственной InceptionV2 пройдена!")


if __name__ == "__main__":
    main()