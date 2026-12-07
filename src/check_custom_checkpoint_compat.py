import os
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
    tf.reset_default_graph()

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            "Не найден checkpoint: " + CHECKPOINT_PATH
        )

    # Создаём граф собственной InceptionV2
    images = tf.placeholder(
        tf.float32,
        shape=[1, 224, 224, 3],
        name="input_images"
    )

    inception_v2_custom_base(images)

    # Получаем все переменные собственной сети
    custom_variables = {
        variable.name.split(":")[0]: tuple(variable.shape.as_list())
        for variable in tf.global_variables()
    }

    # Получаем переменные из официального checkpoint
    checkpoint_variables = {
        name: tuple(shape)
        for name, shape in tf.train.list_variables(CHECKPOINT_PATH)
    }

    matched = []
    missing = []
    shape_mismatches = []

    # Сопоставляем имена и размерности
    for name, custom_shape in custom_variables.items():

        if name not in checkpoint_variables:
            missing.append(name)
            continue

        checkpoint_shape = checkpoint_variables[name]

        if custom_shape == checkpoint_shape:
            matched.append(name)
        else:
            shape_mismatches.append(
                (name, custom_shape, checkpoint_shape)
            )

    # Переменные checkpoint, которые не используются базовой сетью
    checkpoint_only = [
        name
        for name in checkpoint_variables
        if name not in custom_variables
    ]

    print("\n========== РЕЗУЛЬТАТ СВЕРКИ ==========")

    print("Переменных собственной сети:", len(custom_variables))
    print("Переменных в checkpoint:", len(checkpoint_variables))
    print("Совпавших переменных:", len(matched))
    print("Отсутствуют в checkpoint:", len(missing))
    print("Несовпадений размерностей:", len(shape_mismatches))
    print("Дополнительных переменных checkpoint:", len(checkpoint_only))

    if missing:
        print("\n--- Переменные, отсутствующие в checkpoint ---")
        for name in missing:
            print(name)

    if shape_mismatches:
        print("\n--- Несовпадения размерностей ---")
        for name, custom_shape, checkpoint_shape in shape_mismatches:
            print(name)
            print("  Наша сеть:", custom_shape)
            print("  Checkpoint:", checkpoint_shape)

    if checkpoint_only:
        print("\n--- Дополнительные переменные checkpoint ---")
        for name in checkpoint_only:
            print(name)

    print("\n========== ИТОГ ==========")

    if not missing and not shape_mismatches:
        print(
            "Все переменные базовой сети найдены в checkpoint, "
            "их размерности совпадают."
        )
        print("Совместимость по именам и размерностям подтверждена.")
    else:
        print(
            "Совместимость пока не подтверждена. "
            "Нужно разобрать несовпадающие переменные."
        )


if __name__ == "__main__":
    main()