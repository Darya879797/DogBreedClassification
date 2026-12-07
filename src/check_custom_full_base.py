import numpy as np
import tensorflow.compat.v1 as tf

from tensorflow.python.framework import ops
from tensorflow.python.framework import tensor as tensor_lib

if not hasattr(ops, "Tensor"):
    ops.Tensor = tensor_lib.Tensor

tf.disable_eager_execution()

from models.inception_v2_custom import inception_v2_custom_base


def main():
    tf.reset_default_graph()
    tf.set_random_seed(42)

    # Входной тензор: одно RGB-изображение 224x224
    images = tf.placeholder(
        tf.float32,
        shape=[1, 224, 224, 3],
        name="input_images"
    )

    # Построение собственной InceptionV2
    output = inception_v2_custom_base(images)

    # Информация о созданных переменных
    variables = tf.global_variables()
    trainable_variables = tf.trainable_variables()

    print("Всего переменных:", len(variables))
    print("Обучаемых переменных:", len(trainable_variables))

    init_op = tf.global_variables_initializer()

    random_images = np.random.uniform(
        low=-1.0,
        high=1.0,
        size=(1, 224, 224, 3)
    ).astype(np.float32)

    with tf.Session() as session:
        session.run(init_op)

        result = session.run(
            output,
            feed_dict={images: random_images}
        )

    print("Вход:", random_images.shape)
    print("Выход полной базовой сети:", result.shape)

    assert result.shape == (1, 7, 7, 1024)

    print("Полная базовая часть InceptionV2 работает корректно!")


if __name__ == "__main__":
    main()