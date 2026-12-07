import numpy as np
import tensorflow.compat.v1 as tf

from tensorflow.python.framework import ops
from tensorflow.python.framework import tensor as tensor_lib

if not hasattr(ops, "Tensor"):
    ops.Tensor = tensor_lib.Tensor

tf.disable_eager_execution()

from models.inception_v2_custom import (
    inception_v2_custom_arg_scope,
    inception_v2_root
)

import tf_slim as slim


def main():
    tf.reset_default_graph()
    tf.set_random_seed(42)

    # Вход: два изображения размером 224x224, RGB
    images = tf.placeholder(
        tf.float32,
        shape=[2, 224, 224, 3],
        name="input_images"
    )

    # Используем настройки свёрток и Batch Normalization
    with slim.arg_scope(inception_v2_custom_arg_scope()):
        with slim.arg_scope(
            [slim.max_pool2d, slim.avg_pool2d],
            stride=1,
            padding="SAME"
        ):
            # Общая область имён, как в официальной InceptionV2
            with tf.variable_scope("InceptionV2"):
                output = inception_v2_root(images)

    init_op = tf.global_variables_initializer()

    random_images = np.random.uniform(
        low=-1.0,
        high=1.0,
        size=(2, 224, 224, 3)
    ).astype(np.float32)

    with tf.Session() as session:
        session.run(init_op)

        result = session.run(
            output,
            feed_dict={images: random_images}
        )

    print("Вход:", random_images.shape)
    print("Выход Root-блока:", result.shape)

    assert result.shape == (2, 28, 28, 192)

    print("Входная часть InceptionV2 работает корректно!")


if __name__ == "__main__":
    main()