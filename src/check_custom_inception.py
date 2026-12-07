import numpy as np
import tensorflow.compat.v1 as tf
import tf_slim as slim

from models.inception_v2_custom import (
    mixed_3b,
    mixed_3c,
    mixed_4a,
    mixed_4b,
    mixed_4c,
    mixed_4d,
    mixed_4e,
    mixed_5a,
    mixed_5b,
    mixed_5c,
    inception_v2_custom_arg_scope
)

tf.disable_eager_execution()


def main():
    graph = tf.Graph()

    with graph.as_default():

        inputs = tf.placeholder(
            tf.float32,
            shape=[None, 28, 28, 192],
            name="input"
        )

        with slim.arg_scope(inception_v2_custom_arg_scope()):

            output_3b = mixed_3b(inputs)
            output_3c = mixed_3c(output_3b)
            output_4a = mixed_4a(output_3c)
            output_4b = mixed_4b(output_4a)
            output_4c = mixed_4c(output_4b)
            output_4d = mixed_4d(output_4c)
            output_4e = mixed_4e(output_4d)
            output_5a = mixed_5a(output_4e)
            output_5b = mixed_5b(output_5a)
            output_5c = mixed_5c(output_5b)
        initializer = tf.global_variables_initializer()

    test_data = np.random.randn(
        2, 28, 28, 192
    ).astype(np.float32)

    with tf.Session(graph=graph) as session:

        session.run(initializer)

        results = session.run(
            [
                output_3b,
                output_3c,
                output_4a,
                output_4b,
                output_4c,
                output_4d,
                output_4e,
                output_5a,
                output_5b,
                output_5c,
            ],
            feed_dict={inputs: test_data}
        )

    result_3b, result_3c, result_4a, result_4b, result_4c, result_4d, result_4e, result_5a, result_5b, result_5c = results

    print("Вход:", test_data.shape)
    print("Выход Mixed_3b:", result_3b.shape)
    print("Выход Mixed_3c:", result_3c.shape)
    print("Выход Mixed_4a:", result_4a.shape)
    print("Выход Mixed_4b:", result_4b.shape)
    print("Выход Mixed_4c:", result_4c.shape)
    print("Выход Mixed_4d:", result_4d.shape)
    print("Выход Mixed_4e:", result_4e.shape)
    print("Выход Mixed_5a:", result_5a.shape)
    print("Выход Mixed_5b:", result_5b.shape)
    print("Выход Mixed_5c:", result_5c.shape)

    assert result_3b.shape == (2, 28, 28, 256)
    assert result_3c.shape == (2, 28, 28, 320)
    assert result_4a.shape == (2, 14, 14, 576)
    assert result_4b.shape == (2, 14, 14, 576)
    assert result_4c.shape == (2, 14, 14, 576)
    assert result_4d.shape == (2, 14, 14, 576)
    assert result_4e.shape == (2, 14, 14, 576)
    assert result_5a.shape == (2, 7, 7, 1024)
    assert result_5b.shape == (2, 7, 7, 1024)
    assert result_5c.shape == (2, 7, 7, 1024)

    print("Все четыре Inception-модуля работают корректно!")


if __name__ == "__main__":
    main()