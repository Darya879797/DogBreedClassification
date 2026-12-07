
import numpy as np
import tensorflow.compat.v1 as tf

from optimizers import build_adasmooth


tf.disable_eager_execution()

LR = 0.001
BETA1 = 0.5
BETA2 = 0.99
EPS = 1e-6


def numpy_reference(steps=5):
    """Эталонные вычисления по формулам оригинального AdaSmooth."""

    p = np.float32(2.0)
    prev_p = p

    s = np.float32(0.0)
    n = np.float32(0.0)
    v = np.float32(0.0)

    history = []

    for _ in range(steps):

        gradient = p

        difference = p - prev_p

        s = s + difference
        n = n + abs(difference)

        c = abs(s) / (n + np.float32(EPS))

        c = (
            c * np.float32(BETA2 - BETA1)
            + np.float32(1.0 - BETA2)
        )

        weight = c ** 2

        v = v + weight * (gradient ** 2 - v)

        step = (
            np.float32(LR)
            * gradient
            / np.sqrt(v + np.float32(EPS))
        )

        prev_p = p
        p = np.float32(p - step)

        history.append(p)

    return history


def main():

    tf.reset_default_graph()

    parameter = tf.get_variable(
        "parameter",
        initializer=tf.constant(2.0, dtype=tf.float32)
    )

    loss = 0.5 * tf.square(parameter)

    train_op, sync_op = build_adasmooth(
        loss,
        [parameter],
        learning_rate=LR,
        beta1=BETA1,
        beta2=BETA2,
        epsilon=EPS
    )

    reference = numpy_reference(steps=5)

    with tf.Session() as session:

        session.run(tf.global_variables_initializer())

        # Синхронизация начального состояния
        session.run(sync_op)

        initial = session.run(parameter)

        print("Начальный параметр:", initial)
        print("\nСравнение с эталонными вычислениями:")

        for step in range(5):

            session.run(train_op)

            actual = session.run(parameter)
            expected = reference[step]

            print(
                f"Шаг {step + 1}: "
                f"TensorFlow={actual:.8f}, "
                f"Reference={expected:.8f}"
            )

            assert np.isclose(
                actual,
                expected,
                rtol=1e-5,
                atol=1e-6
            ), "Результаты AdaSmooth не совпадают!"

        final_parameter, final_loss = session.run(
            [parameter, loss]
        )

        assert final_parameter < initial
        assert final_loss < 2.0

        print("\nВсе проверки пройдены!")
        print("TensorFlow-адаптация соответствует формулам AdaSmooth.")


if __name__ == "__main__":
    main()
