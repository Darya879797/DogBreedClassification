
import tensorflow.compat.v1 as tf


def build_adasmooth(
    loss,
    variables,
    learning_rate=0.001,
    beta1=0.5,
    beta2=0.99,
    epsilon=1e-6,
    name="AdaSmooth"
):
    """
    Адаптация AdaSmooth из pytorch-optimizer для TensorFlow 2.15.

    Исходный алгоритм:
    https://github.com/kozistr/pytorch_optimizer/blob/main/
    pytorch_optimizer/optimizer/adasmooth.py

    weight_decay = 0
    maximize = False
    """

    if not 0 < learning_rate:
        raise ValueError("Learning rate должен быть положительным.")

    if not 0 <= beta1 < beta2 < 1:
        raise ValueError("Некорректные значения beta1 и beta2.")

    if epsilon <= 0:
        raise ValueError("Epsilon должен быть положительным.")

    gradients = tf.gradients(loss, variables)

    train_updates = []
    sync_updates = []

    with tf.variable_scope(name):

        for index, (parameter, gradient) in enumerate(
            zip(variables, gradients)
        ):

            if gradient is None:
                continue

            if isinstance(gradient, tf.IndexedSlices):
                raise TypeError(
                    "AdaSmooth не поддерживает sparse gradients."
                )

            dtype = parameter.dtype.base_dtype
            shape = parameter.shape

            with tf.variable_scope(f"parameter_{index}"):

                # Состояния оригинального AdaSmooth
                prev_param = tf.get_variable(
                    "prev_param",
                    shape=shape,
                    dtype=dtype,
                    initializer=tf.zeros_initializer(),
                    trainable=False
                )

                s = tf.get_variable(
                    "s",
                    shape=shape,
                    dtype=dtype,
                    initializer=tf.zeros_initializer(),
                    trainable=False
                )

                n = tf.get_variable(
                    "n",
                    shape=shape,
                    dtype=dtype,
                    initializer=tf.zeros_initializer(),
                    trainable=False
                )

                exp_avg_sq = tf.get_variable(
                    "exp_avg_sq",
                    shape=shape,
                    dtype=dtype,
                    initializer=tf.zeros_initializer(),
                    trainable=False
                )

                # Все значения считываются до обновления.
                p, p_prev, s_old, n_old, v_old, grad = tf.tuple([
                    parameter,
                    prev_param,
                    s,
                    n,
                    exp_avg_sq,
                    gradient
                ])

                # Изменение параметра
                p_diff = p - p_prev

                # Накопление изменений
                s_new = s_old + p_diff
                n_new = n_old + tf.abs(p_diff)

                # Effective ratio smoothing
                c = tf.abs(s_new) / (n_new + epsilon)

                c = (
                    c * (beta2 - beta1)
                    + (1.0 - beta2)
                )

                c_squared = tf.square(c)

                # Экспоненциальное сглаживание
                # квадратов градиента
                grad_squared = tf.square(grad)

                v_new = (
                    v_old
                    + c_squared * (grad_squared - v_old)
                )

                # Размер шага
                step_size = (
                    learning_rate
                    * grad
                    / tf.sqrt(v_new + epsilon)
                )

                # Сначала обновляем состояние оптимизатора.
                state_updates = [
                    tf.assign(s, s_new),
                    tf.assign(n, n_new),
                    tf.assign(exp_avg_sq, v_new),
                    tf.assign(prev_param, p)
                ]

                # Затем обновляем сам параметр.
                with tf.control_dependencies(state_updates):

                    parameter_update = tf.assign(
                        parameter,
                        p - step_size
                    )

                train_updates.append(parameter_update)

                # Синхронизация prev_param с текущими весами.
                sync_updates.append(
                    tf.assign(prev_param, parameter)
                )

    if not train_updates:
        raise RuntimeError(
            "AdaSmooth не получил ни одного градиента."
        )

    train_op = tf.group(
        *train_updates,
        name="AdaSmooth_train"
    )

    sync_op = tf.group(
        *sync_updates,
        name="AdaSmooth_sync"
    )

    return train_op, sync_op
