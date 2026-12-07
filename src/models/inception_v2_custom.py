
import sys
import tensorflow.compat.v1 as tf

# Совместимость TensorFlow 2.15 и tf-keras 2.15.
# Перенаправляем старый путь импорта Batch Normalization
# на фактическое расположение модуля в установленном пакете.

import tf_keras.src.legacy_tf_layers as legacy_tf_layers
import tf_keras.src.legacy_tf_layers.normalization as legacy_normalization

sys.modules.setdefault(
    "tf_keras.legacy_tf_layers",
    legacy_tf_layers
)

sys.modules.setdefault(
    "tf_keras.legacy_tf_layers.normalization",
    legacy_normalization
)

import tf_slim as slim


def inception_v2_custom_arg_scope(batch_norm_decay=0.99):
    batch_norm_params = {
        "decay": batch_norm_decay,
        "epsilon": 0.001,
        "updates_collections": tf.GraphKeys.UPDATE_OPS,
        "variables_collections": {
            "beta": None,
            "gamma": None,
            "moving_mean": ["moving_vars"],
            "moving_variance": ["moving_vars"],
        },
    }

    with slim.arg_scope(
        [slim.conv2d, slim.fully_connected],
        weights_regularizer=slim.l2_regularizer(0.00004)
    ):
        with slim.arg_scope(
            [slim.conv2d],
            weights_initializer=slim.variance_scaling_initializer(),
            activation_fn=tf.nn.relu,
            normalizer_fn=slim.batch_norm,
            normalizer_params=batch_norm_params
        ) as scope:
            return scope

def conv2d(
    inputs,
    num_outputs,
    kernel_size,
    stride=1,
    padding="SAME",
    scope=None,
    weights_initializer=None
):
    """Создаёт свёрточный слой InceptionV2."""

    kwargs = {
        "stride": stride,
        "padding": padding,
        "scope": scope
    }

    if weights_initializer is not None:
        kwargs["weights_initializer"] = weights_initializer

    return slim.conv2d(
        inputs,
        num_outputs,
        kernel_size,
        **kwargs
    )

def separable_conv2d(
    inputs,
    num_outputs,
    kernel_size,
    depth_multiplier=1,
    stride=1,
    padding="SAME",
    scope=None,
    weights_initializer=None
):
    kwargs = {
        "depth_multiplier": depth_multiplier,
        "stride": stride,
        "padding": padding,
        "scope": scope
    }

    if weights_initializer is not None:
        kwargs["weights_initializer"] = weights_initializer

    return slim.separable_conv2d(
        inputs,
        num_outputs,
        kernel_size,
        **kwargs
    )


def max_pool2d(
    inputs,
    kernel_size,
    stride=2,
    padding="SAME",
    scope=None
):
    """Выполняет максимальную подвыборку."""
    return slim.max_pool2d(
        inputs,
        kernel_size,
        stride=stride,
        padding=padding,
        scope=scope
    )


def avg_pool2d(
    inputs,
    kernel_size,
    stride=1,
    padding="SAME",
    scope=None
):
    """Выполняет усредняющую подвыборку."""
    return slim.avg_pool2d(
        inputs,
        kernel_size,
        stride=stride,
        padding=padding,
        scope=scope
    )


def concatenate_branches(branches):
    """Объединяет выходы параллельных ветвей по каналам."""
    return tf.concat(branches, axis=3)

def inception_v2_root(inputs):
    """
    Входная часть InceptionV2.
    Преобразует изображение 224x224x3 в карту признаков 28x28x192.
    """

    # Conv2d_1a_7x7: разделимая свёртка 7x7
    net = separable_conv2d(
        inputs,
        64,
        [7, 7],
        depth_multiplier=8,
        stride=2,
        padding="SAME",
        scope="Conv2d_1a_7x7",
        weights_initializer=tf.truncated_normal_initializer(stddev=1.0)
    )

    # MaxPool_2a_3x3
    net = max_pool2d(
        net,
        [3, 3],
        stride=2,
        scope="MaxPool_2a_3x3"
    )

    # Conv2d_2b_1x1
    net = conv2d(
        net,
        64,
        [1, 1],
        scope="Conv2d_2b_1x1",
        weights_initializer=tf.truncated_normal_initializer(stddev=0.1)
    )

    # Conv2d_2c_3x3
    net = conv2d(
        net,
        192,
        [3, 3],
        scope="Conv2d_2c_3x3"
    )

    # MaxPool_3a_3x3
    net = max_pool2d(
        net,
        [3, 3],
        stride=2,
        scope="MaxPool_3a_3x3"
    )

    return net


def mixed_3b(inputs, scope="Mixed_3b"):
    """
    Первый Inception-модуль InceptionV2.

    Вход: 28 x 28 x 192
    Выход: 28 x 28 x 256
    """

    with tf.variable_scope(scope):

        # Ветвь 1: свёртка 1x1
        with tf.variable_scope("Branch_0"):
            branch_0 = conv2d(
                inputs,
                64,
                [1, 1],
                scope="Conv2d_0a_1x1"
            )

        # Ветвь 2: свёртки 1x1 и 3x3
        with tf.variable_scope("Branch_1"):
            branch_1 = conv2d(
                inputs,
                64,
                [1, 1],
                scope="Conv2d_0a_1x1"
            )
            branch_1 = conv2d(
                branch_1,
                64,
                [3, 3],
                scope="Conv2d_0b_3x3"
            )

        # Ветвь 3: свёртки 1x1, 3x3 и 3x3
        with tf.variable_scope("Branch_2"):
            branch_2 = conv2d(
                inputs,
                64,
                [1, 1],
                scope="Conv2d_0a_1x1"
            )
            branch_2 = conv2d(
                branch_2,
                96,
                [3, 3],
                scope="Conv2d_0b_3x3"
            )
            branch_2 = conv2d(
                branch_2,
                96,
                [3, 3],
                scope="Conv2d_0c_3x3"
            )

        # Ветвь 4: Average Pooling и свёртка 1x1
        with tf.variable_scope("Branch_3"):
            branch_3 = avg_pool2d(
                inputs,
                [3, 3],
                stride=1,
                scope="AvgPool_0a_3x3"
            )
            branch_3 = conv2d(
                branch_3,
                32,
                [1, 1],
                scope="Conv2d_0b_1x1"
            )

        # Объединение четырёх ветвей
        output = concatenate_branches([
            branch_0,
            branch_1,
            branch_2,
            branch_3
        ])

        return output


def mixed_3c(inputs, scope="Mixed_3c"):
    """
    Второй Inception-модуль InceptionV2.

    Вход: 28 x 28 x 256
    Выход: 28 x 28 x 320
    """

    with tf.variable_scope(scope):

        # Ветвь 1: свёртка 1x1
        with tf.variable_scope("Branch_0"):
            branch_0 = conv2d(
                inputs,
                64,
                [1, 1],
                scope="Conv2d_0a_1x1"
            )

        # Ветвь 2: свёртки 1x1 и 3x3
        with tf.variable_scope("Branch_1"):
            branch_1 = conv2d(
                inputs,
                64,
                [1, 1],
                scope="Conv2d_0a_1x1"
            )
            branch_1 = conv2d(
                branch_1,
                96,
                [3, 3],
                scope="Conv2d_0b_3x3"
            )

        # Ветвь 3: свёртки 1x1, 3x3 и 3x3
        with tf.variable_scope("Branch_2"):
            branch_2 = conv2d(
                inputs,
                64,
                [1, 1],
                scope="Conv2d_0a_1x1"
            )
            branch_2 = conv2d(
                branch_2,
                96,
                [3, 3],
                scope="Conv2d_0b_3x3"
            )
            branch_2 = conv2d(
                branch_2,
                96,
                [3, 3],
                scope="Conv2d_0c_3x3"
            )

        # Ветвь 4: Average Pooling и свёртка 1x1
        with tf.variable_scope("Branch_3"):
            branch_3 = avg_pool2d(
                inputs,
                [3, 3],
                stride=1,
                scope="AvgPool_0a_3x3"
            )
            branch_3 = conv2d(
                branch_3,
                64,
                [1, 1],
                scope="Conv2d_0b_1x1"
            )

        # Объединение ветвей
        output = concatenate_branches([
            branch_0,
            branch_1,
            branch_2,
            branch_3
        ])

        return output

def mixed_4a(inputs, scope="Mixed_4a"):
    """
    Модуль Mixed_4a архитектуры InceptionV2.

    Вход: 28 x 28 x 320
    Выход: 14 x 14 x 576

    Три ветви:
    1. Свёртки 1x1 и 3x3 со stride=2.
    2. Последовательность из трёх свёрток.
    3. Max Pooling со stride=2.
    """

    with tf.variable_scope(scope):

        # Ветвь 0:
        # 1x1, 128 каналов -> 3x3, 160 каналов, stride=2.
        with tf.variable_scope("Branch_0"):
            branch_0 = conv2d(
                inputs,
                128,
                [1, 1],
                scope="Conv2d_0a_1x1",
                weights_initializer=tf.truncated_normal_initializer(
                    stddev=0.09
                )
            )

            branch_0 = conv2d(
                branch_0,
                160,
                [3, 3],
                stride=2,
                scope="Conv2d_1a_3x3"
            )

        # Ветвь 1:
        # 1x1, 64 канала -> 3x3, 96 каналов ->
        # 3x3, 96 каналов, stride=2.
        with tf.variable_scope("Branch_1"):
            branch_1 = conv2d(
                inputs,
                64,
                [1, 1],
                scope="Conv2d_0a_1x1",
                weights_initializer=tf.truncated_normal_initializer(
                    stddev=0.09
                )
            )

            branch_1 = conv2d(
                branch_1,
                96,
                [3, 3],
                scope="Conv2d_0b_3x3"
            )

            branch_1 = conv2d(
                branch_1,
                96,
                [3, 3],
                stride=2,
                scope="Conv2d_1a_3x3"
            )

        # Ветвь 2:
        # Max Pooling 3x3 со stride=2.
        with tf.variable_scope("Branch_2"):
            branch_2 = max_pool2d(
                inputs,
                [3, 3],
                stride=2,
                scope="MaxPool_1a_3x3"
            )

        # Объединяем результаты трёх ветвей.
        output = concatenate_branches([
            branch_0,
            branch_1,
            branch_2
        ])

        return output

def mixed_4b(inputs, scope="Mixed_4b"):
    """
    Модуль Mixed_4b архитектуры InceptionV2.

    Вход: 14 x 14 x 576
    Выход: 14 x 14 x 576
    """

    with tf.variable_scope(scope):

        # Ветвь 0: одна свёртка 1x1.
        with tf.variable_scope("Branch_0"):
            branch_0 = conv2d(
                inputs,
                224,
                [1, 1],
                scope="Conv2d_0a_1x1"
            )

        # Ветвь 1: свёртки 1x1 и 3x3.
        with tf.variable_scope("Branch_1"):
            branch_1 = conv2d(
                inputs,
                64,
                [1, 1],
                scope="Conv2d_0a_1x1",
                weights_initializer=tf.truncated_normal_initializer(
                    stddev=0.09
                )
            )

            branch_1 = conv2d(
                branch_1,
                96,
                [3, 3],
                scope="Conv2d_0b_3x3"
            )

        # Ветвь 2: три последовательные свёртки.
        with tf.variable_scope("Branch_2"):
            branch_2 = conv2d(
                inputs,
                96,
                [1, 1],
                scope="Conv2d_0a_1x1",
                weights_initializer=tf.truncated_normal_initializer(
                    stddev=0.09
                )
            )

            branch_2 = conv2d(
                branch_2,
                128,
                [3, 3],
                scope="Conv2d_0b_3x3"
            )

            branch_2 = conv2d(
                branch_2,
                128,
                [3, 3],
                scope="Conv2d_0c_3x3"
            )

        # Ветвь 3: Average Pooling и свёртка 1x1.
        with tf.variable_scope("Branch_3"):
            branch_3 = avg_pool2d(
                inputs,
                [3, 3],
                stride=1,
                scope="AvgPool_0a_3x3"
            )

            branch_3 = conv2d(
                branch_3,
                128,
                [1, 1],
                scope="Conv2d_0b_1x1",
                weights_initializer=tf.truncated_normal_initializer(
                    stddev=0.1
                )
            )

        # Объединяем четыре ветви по каналам.
        output = concatenate_branches([
            branch_0,
            branch_1,
            branch_2,
            branch_3
        ])

        return output

def mixed_4c(inputs, scope="Mixed_4c"):
    """
    Модуль Mixed_4c архитектуры InceptionV2.

    Вход: 14 x 14 x 576
    Выход: 14 x 14 x 576
    """

    with tf.variable_scope(scope):

        # Ветвь 0: свёртка 1x1.
        with tf.variable_scope("Branch_0"):
            branch_0 = conv2d(
                inputs,
                192,
                [1, 1],
                scope="Conv2d_0a_1x1"
            )

        # Ветвь 1: свёртки 1x1 и 3x3.
        with tf.variable_scope("Branch_1"):
            branch_1 = conv2d(
                inputs,
                96,
                [1, 1],
                scope="Conv2d_0a_1x1",
                weights_initializer=tf.truncated_normal_initializer(
                    stddev=0.09
                )
            )

            branch_1 = conv2d(
                branch_1,
                128,
                [3, 3],
                scope="Conv2d_0b_3x3"
            )

        # Ветвь 2: три последовательные свёртки.
        with tf.variable_scope("Branch_2"):
            branch_2 = conv2d(
                inputs,
                96,
                [1, 1],
                scope="Conv2d_0a_1x1",
                weights_initializer=tf.truncated_normal_initializer(
                    stddev=0.09
                )
            )

            branch_2 = conv2d(
                branch_2,
                128,
                [3, 3],
                scope="Conv2d_0b_3x3"
            )

            branch_2 = conv2d(
                branch_2,
                128,
                [3, 3],
                scope="Conv2d_0c_3x3"
            )

        # Ветвь 3: Average Pooling и свёртка 1x1.
        with tf.variable_scope("Branch_3"):
            branch_3 = avg_pool2d(
                inputs,
                [3, 3],
                stride=1,
                scope="AvgPool_0a_3x3"
            )

            branch_3 = conv2d(
                branch_3,
                128,
                [1, 1],
                scope="Conv2d_0b_1x1",
                weights_initializer=tf.truncated_normal_initializer(
                    stddev=0.1
                )
            )

        output = concatenate_branches([
            branch_0,
            branch_1,
            branch_2,
            branch_3
        ])

        return output

def mixed_4d(inputs, scope="Mixed_4d"):
    with tf.variable_scope(scope):

        # Ветвь 0: свёртка 1x1
        with tf.variable_scope("Branch_0"):
            branch_0 = conv2d(
                inputs,
                160,
                [1, 1],
                scope="Conv2d_0a_1x1"
            )

        # Ветвь 1: свёртки 1x1 и 3x3
        with tf.variable_scope("Branch_1"):
            branch_1 = conv2d(
                inputs,
                128,
                [1, 1],
                scope="Conv2d_0a_1x1",
                weights_initializer=tf.truncated_normal_initializer(stddev=0.09)
            )
            branch_1 = conv2d(
                branch_1,
                160,
                [3, 3],
                scope="Conv2d_0b_3x3"
            )

        # Ветвь 2: свёртки 1x1 и две 3x3
        with tf.variable_scope("Branch_2"):
            branch_2 = conv2d(
                inputs,
                128,
                [1, 1],
                scope="Conv2d_0a_1x1",
                weights_initializer=tf.truncated_normal_initializer(stddev=0.09)
            )
            branch_2 = conv2d(
                branch_2,
                160,
                [3, 3],
                scope="Conv2d_0b_3x3"
            )
            branch_2 = conv2d(
                branch_2,
                160,
                [3, 3],
                scope="Conv2d_0c_3x3"
            )

        # Ветвь 3: усредняющий пуллинг и свёртка 1x1
        with tf.variable_scope("Branch_3"):
            branch_3 = avg_pool2d(
                inputs,
                [3, 3],
                stride=1,
                scope="AvgPool_0a_3x3"
            )
            branch_3 = conv2d(
                branch_3,
                96,
                [1, 1],
                scope="Conv2d_0b_1x1",
                weights_initializer=tf.truncated_normal_initializer(stddev=0.1)
            )

        output = concatenate_branches([
            branch_0,
            branch_1,
            branch_2,
            branch_3
        ])

        return output

def mixed_4e(inputs, scope="Mixed_4e"):
    with tf.variable_scope(scope):

        # Ветвь 0
        with tf.variable_scope("Branch_0"):
            branch_0 = conv2d(
                inputs, 96, [1, 1],
                scope="Conv2d_0a_1x1"
            )

        # Ветвь 1
        with tf.variable_scope("Branch_1"):
            branch_1 = conv2d(
                inputs, 128, [1, 1],
                scope="Conv2d_0a_1x1",
                weights_initializer=tf.truncated_normal_initializer(stddev=0.09)
            )
            branch_1 = conv2d(
                branch_1, 192, [3, 3],
                scope="Conv2d_0b_3x3"
            )

        # Ветвь 2
        with tf.variable_scope("Branch_2"):
            branch_2 = conv2d(
                inputs, 160, [1, 1],
                scope="Conv2d_0a_1x1",
                weights_initializer=tf.truncated_normal_initializer(stddev=0.09)
            )
            branch_2 = conv2d(
                branch_2, 192, [3, 3],
                scope="Conv2d_0b_3x3"
            )
            branch_2 = conv2d(
                branch_2, 192, [3, 3],
                scope="Conv2d_0c_3x3"
            )

        # Ветвь 3
        with tf.variable_scope("Branch_3"):
            branch_3 = avg_pool2d(
                inputs, [3, 3],
                stride=1,
                scope="AvgPool_0a_3x3"
            )
            branch_3 = conv2d(
                branch_3, 96, [1, 1],
                scope="Conv2d_0b_1x1",
                weights_initializer=tf.truncated_normal_initializer(stddev=0.1)
            )

        output = concatenate_branches([
            branch_0,
            branch_1,
            branch_2,
            branch_3
        ])

        return output

def mixed_5a(inputs, scope="Mixed_5a"):
    with tf.variable_scope(scope):

        # Ветвь 0: 1x1 -> 3x3 со снижением разрешения
        with tf.variable_scope("Branch_0"):
            branch_0 = conv2d(
                inputs,
                128,
                [1, 1],
                scope="Conv2d_0a_1x1",
                weights_initializer=tf.truncated_normal_initializer(stddev=0.09)
            )
            branch_0 = conv2d(
                branch_0,
                192,
                [3, 3],
                stride=2,
                scope="Conv2d_1a_3x3"
            )

        # Ветвь 1: 1x1 -> 3x3 -> 3x3 со снижением разрешения
        with tf.variable_scope("Branch_1"):
            branch_1 = conv2d(
                inputs,
                192,
                [1, 1],
                scope="Conv2d_0a_1x1",
                weights_initializer=tf.truncated_normal_initializer(stddev=0.09)
            )
            branch_1 = conv2d(
                branch_1,
                256,
                [3, 3],
                scope="Conv2d_0b_3x3"
            )
            branch_1 = conv2d(
                branch_1,
                256,
                [3, 3],
                stride=2,
                scope="Conv2d_1a_3x3"
            )

        # Ветвь 2: максимальный пуллинг
        with tf.variable_scope("Branch_2"):
            branch_2 = max_pool2d(
                inputs,
                [3, 3],
                stride=2,
                scope="MaxPool_1a_3x3"
            )

        output = concatenate_branches([
            branch_0,
            branch_1,
            branch_2
        ])

        return output

def mixed_5b(inputs, scope="Mixed_5b"):
    with tf.variable_scope(scope):

        # Ветвь 0: свёртка 1x1
        with tf.variable_scope("Branch_0"):
            branch_0 = conv2d(
                inputs,
                352,
                [1, 1],
                scope="Conv2d_0a_1x1"
            )

        # Ветвь 1: свёртки 1x1 и 3x3
        with tf.variable_scope("Branch_1"):
            branch_1 = conv2d(
                inputs,
                192,
                [1, 1],
                scope="Conv2d_0a_1x1",
                weights_initializer=tf.truncated_normal_initializer(stddev=0.09)
            )
            branch_1 = conv2d(
                branch_1,
                320,
                [3, 3],
                scope="Conv2d_0b_3x3"
            )

        # Ветвь 2: свёртки 1x1 и две 3x3
        with tf.variable_scope("Branch_2"):
            branch_2 = conv2d(
                inputs,
                160,
                [1, 1],
                scope="Conv2d_0a_1x1",
                weights_initializer=tf.truncated_normal_initializer(stddev=0.09)
            )
            branch_2 = conv2d(
                branch_2,
                224,
                [3, 3],
                scope="Conv2d_0b_3x3"
            )
            branch_2 = conv2d(
                branch_2,
                224,
                [3, 3],
                scope="Conv2d_0c_3x3"
            )

        # Ветвь 3: усредняющий пуллинг и свёртка 1x1
        with tf.variable_scope("Branch_3"):
            branch_3 = avg_pool2d(
                inputs,
                [3, 3],
                stride=1,
                scope="AvgPool_0a_3x3"
            )
            branch_3 = conv2d(
                branch_3,
                128,
                [1, 1],
                scope="Conv2d_0b_1x1",
                weights_initializer=tf.truncated_normal_initializer(stddev=0.1)
            )

        output = concatenate_branches([
            branch_0,
            branch_1,
            branch_2,
            branch_3
        ])

        return output

def mixed_5c(inputs, scope="Mixed_5c"):
    with tf.variable_scope(scope):

        # Ветвь 0: свёртка 1x1
        with tf.variable_scope("Branch_0"):
            branch_0 = conv2d(
                inputs,
                352,
                [1, 1],
                scope="Conv2d_0a_1x1"
            )

        # Ветвь 1: свёртки 1x1 и 3x3
        with tf.variable_scope("Branch_1"):
            branch_1 = conv2d(
                inputs,
                192,
                [1, 1],
                scope="Conv2d_0a_1x1",
                weights_initializer=tf.truncated_normal_initializer(stddev=0.09)
            )
            branch_1 = conv2d(
                branch_1,
                320,
                [3, 3],
                scope="Conv2d_0b_3x3"
            )

        # Ветвь 2: свёртки 1x1 и две 3x3
        with tf.variable_scope("Branch_2"):
            branch_2 = conv2d(
                inputs,
                192,
                [1, 1],
                scope="Conv2d_0a_1x1",
                weights_initializer=tf.truncated_normal_initializer(stddev=0.09)
            )
            branch_2 = conv2d(
                branch_2,
                224,
                [3, 3],
                scope="Conv2d_0b_3x3"
            )
            branch_2 = conv2d(
                branch_2,
                224,
                [3, 3],
                scope="Conv2d_0c_3x3"
            )

        # Ветвь 3: максимальный пуллинг и свёртка 1x1
        with tf.variable_scope("Branch_3"):
            branch_3 = max_pool2d(
                inputs,
                [3, 3],
                stride=1,
                scope="MaxPool_0a_3x3"
            )
            branch_3 = conv2d(
                branch_3,
                128,
                [1, 1],
                scope="Conv2d_0b_1x1",
                weights_initializer=tf.truncated_normal_initializer(stddev=0.1)
            )

        output = concatenate_branches([
            branch_0,
            branch_1,
            branch_2,
            branch_3
        ])

        return output

def inception_v2_custom_base(
    inputs,
    scope="InceptionV2",
    reuse=None,
    batch_norm_decay=0.99
):
    with tf.variable_scope(
        scope,
        reuse=reuse,
        values=[inputs]
    ):
        with slim.arg_scope(
            inception_v2_custom_arg_scope(
                batch_norm_decay=batch_norm_decay
            )
        ):
            with slim.arg_scope(
                [slim.max_pool2d, slim.avg_pool2d],
                stride=1,
                padding="SAME"
            ):
                net = inception_v2_root(inputs)

                net = mixed_3b(net)
                net = mixed_3c(net)

                net = mixed_4a(net)
                net = mixed_4b(net)
                net = mixed_4c(net)
                net = mixed_4d(net)
                net = mixed_4e(net)

                net = mixed_5a(net)
                net = mixed_5b(net)
                net = mixed_5c(net)

    return net

def inception_v2_custom_classifier(
    inputs,
    num_classes=120,
    is_training=True,
    dropout_keep_prob=0.8,
    scope="InceptionV2",
    reuse=None,
    batch_norm_decay=0.99
):
    with slim.arg_scope(
        [slim.batch_norm, slim.dropout],
        is_training=is_training
    ):
        net = inception_v2_custom_base(
            inputs,
            scope=scope,
            reuse=reuse,
            batch_norm_decay=batch_norm_decay
        )

    with tf.variable_scope(
        scope + "/Logits",
        reuse=reuse
    ):
        net = slim.avg_pool2d(
            net,
            [7, 7],
            stride=1,
            padding="VALID",
            scope="AvgPool_1a_7x7"
        )

        net = slim.dropout(
            net,
            keep_prob=dropout_keep_prob,
            is_training=is_training,
            scope="Dropout_1b"
        )

        logits_4d = slim.conv2d(
            net,
            num_classes,
            [1, 1],
            activation_fn=None,
            normalizer_fn=None,
            scope="Conv2d_1c_1x1"
        )

        logits = tf.squeeze(
            logits_4d,
            [1, 2],
            name="SpatialSqueeze"
        )

        predictions = tf.nn.softmax(
            logits,
            axis=-1,
            name="Predictions"
        )

    return logits, predictions