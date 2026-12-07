from pathlib import Path
import numpy as np
import tensorflow.compat.v1 as tf

from tensorflow.python.framework import ops
from tensorflow.python.framework import tensor as tensor_lib

if not hasattr(ops, "Tensor"):
    ops.Tensor = tensor_lib.Tensor

tf.disable_eager_execution()

from data_pipeline import create_dataset
from models.inception_v2_custom import inception_v2_custom_classifier


PROJECT_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT = PROJECT_DIR / "checkpoints" / "scratch_adam" / "best_model"


def main():
    tf.reset_default_graph()

    if not Path(str(CHECKPOINT) + ".index").is_file():
        raise FileNotFoundError(f"Checkpoint не найден: {CHECKPOINT}")

    dataset = create_dataset(
        "val",
        batch_size=4,
        num_parallel_calls=2
    )

    iterator = tf.data.make_initializable_iterator(dataset)
    images, labels = iterator.get_next()

    logits, predictions = inception_v2_custom_classifier(
        images,
        num_classes=120,
        is_training=False,
        dropout_keep_prob=1.0
    )

    loss = tf.reduce_mean(
        tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=labels,
            logits=logits
        )
    )

    accuracy = tf.reduce_mean(
        tf.cast(
            tf.equal(
                tf.argmax(logits, axis=1, output_type=tf.int32),
                labels
            ),
            tf.float32
        )
    )

    max_logit = tf.reduce_max(tf.abs(logits))
    mean_logit = tf.reduce_mean(tf.abs(logits))

    variables = tf.global_variables()
    checkpoint_variables = dict(
        tf.train.list_variables(str(CHECKPOINT))
    )

    restore_map = {}

    for variable in variables:
        name = variable.op.name
        shape = tuple(variable.shape.as_list())

        if name in checkpoint_variables:
            if shape == tuple(checkpoint_variables[name]):
                restore_map[name] = variable

    print("Переменных для восстановления:", len(restore_map))

    saver = tf.train.Saver(var_list=restore_map)

    moving_means = [
        v for v in variables
        if "moving_mean" in v.op.name
    ]

    moving_variances = [
        v for v in variables
        if "moving_variance" in v.op.name
    ]

    with tf.Session() as session:
        session.run(tf.global_variables_initializer())
        saver.restore(session, str(CHECKPOINT))
        session.run(iterator.initializer)

        # Проверяем статистики Batch Normalization
        mean_values = session.run(moving_means)
        variance_values = session.run(moving_variances)

        all_means = np.concatenate([
            value.reshape(-1) for value in mean_values
        ])

        all_variances = np.concatenate([
            value.reshape(-1) for value in variance_values
        ])

        print("\n=== Batch Normalization ===")
        print("Moving mean variables:", len(moving_means))
        print("Moving variance variables:", len(moving_variances))
        print("Moving mean: min =", np.min(all_means))
        print("Moving mean: max =", np.max(all_means))
        print("Moving variance: min =", np.min(all_variances))
        print("Moving variance: median =", np.median(all_variances))
        print("Moving variance: max =", np.max(all_variances))
        print("Все статистики конечны:",
              np.isfinite(all_means).all()
              and np.isfinite(all_variances).all())

        # Проверяем первые 10 batch валидационной выборки
        print("\n=== Проверка Validation ===")

        for step in range(10):
            try:
                values = session.run([
                    loss,
                    accuracy,
                    max_logit,
                    mean_logit
                ])
            except tf.errors.OutOfRangeError:
                break

            print(
                f"Batch {step + 1}: "
                f"loss={values[0]:.4f}; "
                f"accuracy={values[1]:.4f}; "
                f"max_abs_logit={values[2]:.4f}; "
                f"mean_abs_logit={values[3]:.4f}"
            )


if __name__ == "__main__":
    main()