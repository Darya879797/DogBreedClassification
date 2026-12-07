import numpy as np
import tensorflow.compat.v1 as tf

from tensorflow.python.framework import ops
from tensorflow.python.framework import tensor as tensor_lib

if not hasattr(ops, "Tensor"):
    ops.Tensor = tensor_lib.Tensor

tf.disable_eager_execution()

from data_pipeline import create_dataset
from models.inception_v2_custom import (
    inception_v2_custom_classifier
)


CHECKPOINT = "checkpoints/scratch_adam/best_model"


def main():
    tf.reset_default_graph()

    dataset = create_dataset(
        "val",
        batch_size=4,
        num_parallel_calls=2
    )

    iterator = tf.data.make_initializable_iterator(dataset)
    images, labels = iterator.get_next()

    # Режим с Batch Normalization по текущему batch.
    # Dropout отключён через keep_prob=1.0.
    train_logits, _ = inception_v2_custom_classifier(
        images,
        num_classes=120,
        is_training=True,
        dropout_keep_prob=1.0,
        scope="InceptionV2",
        reuse=None
    )

    # Режим с накопленной статистикой Batch Normalization.
    eval_logits, _ = inception_v2_custom_classifier(
        images,
        num_classes=120,
        is_training=False,
        dropout_keep_prob=1.0,
        scope="InceptionV2",
        reuse=True
    )

    train_loss = tf.reduce_mean(
        tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=labels,
            logits=train_logits
        )
    )

    eval_loss = tf.reduce_mean(
        tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=labels,
            logits=eval_logits
        )
    )

    train_accuracy = tf.reduce_mean(
        tf.cast(
            tf.equal(
                tf.argmax(train_logits, axis=1, output_type=tf.int32),
                labels
            ),
            tf.float32
        )
    )

    eval_accuracy = tf.reduce_mean(
        tf.cast(
            tf.equal(
                tf.argmax(eval_logits, axis=1, output_type=tf.int32),
                labels
            ),
            tf.float32
        )
    )

    metrics = [
        train_loss,
        train_accuracy,
        tf.reduce_max(tf.abs(train_logits)),
        tf.reduce_mean(tf.abs(train_logits)),
        eval_loss,
        eval_accuracy,
        tf.reduce_max(tf.abs(eval_logits)),
        tf.reduce_mean(tf.abs(eval_logits))
    ]

    variables = tf.global_variables()

    saver = tf.train.Saver(
        var_list={v.op.name: v for v in variables}
    )

    with tf.Session() as session:
        session.run(tf.global_variables_initializer())
        saver.restore(session, CHECKPOINT)
        session.run(iterator.initializer)

        print("Проверка одной партии изображений в двух режимах.\n")

        for step in range(10):
            try:
                values = session.run(metrics)
            except tf.errors.OutOfRangeError:
                break

            print(f"Batch {step + 1}")
            print(
                f"  BN по batch: loss={values[0]:.4f}; "
                f"accuracy={values[1]:.4f}"
            )
            print(
                f"  BN по batch: max_logit={values[2]:.2f}; "
                f"mean_logit={values[3]:.2f}"
            )
            print(
                f"  BN по moving stats: loss={values[4]:.4f}; "
                f"accuracy={values[5]:.4f}"
            )
            print(
                f"  BN по moving stats: max_logit={values[6]:.2f}; "
                f"mean_logit={values[7]:.2f}"
            )
            print()


if __name__ == "__main__":
    main()