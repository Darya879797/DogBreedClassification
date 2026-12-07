
from pathlib import Path
import tensorflow as tf


PROJECT_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_DIR
    / "data"
    / "pretrained"
    / "inception_v2.ckpt"
)


def main():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint не найден: {CHECKPOINT_PATH}"
        )

    print("Проверяем официальный checkpoint InceptionV2...")
    print()

    # Получаем список переменных и их размерностей
    variables = tf.train.list_variables(
        str(CHECKPOINT_PATH)
    )

    print("Количество переменных:", len(variables))

    print("\nПервые 25 переменных:")

    for name, shape in variables[:25]:
        print(f"{name}: {shape}")

    # Проверяем выходной классификационный слой
    print("\nПеременные классификационного слоя:")

    logits_variables = [
        (name, shape)
        for name, shape in variables
        if "Logits" in name
    ]

    for name, shape in logits_variables:
        print(f"{name}: {shape}")

    # Проверяем наличие основных блоков InceptionV2
    print("\nПроверка основных блоков:")

    blocks = [
        "Conv2d_1a_7x7",
        "Conv2d_2b_1x1",
        "Mixed_3b",
        "Mixed_3c",
        "Mixed_4a",
        "Mixed_4e",
        "Mixed_5b",
        "Mixed_5c",
    ]

    for block in blocks:
        found = any(block in name for name, _ in variables)

        print(
            f"{block}: "
            f"{'найден' if found else 'НЕ НАЙДЕН'}"
        )

    print("\nПроверка checkpoint завершена!")


if __name__ == "__main__":
    main()
