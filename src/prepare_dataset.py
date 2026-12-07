
import csv
import random
from pathlib import Path
from collections import Counter

from PIL import Image


# Пути проекта
PROJECT_DIR = Path(__file__).resolve().parents[1]
IMAGES_DIR = PROJECT_DIR / "data" / "raw" / "images"

OUTPUT_DIR = PROJECT_DIR / "data"
SPLIT_FILE = OUTPUT_DIR / "splits.csv"
CLASSES_FILE = OUTPUT_DIR / "classes.csv"
SUMMARY_FILE = OUTPUT_DIR / "class_split_counts.csv"

# Параметры разделения
NUM_CLASSES = 120
RANDOM_SEED = 42

SPLIT_RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def get_images(folder):
    """Получает изображения непосредственно из папки."""

    return sorted([
        path for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ])


def is_valid_image(path):
    """Проверяет, можно ли открыть изображение."""

    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False


def find_class_folders():
    """Находит папки пород собак."""

    folders = [IMAGES_DIR]

    folders.extend(
        path for path in IMAGES_DIR.rglob("*")
        if path.is_dir()
    )

    class_folders = []

    for folder in folders:
        images = get_images(folder)

        if images:
            class_folders.append((folder, images))

    return sorted(
        class_folders,
        key=lambda item: item[0].name.lower()
    )


def calculate_split_counts(total):
    """Рассчитывает количество изображений в каждой выборке."""

    counts = {
        name: int(total * ratio)
        for name, ratio in SPLIT_RATIOS.items()
    }

    remaining = total - sum(counts.values())

    # Распределяем остаток по наибольшим дробным долям
    fractions = {
        name: total * ratio - counts[name]
        for name, ratio in SPLIT_RATIOS.items()
    }

    order = sorted(
        fractions,
        key=lambda name: fractions[name],
        reverse=True
    )

    for name in order[:remaining]:
        counts[name] += 1

    return counts


def main():
    random.seed(RANDOM_SEED)

    if not IMAGES_DIR.exists():
        raise FileNotFoundError(
            f"Не найдена папка с изображениями: {IMAGES_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Поиск папок с породами собак...")

    class_folders = find_class_folders()

    print(f"Найдено папок с изображениями: {len(class_folders)}")

    if len(class_folders) != NUM_CLASSES:
        print(
            f"ОШИБКА: ожидалось {NUM_CLASSES} классов, "
            f"найдено {len(class_folders)}."
        )

        for folder, _ in class_folders:
            print(folder)

        raise SystemExit(1)

    all_rows = []
    class_names = []

    corrupted_count = 0

    for label, (folder, images) in enumerate(class_folders):

        class_name = folder.name
        class_names.append(class_name)

        print(
            f"[{label + 1}/{NUM_CLASSES}] "
            f"Проверка: {class_name}"
        )

        valid_images = []

        for image_path in images:
            if is_valid_image(image_path):
                valid_images.append(image_path)
            else:
                corrupted_count += 1

        if len(valid_images) < 3:
            raise RuntimeError(
                f"Недостаточно изображений класса: {class_name}"
            )

        random.shuffle(valid_images)

        counts = calculate_split_counts(len(valid_images))

        train_count = counts["train"]
        val_count = counts["val"]

        train_images = valid_images[:train_count]

        val_images = valid_images[
            train_count:train_count + val_count
        ]

        test_images = valid_images[
            train_count + val_count:
        ]

        groups = {
            "train": train_images,
            "val": val_images,
            "test": test_images,
        }

        for split_name, group in groups.items():

            for image_path in group:

                relative_path = image_path.relative_to(
                    PROJECT_DIR
                ).as_posix()

                all_rows.append({
                    "filepath": relative_path,
                    "class_name": class_name,
                    "label": label,
                    "split": split_name,
                })

    # Сохраняем общий список изображений и их разбиение
    with open(
        SPLIT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "filepath",
                "class_name",
                "label",
                "split",
            ]
        )

        writer.writeheader()
        writer.writerows(all_rows)

    # Сохраняем соответствие названий классов и номеров
    with open(
        CLASSES_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)
        writer.writerow(["label", "class_name"])

        for label, name in enumerate(class_names):
            writer.writerow([label, name])

    # Считаем количество изображений каждого класса
    class_counts = {}

    for row in all_rows:
        name = row["class_name"]

        if name not in class_counts:
            class_counts[name] = Counter()

        class_counts[name][row["split"]] += 1

    with open(
        SUMMARY_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "class_name",
            "train",
            "val",
            "test",
            "total"
        ])

        for name in class_names:
            counts = class_counts[name]

            writer.writerow([
                name,
                counts["train"],
                counts["val"],
                counts["test"],
                sum(counts.values())
            ])

    # Итоговая статистика
    totals = Counter(row["split"] for row in all_rows)

    print("\n========== РЕЗУЛЬТАТ ==========")

    print(f"Количество классов: {len(class_names)}")

    print(f"Всего изображений: {len(all_rows)}")

    print(f"Повреждённых изображений: {corrupted_count}")

    for split_name in ("train", "val", "test"):

        count = totals[split_name]

        percentage = count / len(all_rows) * 100

        print(
            f"{split_name}: {count} "
            f"({percentage:.2f}%)"
        )

    print("\nСозданы файлы:")
    print(SPLIT_FILE)
    print(CLASSES_FILE)
    print(SUMMARY_FILE)

    print("\nРазделение датасета завершено!")


if __name__ == "__main__":
    main()
