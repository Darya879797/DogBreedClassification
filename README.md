# DogBreedClassification

Лабораторная работа по дисциплине
«Искусственный интеллект в автоматизированных системах».

## Задача

Классификация изображений собак на 120 пород
с использованием Stanford Dogs Dataset.

## Архитектура

InceptionV2 — собственная реализация архитектуры
на TensorFlow и TF-Slim.

Архитектура реализована вручную с использованием
отдельных свёрточных операций и Inception-модулей.
Готовая импортируемая модель InceptionV2
не используется.

## Эксперименты

1. pretrained_adam — предобученная InceptionV2 + Adam.
2. pretrained_adasmooth — предобученная InceptionV2 + AdaSmooth.
3. scratch_adam — InceptionV2 с нуля + Adam.

## Данные

Stanford Dogs Dataset:
- 20 580 изображений;
- 120 пород;
- Train: 14 404;
- Validation: 3 112;
- Test: 3 064.

Разделение сохранено в data/splits.csv.

Сами изображения датасета в репозиторий
не включены.

## Основные компоненты

- src/models/inception_v2_custom.py — архитектура сети.
- src/optimizers.py — реализация AdaSmooth.
- src/data_pipeline.py — подготовка данных.
- src/train_custom.py — обучение моделей.
- src/plot_results.py — построение графиков.

## Среда разработки

- Python 3.11.9
- TensorFlow 2.15.0
- TF-Slim 1.1.0
- tf-keras 2.15.0

## Результаты

Истории обучения и сравнительные графики
находятся в папке results/.

Контрольные точки моделей и предобученные веса
в репозиторий не включены.
