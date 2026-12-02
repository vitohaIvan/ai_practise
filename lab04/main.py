import numpy as np
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

# Вариант 21. Компьютерный класс
# ----------task1----------

print('Task 1')


def cos_similar(a,b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError('Нужны одномерные векторы одинаковой длины')
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        raise ValueError('Сходство с нулевым вектором не определено')
    return float(np.dot(a,b) / (norm_a*norm_b))

vectors = [
    [1, 1, 2],
    [2, 2, 4],
    [1, 0, 1]
]

for i, vector in enumerate(vectors, start=1):
    print(
        f'Вектор {i}: {vector}, '
        f'размерность: {len(vector)}, '
        f'модуль: {np.linalg.norm(vector):.3f}'
    )

a, b, c = np.array(vectors, dtype=float)

cosine_scores = []
euclidean_distances = []

for i, vector in enumerate([b,c], start=2):
    similarity = cos_similar(a, vector)
    cosine_distance = 1 - similarity
    euclidean_distance = np.linalg.norm(a - vector)

    cosine_scores.append(similarity)
    euclidean_distances.append(euclidean_distance)

    print(f'\nВекторы 1 и {i}:')
    print(f'Косинусное сходство: {similarity:.3f}')
    print(f'Косинусное расстояние: {cosine_distance:.3f}')
    print(f'Евклидово расстояние: {euclidean_distance:.3f}')

best_cosine = [
    i for i, score in enumerate(cosine_scores, start=2)
    if score == max(cosine_scores)
]


best_euclidean = [
    i for i, distance in enumerate(euclidean_distances, start=2)
    if distance == min(euclidean_distances)
]

print('\nБлиже по косинусной мере:', *best_cosine)
print('Ближе по евклидову расстоянию:', *best_euclidean)

with open(BASE_DIR / 'task1_vectors.json', 'w', encoding='utf-8') as file:
    json.dump(vectors, file, ensure_ascii=False, indent=2)
