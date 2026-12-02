import numpy as np
import json
from pathlib import Path
import os
from dotenv import load_dotenv
from openai import OpenAI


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

# ----------task2----------

print('Task 2')

load_dotenv(BASE_DIR / '.env')

api_key = os.getenv('LLM_API_KEY')
base_url = os.getenv('LLM_BASE_URL')
model_name = os.getenv('EMBEDDING_MODEL')

if not api_key or not base_url or not model_name:
    raise RuntimeError('Не заполнены настройки в файле .env')


client = OpenAI(
    api_key=api_key,
    base_url=base_url
)

def embed(texts):
    response = client.embeddings.create(
        model=model_name,
        input=texts,
        encoding_format='float'
    )

    items = sorted(response.data, key=lambda item: item.index)

    return [item.embedding for item in items]

phrases = [
    'Компьютер подключён к сети',
    'У компьютера есть подключение к сети',
    'Компьютер отключён от сети'
]

phrase_vectors = embed(phrases)
for i, (phrase, vector) in enumerate(zip(phrases, phrase_vectors), start=1):
    print(f'\nФраза {i}: {phrase}')
    print(f'Размерность: {len(vector)}')
    print(f'Первые три координаты: {vector[:3]}')
    print(f'Модуль вектора {i}: {np.linalg.norm(vector):.3f}')

records = [
    {'text': text, 'embedding': vector}
    for text, vector in zip(phrases, phrase_vectors)
]

with open(BASE_DIR / 'task2_vectors.json', 'w', encoding='utf-8') as file:
    json.dump(records, file, ensure_ascii=False, indent=2)

# ----------task3----------

print('Task 3')

print(f'Исходная фраза: {phrases[0]}')

phrase_scores = []

for i, (phrase, vector) in enumerate(
    zip(phrases[1:], phrase_vectors[1:]), start=2):
    similarity = cos_similar(phrase_vectors[0], vector)
    distance = 1 - similarity

    phrase_scores.append(similarity)
    print(f'\nФраза {i}: {phrase}')
    print(f'Косинусное сходство: {similarity:.3f}')
    print(f'Косинусное расстояние: {distance:.3f}')

best_phrases = [
    phrase for phrase, score in zip(phrases[1:], phrase_scores)
    if score == max(phrase_scores)
]
for phrase in best_phrases:
    print(f'\nБлижайшая фраза: {phrase}')

#----------task4----------

print('\nTask 4')

query = 'Как подключиться к учебной сети Wi-Fi?'

texts = [
    (
        'На компьютере выберите беспроводную сеть School '
        'и введите пароль, который сообщил преподаватель. '
        'После подключения откройте учебный сайт, чтобы проверить доступ. '
        'Название сети и пароль чувствительны к написанию. '
        'Если соединение не устанавливается, попросите преподавателя '
        'проверить настройки.'
    ),
    (
        'Нейронная сеть состоит из связанных вычислительных элементов '
        'и используется в машинном обучении. '
        'Хотя в названии есть слово «сеть», подключение к Wi-Fi '
        'она не настраивает. '
        'Её параметры изменяются во время обучения на примерах. '
        'Такая модель может обрабатывать текст, изображения '
        'или другие данные в зависимости от задачи.'
    ),
    (
        'Пассажиры поезда проверяют номер места в билете. '
        'Проводник помогает найти нужный вагон на платформе. '
        'Информацию о пути отправления показывают на табло вокзала. '
        'Перед посадкой стоит ещё раз проверить время и платформу.'
    )
]

search_texts = [query] + texts
search_vectors = embed(search_texts)

query_vector, *candidate_vectors = search_vectors

results = [
    (cos_similar(query_vector, vector), text)
    for text, vector in zip(texts, candidate_vectors)
]

results.sort(key=lambda pair: pair[0], reverse=True)

for i, (score, text) in enumerate(results, start=1):
    print(f'{i}. Сходство: {score:.3f} — {text}\n')

print(f'Первый результат: {results[0][1]}')

records = [
    {'text': text, 'embedding': vector}
    for text, vector in zip(search_texts, search_vectors)
]

with open(BASE_DIR / 'task4_vectors.json', 'w', encoding='utf-8') as file:
    json.dump(records, file, ensure_ascii=False, indent=2)