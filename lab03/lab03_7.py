import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import time
import json
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

#------task_1--------
print('Task 1')

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / 'output'

OUTPUT_DIR.mkdir(exist_ok=True)

load_dotenv(BASE_DIR / '.env')

api_key = os.getenv('LLM_API_KEY')
base_url = os.getenv('LLM_BASE_URL')
model_name = os.getenv('LLM_MODEL')

if not api_key or not base_url or not model_name:
    raise RuntimeError('Не заполнены настройки в файле .env')

client = OpenAI(
    api_key=api_key,
    base_url=base_url
)

print('Клиент успешно создан')

# Ответы на вопросы:
# 1. .env нужен для хранения настроек и секретных данных

# 2. LLM_BASE_URL — адрес сервера API,
# LLM_MODEL — название используемой языковой модели.

# 3. API-ключ нельзя прикладывать к сдаче, поскольку
# другие люди смогут использовать его и расходовать квоту.

#------task_2--------
print('\nTask 2')

response = client.responses.create(
    model=model_name,
    instructions="Отвечай по-русски ровно одним коротким предложением.",
    input="Что такое цикл while в Python?",
)

answer = response.output_text
print(answer)

with open(OUTPUT_DIR / 'first_answer.txt', 'w', encoding='utf-8') as file:
    file.write(answer)

# 1. instructions задаёт правила поведения модели и требования к формату ответа.

# 2. input передаёт вопрос пользователя.

# 3. Запрос отправляет метод client.responses.create().

# 4. Готовый текст находится в response.output_text.

#------task_3--------
print('\nTask 3')

questions = [
    'Что такое условие цикла?',
    'Когда цикл while прекращается?',
    'Что такое бесконечный цикл?'
]

times = []

for i in questions:
    started_at = time.perf_counter()
    response = client.responses.create(
        model = model_name,
        instructions = "Отвечай кратко по-русски.",
        input = i,
        )
    elapsed_seconds = time.perf_counter() - started_at

    times.append(elapsed_seconds)

    print('Вопрос:', i)
    print('Ответ:', response.output_text)
    print('Время:', elapsed_seconds)

average_seconds = sum(times) / len(times)
print('Среднее время:', average_seconds)

report = {
    'questions': questions,
    'times': times,
    'average_seconds': average_seconds
}

with open(OUTPUT_DIR / 'timing_report.json', 'w', encoding='utf-8') as file:
    json.dump(report, file, ensure_ascii=False, indent=2)

print('\nИнформация о последнем ответе:')

print('ID:', response.id)
print('Статус:', response.status)
print('Текст:', response.output_text)

if response.usage is None:
    print("Сервер не вернул сведения о токенах")
else:
    print("Входные токены:", response.usage.input_tokens)
    print("Выходные токены:", response.usage.output_tokens)
    print("Всего токенов:", response.usage.total_tokens)

# 1. perf_counter измеряет время выполнения запроса
# client.responses.create().

# 2. Полученные времена: заполнить после запуска.
# Среднее вычисляется как сумма времён, делённая
# на количество запросов.

# 3. Токены находятся в response.usage:
# input_tokens, output_tokens, total_tokens.

# 4. Статус completed означает, что обработка
# запроса успешно завершилась (проверить после запуска).

# 5. Трёх измерений недостаточно для надёжных выводов.
# На время влияют нагрузка сервера, сеть,
# количество токенов и другие факторы.

#------task_4--------
# Task 4

print('\nTask 4')


class Entity(BaseModel):
    model_config = ConfigDict(extra='forbid')

    course: Literal['python', 'web', 'data'] | None
    format: Literal['online', 'onsite'] | None
    group_number: int | None = Field(ge=1, le=5)
    certificate: Literal['да', 'нет'] | None

    is_ready: bool
    clarification_question: str | None


messages = [
    'Запиши на курс data онлайн в группу 2 с сертификатом',
    'Нужен курс python очно в группе 4 без сертификата',
    'Хочу записаться на курс web'
]

entities = []

for message in messages:
    structured_response = client.responses.parse(
        model=model_name,
        instructions=(
            'Извлеки данные сущности из сообщения. '
            'Не добавляй поля вне схемы. '
            'Не угадывай недостающие сведения. '
            'Неизвестные поля заполняй значением null. '
            'Если все сведения известны, установи is_ready=true '
            'и clarification_question=null. '
            'Иначе установи is_ready=false и задай один '
            'уточняющий вопрос на русском языке.'
        ),
        input=message,
        text_format=Entity
    )

    result = structured_response.output_parsed

    if result is None:
        raise RuntimeError('Структурированный ответ не получен')

    print('Сообщение:', message)
    print('Результат:', result)
    print()

    entities.append(result.model_dump())


with open(OUTPUT_DIR / 'entities_data.json', 'w', encoding='utf-8') as file:
    json.dump(entities, file, ensure_ascii=False, indent=2)


# 1. Модель содержит курс, формат, номер группы и сертификат.
# Literal ограничивает допустимые значения, Field — номер группы.

# 2. Готовые данные имеют is_ready=True и вопрос None.
# Неполные данные имеют is_ready=False, неизвестные поля None
# и один уточняющий вопрос.

# 3. extra='forbid' запрещает поля, отсутствующие в схеме.

# 4. text_format=Entity задаёт структуру ответа на основе
# Pydantic-модели Entity.

# 5. output_parsed возвращает проверенный объект модели,
# а output_text — текстовое представление ответа.