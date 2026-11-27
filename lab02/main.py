import json

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationError


# Task 1

class BookItem(BaseModel):
    model_config = ConfigDict(extra='forbid')

    book_id: Literal['dune', 'hobbit', 'martian', 'solaris']
    edition: Literal['standard', 'illustrated', 'gift']
    cover: Literal['soft', 'hard']
    quantity: int = Field(ge=1, le=10)


# Task 2

print('\nTask 2')

records = [
    {
        'book_id': 'dune',
        'edition': 'standard',
        'cover': 'hard',
        'quantity': 2
    },
    {
        'book_id': 'hobbit',
        'edition': 'gift',
        'cover': 'hard',
        'quantity': 1
    },
    {
        'book_id': 'foundation',
        'edition': 'standard',
        'cover': 'hard',
        'quantity': 1
    },
    {
        'book_id': 'martian',
        'edition': 'collector',
        'cover': 'leather',
        'quantity': 1
    }
]

for i, record in enumerate(records, start=1):
    try:
        BookItem.model_validate(record)
        print(f'Запись {i}: VALID')

    except ValidationError as error:
        print(f'Запись {i}: INVALID')

        for problem in error.errors():
            print('Поле:', problem['loc'])
            print('Ошибка:', problem['msg'])


# Task 3

print('\nTask 3')

class OrderExtraction(BaseModel):
    model_config = ConfigDict(extra='forbid')

    items: list[BookItem]
    needs_clarification: bool
    clarification_question: str | None


book = BookItem.model_validate(records[0])

order = OrderExtraction(
    items=[book],
    needs_clarification=False,
    clarification_question=None
)

print(type(order).__name__)
print(type(order.items[0]).__name__)
print(order.items[0].book_id)
print(order.items[0].quantity)
print(order.model_dump())


# Task 4

print('\nTask 4')

order_1 = OrderExtraction(
    items=[
        BookItem(
            book_id='dune',
            edition='gift',
            cover='hard',
            quantity=1
        ),
        BookItem(
            book_id='hobbit',
            edition='standard',
            cover='soft',
            quantity=2
        )
    ],
    needs_clarification=False,
    clarification_question=None
)

order_2 = OrderExtraction(
    items=[],
    needs_clarification=True,
    clarification_question=(
        'Какую именно книгу вы хотите, в каком издании, '
        'с какой обложкой и сколько экземпляров?'
    )
)

print('\nOrder 1:')
print(order_1)

for item in order_1.items:
    print(item.book_id, item.edition, item.cover, item.quantity)

print('\nOrder 2:')
print(order_2)