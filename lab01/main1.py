
from tokenizers import Tokenizer as tk

tokenizer = tk.from_pretrained('bert-base-multilingual-cased')
tokenizer2 = tk.from_pretrained('FacebookAI/xlm-roberta-base')


# Task 1

print('\nTask 1')

examples = ['модель', 'Модель', 'МОДЕЛЬ', ' модель', 'модель?']

for text in examples:
    encoding = tokenizer.encode(text, add_special_tokens=False)

    print(repr(text), len(encoding.ids), encoding.tokens)


# Task 2

print('\nTask 2')

tokenizers = [
    ('bert-base-multilingual-cased', tokenizer),
    ('FacebookAI/xlm-roberta-base', tokenizer2)
]

texts = [
    ('RU', 'Сохрани результаты в отдельный файл.'),
    ('EN', 'Save the results to a separate file.')
]

for name, current_tokenizer in tokenizers:
    print('\nTokenizer:', name)

    for lang, text in texts:
        encoding = current_tokenizer.encode(
            text,
            add_special_tokens=False
        )

        chars = len(text)
        tokens = len(encoding.ids)
        ratio = chars / tokens

        print('\nLanguage:', lang)
        print('Text:', repr(text))
        print('Characters:', chars)
        print('Tokens count:', tokens)
        print('Characters per token:', round(ratio, 2))
        print('Tokens:', encoding.tokens)


# Task 3

print('\nTask 3')

text = 'Отчёт готов к проверке.'

plain = tokenizer.encode(text, add_special_tokens=False)
model_input = tokenizer.encode(text, add_special_tokens=True)

print('\nWithout special tokens:')
print('IDs:', plain.ids)
print('Tokens:', plain.tokens)
print('Special tokens mask:', plain.special_tokens_mask)
print('Decoded:', tokenizer.decode(plain.ids))

print('\nWith special tokens:')
print('IDs:', model_input.ids)
print('Tokens:', model_input.tokens)
print('Special tokens mask:', model_input.special_tokens_mask)
print('Decoded:', tokenizer.decode(model_input.ids))

print('\nSpecial token IDs:')

special_tokens = ['[CLS]', '[SEP]', '[PAD]', '[UNK]', '[MASK]']

for token in special_tokens:
    print(token, '->', tokenizer.token_to_id(token))


# Task 4

print('\nTask 4')

pair = tokenizer.encode(
    'Студент отправил новую версию.',
    'Преподаватель оставил комментарий.',
    add_special_tokens=True
)

print('IDs:', pair.ids)
print('Tokens:', pair.tokens)
print('Type IDs:', pair.type_ids)
print('Attention mask:', pair.attention_mask)
print('Special tokens mask:', pair.special_tokens_mask)
print('Total length:', len(pair.ids))


# Task 5

print('\nTask 5')

texts = [
    'Готово.',
    'Работа отправлена.',
    'Исправленная работа отправлена преподавателю.'
]

tokenizer.no_padding()

batch_before = tokenizer.encode_batch(
    texts,
    add_special_tokens=True
)

print('\nBefore padding:')

for i, encoding in enumerate(batch_before):
    print('\nText:', repr(texts[i]))
    print('Tokens:', encoding.tokens)
    print('IDs:', encoding.ids)
    print('Attention mask:', encoding.attention_mask)
    print('Special tokens mask:', encoding.special_tokens_mask)
    print('Length:', len(encoding.ids))

pad_id = tokenizer.token_to_id('[PAD]')

if pad_id is None:
    raise ValueError('PAD token not found')

tokenizer.enable_padding(
    pad_id=pad_id,
    pad_token='[PAD]'
)

batch_after = tokenizer.encode_batch(
    texts,
    add_special_tokens=True
)

print('\nAfter padding:')
print('PAD ID:', pad_id)

for i, encoding in enumerate(batch_after):
    print('\nText:', repr(texts[i]))
    print('Tokens:', encoding.tokens)
    print('IDs:', encoding.ids)
    print('Attention mask:', encoding.attention_mask)
    print('Special tokens mask:', encoding.special_tokens_mask)
    print('Length before:', len(batch_before[i].ids))
    print('Length after:', len(encoding.ids))

tokenizer.no_padding()
