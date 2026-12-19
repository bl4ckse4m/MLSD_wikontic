# Эталон Wikontic Lite, первый цикл

В `dev.jsonl` и `test.jsonl` по 24 документа: 20 синтетических диагностических
текстов и 4 фрагмента опубликованных технических аннотаций. В обоих разбиениях
есть вопросы без утверждений. Синтетические тексты создал LLM-ассистент.
Он подготовил оценочную разметку SPO и evidence по исходным текстам до
получения предсказаний и без использования учительских целей обучения.

После инференса LLM-ассистент сопоставил предсказанные факты с эталоном
в пакете без имён моделей и оценил, подтверждаются ли факты текстом и
указанными цитатами. Человек независимо не проверял ни эталон, ни эти
семантические решения. Поэтому семантические метрики отражают согласие
с этим эталоном и решениями LLM, а точное совпадение цитаты с текстом
проверяется отдельно в коде. [Сырые ответы, заполненная разметка и команда
пересчёта итогового test](../../../reports/hw3/README.md#пересчёт-опубликованных-результатов)
позволяют проверить расчёт метрик; они не заменяют человеческую валидацию.

Dev и test разделены по документам; синтетические сценарии похожи по
структуре. Четыре фрагмента аннотаций на split служат диагностикой переноса:
их мало для вывода о работе с реальными статьями. Нельзя исключить, что
статьи встречались в предобучении.

Строка содержит `document_id`, `text`, `triples`: список четвёрок
`[subject, predicate, object, evidence_text]`. Оценщик вычисляет Unicode-координаты
по единственному точному вхождению `evidence_text`. Для статей `group_id` —
идентификатор ACL Anthology; `slice: "abstract_excerpt"` выделяет этот срез
в отчёте. После фиксации разметки test используется только для оценки.

`empty_only/dev.jsonl` — дополнительная диагностика пустых ответов: 12 новых
вопросов, инструкций, заголовков и списков без утверждений. Срез подготовлен
после первых ошибок на dev, отдельно от основного benchmark. Он не включается
в micro-F1 основного dev и не используется как обучающий материал.

`technical_extra/dev.jsonl` — отдельный дополнительный срез из шести новых
фрагментов технических аннотаций. Он сохраняет сопоставимость с исходным dev
и добавляет реальные тексты для проверки переноса. Срез составлен по исходным
текстам до их инференса; разметку подготовил LLM-ассистент без человеческой
валидации.

### Правила проверки

- Извлекать проверяемые утверждения из входного текста. Сохранять направление,
  условия, время, количественные ограничения, отрицание и степень уверенности.
  Вопрос без явных утверждений допускает пустой набор.
- Evidence — минимальный достаточный непрерывный фрагмент; для местоимения
  допускаются соседние предложения, если вместе они подтверждают весь факт.
- При проверке `matches` перечисляет 0-based индексы эквивалентных gold-фактов,
  без назначения уникального соответствия вручную. Нельзя засчитывать более
  общую формулировку, если она теряет существенное ограничение. Для подтверждённого
  факта, отсутствующего в эталоне, указывается `matches: []`, `supported: true`
  и пояснение в отдельном поле `note`. Его можно рассмотреть как пропуск эталона
  и исправить единообразно для всех систем с фиксацией новой версии. `supported`
  относится ко всему документу, `evidence_supported` — к предъявленному фрагменту.
- Отдельно записывать спорные случаи. Если неопределённость не снята, отчёт
  помечается предварительным; не менять настройки по спорным результатам test.

### Источники фрагментов

Цитируются фрагменты аннотаций с нормализованными пробелами. Авторские права
на тексты сохраняются; [политика ACL](https://aclanthology.org/faq/copyright/)
указывает CC BY 4.0 для материалов ACL с 2016 года. Разметка добавлена в проекте.

| Split | Ссылка и атрибуция |
|---|---|
| dev | [REBEL](https://aclanthology.org/2021.findings-emnlp.204/) — Pere-Lluís Huguet Cabot, Roberto Navigli (2021) |
| dev | [CheckList](https://aclanthology.org/2020.acl-main.442/) — Marco Tulio Ribeiro, Tongshuang Wu, Carlos Guestrin, Sameer Singh (2020) |
| dev | [BLEURT](https://aclanthology.org/2020.acl-main.704/) — Thibault Sellam, Dipanjan Das, Ankur Parikh (2020) |
| dev | [HistRED](https://aclanthology.org/2023.acl-long.180/) — Soyoung Yang, Minseok Choi, Youngwoo Cho, Jaegul Choo (2023) |
| test | [G-Eval](https://aclanthology.org/2023.emnlp-main.153/) — Yang Liu, Dan Iter, Yichong Xu, Shuohang Wang, Ruochen Xu, Chenguang Zhu (2023) |
| test | [Quantifying the Gaps](https://aclanthology.org/2024.emnlp-main.335/) — Kyle Buettner, Adriana Kovashka (2024) |
| test | [Improving Text Embeddings](https://aclanthology.org/2024.acl-long.642/) — Liang Wang, Nan Yang, Xiaolong Huang, Linjun Yang, Rangan Majumder, Furu Wei (2024) |
| test | [CaRB](https://aclanthology.org/D19-1651/) — Sangnie Bhardwaj, Samarth Aggarwal, Mausam (2019) |
| technical_extra | [TruthfulQA](https://aclanthology.org/2022.acl-long.229/) — Stephanie Lin, Jacob Hilton, Owain Evans (2022) |
| technical_extra | [Cross-lingual Text Stream Alignment](https://aclanthology.org/D18-1271/) — Tao Ge, Qing Dou, Heng Ji, Lei Cui, Baobao Chang, Zhifang Sui, Furu Wei, Ming Zhou (2018) |
| technical_extra | [Segment, Mask, and Predict](https://aclanthology.org/2021.emnlp-main.158/) — Mieradilijiang Maimaiti, Yang Liu, Yuanhang Zheng, Gang Chen, Kaiyu Huang, Ji Zhang, Huanbo Luan, Maosong Sun (2021) |
| technical_extra | [Whose Preferences?](https://aclanthology.org/2024.acl-long.509/) — Maria Lerner, Florian Dorner, Elliott Ash, Naman Goel (2024) |
| technical_extra | [BART](https://aclanthology.org/2020.acl-main.703/) — Mike Lewis, Yinhan Liu, Naman Goyal, Marjan Ghazvininejad, Abdelrahman Mohamed, Omer Levy, Veselin Stoyanov, Luke Zettlemoyer (2020) |
| technical_extra | [Minimum Bayes Risk Decoding](https://aclanthology.org/2021.acl-long.22/) — Mathias Müller, Rico Sennrich (2021) |
