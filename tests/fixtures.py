"""Deterministic fixtures for the RAG test suite.

A tiny knowledge base of five distinct topics and a labelled QA set that
maps each question to the chunk id(s) that answer it. Each document is
short enough to become a single chunk at the default chunk size, so the
chunk ids are predictable: "<doc_index>-0".

Students: DO NOT modify this file.
"""

# Five clearly-separated topics so retrieval has an unambiguous target.
DOCS = [
    # doc 0 — photosynthesis
    "Photosynthesis is the process by which green plants convert sunlight "
    "into chemical energy. Chlorophyll in the leaves absorbs light and the "
    "plant combines carbon dioxide and water to produce glucose and oxygen.",
    # doc 1 — the water cycle
    "The water cycle describes how water moves through the environment. "
    "Water evaporates from oceans and lakes, condenses into clouds, and "
    "falls back to earth as precipitation such as rain and snow.",
    # doc 2 — volcanoes
    "A volcano is a rupture in the crust of a planet that allows molten "
    "rock called magma to escape. When magma reaches the surface it is "
    "called lava, and eruptions can build mountains over time.",
    # doc 3 — the printing press
    "The printing press was invented by Johannes Gutenberg around 1440. "
    "It used movable metal type to mass produce books, which dramatically "
    "lowered the cost of printing and spread literacy across Europe.",
    # doc 4 — honeybees
    "Honeybees live in colonies led by a single queen. Worker bees gather "
    "nectar from flowers and convert it into honey, and in the process "
    "they pollinate crops that humans depend on for food.",
]

# Each question is answered by exactly one document's single chunk.
QA_SET = [
    {"question": "How do plants turn sunlight into energy?", "gold_ids": ["0-0"]},
    {"question": "What happens to water when it evaporates and condenses?", "gold_ids": ["1-0"]},
    {"question": "What is magma and what is it called at the surface?", "gold_ids": ["2-0"]},
    {"question": "Who invented the printing press and when?", "gold_ids": ["3-0"]},
    {"question": "How do honeybees make honey and help crops?", "gold_ids": ["4-0"]},
]
