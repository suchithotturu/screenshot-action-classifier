"""The single target and its deterministic source mappings."""
NAMES = {
    "chat": "Messages & conversations",
    "social_meme": "Social & entertainment",
    "map_place": "Places & recommendations",
    "shopping_product": "Products & offers",
    "article_reading": "Reading & information",
    "receipt_confirmation": "Receipts & confirmations",
    "app_screen": "App screens",
    "other": "Miscellaneous",
}
CLASSES = sorted(NAMES)
SOURCE_MAP = {
    ("masc", "Chat"): "chat",
    ("masc", "Map"): "map_place",
    ("masc", "Setting"): "app_screen",
    ("enrico", "news"): "article_reading",
}
FOLDER_LABELS = {**{key.casefold(): key for key in NAMES},
                 **{name.casefold(): key for key, name in NAMES.items()}}
