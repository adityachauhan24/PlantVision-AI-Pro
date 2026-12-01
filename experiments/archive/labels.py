
from pathlib import Path
import re


def get_class_name(filename):
    name = Path(filename).stem

    # Remove numbers at the end
    name = re.sub(r"\s*\(\d+\)$", "", name)
    name = re.sub(r"_\d+$", "", name)

    # Remove image source names
    name = re.split(
        r"_(?:Baidu|Bing|Google)(?:_|$)",
        name,
        flags=re.IGNORECASE
    )[0]

    # Merge duplicate disease labels
    if name.startswith("banana_black_leaf_streak"):
        return "banana_black_leaf_streak"

    if name.startswith("wheat_bacterial_leaf_streak_(black_chaff)"):
        return "wheat_bacterial_leaf_streak_(black_chaff)"

    if name.startswith("wheat_septoria_blotch"):
        return "wheat_septoria_blotch"

    return name
