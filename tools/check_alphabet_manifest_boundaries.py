import json
from pathlib import Path

path = Path("data/alphabet_extraction_manifest_draft.json")
data = json.loads(path.read_text(encoding="utf-8"))

# Label-transition frames reviewed in the PDF.
boundaries = {
    "A": 129,
    "B": 189,
    "C": 264,
    "D": 342,
    "E_variant_1": 428,
    "E_variant_2": 506,
    "E_variant_3": 575,
    "F": 641,
    "G": 704,
    "H": 776,
    "I": 842,
    "J": 968,
    "J_variant_2": 1035,
    "J_variant_3": 1131,
    "K": 1195,
    "L": 1266,
    "M": 1331,
    "N": 1392,
    "O": 1456,
    "P": 1530,
    "Q": 1592,
    "R": 1659,
    "S": 1730,
    "T": 1784,
    "U": 1840,
    "V": 1901,
    "W": 1980,
    "X": 2038,
    "Y": 2123,
    "Z": 2193,
}

print("ALPHABET BOUNDARY COMPARISON")
print("-" * 65)

for clip in data["clips"]:
    filename = clip["filename"]
    key = Path(filename).stem

    if key in boundaries:
        expected = boundaries[key]
        actual = clip["end_frame_exclusive"]

        if actual == expected:
            status = "MATCH"
        else:
            status = "CHECK"

        print(
            f"{filename:20} "
            f"Current end: {actual:4} | "
            f"PDF boundary: {expected:4} | "
            f"{status}"
        )

print("\nReport only. Manifest unchanged.")
print("No videos extracted. Database unchanged.")