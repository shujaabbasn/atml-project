"""Save the printed output of each notebook as plain text in results/.
run: python3 extract_results.py"""
import glob
import json
import os

here = os.path.dirname(os.path.abspath(__file__))
for number in ["02", "03", "06", "07", "09", "10", "11", "12", "13", "14", "15"]:
    path = glob.glob(os.path.join(here, "..", "notebooks", number + "_*.ipynb"))[0]
    text = []
    for cell in json.load(open(path))["cells"]:
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream":
                text.append("".join(out["text"]))
    open(os.path.join(here, "results", "nb" + number + ".txt"), "w").write("\n".join(text))
    print(number, os.path.basename(path))
