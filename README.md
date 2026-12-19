# Gas Cylinder Dataset: Curation and Quality Check

![Cylinders in a landfill with label boxes](docs/example_labels.jpg)

*Photo: U.S. Department of Energy, public domain.*

A small YOLO detection dataset for pressurized gas cylinders, the labeling rules behind it, and a script that checks it.

| | Images | With cylinders | Without | Boxes |
|---|---|---|---|---|
| Train | 20 | 16 | 4 | 85 |
| Val | 5 | 4 | 1 | 17 |
| **Total** | **25** | **20** | **5** | **102** |

## Run it

Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python validate_dataset.py --data dataset/dataset.yaml --manifest manifest.csv
python tests/make_broken_dataset.py
```

The first command checks the dataset and prints a summary. It exits with code 1 if there are errors. The second plants one mistake per check in a temporary copy and confirms that all 19 checks work.

## What is in here

| Path | Content |
|---|---|
| `dataset/` | Images, YOLO labels and `dataset.yaml` |
| `LABELING_GUIDELINE.md` | What counts as a cylinder and how to draw the box |
| `validate_dataset.py` | The dataset checks |
| `manifest.csv` | Source, author, licence, split and scene for every image |
| `rejected.csv` | Images and sources I left out, with the reason |
| `tools/` | Two small scripts: preparing the images and drawing the boxes for review |
| `tests/` | The planted-mistake test for the validator |

## How it was built

1. **Collect.** 40 images from Wikimedia Commons, 25 kept. I also looked at a public set of 102 scrapyard images and rejected it: the files were screenshots with no original source, and many cylinders had no label.
2. **Prepare.** Camera rotation applied, long side limited to 1920 px, five images cropped. This happened before labeling, because it would shift the boxes afterwards.
3. **Split.** By scene, not by single image. The val images were chosen by hand to cover buried, tilted, small and partly hidden cylinders, plus one image without any.
4. **Label.** Five pilot images first, then the rules were refined, then the rest. Tool: CVAT.
5. **Review.** The first full pass had 120 boxes. Checking them by eye against the guideline brought this to 103, mostly by removing cylinders where only the cap was visible. The validator then flagged one more box under the 10 px limit. Removing it gives the final 102.

## Limits

- Public photos are easier than a bunker camera: better light, less dust, different angle.
- 25 images are enough to test the process, not to measure a model. I did not train one.
- The validator cannot see whether a box is on the right object. That needs a person.
- One person labeled everything.

## Image licences

All images come from Wikimedia Commons under CC0, public domain, CC BY or CC BY-SA. Author, licence and source link are in `manifest.csv`. Images were resized, and those with a value in the `crop` column were cropped. CC BY-SA images keep their licence.

## Use of AI tools

I used AI to find candidates on Commons and to help write scripts. Then I looked at them one by one and decided what to keep. I dropped 15, mostly because the cylinders were too dense to box.