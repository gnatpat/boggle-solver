# Boggle Solver

Live at https://natpat.net/boggle

A Web App for solving Boggle Boards. No server-side processing is required - everything runs **in browser**.

![Demo Screenshot](https://github.com/gnatpat/boggle-solver/blob/main/readme_assets/live-scan.png?raw=true)

## Overview
Technologies used:
- FastAPI
- PyTorch
- OpenCV
- OnnxRuntime

No front end framework - just vanilla HTML/CSS/JS.

## How does it work?

At a high level, the app does the following:

1. Finds the dice in each frame from the camera with a small neural network, and fits a 4x4 or 5x5 grid to them (`static/detect.js`)
2. Straightens the board with OpenCV, as if the picture had been taken from directly above
3. Passes a photo of each die through a CNN to recognize the letters (`static/reader.js`)
4. Combines the readings from several frames, ignoring any it isn't sure of, until every letter is settled (`static/votes.js`)
5. Meanwhile, a mini 3D board shows what it has read so far, tilted like the real one (`static/board3d.js`)
6. The detected letters are shown to the user for confirmation
7. The letters are passed to a word search algorithm that finds all valid words on the board
8. The found words are displayed to the user, sorted by length and score
9. The user can tap on words to see their paths on the board

### Letter Recognition Model
The letter recognition model is a small, custom CNN trained on a dataset of Boggle dice images. The dataset was created by taking photos of Boggle boards, splitting the images into individual dice, and labeling the letters on each die. Fake glare is added during training, because light reflecting off the ink can turn the letters gold or white.

The model was trained using PyTorch and then converted to ONNX format for use in the web app with OnnxRuntime. It reads 99.6% of dice correctly, on boards left out of the training.

### Dice Finder
Another small network marks the middle of the top of each die. There aren't enough photos of whole boards to train it on, so `finder.py` draws its own: 3D boards, with photos of real dice on them, from every angle and in all sorts of light. Real photos of boards are only used to test it.

## Local Development

This repository uses `uv` for local development.

### Serving the Web App

The Web App can be served by serving everything in the `static/` directory. For convenience, the development server (used for collecting training data and labelling) will also serve the static files. Run

```bash
uv run fastapi dev main.py --port 8000
```

And navigate to `http://localhost:8000/` to see the app.

#### Prerequisites

In order to run, the app requires:
1. A trained letter recognition model in ONNX format, named `boggle_cnn.onnx` in the `static/` directory. You can:
    - train your own using the code in `model.py` (see Training the Models below) - contact me (find my email on e.g. my website) if you want the dataset used to train
    - download the model [here](http://natpat.net/boggle/boggle_cnn.onnx)
2. At least one trie file in `static/tries/`, along with a metadata file
    - these can be generated using the code in `make_word_list.py` and `make_trie.py` - this also assumes you have a copy of [SCOWL](http://wordlist.aspell.net/) downloaded
    - or contact me if you want the tries I generated

### Training the Models

To train the letter recognition model, you will need:
 - a folder containing images of individual Boggle dice, named `<image_id>_raw.png` (e.g. `0001_raw.png`), at `images/`
 - a `labels.json` file mapping image ids to their corresponding letters, e.g. `{"0001": "A", "0002": "B", ...}`

You can then run

```bash
uv run model.py          # check how well it does on boards left out of the training
uv run model.py --final  # train on everything
```

The trained model will be saved as `boggle_cnn.onnx`. Copy it to `static/` to use it in the app.

To train the dice finder, using the same images, run

```bash
uv run finder.py
```

It takes about 10 minutes with a GPU, and saves `dice_finder.onnx`. Copy that to `static/` too.

### Tests

```bash
node --test tests/*.test.js
```

### Collecting Training Data

A server is provided to collect training data and help label it.

To run the server, use:

```bash
uv run fastapi dev main.py --port 8000
```

In `static/script.js`, set `DATA_COLLECTION` to `true` to enable data collection mode. This will store a photo of each die, along with a unique id, in the `images/` folder whenever a board has been read.

To label the collected data, navigate to `http://localhost:8000/static/labeller.html` on the running server. This page will show each collected image and allow you to enter the corresponding letter. The labels will be saved in `labels.json`.


## Licence

MIT, see [LICENSE](LICENSE). The word lists in `static/tries/` are made from [SCOWL](http://wordlist.aspell.net/), which has [its own terms](static/tries/SCOWL-COPYRIGHT.txt).
