# Dice finder

Replace the brightness-based search in `static/detect.js` with a small network that marks the middle of the
top of each die, so that the board is found from the angle you see it at while playing.

**Why:** from a low angle the fronts of the dice show, and can be darker or brighter than the tops. No
brightness cut-off separates them. The current code found 7 of 14 real photos taken from a seat at the table;
a rough version of this found 13, without training on any real photo of a whole board.

**Approaches considered:** more brightness rules (tried: each fix found more boards but got more wrong), a
network that finds the board's corners (fewer clues when part of it is hidden), a network that finds each die
(chosen: `fitGrid` already turns dice into a grid, and copes with a few missing).

## Steps

1. `finder.py`: draws random 3D boards with photos of real dice on them, trains `DiceFinder`, saves
   `dice_finder.onnx`. Input `1x3xHxW` RGB 0-1; output `1x1xH/2xW/2`, 0-1, peaking at the middle of each top.
2. `static/detect.js`: `loadFinder()`, `async findDice(src)` -> `[{x, y, size}]`, `async findBoard(src, n)`.
   Remove the thresholds, light evening, tilted search and edge check. Keep `fitGrid` and what it uses.
3. `static/script.js`, `static/detect-test.js`: await `findBoard`; wait for the finder to load; stop if the
   scan ended while waiting.
4. Raise `?v=`, ignore the root `dice_finder.*`, commit `static/dice_finder.onnx`, update the README.

## Checks

- Real photos: at least 13 of today's 14, and all 19 older ones, none wrong.
- Generated flat boards: as good as now. Squashed copies of low photos: at least as good as now (65 of 72).
- Boards with unfamiliar lettering: at least 110 of 117.
- The whole app with a fake camera: glare, still, turned, 5x5, editing, camera refused.
- Speed on a real phone, before merging. Nothing is pushed to `main` until then.

## Results

- Real photos: 14 of the 14 new ones (7 before) and all 19 older ones. None found in the wrong place.
- Generated flat boards: 191 of 192, none wrong. This allows 18px of error, where the old check allowed 12px.
- Unfamiliar lettering: 117 of 117 (29 before).
- **Missed:** squashed copies of low photos, 48 of 72 (65 before), 1 wrong. As taken, all 24 are found; squashed to
  88% of their height, 14 of 24; to 78%, 10 of 24. They are copies of only two photos.
- The whole app with a fake camera: all passed.
- Speed: about 45ms a frame on a computer. Not yet timed on a phone.
