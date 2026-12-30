# Live board scanning

## Why
Lining the board up with a grid and taking a picture works, but it is fiddly. You should be able to
point the phone at a board and have the app read it.

## What happens
1. Tap Start Camera and point it at the board, at any angle. There is no grid and no shutter button.
2. The board is outlined in the live picture. Letters fill in on the board below as each one is settled.
3. Dice it isn't sure of are highlighted. If any are left after about 2 seconds, it says to tilt the phone.
4. When every die is settled it locks in: the camera stops and the board is shown, as it is today.
5. Fix any letter by tapping it, then tap Find Words, as today.

A "Use this" button finishes early with the best guesses, leaving the unsure dice highlighted to check.

## Goals
- Works for 4x4 and 5x5, choosing the size itself. The dropdown stays, with Auto as the default.
- Would rather wait than lock in a wrong letter.
- Still runs entirely in the browser, in plain HTML and JS with no build step.

## Not doing
- Solving automatically: you might be mid-game, so finding words stays a separate tap.
- Changing the solver, word lists or timer.

## Approaches
- Finding the dice: OpenCV (chosen), a trained detector (needs whole-board training photos), or a
  vision API (needs a server, and sends pictures away).
- Reading letters: retrained on photos of the dice (chosen). The old black and white step loses
  letters to glare before the model sees them.
- Locking in: votes across frames (chosen), or the first frame where everything looks sure. The second
  is simpler, but one bad frame could lock in a wrong letter, and glare rarely spares every die at once.

## How it works
Each frame: detect.js finds and straightens the board, then the model reads all the dice in one go.

**Voting.** Only readings at least 80% sure count. A die is settled once one letter has 3 votes and at
least 80% of that die's votes.

**Keeping track of the board.** If the phone turns, the same board can come out rotated by a quarter
turn. Each frame is tried all four ways round and matched to the way that best agrees with the votes so
far. If no way round agrees, it is a different board, so the votes start again.

## Code
- `static/detect.js`: as it is.
- `static/reader.js`: loads the model, and turns a straightened board into letters and how sure it is.
- `static/votes.js`: the voting and turning. Plain functions with no camera, so they can be tested.
- `static/script.js`: the camera loop replaces the grid overlay, `captureOCR` and `preprocessDie`.
- `static/boggle_cnn.onnx`: replaced by the new model.
- `photo_model.py` replaces `model.py`, without the comparison against the old model.
- Data collection keeps working with the labeller, but saves the straightened dice when a board locks in.
- `detect-test.html` stays until Big Boggle has been tested with glare, and is then deleted.

## Checks
- `votes.js`: settling, ignoring unsure readings, a turned board, and swapping to a new board.
- The whole app in a browser, with a fake camera moving between the real glare photos.
- On a real phone before it replaces the live version.
- Big Boggle with glare has not been tested yet.
