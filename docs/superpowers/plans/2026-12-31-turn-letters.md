# Turning the letters

**Why:** the letters are for spot checking against the picture, which is hard if they're a different way round.
They stay the way round the first frame saw the board, so turning the phone while scanning leaves them behind.
The yellow marks on the picture have the same problem: they can land on the wrong dice.

**Agreed design:** the letters match the picture automatically, during the scan and after it. Buttons at their top
corners turn them further, for someone sitting at another side of the board. The tiles swing round while each
letter stays upright. The gap left by the empty status message closes. The test page shows what it reads.

**Approaches considered:** only buttons (leaves the usual case to be fixed by hand), only automatic (the picture's
way up isn't always yours), both (chosen).

## Steps

1. `static/votes.js`, `addReadings`: turn the votes to match the latest frame, instead of turning the frame to
   match the votes. Set `votes.turned` to the quarter turns clockwise made by this frame. Remove `votes.turns`.
   - Test `follows the board when the phone is turned`: letters equal the board as last seen; `turned` is right,
     and goes back to 0 on the next frame.
   - Test `unsure dice are where the last frame saw them`.
2. `static/script.js`: `turnLetters(turns)` turns `predictions`, the yellow tiles, the found words' paths and the
   highlighted word, then animates. `swingLetters(turns)` spins the board from where it was, with each tile
   spinning the other way. Called by the scan and by `#turn-left` and `#turn-right`.
3. `static/index.html`, `static/style.css`: the buttons, hidden while scanning; collapse an empty `#scan-status`.
4. `static/detect-test.*`: each die's letter and how sure it is, under its picture. Save Photo saves the frame
   those came from, with the letters in the file name.
5. Raise `?v=` to 5.

## Checks

- Fake camera that turns halfway: letters match the last picture, and yellow marks are on the right dice.
- Buttons: four turns get back to the start; a found word's path still spells the word after a turn.
- Everything the app was checked for before.
