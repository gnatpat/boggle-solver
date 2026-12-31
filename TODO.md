# To do

## Mini 3D board (idea, needs talking through)

A small 3D Boggle board next to the camera picture, so that you can see at a glance what the camera sees. It
tilts as you move the phone, letters appear on it as they're read, and dice it isn't sure of are yellow.
Overkill, but fun.

- `findBoard` already returns where the board is in the picture, which is enough to work out the angle it's
  seen from. CSS 3D transforms can draw the dice, so it shouldn't need a library.
- It could replace the flat grid of letters while scanning. That grid is often off the bottom of the screen.
- To decide: what's the fun part, the board moving with the phone or the letters landing? Does it go beside the
  camera or above it? What happens to it once the board has been read?
- Do this after the dice finder, so that it works from more angles.

## Letter reader that copes with other people's Boggle (optional)

The letter model has only seen two sets: orange Boggle, and Big Boggle with cream dice and blue letters.

- Trained on orange Boggle only, it read 94.9% of the Big Boggle dice (5 of 760 confidently wrong). The other way
  round it was 69.4%, but there are fewer Big Boggle photos and their lighting varies less.
- On letters drawn in 12 computer fonts, the current model read 104 of 312. Those are cruder than real dice.
- First, borrow another set and photograph 5 to 10 boards from normal playing angles. Only test on them. Don't
  train on them, or there's no way left to tell how it does on a new set.
- If it struggles, mix dice drawn in other fonts into the training in `model.py`. Keep the new model only if
  it does better on other sets and no worse on ours.

## Confidently wrong letters from a low angle

With the board small and seen from low down, a sideways S was read as B (92% sure) and a square O as D (94%), so
neither turned yellow. The straightened dice are blurry and stretched there.

- Collect more: Save Photo on the test page saves the frame, with what it read in the file name.
- Then try training `model.py` on dice that have been squashed, shrunk and stretched back the same way. Keep these
  photos for testing only.

## Small things

- Remove `static/detect-test.html` and `static/detect-test.js` once Big Boggle has been tried with glare and from
  a low angle.
- Choose a licence. The app says that it's open source, but there isn't one.
