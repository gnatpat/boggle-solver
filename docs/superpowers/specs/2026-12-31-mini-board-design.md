# Mini 3D board

**Why:** it's fun, and it shows at a glance what the app thinks it's looking at. Now the letters are often off the
bottom of the screen while scanning.

**What it is:** there is one board. While scanning it's small, 3D, and tilts and spins like the real one. When the
scan finishes it becomes the normal flat letters.

## While scanning

- It sits over the bottom right corner of the camera picture, hanging into the empty space beside the picture if
  there is any, and never off the screen. About a third of the screen's width, up to a fixed limit.
- It follows the real board's tilt and spin, gliding between readings. The tilt stops at about 50 degrees, so the
  letters can always be read.
- Dice are blank until they have a guess. Settled letters are black, guesses are grey, and dice it's stuck on are
  yellow, as now. Letters stay upright, because the reader doesn't know which way up the real ones are.
- If the board is lost, it holds still and fades a little. Before any board is found, it isn't there.
- The flat letters below are hidden.

## When it finishes

- It moves to the normal place for the letters, flattening and growing, once, in under half a second. After that it's
  the same as now: tap to edit, arrows to turn, find words.
- With the phone's "reduce motion" setting on, it's just there, without the move.

## Not doing

- Anything tied to scrolling, bouncing, or sound. No letters flying in.
- A 3D library. CSS can draw the dice.
- An exact copy of the camera's angle. Close is enough.

## Approaches

- Keep the flat letters too: simplest, but shows everything twice.
- **One board that changes from small to full size: chosen.** Tidier, for a bit more work.
- Tilt the full-size letters where they are: you'd have to look away from the picture.

## Checks

- Tilt and spin are right for boards drawn at known angles.
- No jumps when the phone turns far enough for the letters to swap round.
- Small phone, big phone, sideways phone and desktop. Scanning is no slower.
- iPhones: Safari can't be tested properly here, so try one before relying on it.
- If it turns out to be annoying, it comes out again.
