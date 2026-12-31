# Mini 3D board

Design: `docs/superpowers/specs/2026-12-31-mini-board-design.md`

A pose is `{leanX, leanY, spin}` in degrees. `(leanX, leanY)` is the axis the board leans around, as long as the
angle it leans by. `spin` is clockwise. All zero is seen from directly above, the right way up.

## Steps

1. `static/board3d.js`, sums only:
   - `getPose(transform, n, width, height)`: from the grid that `findBoard` returns. Undo the camera (focal length
     about the picture's short side), turn to face the board, then split into a lean and a spin. The lean is capped
     at `MAX_LEAN` (50).
   - `movePose(from, to, share)`: part of the way there, spinning the short way round.
   - `poseTransform(pose, size, height)`: the CSS for a flat layer `height` px above the bottom of the dice.
   - `tests/board3d.test.js`: recovers known angles, on and off centre; caps the lean; spins the short way round.
2. `static/index.html`: `#board-holder` around `#boggle-board`. It's moved into `.video-container` for the scan.
3. `static/script.js`: `renderBoard` adds the slices that make the sides of the dice. `showMini(grid)` sets where the
   mini board is heading, a loop glides it there, and `settleBoard()` moves it to the normal place at the end.
   `turnLetters` takes a quarter turn off the spin during a scan, so that nothing jumps.
4. `static/style.css`: `.mini` size and place. Raise `?v=` to 8.

## Checks

- Unit tests, and the lean it works out for all the real photos: the far edge should be the top one.
- Fake camera: pictures at several screen sizes, a turning phone, losing the board, reduced motion, second scan.
- All the earlier app checks. Frame time no worse than before.
