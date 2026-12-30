// Finds a Boggle board in an image, at any angle, using OpenCV.
//
// 1. findDice: look for light, squarish blobs.
// 2. fitGrid:  find the 4x4 or 5x5 grid that the most blobs sit on.
// 3. straightenBoard: warp the image so that the grid is square again.

const THRESHOLDS = [90, 110, 130, 150, 170, 190, 210];

// Divide each pixel by the brightest thing near it, so that dice in shadow come out as bright as the rest.
// Changes the image in place. reach is how far away "near" is, in pixels.
function evenOutLight(image, reach) {
    // The light changes slowly across the image, so a small copy is good enough and much faster
    const SHRINK = 8;
    const size = Math.round(reach / SHRINK) | 1; // must be odd
    const kernel = cv.Mat.ones(size, size, cv.CV_8U);
    const light = new cv.Mat();
    cv.resize(image, light, new cv.Size(Math.round(image.cols / SHRINK), Math.round(image.rows / SHRINK)), 0, 0, cv.INTER_AREA);
    cv.dilate(light, light, kernel);
    cv.GaussianBlur(light, light, new cv.Size(size, size), 0);
    cv.resize(light, light, new cv.Size(image.cols, image.rows));
    cv.divide(image, light, image, 255);
    kernel.delete();
    light.delete();
}

// Returns [{x, y, size, corners, score}] for everything in src (an RGBA cv.Mat) that looks like a die.
function findDice(src) {
    // Dice are white and trays are colourful, so the darkest of R, G and B separates them better than
    // brightness does: orange is bright, but has almost no blue in it.
    const channels = new cv.MatVector();
    cv.split(src, channels);
    const [r, g, b] = [channels.get(0), channels.get(1), channels.get(2)];
    const whiteness = new cv.Mat();
    cv.min(r, g, whiteness);
    cv.min(whiteness, b, whiteness);

    const shortSide = Math.min(src.cols, src.rows);
    evenOutLight(whiteness, shortSide * 0.16);
    const minSize = shortSide * 0.04;
    const maxSize = shortSide * 0.25;
    const kernelSize = Math.max(3, Math.round(shortSide / 120));
    const kernel = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(kernelSize, kernelSize));
    const thresh = new cv.Mat();
    const contours = new cv.MatVector();
    const hierarchy = new cv.Mat();
    const blobs = [];

    // No single threshold suits every die, so try several and keep the best blobs.
    for (const threshold of THRESHOLDS) {
        cv.threshold(whiteness, thresh, threshold, 255, cv.THRESH_BINARY);
        cv.morphologyEx(thresh, thresh, cv.MORPH_OPEN, kernel); // separate dice that just touch
        cv.findContours(thresh, contours, hierarchy, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE);
        for (let i = 0; i < contours.size(); i++) {
            if (hierarchy.data32S[i * 4 + 3] !== -1) continue; // a hole, e.g. a letter
            const contour = contours.get(i);
            const rect = cv.minAreaRect(contour);
            const area = cv.contourArea(contour);
            contour.delete();
            const { width, height } = rect.size;
            const short = Math.min(width, height);
            const long = Math.max(width, height);
            if (short < minSize || long > maxSize || long > short * 1.7) continue;
            const fill = area / (width * height);
            if (fill < 0.72) continue;
            blobs.push({
                x: rect.center.x,
                y: rect.center.y,
                size: Math.sqrt(width * height),
                corners: cv.RotatedRect.points(rect),
                score: fill * short / long,
            });
        }
    }
    [r, g, b, channels, whiteness, kernel, thresh, contours, hierarchy].forEach(mat => mat.delete());

    // The same die shows up at several thresholds. Keep the squarest.
    blobs.sort((a, b) => b.score - a.score);
    const dice = [];
    for (const blob of blobs) {
        if (dice.every(die => distance(die, blob) > Math.max(die.size, blob.size) * 0.5)) {
            dice.push(blob);
        }
    }
    return dice;
}

function distance(a, b) {
    return Math.hypot(a.x - b.x, a.y - b.y);
}

function nearest(dice, x, y, maxDistance) {
    let best = null;
    for (const die of dice) {
        const d = Math.hypot(die.x - x, die.y - y);
        if (d < maxDistance) {
            best = die;
            maxDistance = d;
        }
    }
    return best;
}

// Start at one die with a guess at the steps to its right-hand neighbour and the one below, and walk
// outwards die by die. The steps are updated on the way, which is what copes with perspective.
// Returns [{col, row, die}], with the starting die at 0, 0.
function walkGrid(dice, start, right, down) {
    const cells = [{ col: 0, row: 0, die: start, right, down }];
    const seenDice = new Set([start]);
    const seenCells = new Set(['0,0']);
    for (let i = 0; i < cells.length; i++) {
        const { col, row, die, right, down } = cells[i];
        for (const [dc, dr] of [[1, 0], [0, 1], [-1, 0], [0, -1]]) {
            const key = `${col + dc},${row + dr}`;
            if (seenCells.has(key)) continue;
            const sign = dc + dr;
            const step = dc ? right : down;
            const reach = Math.hypot(step.x, step.y) * 0.35;
            const next = nearest(dice, die.x + sign * step.x, die.y + sign * step.y, reach);
            if (!next || seenDice.has(next)) continue;
            // Move our guess halfway towards the step we really took
            const newStep = {
                x: (step.x + sign * (next.x - die.x)) / 2,
                y: (step.y + sign * (next.y - die.y)) / 2,
            };
            seenDice.add(next);
            seenCells.add(key);
            cells.push({
                col: col + dc,
                row: row + dr,
                die: next,
                right: dc ? newStep : right,
                down: dr ? newStep : down,
            });
        }
    }
    return cells;
}

// Find the n x n window with the most dice in it. Every outside edge must have at least half its dice.
function bestWindow(cells, n) {
    let best = null;
    const cols = cells.map(c => c.col);
    const rows = cells.map(c => c.row);
    for (let left = Math.min(...cols); left <= Math.max(...cols) - n + 1; left++) {
        for (let top = Math.min(...rows); top <= Math.max(...rows) - n + 1; top++) {
            const inside = cells
                .map(c => ({ ...c, col: c.col - left, row: c.row - top }))
                .filter(c => c.col >= 0 && c.col < n && c.row >= 0 && c.row < n);
            const edges = [
                inside.filter(c => c.col === 0), inside.filter(c => c.col === n - 1),
                inside.filter(c => c.row === 0), inside.filter(c => c.row === n - 1),
            ];
            if (edges.some(edge => edge.length < n / 2)) continue;
            if (!best || inside.length > best.length) best = inside;
        }
    }
    return best;
}

// Returns {n, found, transform} or null. transform is a 3x3 matrix (9 numbers) from grid
// coordinates to image coordinates: the board's corners are (0, 0) and (n, n).
// n is 4, 5, or null to work it out.
function fitGrid(dice, n = null) {
    let best = [];
    for (const start of dice) {
        const similar = dice.filter(d => d.size > start.size * 0.65 && d.size < start.size * 1.5);
        for (const neighbour of similar) {
            const step = { x: neighbour.x - start.x, y: neighbour.y - start.y };
            // Only steps pointing roughly right, so the board comes out the way up it was seen
            if (neighbour === start || step.x <= 0 || Math.abs(step.y) > step.x * 1.01) continue;
            const length = Math.hypot(step.x, step.y);
            if (length < start.size * 0.85 || length > start.size * 1.9) continue;
            // Down is roughly right turned by 90 degrees, but can be a different length if the camera is tilted
            const others = similar.filter(d => d !== start && d !== neighbour);
            const below = nearest(others, start.x - step.y, start.y + step.x, length * 0.55);
            const down = below ? { x: below.x - start.x, y: below.y - start.y } : { x: -step.y, y: step.x };
            const cells = walkGrid(similar, start, step, down);
            if (cells.length > best.length) best = cells;
        }
    }

    for (const size of n ? [n] : [5, 4]) {
        const cells = bestWindow(best, size);
        if (!cells || cells.length < size * size * 0.65) continue;
        // Lots of dice left over means this is really a bigger board. Better to say nothing than be wrong.
        if (best.length - cells.length >= 2) continue;
        const transform = findTransform(cells);
        if (transform) return { n: size, found: cells.length, transform };
    }
    return null;
}

function findTransform(cells) {
    const from = cv.matFromArray(cells.length, 1, cv.CV_32FC2, cells.flatMap(c => [c.col + 0.5, c.row + 0.5]));
    const to = cv.matFromArray(cells.length, 1, cv.CV_32FC2, cells.flatMap(c => [c.die.x, c.die.y]));
    const step = cells[0].right;
    const mask = new cv.Mat();
    const matrix = cv.findHomography(from, to, cv.RANSAC, Math.hypot(step.x, step.y) * 0.2, mask);
    const agreeing = cv.countNonZero(mask);
    const transform = matrix.empty() ? null : Array.from(matrix.data64F);
    [from, to, mask, matrix].forEach(mat => mat.delete());
    return agreeing >= cells.length * 0.75 ? transform : null;
}

// Grid coordinates to image coordinates
function gridToImage(transform, col, row) {
    const [a, b, c, d, e, f, g, h, i] = transform;
    const w = g * col + h * row + i;
    return { x: (a * col + b * row + c) / w, y: (d * col + e * row + f) / w };
}

// Returns a new cv.Mat of just the board, with each die cellSize pixels wide. The caller must delete it.
function straightenBoard(src, grid, cellSize) {
    const { n, transform } = grid;
    const side = n * cellSize;
    const corners = [[0, 0], [n, 0], [n, n], [0, n]].flatMap(([col, row]) => {
        const point = gridToImage(transform, col, row);
        return [point.x, point.y];
    });
    const from = cv.matFromArray(4, 1, cv.CV_32FC2, corners);
    const to = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, side, 0, side, side, 0, side]);
    const matrix = cv.getPerspectiveTransform(from, to);
    const board = new cv.Mat();
    cv.warpPerspective(src, board, matrix, new cv.Size(side, side));
    [from, to, matrix].forEach(mat => mat.delete());
    return board;
}
