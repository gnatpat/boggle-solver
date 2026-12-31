const SHORT_SIDE = 480; // shrink frames to this before looking for dice
const CELL_SIZE = 84;   // about the size of the dice images the letter model was trained on

const LABEL_HEIGHT = 26; // space under each die for its letter

const video = document.querySelector('#video');
const view = document.querySelector('#view');
const statusText = document.querySelector('#status');
let analysed = null;   // {frame, letters}: the last frame that was looked at, and what it said
let recentFrames = []; // whether the board was found in each of the last 30 frames

function drawShape(ctx, points, color) {
    ctx.strokeStyle = color;
    ctx.beginPath();
    points.forEach(p => ctx.lineTo(p.x, p.y));
    ctx.closePath();
    ctx.stroke();
}

// Draw each die with its reading underneath
function drawReadings(board, n, readings) {
    const dice = document.createElement('canvas');
    cv.imshow(dice, board);
    const canvas = document.querySelector('#board');
    const rowHeight = CELL_SIZE + LABEL_HEIGHT;
    canvas.width = n * CELL_SIZE;
    canvas.height = n * rowHeight;
    const ctx = canvas.getContext('2d');
    ctx.font = 'bold 20px Arial';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    readings.forEach(({ letter, confidence }, i) => {
        const x = (i % n) * CELL_SIZE;
        const row = Math.floor(i / n);
        const y = row * rowHeight;
        ctx.drawImage(dice, x, row * CELL_SIZE, CELL_SIZE, CELL_SIZE, x, y, CELL_SIZE, CELL_SIZE);
        ctx.fillStyle = confidence >= SURE ? 'white' : '#ffe58a';
        ctx.fillRect(x, y + CELL_SIZE, CELL_SIZE, LABEL_HEIGHT);
        ctx.fillStyle = 'black';
        ctx.fillText(`${letter} ${Math.floor(confidence * 100)}%`, x + CELL_SIZE / 2, y + CELL_SIZE + LABEL_HEIGHT / 2);
    });
}

async function processImage(image, width, height) {
    // Keep a plain copy, so that Save Photo saves the picture these letters came from
    const frame = document.createElement('canvas');
    frame.width = width;
    frame.height = height;
    frame.getContext('2d').drawImage(image, 0, 0);

    const scale = SHORT_SIDE / Math.min(width, height);
    view.width = Math.round(width * scale);
    view.height = Math.round(height * scale);
    const ctx = view.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(frame, 0, 0, view.width, view.height);

    const started = performance.now();
    const src = cv.imread(view);
    const grid = await findBoard(src, parseInt(document.querySelector('#size').value) || null);
    let readings = [];
    if (grid) {
        const board = straightenPhoto(frame, view.width, grid, CELL_SIZE);
        readings = await readBoard(board, grid.n);
        drawReadings(board, grid.n, readings);
        board.delete();
    }
    const time = Math.round(performance.now() - started);
    analysed = { frame, letters: readings.map(r => r.letter).join('') };
    src.delete();

    ctx.lineWidth = 2;
    if (grid) {
        const { n, transform } = grid;
        for (let i = 0; i <= n; i++) {
            drawShape(ctx, [gridToImage(transform, i, 0), gridToImage(transform, i, n)], 'lime');
            drawShape(ctx, [gridToImage(transform, 0, i), gridToImage(transform, n, i)], 'lime');
        }
    }
    const result = grid ? `${grid.n}x${grid.n}, ${grid.found}/${grid.n * grid.n} dice` : 'No board';
    statusText.textContent = `${result} | ${time}ms | ${width}x${height}`;
    return grid;
}

async function processFrame() {
    if (!video.srcObject) return;
    if (video.videoWidth) {
        const grid = await processImage(video, video.videoWidth, video.videoHeight);
        recentFrames = [...recentFrames, Boolean(grid)].slice(-30);
        const found = recentFrames.filter(Boolean).length;
        statusText.textContent += ` | found in ${found} of last ${recentFrames.length} frames`;
    }
    requestAnimationFrame(processFrame);
}

document.querySelector('#start').onclick = async () => {
    if (!cvReady) return;
    try {
        video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', width: { ideal: 1600 }, height: { ideal: 1200 } } });
        document.querySelector('#start').disabled = true;
        document.querySelector('#save').disabled = false;
        processFrame();
    } catch (err) {
        statusText.textContent = `Couldn't start the camera: ${err.message}`;
    }
};

// Save the last frame that was looked at, without the outlines, so it can be run through the detector again later
document.querySelector('#save').onclick = () => {
    if (!analysed) return;
    const result = analysed.letters || 'no-board';
    analysed.frame.toBlob(blob => {
        const link = document.createElement('a');
        link.href = URL.createObjectURL(blob);
        link.download = `boggle-${result}-${Date.now()}.png`;
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 10000);
    }, 'image/png');
};

document.querySelector('#photo').onchange = async event => {
    const file = event.target.files[0];
    if (!file || !cvReady) return;
    if (video.srcObject) {
        video.srcObject.getTracks().forEach(track => track.stop());
        video.srcObject = null;
        document.querySelector('#start').disabled = false;
        document.querySelector('#save').disabled = true;
    }
    const image = await createImageBitmap(file);
    processImage(image, image.width, image.height);
};

let cvReady = false;
loadFinder();
loadReader();
const waitForCv = setInterval(() => {
    if (window.cv && cv.Mat && finderSession && inferenceSession) {
        clearInterval(waitForCv);
        cvReady = true;
        statusText.textContent = 'Ready';
    }
}, 100);
