const SHORT_SIDE = 480; // shrink frames to this before looking for dice
const CELL_SIZE = 84;   // about the size of the dice images the letter model was trained on

const video = document.querySelector('#video');
const view = document.querySelector('#view');
const statusText = document.querySelector('#status');
let recentFrames = []; // whether the board was found in each of the last 30 frames

function drawShape(ctx, points, color) {
    ctx.strokeStyle = color;
    ctx.beginPath();
    points.forEach(p => ctx.lineTo(p.x, p.y));
    ctx.closePath();
    ctx.stroke();
}

function processImage(image, width, height) {
    const scale = SHORT_SIDE / Math.min(width, height);
    view.width = Math.round(width * scale);
    view.height = Math.round(height * scale);
    const ctx = view.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(image, 0, 0, view.width, view.height);

    const started = performance.now();
    const src = cv.imread(view);
    const dice = findDice(src);
    const grid = fitGrid(dice, parseInt(document.querySelector('#size').value) || null);
    const time = Math.round(performance.now() - started);

    if (grid) {
        const board = straightenBoard(src, grid, CELL_SIZE);
        cv.imshow('board', board);
        board.delete();
    }
    src.delete();

    ctx.lineWidth = 2;
    dice.forEach(die => drawShape(ctx, die.corners, 'yellow'));
    if (grid) {
        const { n, transform } = grid;
        for (let i = 0; i <= n; i++) {
            drawShape(ctx, [gridToImage(transform, i, 0), gridToImage(transform, i, n)], 'lime');
            drawShape(ctx, [gridToImage(transform, 0, i), gridToImage(transform, n, i)], 'lime');
        }
    }
    const result = grid ? `${grid.n}x${grid.n}, ${grid.found}/${grid.n * grid.n} dice` : 'No board';
    statusText.textContent = `${result} | ${time}ms`;
    return grid;
}

function processFrame() {
    if (!video.srcObject) return;
    if (video.videoWidth) {
        const grid = processImage(video, video.videoWidth, video.videoHeight);
        recentFrames = [...recentFrames, Boolean(grid)].slice(-30);
        const found = recentFrames.filter(Boolean).length;
        statusText.textContent += ` | found in ${found} of last ${recentFrames.length} frames`;
    }
    requestAnimationFrame(processFrame);
}

document.querySelector('#start').onclick = async () => {
    if (!cvReady) return;
    try {
        video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
        document.querySelector('#start').disabled = true;
        document.querySelector('#save').disabled = false;
        processFrame();
    } catch (err) {
        statusText.textContent = `Couldn't start the camera: ${err.message}`;
    }
};

// Save the plain camera frame, without the outlines, so it can be run through the detector again later
document.querySelector('#save').onclick = () => {
    if (!video.srcObject || !video.videoWidth) return;
    const frame = document.createElement('canvas');
    frame.width = video.videoWidth;
    frame.height = video.videoHeight;
    frame.getContext('2d').drawImage(video, 0, 0);
    const grid = processImage(frame, frame.width, frame.height);
    const result = grid ? `${grid.n}x${grid.n}-found-${grid.found}` : 'no-board';
    frame.toBlob(blob => {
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
const waitForCv = setInterval(() => {
    if (window.cv && cv.Mat) {
        clearInterval(waitForCv);
        cvReady = true;
        statusText.textContent = 'Ready';
    }
}, 100);
