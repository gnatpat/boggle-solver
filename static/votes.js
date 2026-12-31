// Combines readings of the same board from many frames, so that one bad frame can't decide a letter.
// A reading is {letter, confidence}, and a board's readings are listed row by row.

const SURE = 0.8;         // ignore readings less confident than this
const VOTES_NEEDED = 3;
const SHARE_NEEDED = 0.8; // of the votes for that die
const MISSES_ALLOWED = 2; // frames in a row that don't match, before deciding it's a different board

function newVotes(n) {
    return {
        n,
        turned: 0, // quarter turns clockwise that the latest frame turned the board by
        misses: 0,
        dice: Array.from({ length: n * n }, () => ({ sure: {}, all: {} })),
    };
}

// Turn a board, listed row by row, clockwise by a number of quarter turns
function turnBoard(list, n, turns) {
    for (let t = 0; t < turns; t++) {
        const before = list;
        list = before.map((_, i) => {
            const row = Math.floor(i / n);
            const col = i % n;
            return before[(n - 1 - col) * n + row];
        });
    }
    return list;
}

function topLetter(counts) {
    const letters = Object.keys(counts);
    return letters.length ? letters.reduce((a, b) => (counts[b] > counts[a] ? b : a)) : null;
}

// How many sure readings match the votes so far, and how many don't
function compare(dice, readings) {
    let same = 0;
    let different = 0;
    readings.forEach(({ letter, confidence }, i) => {
        const expected = topLetter(dice[i].sure);
        if (confidence < SURE || !expected) return;
        if (letter === expected) same++;
        else different++;
    });
    return { same, different };
}

// Add one frame. Returns the votes to use from now on, which are new ones if the board has changed.
function addReadings(votes, n, readings) {
    if (!votes) votes = newVotes(n);
    votes.turned = 0;
    let matches = votes.n === n;
    if (matches) {
        // Turning the phone can turn the board we see. Only believe that if it's clearly a better match.
        const ways = [0, 1, 2, 3].map(turns => {
            const dice = turnBoard(votes.dice, n, turns);
            return { turns, dice, ...compare(dice, readings) };
        });
        let way = ways[0];
        for (const other of ways) {
            if (other.same >= way.same + 2) way = other;
        }
        matches = way.same >= way.different;
        if (matches) {
            // Keep the votes the same way round as the picture
            votes.turned = way.turns;
            votes.dice = way.dice;
            votes.misses = 0;
            readings.forEach(({ letter, confidence }, i) => {
                const { sure, all } = votes.dice[i];
                all[letter] = (all[letter] || 0) + confidence;
                if (confidence >= SURE) sure[letter] = (sure[letter] || 0) + 1;
            });
        }
    }
    if (!matches) {
        votes.misses++;
        if (votes.misses > MISSES_ALLOWED) return addReadings(newVotes(n), n, readings);
    }
    return votes;
}

// The letter for a die, or null if it isn't certain yet
function settledLetter(die) {
    const letter = topLetter(die.sure);
    if (!letter) return null;
    const total = Object.values(die.sure).reduce((a, b) => a + b, 0);
    return die.sure[letter] >= VOTES_NEEDED && die.sure[letter] >= total * SHARE_NEEDED ? letter : null;
}

function bestGuess(die) {
    return topLetter(die.sure) || topLetter(die.all);
}

function isFinished(votes) {
    return votes.dice.every(settledLetter);
}

// For the tests, which run in Node
if (typeof module !== 'undefined') {
    module.exports = { newVotes, turnBoard, addReadings, settledLetter, bestGuess, isFinished };
}
