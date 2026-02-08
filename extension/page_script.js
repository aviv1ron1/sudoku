// Runs in MAIN world - has access to page JS globals (fixedcells, cellcontent, displaycell)

window.addEventListener('message', (event) => {
  if (event.data?.type === 'sudoku-extract') {
    try {
      const fixedcells = window.fixedcells;
      const cellcontent = window.cellcontent;

      if (!fixedcells || !cellcontent) {
        window.postMessage({ type: 'sudoku-extracted', error: 'Puzzle data not found on page' }, '*');
        return;
      }

      // cellcontent entries are either 0 (empty) or arrays where first element is the digit string
      const digits = Array.from(cellcontent).map(cell => {
        if (Array.isArray(cell)) return parseInt(cell[0], 10) || 0;
        if (typeof cell === 'string') return parseInt(cell, 10) || 0;
        return cell || 0;
      });

      window.postMessage({
        type: 'sudoku-extracted',
        fixedcells: Array.from(fixedcells),
        cellcontent: digits
      }, '*');
    } catch (e) {
      window.postMessage({ type: 'sudoku-extracted', error: e.message }, '*');
    }
  }

  if (event.data?.type === 'sudoku-fill') {
    const solutionFlat = event.data.solution.flat();
    const fixedcells = event.data.fixedcells;

    const emptyCells = [];
    for (let i = 0; i < 81; i++) {
      if (fixedcells[i] === 0) {
        emptyCells.push({ index: i, digit: solutionFlat[i] });
      }
    }

    // Fill cells one at a time with delay
    // cellcontent[i] is an array: [digit, pm1, pm2, ..., pm9, flag]
    // Set index 0 to the digit and clear pencil marks
    let delay = 0;
    for (const cell of emptyCells) {
      setTimeout(() => {
        if (!Array.isArray(window.cellcontent[cell.index])) {
          window.cellcontent[cell.index] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        }
        window.cellcontent[cell.index][0] = String(cell.digit);
        for (let p = 1; p <= 9; p++) {
          window.cellcontent[cell.index][p] = 0;
        }
        window.cellcontent[cell.index][10] = 1;
        window.displaycell(cell.index);
      }, delay);
      delay += 100;
    }
  }
});
