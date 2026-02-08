// Content script for extracting and solving Sudoku puzzles on livesudoku.com

console.log('Sudoku Solver content script loaded');

// Extract puzzle data from page globals
function extractPuzzleData() {
  return new Promise((resolve, reject) => {
    // Inject script into page context to access window globals
    const script = document.createElement('script');
    script.textContent = `
      (function() {
        try {
          // Read the global variables
          const fixedcells = window.fixedcells;
          const cellcontent = window.cellcontent;
          
          if (!fixedcells || !cellcontent) {
            throw new Error('Puzzle data not found');
          }
          
          // Send data back to content script
          document.dispatchEvent(new CustomEvent('sudoku-data', {
            detail: {
              fixedcells: Array.from(fixedcells),
              cellcontent: Array.from(cellcontent)
            }
          }));
        } catch (error) {
          document.dispatchEvent(new CustomEvent('sudoku-data-error', {
            detail: { error: error.message }
          }));
        }
      })();
    `;
    
    // Listen for the data
    const dataListener = (event) => {
      document.removeEventListener('sudoku-data', dataListener);
      document.removeEventListener('sudoku-data-error', errorListener);
      document.head.removeChild(script);
      resolve(event.detail);
    };
    
    const errorListener = (event) => {
      document.removeEventListener('sudoku-data', dataListener);
      document.removeEventListener('sudoku-data-error', errorListener);
      document.head.removeChild(script);
      reject(new Error(event.detail.error));
    };
    
    document.addEventListener('sudoku-data', dataListener);
    document.addEventListener('sudoku-data-error', errorListener);
    
    // Inject the script
    document.head.appendChild(script);
  });
}

// Convert flat arrays to 9x9 board
function convertToBoard(fixedcells, cellcontent) {
  const board = [];
  for (let row = 0; row < 9; row++) {
    const boardRow = [];
    for (let col = 0; col < 9; col++) {
      const index = row * 9 + col;
      // If it's a given (fixed), use the value, otherwise 0 for empty
      boardRow.push(fixedcells[index] === 1 ? cellcontent[index] : 0);
    }
    board.push(boardRow);
  }
  return board;
}

// Send board to solver server
async function solvePuzzle(board) {
  try {
    const response = await fetch('http://localhost:5555/solve', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({ board })
    });
    
    if (!response.ok) {
      throw new Error(`Server returned ${response.status}`);
    }
    
    return await response.json();
  } catch (error) {
    if (error.message.includes('Failed to fetch') || error.message.includes('NetworkError')) {
      throw new Error('Server not running - start solve_server.py first');
    }
    throw error;
  }
}

// Fill in the solution on the page
async function fillSolution(fixedcells, solution) {
  // Flatten the solution board
  const solutionFlat = solution.flat();
  
  // Find all empty cells and fill them one by one
  const emptyCells = [];
  for (let i = 0; i < 81; i++) {
    if (fixedcells[i] === 0) {
      emptyCells.push({ index: i, digit: solutionFlat[i] });
    }
  }
  
  console.log(`Filling ${emptyCells.length} empty cells`);
  
  // Fill cells with delay for visual effect
  for (const cell of emptyCells) {
    await new Promise(resolve => setTimeout(resolve, 100));
    
    // Inject script to set cell value and update display
    const script = document.createElement('script');
    script.textContent = `
      (function() {
        window.cellcontent[${cell.index}] = ${cell.digit};
        window.displaycell(${cell.index});
      })();
    `;
    document.head.appendChild(script);
    document.head.removeChild(script);
  }
}

// Main execution
(async function main() {
  try {
    // Notify popup we're solving
    chrome.runtime.sendMessage({ type: 'status', status: 'solving' });
    
    // Extract puzzle data
    console.log('Extracting puzzle data...');
    const { fixedcells, cellcontent } = await extractPuzzleData();
    console.log('Puzzle data extracted:', { fixedcells, cellcontent });
    
    // Convert to board format
    const board = convertToBoard(fixedcells, cellcontent);
    console.log('Board:', board);
    
    // Solve the puzzle
    console.log('Sending to solver...');
    const result = await solvePuzzle(board);
    console.log('Solver result:', result);
    
    if (!result.success) {
      console.error('Solver failed');
      chrome.runtime.sendMessage({ type: 'status', status: 'failed' });
      return;
    }
    
    // Fill in the solution
    console.log('Filling solution...');
    await fillSolution(fixedcells, result.solution);
    
    console.log('Puzzle solved!', result.stats);
    chrome.runtime.sendMessage({ type: 'status', status: 'solved' });
    
  } catch (error) {
    console.error('Error solving puzzle:', error);
    
    if (error.message.includes('Server not running')) {
      chrome.runtime.sendMessage({ type: 'status', status: 'server_error' });
    } else {
      chrome.runtime.sendMessage({ type: 'status', status: 'failed' });
    }
  }
})();
