// Content script for extracting and solving Sudoku puzzles on livesudoku.com

(async function() {
  try {
    // Step 1: Extract puzzle data from page
    const puzzleData = await extractPuzzleData();
    
    if (!puzzleData) {
      sendStatus('Failed to extract puzzle data', 'error');
      sendComplete(false);
      return;
    }
    
    // Step 2: Convert to 9x9 board format
    const board = convertToBoard(puzzleData.fixedcells, puzzleData.cellcontent);
    
    // Step 3: Send to solver
    sendStatus('Sending to solver...', 'solving');
    
    let response;
    try {
      response = await fetch('http://localhost:5555/solve', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({ board })
      });
    } catch (error) {
      sendStatus('Server not running - start solve_server.py first', 'error');
      sendComplete(false);
      return;
    }
    
    const result = await response.json();
    
    if (!result.success) {
      sendStatus('Solver failed to find solution', 'error');
      sendComplete(false);
      return;
    }
    
    // Step 4: Fill in the solution
    sendStatus('Filling in solution...', 'solving');
    await fillSolution(puzzleData.fixedcells, result.solution);
    
    sendStatus('Solved!', 'success');
    sendComplete(true);
    
  } catch (error) {
    console.error('Content script error:', error);
    sendStatus('Error: ' + error.message, 'error');
    sendComplete(false);
  }
})();

// Extract puzzle data from page globals using postMessage technique
function extractPuzzleData() {
  return new Promise((resolve, reject) => {
    // Inject script to access page globals
    const script = document.createElement('script');
    script.textContent = `
      (function() {
        try {
          if (typeof fixedcells === 'undefined' || typeof cellcontent === 'undefined') {
            document.dispatchEvent(new CustomEvent('sudoku-data', { 
              detail: { error: 'Puzzle data not found' } 
            }));
            return;
          }
          
          document.dispatchEvent(new CustomEvent('sudoku-data', { 
            detail: { 
              fixedcells: fixedcells.slice(), 
              cellcontent: cellcontent.slice() 
            } 
          }));
        } catch (error) {
          document.dispatchEvent(new CustomEvent('sudoku-data', { 
            detail: { error: error.message } 
          }));
        }
      })();
    `;
    
    // Listen for the data
    const listener = (event) => {
      document.removeEventListener('sudoku-data', listener);
      document.head.removeChild(script);
      
      if (event.detail.error) {
        reject(new Error(event.detail.error));
      } else {
        resolve(event.detail);
      }
    };
    
    document.addEventListener('sudoku-data', listener);
    
    // Inject the script
    document.head.appendChild(script);
    
    // Timeout after 5 seconds
    setTimeout(() => {
      document.removeEventListener('sudoku-data', listener);
      if (document.head.contains(script)) {
        document.head.removeChild(script);
      }
      reject(new Error('Timeout extracting puzzle data'));
    }, 5000);
  });
}

// Convert flat arrays to 9x9 board
function convertToBoard(fixedcells, cellcontent) {
  const board = [];
  for (let row = 0; row < 9; row++) {
    const boardRow = [];
    for (let col = 0; col < 9; col++) {
      const index = row * 9 + col;
      // If it's a given (fixed), use the value, otherwise 0
      boardRow.push(fixedcells[index] === 1 ? cellcontent[index] : 0);
    }
    board.push(boardRow);
  }
  return board;
}

// Fill in the solution with visual delay
async function fillSolution(fixedcells, solution) {
  // Collect all cells to fill
  const cellsToFill = [];
  for (let row = 0; row < 9; row++) {
    for (let col = 0; col < 9; col++) {
      const index = row * 9 + col;
      if (fixedcells[index] === 0) {
        // Empty cell - needs to be filled
        cellsToFill.push({
          index,
          digit: solution[row][col]
        });
      }
    }
  }
  
  // Fill cells one at a time with delay
  for (const cell of cellsToFill) {
    await fillCell(cell.index, cell.digit);
    await sleep(100); // 100ms delay between cells
  }
}

// Fill a single cell
function fillCell(index, digit) {
  return new Promise((resolve) => {
    const script = document.createElement('script');
    script.textContent = `
      (function() {
        try {
          cellcontent[${index}] = ${digit};
          displaycell(${index});
        } catch (error) {
          console.error('Error filling cell:', error);
        }
      })();
    `;
    document.head.appendChild(script);
    document.head.removeChild(script);
    resolve();
  });
}

// Utility: sleep
function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

// Send status update to popup
function sendStatus(message, statusType) {
  chrome.runtime.sendMessage({
    type: 'status',
    message,
    statusType
  });
}

// Send completion message to popup
function sendComplete(success) {
  chrome.runtime.sendMessage({
    type: 'complete',
    success
  });
}
