// Content script - orchestrates extraction, solving, and filling
// Cannot access page JS globals directly, so delegates to page_script.js via messaging

console.log('Sudoku Solver content script loaded');

// Listen for data from the page script (injected into MAIN world)
window.addEventListener('message', async (event) => {
  if (event.data?.type !== 'sudoku-extracted') return;

  const { fixedcells, cellcontent, error } = event.data;

  if (error) {
    console.log('No puzzle on this page:', error);
    chrome.runtime.sendMessage({ type: 'status', status: 'no_puzzle' });
    return;
  }

  console.log('Puzzle extracted, empty cells:', fixedcells.filter(x => x === 0).length);

  // Convert flat arrays to 9x9 board
  const board = [];
  for (let row = 0; row < 9; row++) {
    const boardRow = [];
    for (let col = 0; col < 9; col++) {
      const index = row * 9 + col;
      boardRow.push(fixedcells[index] === 1 ? cellcontent[index] : 0);
    }
    board.push(boardRow);
  }

  console.log('Board:', board);

  // Send to solver
  try {
    chrome.runtime.sendMessage({ type: 'status', status: 'solving' });

    console.log('Sending to solver...');
    const response = await fetch('http://localhost:5555/solve', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ board })
    });

    if (!response.ok) throw new Error(`Server returned ${response.status}`);

    const result = await response.json();
    console.log('Solver result:', result);

    if (!result.success) {
      console.error('Solver failed');
      chrome.runtime.sendMessage({ type: 'status', status: 'failed' });
      return;
    }

    // Send solution back to page script to fill in
    window.postMessage({
      type: 'sudoku-fill',
      solution: result.solution,
      fixedcells: fixedcells
    }, '*');

    console.log('Puzzle solved!', result.stats);
    chrome.runtime.sendMessage({ type: 'status', status: 'solved' });

  } catch (error) {
    console.error('Error:', error);
    if (error.message.includes('Failed to fetch') || error.message.includes('NetworkError')) {
      chrome.runtime.sendMessage({ type: 'status', status: 'server_error' });
    } else {
      chrome.runtime.sendMessage({ type: 'status', status: 'failed' });
    }
  }
});

// Trigger extraction
window.postMessage({ type: 'sudoku-extract' }, '*');
