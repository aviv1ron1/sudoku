// DOM elements
const browseButton = document.getElementById('browseButton');
const solveButton = document.getElementById('solveButton');
const difficultySelect = document.getElementById('difficulty');
const statusDiv = document.getElementById('status');

function setStatus(message, className = '') {
  statusDiv.textContent = message;
  statusDiv.className = className;
}

// Listen for status updates from content script (via background)
chrome.runtime.onMessage.addListener((message) => {
  if (message.type === 'status') {
    switch (message.status) {
      case 'solving':
        setStatus('Solving...', 'solving');
        break;
      case 'solved':
        setStatus('Solved!', 'solved');
        break;
      case 'failed':
        setStatus('Failed', 'failed');
        break;
      case 'no_puzzle':
        setStatus('No puzzle found on page', '');
        break;
      case 'server_error':
        setStatus('Server not running - start solve_server.py first', 'failed');
        break;
    }
  }
});

// Browse: navigate to a new puzzle URL
browseButton.addEventListener('click', async () => {
  const difficulty = difficultySelect.value;
  const url = `https://www.livesudoku.com/he/sudoku/${difficulty}`;

  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });

  setStatus('Loading puzzle...', 'loading');

  chrome.runtime.sendMessage({
    type: 'browse',
    tabId: tab.id,
    url: url
  });
});

// Solve: solve the puzzle on the current page
solveButton.addEventListener('click', async () => {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });

  setStatus('Solving...', 'solving');

  chrome.runtime.sendMessage({
    type: 'solve',
    tabId: tab.id
  });
});

setStatus('Idle', '');
