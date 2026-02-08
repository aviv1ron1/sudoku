// DOM elements
const toggleButton = document.getElementById('toggleButton');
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
      case 'server_error':
        setStatus('Server not running - start solve_server.py first', 'failed');
        break;
    }
  }
});

toggleButton.addEventListener('click', async () => {
  const difficulty = difficultySelect.value;
  const url = `https://www.livesudoku.com/he/sudoku/${difficulty}`;

  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });

  setStatus('Loading puzzle...', 'loading');

  // Delegate to background worker (survives popup closing)
  chrome.runtime.sendMessage({
    type: 'start_solving',
    tabId: tab.id,
    url: url
  });
});

setStatus('Idle', '');
