// State management
let isActive = false;
let currentTabId = null;

// DOM elements
const toggleButton = document.getElementById('toggleButton');
const difficultySelect = document.getElementById('difficulty');
const statusDiv = document.getElementById('status');

// Update status display
function setStatus(message, className = '') {
  statusDiv.textContent = message;
  statusDiv.className = className;
}

// Update button state
function setButtonState(active) {
  isActive = active;
  if (active) {
    toggleButton.textContent = 'Stop';
    toggleButton.classList.add('stop');
  } else {
    toggleButton.textContent = 'Start';
    toggleButton.classList.remove('stop');
  }
}

// Handle messages from content script
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type === 'status') {
    switch (message.status) {
      case 'solving':
        setStatus('Solving...', 'solving');
        break;
      case 'solved':
        setStatus('Solved!', 'solved');
        setButtonState(false);
        break;
      case 'failed':
        setStatus('Failed', 'failed');
        setButtonState(false);
        break;
      case 'server_error':
        setStatus('Server not running - start solve_server.py first', 'failed');
        setButtonState(false);
        break;
    }
  }
});

// Start solving
async function startSolving() {
  const difficulty = difficultySelect.value;
  const url = `https://www.livesudoku.com/he/sudoku/${difficulty}`;
  
  try {
    // Get current tab
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    currentTabId = tab.id;
    
    // Update UI
    setButtonState(true);
    setStatus('Loading puzzle...', 'loading');
    
    // Navigate to puzzle page
    await chrome.tabs.update(currentTabId, { url: url });
    
    // Wait for navigation to complete
    chrome.tabs.onUpdated.addListener(function listener(tabId, changeInfo) {
      if (tabId === currentTabId && changeInfo.status === 'complete') {
        chrome.tabs.onUpdated.removeListener(listener);
        
        // Wait 2 seconds for page to fully load
        setTimeout(async () => {
          if (!isActive) return; // Check if user clicked Stop
          
          try {
            // Inject content script
            await chrome.scripting.executeScript({
              target: { tabId: currentTabId },
              files: ['content.js']
            });
          } catch (error) {
            console.error('Failed to inject content script:', error);
            setStatus('Failed to inject script', 'failed');
            setButtonState(false);
          }
        }, 2000);
      }
    });
    
  } catch (error) {
    console.error('Error starting solver:', error);
    setStatus('Failed', 'failed');
    setButtonState(false);
  }
}

// Stop solving
function stopSolving() {
  setButtonState(false);
  setStatus('Idle', '');
  currentTabId = null;
}

// Toggle button click handler
toggleButton.addEventListener('click', () => {
  if (isActive) {
    stopSolving();
  } else {
    startSolving();
  }
});

// Initialize
setStatus('Idle', '');
