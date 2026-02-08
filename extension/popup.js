// State management
let isActive = false;
let currentTabId = null;

// DOM elements
const toggleButton = document.getElementById('toggleButton');
const difficultySelect = document.getElementById('difficulty');
const statusDiv = document.getElementById('status');

// Update status display
function setStatus(message, type = 'idle') {
  statusDiv.textContent = message;
  statusDiv.className = type;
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

// Handle toggle button click
toggleButton.addEventListener('click', async () => {
  if (isActive) {
    // Stop solving
    setButtonState(false);
    setStatus('Idle', 'idle');
    currentTabId = null;
  } else {
    // Start solving
    const difficulty = difficultySelect.value;
    
    try {
      setButtonState(true);
      setStatus('Loading puzzle...', 'solving');
      
      // Get current tab
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      currentTabId = tab.id;
      
      // Navigate to puzzle page
      const url = `https://www.livesudoku.com/he/sudoku/${difficulty}`;
      await chrome.tabs.update(tab.id, { url });
      
      // Wait for navigation to complete
      await new Promise(resolve => {
        const listener = (tabId, changeInfo) => {
          if (tabId === currentTabId && changeInfo.status === 'complete') {
            chrome.tabs.onUpdated.removeListener(listener);
            resolve();
          }
        };
        chrome.tabs.onUpdated.addListener(listener);
      });
      
      // Wait 2 seconds for page to fully load
      await new Promise(resolve => setTimeout(resolve, 2000));
      
      // Check if still active (user might have clicked Stop)
      if (!isActive) {
        return;
      }
      
      setStatus('Solving...', 'solving');
      
      // Inject content script
      await chrome.scripting.executeScript({
        target: { tabId: currentTabId },
        files: ['content.js']
      });
      
    } catch (error) {
      console.error('Error:', error);
      setStatus('Error: ' + error.message, 'error');
      setButtonState(false);
    }
  }
});

// Listen for messages from content script
chrome.runtime.onMessage.addListener((message, sender) => {
  if (sender.tab && sender.tab.id === currentTabId) {
    if (message.type === 'status') {
      setStatus(message.message, message.statusType || 'solving');
    } else if (message.type === 'complete') {
      setStatus(message.success ? 'Solved!' : 'Failed', message.success ? 'success' : 'error');
      setButtonState(false);
    }
  }
});
