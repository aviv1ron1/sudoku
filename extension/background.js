// Background service worker - handles navigation and content script injection

async function injectSolver(tabId) {
  try {
    await chrome.scripting.executeScript({
      target: { tabId },
      files: ['page_script.js'],
      world: 'MAIN'
    });
    await chrome.scripting.executeScript({
      target: { tabId },
      files: ['content.js']
    });
  } catch (error) {
    console.error('Failed to inject scripts:', error);
  }
}

chrome.runtime.onMessage.addListener((message) => {
  if (message.type === 'browse') {
    const { tabId, url } = message;

    chrome.tabs.update(tabId, { url });

    chrome.tabs.onUpdated.addListener(function listener(updatedTabId, changeInfo) {
      if (updatedTabId === tabId && changeInfo.status === 'complete') {
        chrome.tabs.onUpdated.removeListener(listener);
        // Wait for page JS globals to initialize
        setTimeout(() => injectSolver(tabId), 2000);
      }
    });
  }

  if (message.type === 'solve') {
    injectSolver(message.tabId);
  }
});
