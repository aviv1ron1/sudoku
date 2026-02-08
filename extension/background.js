// Background service worker - handles navigation and content script injection

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type === 'start_solving') {
    const { tabId, url } = message;

    chrome.tabs.update(tabId, { url: url });

    chrome.tabs.onUpdated.addListener(function listener(updatedTabId, changeInfo) {
      if (updatedTabId === tabId && changeInfo.status === 'complete') {
        chrome.tabs.onUpdated.removeListener(listener);

        // Wait for page JS to initialize
        setTimeout(async () => {
          try {
            // First inject page_script.js into MAIN world (access to page globals)
            await chrome.scripting.executeScript({
              target: { tabId: tabId },
              files: ['page_script.js'],
              world: 'MAIN'
            });

            // Then inject content.js into ISOLATED world (access to chrome APIs)
            await chrome.scripting.executeScript({
              target: { tabId: tabId },
              files: ['content.js']
            });
          } catch (error) {
            console.error('Failed to inject scripts:', error);
          }
        }, 2000);
      }
    });
  }
});
