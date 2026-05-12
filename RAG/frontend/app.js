const API_BASE = '';

let isLoading = false;

document.addEventListener('DOMContentLoaded', () => {
    loadDocCount();
});

async function loadDocCount() {
    try {
        const response = await fetch(`${API_BASE}/api/knowledge/count`);
        const data = await response.json();
        if (data.success) {
            document.getElementById('docCount').textContent = data.count;
        }
    } catch (error) {
        console.error('Failed to load doc count:', error);
    }
}

async function sendMessage(message) {
    if (isLoading || !message.trim()) return;

    isLoading = true;
    addUserMessage(message);
    const input = document.getElementById('chatInput');
    input.value = '';

    const loadingDiv = addBotMessage('思考中...');

    try {
        const response = await fetch(`${API_BASE}/api/chat`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message })
        });

        const data = await response.json();

        loadingDiv.remove();

        if (data.success) {
            addBotMessage(data.response);
        } else {
            addBotMessage('抱歉，发生了错误：' + (data.detail || data.message));
        }
    } catch (error) {
        loadingDiv.remove();
        addBotMessage('抱歉，无法连接到服务器。请确保后端服务已启动。\n错误信息：' + error.message);
    } finally {
        isLoading = false;
    }
}

function addUserMessage(message) {
    const chatMessages = document.getElementById('chatMessages');
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message user-message';
    messageDiv.innerHTML = `
        <div class="avatar">🧑</div>
        <div class="message-content">
            <p>${escapeHtml(message)}</p>
        </div>
    `;
    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function addBotMessage(message) {
    const chatMessages = document.getElementById('chatMessages');
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message bot-message';
    messageDiv.innerHTML = `
        <div class="avatar">🤖</div>
        <div class="message-content">
            <p>${formatMessage(message)}</p>
        </div>
    `;
    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return messageDiv;
}

function formatMessage(message) {
    return escapeHtml(message)
        .replace(/\n/g, '<br>')
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        .replace(/`(.*?)`/g, '<code>$1</code>');
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

document.getElementById('sendBtn').addEventListener('click', () => {
    const input = document.getElementById('chatInput');
    sendMessage(input.value);
});

document.getElementById('chatInput').addEventListener('keypress', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage(e.target.value);
    }
});

async function addStock() {
    const symbol = document.getElementById('stockSymbol').value.trim();
    if (!symbol) {
        alert('请输入股票代码');
        return;
    }

    showNotification('正在添加股票数据...', 'info');

    try {
        const response = await fetch(`${API_BASE}/api/stock/add`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ symbol })
        });

        const data = await response.json();

        if (data.success) {
            const result = data.result;
            showNotification(
                `添加成功！新增: ${result.documents_added}, 跳过重复: ${result.documents_skipped}`,
                'success'
            );
            loadDocCount();
            document.getElementById('stockSymbol').value = '';
        } else {
            showNotification('添加失败：' + (data.detail || data.message), 'error');
        }
    } catch (error) {
        showNotification('添加失败：' + error.message, 'error');
    }
}

async function addNews() {
    const symbol = document.getElementById('newsSymbol').value.trim();
    const days = parseInt(document.getElementById('newsDays').value) || 7;

    if (!symbol) {
        alert('请输入股票代码');
        return;
    }

    showNotification('正在添加新闻数据...', 'info');

    try {
        const response = await fetch(`${API_BASE}/api/news/add`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ symbol, days })
        });

        const data = await response.json();

        if (data.success) {
            const result = data.result;
            showNotification(
                `添加成功！新增: ${result.documents_added}, 跳过重复: ${result.documents_skipped}`,
                'success'
            );
            loadDocCount();
            document.getElementById('newsSymbol').value = '';
        } else {
            showNotification('添加失败：' + (data.detail || data.message), 'error');
        }
    } catch (error) {
        showNotification('添加失败：' + error.message, 'error');
    }
}

async function addMacro() {
    showNotification('正在添加宏观数据...', 'info');

    try {
        const response = await fetch(`${API_BASE}/api/macro/add`, {
            method: 'POST'
        });

        const data = await response.json();

        if (data.success) {
            const result = data.result;
            showNotification(
                `添加成功！新增: ${result.documents_added}, 跳过重复: ${result.documents_skipped}`,
                'success'
            );
            loadDocCount();
        } else {
            showNotification('添加失败：' + (data.detail || data.message), 'error');
        }
    } catch (error) {
        showNotification('添加失败：' + error.message, 'error');
    }
}

async function searchStock() {
    const keyword = document.getElementById('searchKeyword').value.trim();
    if (!keyword) {
        alert('请输入搜索关键词');
        return;
    }

    const searchResults = document.getElementById('searchResults');
    searchResults.innerHTML = '<div class="loading"></div>';

    try {
        const response = await fetch(`${API_BASE}/api/stock/search?keyword=${encodeURIComponent(keyword)}`);
        const data = await response.json();

        searchResults.innerHTML = '';

        if (data.success && data.results && data.results.length > 0) {
            data.results.forEach(stock => {
                const item = document.createElement('div');
                item.className = 'search-result-item';
                item.innerHTML = `
                    <span class="stock-code">${stock.code || stock.代码}</span>
                    <span class="stock-name">${stock.name || stock.名称}</span>
                    <div class="stock-price">
                        <div>现价: ${stock.price || stock.现价 || 'N/A'}</div>
                        <div style="color: ${(stock.change || stock.涨跌幅 || '').includes('-') ? '#d93025' : '#34a853'}">
                            ${stock.change || stock.涨跌幅 || 'N/A'}
                        </div>
                    </div>
                `;
                item.onclick = () => {
                    const code = stock.code || stock.代码;
                    sendMessage(`帮我分析一下 ${code} 这只股票`);
                };
                searchResults.appendChild(item);
            });
        } else {
            searchResults.innerHTML = '<div style="color: #5f6368; font-size: 13px;">未找到相关股票</div>';
        }
    } catch (error) {
        searchResults.innerHTML = '<div class="error-message">搜索失败：' + error.message + '</div>';
    }
}

async function quickAction(action) {
    const input = document.getElementById('chatInput');
    input.value = action;
    sendMessage(action);
}

function showNotification(message, type) {
    const existing = document.querySelector('.notification');
    if (existing) existing.remove();

    const notification = document.createElement('div');
    notification.className = `notification ${type}-message`;
    notification.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        padding: 12px 20px;
        background: ${type === 'success' ? '#34a853' : type === 'error' ? '#d93025' : '#1a73e8'};
        color: white;
        border-radius: 8px;
        font-size: 14px;
        z-index: 1000;
        animation: fadeIn 0.3s ease;
    `;
    notification.textContent = message;
    document.body.appendChild(notification);

    setTimeout(() => {
        notification.remove();
    }, 3000);
}
