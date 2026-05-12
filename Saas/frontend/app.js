const API_BASE = '';

let isLoading = false;

document.addEventListener('DOMContentLoaded', () => {
    loadStats();
});

async function loadStats() {
    try {
        const response = await fetch(`${API_BASE}/api/stats`);
        const data = await response.json();
        if (data.success) {
            document.getElementById('templatesCount').textContent = data.stats.templates_count;
            document.getElementById('casesCount').textContent = data.stats.cases_count;
        }
    } catch (error) {
        console.error('Failed to load stats:', error);
    }
}

async function sendMessage(message) {
    if (isLoading || !message.trim()) return;

    isLoading = true;
    addUserMessage(message);
    const input = document.getElementById('chatInput');
    input.value = '';

    const loadingDiv = addBotMessage('🍷 思考中，请稍候...');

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
        <div class="avatar">🍷</div>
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

function quickSearch(keyword) {
    sendMessage(`帮我搜索关于"${keyword}"的相关内容`);
}

async function showAdCopyGenerator() {
    const modalBody = document.getElementById('modalBody');
    modalBody.innerHTML = `
        <h2>📝 生成广告文案</h2>
        <form onsubmit="generateAdCopy(event)">
            <div class="form-group">
                <label>产品名称</label>
                <input type="text" id="productName" placeholder="例如：人头马XO干邑" required>
            </div>
            <div class="form-group">
                <label>风格要求</label>
                <select id="style">
                    <option value="高端奢华">高端奢华</option>
                    <option value="送礼场景">送礼场景</option>
                    <option value="派对狂欢">派对狂欢</option>
                    <option value="健康生活">健康生活</option>
                    <option value="商务宴请">商务宴请</option>
                </select>
            </div>
            <div class="form-group">
                <label>目标人群</label>
                <input type="text" id="targetAudience" placeholder="例如：25-45岁商务人士" value="25-45岁商务人士">
            </div>
            <button type="submit" class="btn-primary">生成文案</button>
        </form>
        <div id="adCopyResult" class="result-area"></div>
    `;
    document.getElementById('modal').style.display = 'flex';
}

async function generateAdCopy(event) {
    event.preventDefault();
    const productName = document.getElementById('productName').value;
    const style = document.getElementById('style').value;
    const targetAudience = document.getElementById('targetAudience').value;

    const resultDiv = document.getElementById('adCopyResult');
    resultDiv.innerHTML = '<p>🍷 生成中，请稍候...</p>';

    try {
        const response = await fetch(`${API_BASE}/api/ad/copy`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ product_name: productName, style, target_audience: targetAudience })
        });
        const data = await response.json();

        if (data.success) {
            resultDiv.innerHTML = `<div class="result-content">${formatMessage(data.result)}</div>`;
        } else {
            resultDiv.innerHTML = '<p class="error">生成失败：' + (data.detail || data.message) + '</p>';
        }
    } catch (error) {
        resultDiv.innerHTML = '<p class="error">请求失败：' + error.message + '</p>';
    }
}

async function showSloganGenerator() {
    const modalBody = document.getElementById('modalBody');
    modalBody.innerHTML = `
        <h2>✍️ 生成广告标语</h2>
        <form onsubmit="generateSlogan(event)">
            <div class="form-group">
                <label>品牌名称</label>
                <input type="text" id="brandName" placeholder="例如：人头马" required>
            </div>
            <div class="form-group">
                <label>产品类型</label>
                <select id="productType">
                    <option value="洋酒">洋酒（通用）</option>
                    <option value="干邑白兰地">干邑白兰地</option>
                    <option value="威士忌">威士忌</option>
                    <option value="伏特加">伏特加</option>
                    <option value="金酒">金酒</option>
                    <option value="朗姆酒">朗姆酒</option>
                    <option value="香槟">香槟</option>
                </select>
            </div>
            <button type="submit" class="btn-primary">生成标语</button>
        </form>
        <div id="sloganResult" class="result-area"></div>
    `;
    document.getElementById('modal').style.display = 'flex';
}

async function generateSlogan(event) {
    event.preventDefault();
    const brandName = document.getElementById('brandName').value;
    const productType = document.getElementById('productType').value;

    const resultDiv = document.getElementById('sloganResult');
    resultDiv.innerHTML = '<p>✍️ 生成中，请稍候...</p>';

    try {
        const response = await fetch(`${API_BASE}/api/slogan`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ brand_name: brandName, product_type: productType })
        });
        const data = await response.json();

        if (data.success) {
            resultDiv.innerHTML = `<div class="result-content">${formatMessage(data.result)}</div>`;
        } else {
            resultDiv.innerHTML = '<p class="error">生成失败：' + (data.detail || data.message) + '</p>';
        }
    } catch (error) {
        resultDiv.innerHTML = '<p class="error">请求失败：' + error.message + '</p>';
    }
}

function closeModal() {
    document.getElementById('modal').style.display = 'none';
}

window.onclick = function(event) {
    const modal = document.getElementById('modal');
    if (event.target === modal) {
        modal.style.display = 'none';
    }
}
