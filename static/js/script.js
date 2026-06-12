document.addEventListener('DOMContentLoaded', () => {

    // ── DOM References ──────────────────────────────────────────────
    const sidebar       = document.getElementById('sidebar');
    const sidebarToggle = document.getElementById('sidebar-toggle');
    const mainWrapper   = document.querySelector('.main-wrapper');
    const themeToggle   = document.getElementById('theme-toggle');
    const themeIcon     = document.getElementById('theme-icon');
    const topbarTime    = document.getElementById('topbar-time');
    const navItems      = document.querySelectorAll('.nav-item');
    const tabPanels     = document.querySelectorAll('.tab-panel');
    const pageHeading   = document.getElementById('page-heading');
    const breadcrumb    = document.getElementById('page-breadcrumb-active');

    const form          = document.getElementById('prediction-form');
    const submitBtn     = document.getElementById('submit-btn');
    const submitText    = document.getElementById('submit-text');
    const resultIdle    = document.getElementById('result-idle');
    const resultOutput  = document.getElementById('result-output');
    const resultBadge   = document.getElementById('result-badge');
    const resultIcon    = document.getElementById('result-icon');
    const resultTitle   = document.getElementById('result-title');
    const resultSubtitle= document.getElementById('result-subtitle');
    const resultMessage = document.getElementById('result-message');
    const resultParams  = document.getElementById('result-params');
    const confValue     = document.getElementById('confidence-value');
    const confFill      = document.getElementById('confidence-fill');
    const resetBtn      = document.getElementById('reset-btn');

    const gaugeArc      = document.getElementById('gauge-arc');
    const gaugeNeedle   = document.getElementById('gauge-needle');
    const gaugeValue    = document.getElementById('gauge-value');

    // ── Theme ───────────────────────────────────────────────────────
    const saved = localStorage.getItem('dp-theme') || 'dark';
    applyTheme(saved);

    themeToggle.addEventListener('click', () => {
        const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
        applyTheme(isDark ? 'light' : 'dark');
    });

    function applyTheme(theme) {
        document.documentElement.setAttribute('data-theme', theme);
        localStorage.setItem('dp-theme', theme);
        if (theme === 'dark') {
            themeIcon.className = 'ri-moon-fill';
        } else {
            themeIcon.className = 'ri-sun-fill';
        }
    }

    // ── Live Clock ──────────────────────────────────────────────────
    function updateClock() {
        const now = new Date();
        topbarTime.textContent = now.toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit' });
    }
    updateClock();
    setInterval(updateClock, 1000);

    // ── Notifications ────────────────────────────────────────────────
    const notifBtn   = document.getElementById('notif-btn');
    const notifPanel = document.getElementById('notif-panel');
    const notifDot   = document.getElementById('notif-dot');
    const notifClearBtn  = document.getElementById('notif-clear-btn');
    const notifList  = document.getElementById('notif-list');

    let notifOpen = false;

    function toggleNotifPanel() {
        notifOpen = !notifOpen;
        notifPanel.classList.toggle('open', notifOpen);
    }

    notifBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        toggleNotifPanel();
    });

    // Close when clicking outside
    document.addEventListener('click', (e) => {
        if (notifOpen && !notifPanel.contains(e.target) && e.target !== notifBtn) {
            notifOpen = false;
            notifPanel.classList.remove('open');
        }
    });

    // Mark individual item as read on click
    notifList.querySelectorAll('.notif-item').forEach(item => {
        item.addEventListener('click', () => {
            item.classList.remove('unread');
            updateNotifDot();
        });
    });

    // Mark all read
    notifClearBtn.addEventListener('click', () => {
        notifList.querySelectorAll('.notif-item.unread').forEach(el => el.classList.remove('unread'));
        updateNotifDot();
    });

    // "View all alerts" scrolls to history tab
    document.getElementById('notif-view-all').addEventListener('click', () => {
        switchTab('history');
        notifOpen = false;
        notifPanel.classList.remove('open');
    });

    function updateNotifDot() {
        const hasUnread = notifList.querySelectorAll('.notif-item.unread').length > 0;
        notifDot.classList.toggle('hidden', !hasUnread);
    }

    // Add a new notification dynamically when a prediction is made
    function addPredictionNotif(resultText, isHighRisk) {
        const item = document.createElement('div');
        item.className = 'notif-item unread';
        item.innerHTML = `
            <div class="notif-item-icon" style="background:${isHighRisk ? 'rgba(244,63,94,0.12)' : 'rgba(16,185,129,0.12)'};color:${isHighRisk ? 'var(--rose)' : 'var(--teal)'}">
                <i class="ri-stethoscope-line"></i>
            </div>
            <div class="notif-item-body">
                <p class="notif-item-title">New Prediction Result</p>
                <p class="notif-item-desc">${resultText}</p>
                <span class="notif-item-time">Just now</span>
            </div>`;
        item.addEventListener('click', () => { item.classList.remove('unread'); updateNotifDot(); });
        notifList.prepend(item);
        notifDot.classList.remove('hidden');
    }
    // Expose globally so prediction handler can call it
    window.addPredictionNotif = addPredictionNotif;

    // ── Sidebar Toggle ──────────────────────────────────────────────
    const sidebarOverlay = document.getElementById('sidebar-overlay');
    let sidebarOpen = window.innerWidth > 900;
    syncSidebar();

    sidebarToggle.addEventListener('click', () => {
        sidebarOpen = !sidebarOpen;
        syncSidebar();
    });

    sidebarOverlay.addEventListener('click', () => {
        sidebarOpen = false;
        syncSidebar();
    });

    function syncSidebar() {
        const isMobile = window.innerWidth <= 900;
        if (isMobile) {
            sidebar.classList.toggle('open', sidebarOpen);
            sidebar.classList.remove('collapsed');
            mainWrapper.classList.remove('expanded');
            sidebarOverlay.classList.toggle('active', sidebarOpen);
        } else {
            sidebar.classList.remove('open');
            sidebarOverlay.classList.remove('active');
            sidebar.classList.toggle('collapsed', !sidebarOpen);
            mainWrapper.classList.toggle('expanded', !sidebarOpen);
        }
    }

    window.addEventListener('resize', () => {
        sidebarOpen = window.innerWidth > 900;
        syncSidebar();
    });

    // ── Tab Navigation ──────────────────────────────────────────────
    const tabMeta = {
        dashboard: { heading: 'Dashboard',   bread: 'Overview' },
        analyze:   { heading: 'Analyze',     bread: 'Run Analysis' },
        history:   { heading: 'History',     bread: 'Past Records' },
        about:     { heading: 'About',       bread: 'Information' },
    };
    const mobileNavBtns = document.querySelectorAll('.mobile-nav-btn');

    // Sidebar nav clicks
    navItems.forEach(item => {
        item.addEventListener('click', e => {
            e.preventDefault();
            switchTab(item.dataset.tab);
            if (window.innerWidth <= 900) { sidebarOpen = false; syncSidebar(); }
        });
    });

    // Mobile bottom nav clicks
    mobileNavBtns.forEach(btn => {
        btn.addEventListener('click', () => switchTab(btn.dataset.tab));
    });

    function switchTab(tab) {
        navItems.forEach(n => n.classList.toggle('active', n.dataset.tab === tab));
        mobileNavBtns.forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
        tabPanels.forEach(p => p.classList.toggle('active', p.id === `tab-${tab}`));
        const meta = tabMeta[tab] || { heading: tab, bread: tab };
        pageHeading.textContent = meta.heading;
        breadcrumb.textContent  = meta.bread;
    }

    // ── Animated Counters (Dashboard stat cards) ────────────────────
    function animateCounter(el) {
        const target = parseInt(el.dataset.target, 10);
        const duration = 1200;
        const start = performance.now();
        function step(now) {
            const progress = Math.min((now - start) / duration, 1);
            const eased = 1 - Math.pow(1 - progress, 3);
            el.textContent = Math.round(eased * target);
            if (progress < 1) requestAnimationFrame(step);
        }
        requestAnimationFrame(step);
    }

    const counterObserver = new IntersectionObserver(entries => {
        entries.forEach(e => {
            if (e.isIntersecting) {
                animateCounter(e.target);
                counterObserver.unobserve(e.target);
            }
        });
    }, { threshold: 0.3 });

    document.querySelectorAll('.counter').forEach(el => counterObserver.observe(el));

    // Animate reference bars on scroll
    const refObserver = new IntersectionObserver(entries => {
        entries.forEach(e => {
            if (e.isIntersecting) {
                e.target.querySelectorAll('.ref-fill').forEach(fill => {
                    const w = fill.style.width;
                    fill.style.width = '0%';
                    setTimeout(() => { fill.style.width = w; }, 100);
                });
                refObserver.unobserve(e.target);
            }
        });
    }, { threshold: 0.3 });

    const refCard = document.querySelector('.card-reference');
    if (refCard) refObserver.observe(refCard);

    // ── Gauge Helper ────────────────────────────────────────────────
    // arc total length ≈ 251.2 (half-circle of r=80)
    const ARC_LEN = 251.2;

    function setGauge(pct) {
        // pct: 0–100
        const offset = ARC_LEN - (pct / 100) * ARC_LEN;
        gaugeArc.style.strokeDashoffset = offset;

        // Needle: rotate from -90deg (left) to +90deg (right)
        const angle = -90 + (pct / 100) * 180;
        gaugeNeedle.style.transform = `rotate(${angle}deg)`;
        gaugeValue.textContent = pct < 40 ? 'Low' : pct < 70 ? 'Medium' : 'High';
    }

    // Reset gauge to zero on load
    gaugeArc.style.strokeDashoffset = ARC_LEN;

    // ── Form Submission ─────────────────────────────────────────────
    form.addEventListener('submit', async e => {
        e.preventDefault();

        // Gather values
        const data = {
            pregnancies:    parseFloat(form.pregnancies.value),
            glucose:        parseFloat(form.glucose.value),
            blood_pressure: parseFloat(form.blood_pressure.value),
            skin_thickness: parseFloat(form.skin_thickness.value),
            insulin:        parseFloat(form.insulin.value),
            bmi:            parseFloat(form.bmi.value),
            dpf:            parseFloat(form.dpf.value),
            age:            parseFloat(form.age.value),
        };

        // UI → loading state
        submitBtn.disabled = true;
        submitText.textContent = 'Processing...';
        submitBtn.querySelector('i').className = 'ri-loader-4-line spin';
        resultIdle.classList.add('hidden');
        resultOutput.classList.add('hidden');

        try {
            const res  = await fetch('/predict', {
                method:  'POST',
                headers: { 'Content-Type': 'application/json' },
                body:    JSON.stringify(data),
            });
            if (!res.ok) throw new Error('Server error');
            const json = await res.json();

            if (json.status === 'success') {
                displayResult(json, data);
            } else {
                displayError(json.message || 'Unknown error');
            }

        } catch (err) {
            displayError('Could not reach the prediction server. Make sure app.py is running.');
        } finally {
            submitBtn.disabled = false;
            submitText.textContent = 'Run Analysis';
            submitBtn.querySelector('i').className = 'ri-cpu-line';
        }
    });

    // ── Display Result ──────────────────────────────────────────────
    function displayResult(data, inputs) {
        const isHigh = data.prediction === 1;
        const pct    = parseFloat(data.confidence);  // e.g. "82.5%"
        const numPct = parseFloat(pct) || 0;

        // Badge
        resultBadge.className = `result-badge ${isHigh ? 'danger' : 'success'}`;
        resultIcon.className  = isHigh ? 'ri-error-warning-fill' : 'ri-checkbox-circle-fill';

        // Text
        resultTitle.textContent    = isHigh ? 'High Risk Detected' : 'Low Risk Indicated';
        resultTitle.style.color    = isHigh ? 'var(--rose)' : 'var(--teal)';
        resultSubtitle.textContent = `AI Prediction • ${new Date().toLocaleString('en-IN', {dateStyle:'medium',timeStyle:'short'})}`;
        resultMessage.textContent  = isHigh
            ? 'Based on the provided parameters, our model indicates a high probability of diabetes. Please consult a qualified healthcare professional for a thorough evaluation.'
            : 'Based on the provided parameters, our model indicates a low probability of diabetes. Continue maintaining a healthy lifestyle and schedule regular check-ups.';

        // Confidence bar
        confValue.textContent = data.confidence;
        confFill.className    = `confidence-fill ${isHigh ? 'danger' : 'success'}`;
        confFill.style.width  = '0%';
        setTimeout(() => { confFill.style.width = data.confidence; }, 80);

        // Input chips
        const labels = {
            pregnancies: 'Pregnancies', glucose: 'Glucose', blood_pressure: 'BP',
            skin_thickness: 'Skin Thickness', insulin: 'Insulin', bmi: 'BMI',
            dpf: 'Pedigree Fn', age: 'Age',
        };
        resultParams.innerHTML = Object.entries(inputs).map(([k, v]) =>
            `<div class="param-chip"><strong>${labels[k] || k}</strong>${v}</div>`
        ).join('');

        // Update dashboard gauge
        const gaugeScore = isHigh ? Math.round(50 + numPct * 0.5) : Math.round(numPct * 0.45);
        setTimeout(() => setGauge(Math.min(gaugeScore, 99)), 100);

        // Update dashboard risk stat card value
        const riskCard = document.querySelector('.stat-card:last-child .stat-value');
        if (riskCard) {
            riskCard.textContent = isHigh ? 'High' : 'Low';
            riskCard.style.color = isHigh ? 'var(--rose)' : 'var(--teal)';
        }

        // Show result
        resultIdle.classList.add('hidden');
        resultOutput.classList.remove('hidden');

        // Add to history table
        addHistoryRow(inputs, data);

        // Push notification to bell panel
        const notifMsg = isHigh
            ? `Analysis complete: High Risk (${data.confidence} confidence). Please consult a doctor.`
            : `Analysis complete: Low Risk (${data.confidence} confidence). Keep up the healthy habits!`;
        window.addPredictionNotif(notifMsg, isHigh);
    }

    function displayError(msg) {
        resultBadge.className      = 'result-badge danger';
        resultIcon.className       = 'ri-close-circle-fill';
        resultTitle.textContent    = 'Error';
        resultTitle.style.color    = 'var(--rose)';
        resultSubtitle.textContent = 'Connection failed';
        resultMessage.textContent  = msg;
        confFill.style.width       = '0%';
        confValue.textContent      = '—';
        resultParams.innerHTML     = '';
        resultIdle.classList.add('hidden');
        resultOutput.classList.remove('hidden');
    }

    // ── Reset ───────────────────────────────────────────────────────
    resetBtn.addEventListener('click', () => {
        form.reset();
        resultOutput.classList.add('hidden');
        resultIdle.classList.remove('hidden');
    });

    // ── History Table ───────────────────────────────────────────────
    let historyCount = 3; // matches the 3 demo rows already in HTML

    function addHistoryRow(inputs, result) {
        historyCount++;
        const isHigh = result.prediction === 1;
        const tbody  = document.getElementById('history-body');
        const now    = new Date().toLocaleDateString('en-IN', { day:'2-digit', month:'short', year:'numeric' });
        const row    = document.createElement('tr');
        row.style.animation = 'fadeUp 0.4s ease forwards';
        row.innerHTML = `
            <td>${historyCount}</td>
            <td>${now}</td>
            <td>${inputs.glucose} mg/dL</td>
            <td>${inputs.bmi}</td>
            <td>${inputs.age}</td>
            <td><span class="pill ${isHigh ? 'pill-danger' : 'pill-success'}">${isHigh ? 'High Risk' : 'Low Risk'}</span></td>
            <td>${result.confidence}</td>
        `;
        tbody.appendChild(row);

        // Update badge count
        const badge = document.querySelector('.nav-item[data-tab="history"] .badge');
        if (badge) badge.textContent = historyCount;
    }

    // ── AI Chat Widget ─────────────────────────────────────────────
    const chatFab      = document.getElementById('chat-fab');
    const chatFabIcon  = document.getElementById('chat-fab-icon');
    const chatWindow   = document.getElementById('chat-window');
    const chatCloseBtn = document.getElementById('chat-close-btn');
    const chatForm     = document.getElementById('chat-form');
    const chatInput    = document.getElementById('chat-input');
    const chatSendBtn  = document.getElementById('chat-send-btn');
    const chatMessages = document.getElementById('chat-messages');

    let chatOpen    = false;
    let chatHistory = [];   // [{role, content}]

    // Quick suggestion chips shown after welcome message
    const SUGGESTIONS = [
        'What does my result mean?',
        'What is Glucose level?',
        'How to prevent diabetes?',
        'Explain Pedigree Function'
    ];
    const suggestionsEl = document.createElement('div');
    suggestionsEl.className = 'chat-suggestions';
    SUGGESTIONS.forEach(q => {
        const btn = document.createElement('button');
        btn.className = 'chat-suggestion-btn';
        btn.textContent = q;
        btn.addEventListener('click', () => {
            sendChatMessage(q);
            suggestionsEl.remove();
        });
        suggestionsEl.appendChild(btn);
    });
    // Insert suggestions between messages and input area
    chatWindow.insertBefore(suggestionsEl, chatWindow.querySelector('.chat-input-area'));

    function toggleChat() {
        chatOpen = !chatOpen;
        chatWindow.classList.toggle('open', chatOpen);
        chatFabIcon.className = chatOpen ? 'ri-close-line' : 'ri-robot-2-line';
        if (chatOpen) { chatInput.focus(); scrollChat(); }
    }

    chatFab.addEventListener('click', toggleChat);
    chatCloseBtn.addEventListener('click', toggleChat);

    chatForm.addEventListener('submit', e => {
        e.preventDefault();
        const msg = chatInput.value.trim();
        if (!msg) return;
        chatInput.value = '';
        suggestionsEl.remove();   // hide chips after first real message
        sendChatMessage(msg);
    });

    async function sendChatMessage(text) {
        appendMessage('user', text);
        chatHistory.push({ role: 'user', content: text });

        const typingEl = appendTyping();
        chatSendBtn.disabled = true;
        chatInput.disabled   = true;

        try {
            const res = await fetch('/chat', {
                method:  'POST',
                headers: { 'Content-Type': 'application/json' },
                body:    JSON.stringify({ message: text, history: chatHistory }),
            });
            const json = await res.json();
            typingEl.remove();

            if (json.status === 'success') {
                appendMessage('assistant', json.reply);
                chatHistory.push({ role: 'assistant', content: json.reply });
            } else {
                appendMessage('assistant', `Sorry, I couldn't process that. ${json.message || ''}`);
            }
        } catch {
            typingEl.remove();
            appendMessage('assistant', 'Connection error. Please make sure the server is running.');
        } finally {
            chatSendBtn.disabled = false;
            chatInput.disabled   = false;
            chatInput.focus();
        }
    }

    function appendMessage(role, text) {
        const div = document.createElement('div');
        div.className = `chat-msg ${role}`;
        div.innerHTML = `<div class="chat-bubble"><p>${escapeHtml(text)}</p></div>`;
        chatMessages.appendChild(div);
        scrollChat();
        return div;
    }

    function appendTyping() {
        const div = document.createElement('div');
        div.className = 'chat-msg assistant chat-typing';
        div.innerHTML = `<div class="chat-bubble">
            <span class="typing-dot"></span>
            <span class="typing-dot"></span>
            <span class="typing-dot"></span>
        </div>`;
        chatMessages.appendChild(div);
        scrollChat();
        return div;
    }

    function scrollChat() {
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function escapeHtml(str) {
        return str.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
                  .replace(/"/g,'&quot;').replace(/'/g,'&#039;')
                  .replace(/\n/g,'<br>');
    }

});
