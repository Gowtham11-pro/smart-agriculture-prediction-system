// ============================================================
// SMART AGRICULTURE PREDICTION SYSTEM — script.js (UPDATED)
// ============================================================

const Auth = {
  VALID_USERS: [
    { username: 'admin',  password: 'farm123',   displayName: 'Admin' },
    { username: 'farmer', password: 'agri2024',  displayName: 'Farmer' },
    { username: 'demo',   password: 'demo',      displayName: 'Demo User' },
  ],

  login(username, password) {
    const user = this.VALID_USERS.find(
      u => u.username === username.toLowerCase() && u.password === password
    );
    if (user) {
      sessionStorage.setItem('agri_user', JSON.stringify({ username: user.username, displayName: user.displayName }));
      return true;
    }
    return false;
  },

  logout() {
    sessionStorage.removeItem('agri_user');
    window.location.href = 'index.html';
  },

  getUser() {
    const u = sessionStorage.getItem('agri_user');
    return u ? JSON.parse(u) : null;
  },

  requireAuth() {
    if (!this.getUser()) {
      window.location.href = 'index.html';
      return false;
    }
    return true;
  },

  populateNav() {
    const user = this.getUser();
    if (!user) return;
    const nameEl = document.getElementById('nav-user-name');
    const avatarEl = document.getElementById('nav-avatar');
    if (nameEl) nameEl.textContent = user.displayName;
    if (avatarEl) avatarEl.textContent = user.displayName.charAt(0).toUpperCase();
  }
};

const Predictor = {
  // Expense Forecast
  forecastExpenses(fertilizer, labor, seed) {
    const total  = fertilizer + labor + seed;
    const future = Math.round(total * 1.08); 
    return { total, future, increase: future - total };
  },

  // Revenue Calculation
  calcRevenue(yieldKg, pricePerKg) {
    const revenue   = yieldKg * pricePerKg;
    const projected = Math.round(revenue * 1.05); 
    return { revenue, projected };
  },

  // Profit / Loss
  calcProfit(revenue, expenses) {
    const profit = revenue - expenses;
    const margin = revenue > 0 ? ((profit / revenue) * 100).toFixed(1) : 0;
    return { profit, margin, isProfit: profit >= 0 };
  }
};

function formatINR(amount) {
  return '₹' + Math.abs(amount).toLocaleString('en-IN');
}

function showResults(containerId) {
  const el = document.getElementById(containerId);
  if (el) {
    el.style.display = 'flex';
    el.style.flexDirection = 'column';
    el.style.gap = '0.9rem';
    el.style.animation = 'fadeUp 0.35s ease both';
  }
}

function hideEmpty(emptyId) {
  const el = document.getElementById(emptyId);
  if (el) el.style.display = 'none';
}

// ── MARKET PRICE PREDICTION (CONNECTING TO AI BACKEND) ───────
function initMarketPage() {
  if (!Auth.requireAuth()) return;
  Auth.populateNav();

  const form = document.getElementById('market-form');
  if (!form) return;

  form.addEventListener('submit', async function(e) {
    e.preventDefault();

    const btn = e.target.querySelector('button');
    const originalText = btn.innerHTML;
    
    // UI Loading state
    btn.disabled = true;
    btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> AI Predicting...';

    const commodity = document.getElementById('crop').value;
    const currentPrice = parseFloat(document.getElementById('current-price').value);
    
    // Prepare data for Python API
    // Prepare data for Python API
    const requestData = {
      commodity:    commodity,
      variety:      "Local",       // Broad fallback — app.py will try-encode or use index-0
      grade:        "Faq",         // Must match a class in encoders['grade']
      arrival_date: new Date().toISOString().split('T')[0]
    };

    try {
      // 🚀 Calling Flask Backend (Run app.py before testing this!)
      const response = await fetch('http://127.0.0.1:5000/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(requestData)
      });

      const result = await response.json();

      if (result && result.success) {
        const predicted = result.predicted_price;
        const diff = predicted - currentPrice;
        const pct = ((diff / currentPrice) * 100).toFixed(1);
        const willRise = diff >= 0;

        // Update UI
        document.getElementById('res-crop').textContent = commodity;
        document.getElementById('res-season').textContent = document.getElementById('season').value;
        document.getElementById('res-current').textContent = formatINR(currentPrice);
        document.getElementById('res-predicted').textContent = formatINR(predicted);
        document.getElementById('res-diff').textContent = (willRise ? '+' : '') + formatINR(diff) + ' (' + (willRise ? '+' : '') + pct + '%)';

        const badge = document.getElementById('rec-badge');
        if (willRise) {
          badge.className = 'rec-badge rec-hold';
          badge.innerHTML = '<i class="fa-solid fa-box-archive"></i> Hold — AI expects price rise';
        } else {
          badge.className = 'rec-badge rec-sell';
          badge.innerHTML = '<i class="fa-solid fa-coins"></i> Sell — AI expects price fall';
        }

        hideEmpty('result-empty');
        showResults('result-content');
      } else {
        alert("AI Model Error: " + result.error);
      }
    } catch (error) {
      // Network error — log technically, show user-friendly message in the result panel
      console.error("[Market] Fetch error:", error);
      const badge = document.getElementById('rec-badge');
      if (badge) {
        badge.className = 'rec-badge rec-sell';
        badge.innerHTML = '<i class="fa-solid fa-triangle-exclamation"></i> Cannot reach Flask server — run: python app.py';
      }
      document.getElementById('res-predicted').textContent = 'Error';
      hideEmpty('result-empty');
      showResults('result-content');
    } finally {
      btn.disabled = false;
      btn.innerHTML = originalText;
    }
  });
}

// ── OTHERS (No changes needed) ──────────────────────────────
function initExpensePage() {
  if (!Auth.requireAuth()) return;
  Auth.populateNav();
  document.getElementById('expense-form').addEventListener('submit', function(e) {
    e.preventDefault();
    const fertilizer = parseFloat(document.getElementById('fertilizer').value) || 0;
    const labor = parseFloat(document.getElementById('labor').value) || 0;
    const seed = parseFloat(document.getElementById('seed').value) || 0;
    const result = Predictor.forecastExpenses(fertilizer, labor, seed);
    document.getElementById('res-fertilizer').textContent = formatINR(fertilizer);
    document.getElementById('res-labor').textContent = formatINR(labor);
    document.getElementById('res-seed').textContent = formatINR(seed);
    document.getElementById('res-total').textContent = formatINR(result.total);
    document.getElementById('res-future').textContent = formatINR(result.future);
    document.getElementById('res-increase').textContent = '+' + formatINR(result.increase) + ' (8% inflation est.)';
    hideEmpty('result-empty');
    showResults('result-content');
  });
}

function initRevenuePage() {
  if (!Auth.requireAuth()) return;
  Auth.populateNav();
  document.getElementById('revenue-form').addEventListener('submit', function(e) {
    e.preventDefault();
    const yieldKg = parseFloat(document.getElementById('yield-kg').value) || 0;
    const pricePerKg = parseFloat(document.getElementById('price-per-kg').value) || 0;
    const result = Predictor.calcRevenue(yieldKg, pricePerKg);
    document.getElementById('res-yield').textContent = yieldKg.toLocaleString('en-IN') + ' kg';
    document.getElementById('res-pricepkg').textContent = formatINR(pricePerKg) + '/kg';
    document.getElementById('res-revenue').textContent = formatINR(result.revenue);
    document.getElementById('res-projected').textContent = formatINR(result.projected);
    hideEmpty('result-empty');
    showResults('result-content');
  });
}

function initProfitPage() {
  if (!Auth.requireAuth()) return;
  Auth.populateNav();
  document.getElementById('profit-form').addEventListener('submit', function(e) {
    e.preventDefault();
    const revenue = parseFloat(document.getElementById('total-revenue').value) || 0;
    const expenses = parseFloat(document.getElementById('total-expense').value) || 0;
    const result = Predictor.calcProfit(revenue, expenses);
    document.getElementById('res-revenue').textContent = formatINR(revenue);
    document.getElementById('res-expenses').textContent = formatINR(expenses);
    document.getElementById('res-profit').textContent = (result.isProfit ? '' : '−') + formatINR(result.profit);
    document.getElementById('res-profit').className = 'metric-val ' + (result.isProfit ? 'profit' : 'loss');
    document.getElementById('res-margin').textContent = result.margin + '%';
    const badge = document.getElementById('profit-badge');
    badge.className = 'rec-badge ' + (result.isProfit ? 'rec-profit' : 'rec-loss');
    badge.innerHTML = result.isProfit ? '<i class="fa-solid fa-arrow-trend-up"></i> Profitable Season' : '<i class="fa-solid fa-arrow-trend-down"></i> Loss — Review costs';
    hideEmpty('result-empty');
    showResults('result-content');
  });
}

function initDashboard() {
  if (!Auth.requireAuth()) return;
  Auth.populateNav();
}

function initLoginPage() {
  const form = document.getElementById('login-form');
  const errMsg = document.getElementById('error-msg');
  if (!form) return;
  form.addEventListener('submit', function(e) {
    e.preventDefault();
    const username = document.getElementById('username').value.trim();
    const password = document.getElementById('password').value;
    if (Auth.login(username, password)) {
      window.location.href = 'dashboard.html';
    } else {
      errMsg.textContent = '✕ Invalid credentials. Try: farmer / agri2024';
      errMsg.style.display = 'block';
    }
  });
}