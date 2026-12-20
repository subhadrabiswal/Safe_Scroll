/* Shared SafeScroll frontend utilities */

const SafeScroll = (() => {
  const TOKEN_KEY = "safescroll_token";
  const USER_KEY = "safescroll_user";

  const SHIELD_SVG = `
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36" class="w-8 h-8 shrink-0" aria-hidden="true">
      <defs>
        <linearGradient id="ssShieldGrad" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#2dd4bf" />
          <stop offset="100%" stop-color="#0284c7" />
        </linearGradient>
      </defs>
      <path d="M18 3L5 8v9.5C5 25.4 10.6 31.6 18 33c7.4-1.4 13-7.6 13-15.5V8L18 3z"
            fill="rgba(20,184,166,0.14)" stroke="url(#ssShieldGrad)" stroke-width="2.2" stroke-linejoin="round"/>
      <path d="M12.5 18.2l3.8 3.8 7.4-7.6"
            fill="none" stroke="#2dd4bf" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>`;

  const LABELS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
  ];

  const LABEL_NAMES = {
    toxic: "Toxic",
    severe_toxic: "Severe Toxic",
    obscene: "Obscene",
    threat: "Threat",
    insult: "Insult",
    identity_hate: "Identity Hate",
  };

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function getToken() {
    return localStorage.getItem(TOKEN_KEY) || "";
  }

  function getUser() {
    try {
      const raw = localStorage.getItem(USER_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  }

  function setAuth(token, user) {
    localStorage.setItem(TOKEN_KEY, token);
    localStorage.setItem(USER_KEY, JSON.stringify(user));
  }

  function clearAuth() {
    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem(USER_KEY);
  }

  function logout() {
    clearAuth();
    window.location.href = "/login.html";
  }

  function requireAuth(allowedRoles = ["moderator", "admin"]) {
    const token = getToken();
    const user = getUser();
    if (!token || !user || !allowedRoles.includes(user.role)) {
      window.location.href = "/login.html";
      return null;
    }
    return user;
  }

  function ensureToastContainer() {
    let el = document.getElementById("toast-container");
    if (!el) {
      el = document.createElement("div");
      el.id = "toast-container";
      document.body.appendChild(el);
    }
    return el;
  }

  function showToast(message, type = "info", duration = 4200) {
    const container = ensureToastContainer();
    const toast = document.createElement("div");
    toast.className = `ss-toast toast-${type}`;
    toast.innerHTML = `
      <span>${escapeHtml(message)}</span>
      <button type="button" class="text-slate-400 hover:text-white leading-none text-lg" aria-label="Dismiss">&times;</button>
    `;
    toast.querySelector("button").addEventListener("click", () => toast.remove());
    container.appendChild(toast);
    if (duration > 0) {
      setTimeout(() => {
        if (toast.parentNode) toast.remove();
      }, duration);
    }
  }

  async function apiFetch(url, options = {}) {
    const headers = { ...(options.headers || {}) };
    const token = getToken();
    if (token) {
      headers["Authorization"] = `Bearer ${token}`;
    }
    const isFormData = options.body instanceof FormData;
    if (!isFormData && options.body && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }

    let response;
    try {
      response = await fetch(url, { ...options, headers });
    } catch {
      throw new Error("Network error. Please verify the server is reachable.");
    }

    if (response.status === 401 && !url.includes("/api/auth/login")) {
      clearAuth();
      if (window.location.pathname.includes("dashboard") || window.location.pathname.includes("admin")) {
        window.location.href = "/login.html";
      }
      throw new Error("Session expired. Please sign in again.");
    }

    let data = null;
    const text = await response.text();
    try {
      data = text ? JSON.parse(text) : null;
    } catch {
      data = { detail: text || "Unexpected server response." };
    }

    if (!response.ok) {
      const msg = (data && (data.detail || data.message)) || `Request failed (${response.status})`;
      throw new Error(msg);
    }
    return data;
  }

  function renderNavbar(activePage = "") {
    const mount = document.getElementById("navbar-mount");
    if (!mount) return;
    const user = getUser();

    const navLink = (href, id, label) => {
      const active = activePage === id;
      return `<a href="${href}" class="px-3 py-1.5 rounded-lg text-sm font-medium transition ${
        active
          ? "bg-teal-500/15 text-teal-300 border border-teal-400/30"
          : "text-slate-300 hover:text-white hover:bg-slate-800/70"
      }">${label}</a>`;
    };

    const staffLinks = user
      ? `${navLink("/dashboard.html", "dashboard", "Moderator")}
         ${navLink("/admin.html", "admin", "Admin")}`
      : "";

    const authSection = user
      ? `<div class="flex items-center gap-2.5">
           <span class="hidden sm:inline-flex items-center gap-1.5 text-xs px-2.5 py-1 rounded-full bg-slate-800 border border-slate-700 text-slate-300">
             <span class="w-1.5 h-1.5 rounded-full bg-teal-400"></span>
             ${escapeHtml(user.username)} <span class="text-teal-300 uppercase">${escapeHtml(user.role)}</span>
           </span>
           <button id="ss-logout-btn" type="button" class="ss-btn-secondary px-3 py-1.5 text-xs">Logout</button>
         </div>`
      : `<a href="/login.html" class="ss-btn-primary px-4 py-1.5 text-sm">Staff Login</a>`;

    mount.innerHTML = `
      <header class="sticky top-0 z-40 border-b border-slate-800/80 bg-[#060d1b]/90 backdrop-blur-md">
        <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
          <a href="/" class="flex items-center gap-2.5 group">
            ${SHIELD_SVG}
            <div class="leading-tight">
              <div class="font-bold tracking-tight text-white text-lg">Safe<span class="text-teal-400">Scroll</span></div>
              <div class="text-[10px] tracking-wider uppercase text-slate-400 hidden sm:block">Campus Safety AI</div>
            </div>
          </a>

          <nav class="hidden md:flex items-center gap-1">
            ${navLink("/", "home", "Home")}
            ${navLink("/try.html", "try", "Try It")}
            ${navLink("/report.html", "report", "Report")}
            ${staffLinks}
          </nav>

          <div class="flex items-center gap-2">
            ${authSection}
            <button id="ss-mobile-toggle" type="button" class="md:hidden p-2 rounded-lg text-slate-300 hover:bg-slate-800" aria-label="Toggle menu">
              <svg class="w-5 h-5" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" d="M4 6h16M4 12h16M4 18h16"/>
              </svg>
            </button>
          </div>
        </div>

        <div id="ss-mobile-menu" class="md:hidden hidden border-t border-slate-800/80 px-4 py-3 flex flex-col gap-1 bg-[#081224]">
          ${navLink("/", "home", "Home")}
          ${navLink("/try.html", "try", "Try It")}
          ${navLink("/report.html", "report", "Report")}
          ${staffLinks}
        </div>
      </header>`;

    const logoutBtn = document.getElementById("ss-logout-btn");
    if (logoutBtn) logoutBtn.addEventListener("click", logout);

    const mobileToggle = document.getElementById("ss-mobile-toggle");
    const mobileMenu = document.getElementById("ss-mobile-menu");
    if (mobileToggle && mobileMenu) {
      mobileToggle.addEventListener("click", () => {
        mobileMenu.classList.toggle("hidden");
      });
    }
  }

  function renderFooter() {
    const mount = document.getElementById("footer-mount");
    if (!mount) return;
    mount.innerHTML = `
      <footer class="border-t border-slate-800/80 mt-16 py-8 bg-[#050a16]/70">
        <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between gap-4 text-sm text-slate-400">
          <div class="flex items-center gap-2">
            ${SHIELD_SVG}
            <span><strong class="text-slate-200">SafeScroll</strong> — AI suggests, humans decide. Data is anonymised.</span>
          </div>
          <div class="flex items-center gap-4 text-xs">
            <a href="/try.html" class="hover:text-teal-300 transition">Try Detector</a>
            <a href="/report.html" class="hover:text-teal-300 transition">Anonymous Report</a>
            <a href="/login.html" class="hover:text-teal-300 transition">Staff Portal</a>
          </div>
        </div>
      </footer>`;
  }

  function severityBadge(severity) {
    const s = (severity || "low").toLowerCase();
    if (s === "high") return `<span class="badge badge-high">High</span>`;
    if (s === "medium") return `<span class="badge badge-medium">Medium</span>`;
    return `<span class="badge badge-low">Low</span>`;
  }

  function statusBadge(status) {
    const s = (status || "pending").toLowerCase();
    const map = {
      pending: "badge-pending",
      deleted: "badge-deleted",
      warned: "badge-warned",
      ignored: "badge-ignored",
    };
    return `<span class="badge ${map[s] || "badge-pending"}">${escapeHtml(s)}</span>`;
  }

  function formatDate(isoStr) {
    if (!isoStr) return "—";
    const d = new Date(isoStr.endsWith("Z") ? isoStr : isoStr + "Z");
    if (Number.isNaN(d.getTime())) return escapeHtml(isoStr);
    return d.toLocaleDateString("en-IN", { day: "2-digit", month: "short", year: "numeric" });
  }

  function formatDateTime(isoStr) {
    if (!isoStr) return "—";
    const d = new Date(isoStr.endsWith("Z") ? isoStr : isoStr + "Z");
    if (Number.isNaN(d.getTime())) return escapeHtml(isoStr);
    return d.toLocaleString("en-IN", {
      day: "2-digit",
      month: "short",
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  function setPageSpinner(id, visible) {
    const el = document.getElementById(id);
    if (!el) return;
    el.classList.toggle("hidden", !visible);
  }

  function setupChartDefaults() {
    if (window.Chart) {
      Chart.defaults.color = "#94a3b8";
      Chart.defaults.borderColor = "rgba(148, 163, 184, 0.12)";
      Chart.defaults.font.family = '"Inter", system-ui, sans-serif';
    }
  }

  return {
    LABELS,
    LABEL_NAMES,
    SHIELD_SVG,
    escapeHtml,
    getToken,
    getUser,
    setAuth,
    clearAuth,
    logout,
    requireAuth,
    showToast,
    apiFetch,
    renderNavbar,
    renderFooter,
    severityBadge,
    statusBadge,
    formatDate,
    formatDateTime,
    setPageSpinner,
    setupChartDefaults,
  };
})();

