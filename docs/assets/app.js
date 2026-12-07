/* South Estonian NLP SDK — Documentation Interactivity */

(function () {
  "use strict";

  /* ── Theme Toggle ─────────────────────────────────────── */
  const root = document.documentElement;
  const themeBtn = document.getElementById("theme-toggle");
  const savedTheme = localStorage.getItem("se-docs-theme");
  const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;

  function applyTheme(theme) {
    root.setAttribute("data-theme", theme);
    localStorage.setItem("se-docs-theme", theme);
    if (themeBtn) {
      themeBtn.setAttribute("aria-label", theme === "dark" ? "Switch to light mode" : "Switch to dark mode");
      themeBtn.innerHTML = theme === "dark"
        ? '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/></svg>'
        : '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>';
    }
  }

  applyTheme(savedTheme || (prefersDark ? "dark" : "light"));
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      applyTheme(root.getAttribute("data-theme") === "dark" ? "light" : "dark");
    });
  }

  /* ── Mobile Sidebar ───────────────────────────────────── */
  const sidebar = document.getElementById("sidebar");
  const menuBtn = document.getElementById("menu-btn");
  if (menuBtn && sidebar) {
    menuBtn.addEventListener("click", () => sidebar.classList.toggle("open"));
    sidebar.querySelectorAll("a").forEach((a) => {
      a.addEventListener("click", () => sidebar.classList.remove("open"));
    });
  }

  /* ── PyTorch-style Install Matrix ─────────────────────── */
  const matrixState = {
    source: "local",
    installer: "pip",
    extras: new Set(),
  };

  const cmdEl = document.getElementById("install-cmd");
  function updateInstallCommand() {
    if (!cmdEl) return;
    const extras = Array.from(matrixState.extras);
    const extraSuffix = extras.length ? `[${extras.join(",")}]` : "";
    let pkg;
    if (matrixState.source === "local") {
      pkg = extras.length ? `".${extraSuffix}"` : ".";
    } else if (matrixState.source === "editable") {
      pkg = extras.length ? `-e ".${extraSuffix}"` : "-e .";
    } else {
      pkg = extras.length
        ? `"south-estonian-sdk${extraSuffix} @ git+https://github.com/south-estonian-nlp/south-estonian-sdk.git"`
        : "git+https://github.com/south-estonian-nlp/south-estonian-sdk.git";
    }
    const prefix = matrixState.installer === "uv" ? "uv pip install" : "python -m pip install";
    cmdEl.textContent = `${prefix} ${pkg}`;
  }

  document.querySelectorAll("[data-matrix-group]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const group = btn.getAttribute("data-matrix-group");
      const val = btn.getAttribute("data-matrix-value");
      if (group === "extras") {
        if (val === "none") {
          matrixState.extras.clear();
          document.querySelectorAll('[data-matrix-group="extras"]').forEach((b) => b.classList.remove("selected"));
          btn.classList.add("selected");
        } else {
          const noneBtn = document.querySelector('[data-matrix-group="extras"][data-matrix-value="none"]');
          if (noneBtn) noneBtn.classList.remove("selected");
          if (matrixState.extras.has(val)) {
            matrixState.extras.delete(val);
            btn.classList.remove("selected");
            if (matrixState.extras.size === 0 && noneBtn) noneBtn.classList.add("selected");
          } else {
            matrixState.extras.add(val);
            btn.classList.add("selected");
          }
        }
      } else {
        matrixState[group] = val;
        document.querySelectorAll(`[data-matrix-group="${group}"]`).forEach((b) => b.classList.remove("selected"));
        btn.classList.add("selected");
      }
      updateInstallCommand();
    });
  });
  updateInstallCommand();

  /* ── Copy Buttons ─────────────────────────────────────── */
  function attachCopy(btn, getText) {
    btn.addEventListener("click", async () => {
      const text = getText();
      try {
        await navigator.clipboard.writeText(text);
      } catch {
        const ta = document.createElement("textarea");
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      const prev = btn.textContent;
      btn.textContent = "Copied";
      btn.classList.add("copied");
      setTimeout(() => {
        btn.textContent = prev;
        btn.classList.remove("copied");
      }, 1500);
    });
  }

  document.querySelectorAll(".code-block").forEach((block) => {
    const btn = block.querySelector(".copy-btn");
    const pre = block.querySelector("pre");
    if (btn && pre) attachCopy(btn, () => pre.innerText.trim());
  });

  const installCopyBtn = document.getElementById("install-copy");
  if (installCopyBtn && cmdEl) {
    attachCopy(installCopyBtn, () => cmdEl.textContent.trim());
  }

  /* ── Lightweight Python & Shell Syntax Highlighting ───── */
  function escapeHtml(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  const pyKeywords = new Set([
    "from", "import", "as", "for", "in", "if", "else", "elif", "return",
    "def", "class", "with", "True", "False", "None", "and", "or", "not",
  ]);

  function highlightPython(code) {
    const tokenRe = /(#[^\n]*|"""[\s\S]*?"""|'''[\s\S]*?'''|f?"(?:\\.|[^"\\])*"|f?'(?:\\.|[^'\\])*'|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b)/g;
    let out = "";
    let last = 0;
    let m;
    while ((m = tokenRe.exec(code)) !== null) {
      out += escapeHtml(code.slice(last, m.index));
      const tok = m[0];
      if (tok.startsWith("#")) {
        out += `<span class="tok-com">${escapeHtml(tok)}</span>`;
      } else if (tok.startsWith('"') || tok.startsWith("'") || tok.startsWith('f"') || tok.startsWith("f'")) {
        out += `<span class="tok-str">${escapeHtml(tok)}</span>`;
      } else if (/^\d/.test(tok)) {
        out += `<span class="tok-num">${escapeHtml(tok)}</span>`;
      } else if (pyKeywords.has(tok)) {
        out += `<span class="tok-kw">${escapeHtml(tok)}</span>`;
      } else if (/^[A-Z][A-Za-z0-9_]*$/.test(tok)) {
        out += `<span class="tok-cls">${escapeHtml(tok)}</span>`;
      } else if (code[tokenRe.lastIndex] === "(") {
        out += `<span class="tok-fn">${escapeHtml(tok)}</span>`;
      } else {
        out += escapeHtml(tok);
      }
      last = tokenRe.lastIndex;
    }
    out += escapeHtml(code.slice(last));
    return out;
  }

  function highlightShell(code) {
    return code.split("\n").map((line) => {
      if (line.trim().startsWith("#")) {
        return `<span class="tok-com">${escapeHtml(line)}</span>`;
      }
      return escapeHtml(line)
        .replace(/\b(python|python3|pip|uv|se-nlp)\b/g, '<span class="tok-fn">$1</span>')
        .replace(/(--?[a-zA-Z0-9-]+)/g, '<span class="tok-kw">$1</span>')
        .replace(/(&quot;[^&]*&quot;|"[^"]*")/g, '<span class="tok-str">$1</span>');
    }).join("\n");
  }

  document.querySelectorAll("pre[data-lang]").forEach((pre) => {
    const lang = pre.getAttribute("data-lang");
    const raw = pre.textContent;
    if (lang === "python") pre.innerHTML = highlightPython(raw);
    else if (lang === "sh") pre.innerHTML = highlightShell(raw);
  });

  /* ── Auto-populate Right TOC & Scroll-Spy ─────────────── */
  const tocList = document.getElementById("toc-list");
  const sections = Array.from(document.querySelectorAll(".doc-section[id]"));
  if (tocList) {
    sections.forEach((sec) => {
      const h2 = sec.querySelector("h2");
      if (!h2) return;
      const li = document.createElement("li");
      const a = document.createElement("a");
      a.href = `#${sec.id}`;
      a.textContent = h2.textContent.trim();
      li.appendChild(a);
      tocList.appendChild(li);
    });
  }

  const sidebarLinks = Array.from(document.querySelectorAll(".sidebar .nav-list a"));
  const tocLinks = Array.from(document.querySelectorAll("#toc-list a"));

  function setActive(id) {
    sidebarLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === `#${id}`));
    tocLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === `#${id}`));
  }

  if ("IntersectionObserver" in window && sections.length) {
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible.length) setActive(visible[0].target.id);
      },
      { rootMargin: "-72px 0px -70% 0px", threshold: 0 }
    );
    sections.forEach((s) => observer.observe(s));
  }

  /* ── Search Modal (⌘K / /) ────────────────────────────── */
  const backdrop = document.getElementById("search-backdrop");
  const searchInput = document.getElementById("search-input");
  const searchResults = document.getElementById("search-results");
  const searchTrigger = document.getElementById("search-trigger");

  // Build search index from sections + API signature cards
  const searchIndex = [];
  sections.forEach((sec) => {
    const h2 = sec.querySelector("h2");
    if (h2) {
      searchIndex.push({
        title: h2.textContent.trim(),
        sub: `#${sec.id}`,
        href: `#${sec.id}`,
        haystack: `${h2.textContent} ${sec.id}`.toLowerCase(),
      });
    }
    sec.querySelectorAll(".api-sig").forEach((sig) => {
      const nameEl = sig.querySelector(".sig-name");
      const name = nameEl ? nameEl.textContent.trim() : sig.textContent.trim();
      searchIndex.push({
        title: name,
        sub: h2 ? h2.textContent.trim() : sec.id,
        href: `#${sec.id}`,
        haystack: `${sig.textContent} ${sec.id}`.toLowerCase(),
      });
    });
  });

  let selectedIdx = 0;
  let currentMatches = [];

  function renderSearch(q) {
    const query = q.trim().toLowerCase();
    currentMatches = query
      ? searchIndex.filter((item) => item.haystack.includes(query)).slice(0, 12)
      : searchIndex.slice(0, 10);
    selectedIdx = 0;

    if (!currentMatches.length) {
      searchResults.innerHTML = '<div class="search-empty">No matching sections or APIs found.</div>';
      return;
    }

    searchResults.innerHTML = currentMatches
      .map(
        (item, i) => `
        <a class="search-item${i === 0 ? " selected" : ""}" href="${item.href}" data-idx="${i}">
          <span class="search-item-title">${escapeHtml(item.title)}</span>
          <span class="search-item-sub">${escapeHtml(item.sub)}</span>
        </a>`
      )
      .join("");

    searchResults.querySelectorAll(".search-item").forEach((el) => {
      el.addEventListener("click", () => closeSearch());
    });
  }

  function openSearch() {
    if (!backdrop) return;
    backdrop.classList.add("open");
    searchInput.value = "";
    renderSearch("");
    setTimeout(() => searchInput.focus(), 10);
  }

  function closeSearch() {
    if (!backdrop) return;
    backdrop.classList.remove("open");
  }

  if (searchTrigger) searchTrigger.addEventListener("click", openSearch);
  if (backdrop) {
    backdrop.addEventListener("click", (e) => {
      if (e.target === backdrop) closeSearch();
    });
  }

  if (searchInput) {
    searchInput.addEventListener("input", (e) => renderSearch(e.target.value));
    searchInput.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeSearch();
      } else if (e.key === "ArrowDown" && currentMatches.length) {
        e.preventDefault();
        selectedIdx = (selectedIdx + 1) % currentMatches.length;
        updateSelected();
      } else if (e.key === "ArrowUp" && currentMatches.length) {
        e.preventDefault();
        selectedIdx = (selectedIdx - 1 + currentMatches.length) % currentMatches.length;
        updateSelected();
      } else if (e.key === "Enter" && currentMatches[selectedIdx]) {
        e.preventDefault();
        window.location.hash = currentMatches[selectedIdx].href;
        closeSearch();
      }
    });
  }

  function updateSelected() {
    searchResults.querySelectorAll(".search-item").forEach((el, i) => {
      el.classList.toggle("selected", i === selectedIdx);
    });
  }

  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      openSearch();
    } else if (e.key === "/" && document.activeElement.tagName !== "INPUT" && document.activeElement.tagName !== "TEXTAREA") {
      e.preventDefault();
      openSearch();
    }
  });
})();
