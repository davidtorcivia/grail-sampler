(function () {
  var saved = localStorage.getItem("grail-theme");
  if (saved === "dark" || saved === "light") {
    document.documentElement.setAttribute("data-theme", saved);
  }
  window.toggleTheme = function () {
    var cur = document.documentElement.getAttribute("data-theme") || "light";
    var nxt = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", nxt);
    localStorage.setItem("grail-theme", nxt);
    var btn = document.getElementById("theme-toggle");
    if (btn) btn.textContent = nxt === "dark" ? "Light" : "Dark";
  };
  document.addEventListener("DOMContentLoaded", function () {
    var cur = document.documentElement.getAttribute("data-theme") || "light";
    var btn = document.getElementById("theme-toggle");
    if (btn) btn.textContent = cur === "dark" ? "Light" : "Dark";
  });

  window.renderProseParagraphs = function (el, rawText) {
    el.textContent = "";
    var parts = String(rawText || "").split(/\n\n+/);
    parts.forEach(function (chunk) {
      var trimmed = chunk.trim();
      if (!trimmed) return;
      var p = document.createElement("p");
      p.textContent = trimmed;
      el.appendChild(p);
    });
  };

  window.renderMetricPills = function (container, metrics, isBase) {
    container.textContent = "";
    (metrics || []).forEach(function (m) {
      var span = document.createElement("span");
      var cls = "metric";
      if (typeof m.good === "boolean") {
        cls += m.good ? " good" : (isBase ? " bad" : "");
      }
      span.className = cls;
      span.textContent = m.label + " " + m.val;
      container.appendChild(span);
    });
  };

  window.copyText = function (btn, text) {
    if (!navigator.clipboard) return;
    navigator.clipboard.writeText(text).then(function () {
      var old = btn.textContent;
      btn.textContent = "Copied";
      setTimeout(function () { btn.textContent = old; }, 1400);
    });
  };
})();
