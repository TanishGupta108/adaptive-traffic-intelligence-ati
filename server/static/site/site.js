"use strict";

// Masthead: retract the banner once the page scrolls, keep the bar
(() => {
  const masthead = document.getElementById("masthead");
  if (!masthead) return;
  let retracted = false;
  const update = () => {
    const next = window.scrollY > 48;
    if (next !== retracted) {
      retracted = next;
      masthead.classList.toggle("is-retracted", next);
    }
  };
  window.addEventListener("scroll", update, { passive: true });
  update();
})();

// Switcher: tabs with arrow keys; without script every panel shows in order
document.querySelectorAll("[data-switch]").forEach((root) => {
  const tabs = Array.from(root.querySelectorAll('[role="tab"]'));
  const select = (tab, focus) => {
    tabs.forEach((t) => {
      const on = t === tab;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      document.getElementById(t.getAttribute("aria-controls")).hidden = !on;
    });
    if (focus) tab.focus();
  };
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => select(tab, false));
    tab.addEventListener("keydown", (e) => {
      const delta = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (e.key === "Home") { e.preventDefault(); select(tabs[0], true); }
      else if (e.key === "End") { e.preventDefault(); select(tabs[tabs.length - 1], true); }
      else if (delta) { e.preventDefault(); select(tabs[(i + delta + tabs.length) % tabs.length], true); }
    });
  });
  root.classList.add("is-ready");
  select(tabs.find((t) => t.getAttribute("aria-selected") === "true") || tabs[0], false);
});

// Pinned: the held visual follows whichever panel is in the middle of the screen
(() => {
  const panels = Array.from(document.querySelectorAll(".panel[data-show]"));
  const shots = Array.from(document.querySelectorAll(".pinned__shot[data-for]"));
  if (!panels.length || !("IntersectionObserver" in window)) return;
  const show = (key) => {
    shots.forEach((s) => s.classList.toggle("is-active", s.dataset.for === key));
    panels.forEach((p) => p.classList.toggle("is-active", p.dataset.show === key));
  };
  const io = new IntersectionObserver(
    (entries) => entries.forEach((e) => { if (e.isIntersecting) show(e.target.dataset.show); }),
    { rootMargin: "-45% 0px -45% 0px" },
  );
  panels.forEach((p) => io.observe(p));
  show(panels[0].dataset.show);
})();
