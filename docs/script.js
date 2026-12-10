(function () {
  "use strict";

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const revealItems = document.querySelectorAll(".reveal");
  if ("IntersectionObserver" in window && !reduceMotion) {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("in");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.15, rootMargin: "0px 0px -40px" }
    );
    revealItems.forEach((el) => observer.observe(el));
  } else {
    revealItems.forEach((el) => el.classList.add("in"));
  }

  const header = document.querySelector(".site-header");
  const onScroll = () => header.classList.toggle("scrolled", window.scrollY > 12);
  onScroll();
  window.addEventListener("scroll", onScroll, { passive: true });

  document.getElementById("year").textContent = new Date().getFullYear();

  const copyButtons = document.querySelectorAll(".copy");
  const fallbackCopy = (text) => {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    try {
      document.execCommand("copy");
    } finally {
      document.body.removeChild(area);
    }
  };

  copyButtons.forEach((button) => {
    button.addEventListener("click", async () => {
      const source = document.getElementById(button.dataset.copy);
      if (!source) return;
      const text = source.innerText;
      try {
        if (navigator.clipboard && window.isSecureContext) {
          await navigator.clipboard.writeText(text);
        } else {
          fallbackCopy(text);
        }
        button.textContent = "Copied";
        button.classList.add("copied");
        setTimeout(() => {
          button.textContent = "Copy";
          button.classList.remove("copied");
        }, 1600);
      } catch (error) {
        fallbackCopy(text);
        button.textContent = "Copied";
        setTimeout(() => (button.textContent = "Copy"), 1600);
      }
    });
  });

  const tabs = Array.from(document.querySelectorAll(".tab"));
  const panels = Array.from(document.querySelectorAll(".tab-panel"));
  const activateTab = (name) => {
    tabs.forEach((tab) => {
      const active = tab.dataset.tab === name;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
    });
    panels.forEach((panel) => {
      panel.hidden = panel.id !== "panel-" + name;
    });
  };
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => activateTab(tab.dataset.tab));
    tab.addEventListener("keydown", (event) => {
      if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
      event.preventDefault();
      const index = tabs.indexOf(tab);
      const next = tabs[(index + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length];
      next.focus();
      activateTab(next.dataset.tab);
    });
  });

  const canvas = document.getElementById("waveform");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const state = { width: 0, height: 0, dpr: 1, t: 0, energy: 0.35, target: 0.35 };

  const resize = () => {
    const rect = canvas.getBoundingClientRect();
    state.dpr = Math.min(window.devicePixelRatio || 1, 2);
    state.width = rect.width;
    state.height = rect.height;
    canvas.width = Math.max(1, Math.floor(rect.width * state.dpr));
    canvas.height = Math.max(1, Math.floor(rect.height * state.dpr));
    ctx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
    draw();
  };

  const palette = ["rgba(94, 234, 212, ", "rgba(96, 165, 250, ", "rgba(167, 139, 250, "];

  const draw = () => {
    const { width, height } = state;
    if (!width || !height) return;
    ctx.clearRect(0, 0, width, height);

    const mid = height / 2;
    const amplitude = height * 0.16 * state.energy;
    const waves = [
      { freq: 1.6, speed: 0.9, amp: 1, alpha: 0.7, line: 1.6 },
      { freq: 2.3, speed: -0.6, amp: 0.62, alpha: 0.42, line: 1.2 },
      { freq: 0.9, speed: 1.35, amp: 1.35, alpha: 0.26, line: 1 },
    ];

    waves.forEach((wave, index) => {
      ctx.beginPath();
      const phase = state.t * wave.speed;
      for (let x = 0; x <= width; x += 2) {
        const norm = x / width;
        const envelope = Math.sin(norm * Math.PI) ** 1.4;
        const y =
          mid +
          Math.sin(norm * Math.PI * 2 * wave.freq + phase) * amplitude * wave.amp * envelope +
          Math.sin(norm * Math.PI * 2 * (wave.freq * 2.7) - phase * 1.3) * amplitude * 0.18 * envelope;
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = palette[index] + wave.alpha + ")";
      ctx.lineWidth = wave.line;
      ctx.stroke();
    });

    const glow = ctx.createLinearGradient(0, 0, width, 0);
    glow.addColorStop(0, "rgba(94, 234, 212, 0)");
    glow.addColorStop(0.5, "rgba(94, 234, 212, 0.05)");
    glow.addColorStop(1, "rgba(167, 139, 250, 0)");
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, width, height);
  };

  let raf = 0;
  const tick = (time) => {
    state.t = time / 1000;
    state.energy += (state.target - state.energy) * 0.035;
    state.target = 0.32 + Math.sin(state.t * 0.8) * 0.12 + Math.sin(state.t * 2.1) * 0.06;
    draw();
    raf = requestAnimationFrame(tick);
  };

  const hero = document.querySelector(".hero-visual");
  if (hero) {
    hero.addEventListener("pointermove", (event) => {
      const rect = hero.getBoundingClientRect();
      const x = (event.clientX - rect.left) / rect.width;
      const y = (event.clientY - rect.top) / rect.height;
      state.target = 0.45 + Math.abs(x - 0.5) * 0.9 + (1 - y) * 0.3;
    });
    hero.addEventListener("pointerleave", () => (state.target = 0.35));
  }

  window.addEventListener("resize", resize);
  resize();

  if (!reduceMotion) {
    raf = requestAnimationFrame(tick);
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        cancelAnimationFrame(raf);
      } else {
        raf = requestAnimationFrame(tick);
      }
    });
  } else {
    state.t = 1.2;
    state.energy = 0.5;
    draw();
  }
})();
