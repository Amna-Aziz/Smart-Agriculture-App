"""Animated 3D Agri Agent robot (HTML/CSS in a Streamlit component)."""

import streamlit.components.v1 as components


def render_agent(state: str = "idle", height: int = 300, tr=lambda text: text):
    """state: idle | scanning | done"""
    if state == "scanning":
        title = tr("Agri Agent is scanning your leaf")
        lines = [tr("Checking disease patterns"), tr("Measuring severity"),
                 tr("Preparing your treatment plan")]
        badge = "🔍"
    elif state == "done":
        title = tr("Diagnosis ready")
        lines = [tr("Diagnosis ready")]
        badge = "✅"
    else:
        title = tr("Upload a leaf and I will diagnose it for you")
        lines = [tr("Upload a leaf and I will diagnose it for you")]
        badge = "🌱"
    lines_js = "[" + ", ".join(repr(x) for x in lines) + "]"
    html = """
    <style>
      * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, sans-serif; }
      body { margin: 0; background: transparent; overflow: hidden; }
      .stage { position: relative; height: __HEIGHT__px; display: flex; flex-direction: column;
               align-items: center; justify-content: center; perspective: 900px; }
      .glow { position: absolute; width: 240px; height: 240px; border-radius: 50%;
              background: radial-gradient(circle, rgba(102,187,106,.45), rgba(102,187,106,0) 70%);
              animation: pulse 3.2s cubic-bezier(.45,0,.55,1) infinite; }
      @keyframes pulse { 0%,100% { transform: scale(.9); opacity:.7; } 50% { transform: scale(1.12); opacity:1; } }
      .ring { position: absolute; width: 196px; height: 196px; border-radius: 50%;
              border: 3px dashed rgba(46,125,50,.45); animation: spin 16s linear infinite; }
      .ring2 { width: 232px; height: 232px; border-color: rgba(46,125,50,.22);
               animation: spinRev 22s linear infinite; }
      @keyframes spin { to { transform: rotate(360deg); } }
      @keyframes spinRev { to { transform: rotate(-360deg); } }
      .robot { position: relative; width: 128px; height: 150px; transform-style: preserve-3d;
               animation: bob 3.4s cubic-bezier(.45,0,.55,1) infinite; z-index: 2; }
      @keyframes bob { 0%,100% { transform: translateY(0) rotateY(-7deg); }
                       50% { transform: translateY(-13px) rotateY(7deg); } }
      .antenna { position: absolute; left: 50%; top: -24px; width: 5px; height: 26px;
                 background: #2E7D32; border-radius: 4px; transform: translateX(-50%); }
      .antenna::after { content: ""; position: absolute; left: 50%; top: -13px; width: 15px; height: 15px;
                 border-radius: 50%; transform: translateX(-50%);
                 background: radial-gradient(circle at 35% 30%, #E8F5E9, #43A047 65%);
                 box-shadow: 0 0 14px #66BB6A; animation: blinkDot 1.2s ease-in-out infinite; }
      @keyframes blinkDot { 0%,100% { box-shadow: 0 0 5px #66BB6A; } 50% { box-shadow: 0 0 20px #66BB6A; } }
      .head { position: absolute; top: 0; left: 50%; transform: translateX(-50%);
              width: 118px; height: 92px; border-radius: 34px;
              background: linear-gradient(145deg, #FFFFFF, #DCEBDC);
              box-shadow: inset -10px -12px 22px rgba(27,94,32,.20), inset 8px 10px 18px rgba(255,255,255,.9),
                          0 20px 34px rgba(27,94,32,.28); }
      .face { position: absolute; inset: 15px 13px; border-radius: 26px;
              background: linear-gradient(160deg, #123B1E, #1B5E20);
              box-shadow: inset 0 0 20px rgba(0,0,0,.45); overflow: hidden; }
      .eye { position: absolute; top: 24px; width: 17px; height: 24px; border-radius: 50%;
             background: radial-gradient(circle at 40% 32%, #EFFFF0, #69F0AE 70%);
             box-shadow: 0 0 13px #69F0AE; animation: eyeBlink 3.6s infinite; }
      .eye.l { left: 24px; } .eye.r { right: 24px; }
      @keyframes eyeBlink { 0%, 92%, 100% { transform: scaleY(1); } 95% { transform: scaleY(.12); } }
      .mouth { position: absolute; left: 50%; bottom: 15px; width: 30px; height: 15px;
               transform: translateX(-50%); border: 4px solid #69F0AE; border-top: 0;
               border-left-color: transparent; border-right-color: transparent;
               border-radius: 0 0 30px 30px; filter: drop-shadow(0 0 5px #69F0AE); }
      .cheek { position: absolute; top: 42px; width: 14px; height: 9px; border-radius: 50%;
               background: rgba(255,138,128,.65); filter: blur(1px); }
      .cheek.l { left: 12px; } .cheek.r { right: 12px; }
      .scanline { position: absolute; left: 6px; right: 6px; height: 4px; border-radius: 4px;
                  background: #69F0AE; box-shadow: 0 0 16px #69F0AE; opacity: 0; }
      .scanning .scanline { opacity: 1; animation: scan 1.5s ease-in-out infinite; }
      @keyframes scan { 0%,100% { top: 8px; } 50% { top: calc(100% - 12px); } }
      .body { position: absolute; top: 96px; left: 50%; transform: translateX(-50%);
              width: 84px; height: 56px; border-radius: 26px 26px 32px 32px;
              background: linear-gradient(150deg, #43A047, #1B5E20);
              box-shadow: inset -8px -10px 18px rgba(0,0,0,.28), inset 7px 8px 14px rgba(255,255,255,.35),
                          0 16px 26px rgba(27,94,32,.30);
              display: flex; align-items: center; justify-content: center; font-size: 27px; }
      .arm { position: absolute; top: 104px; width: 20px; height: 52px; border-radius: 12px;
             background: linear-gradient(160deg, #A5D6A7, #43A047);
             box-shadow: 0 10px 16px rgba(27,94,32,.25); transform-origin: top center; }
      .arm.l { left: 2px; transform: rotate(24deg); }
      .arm.r { right: 2px; transform: rotate(-24deg); animation: wave 2.4s cubic-bezier(.45,0,.55,1) infinite; }
      @keyframes wave { 0%,100% { transform: rotate(-24deg); } 50% { transform: rotate(-58deg); } }
      .scanning .arm.r { animation: pointArm .8s ease-in-out infinite alternate; }
      @keyframes pointArm { from { transform: rotate(-70deg); } to { transform: rotate(-38deg); } }
      .shadow { width: 118px; height: 18px; border-radius: 50%; margin-top: 8px;
                background: radial-gradient(ellipse, rgba(27,94,32,.35), rgba(27,94,32,0) 70%);
                animation: shadowPulse 2.6s ease-in-out infinite; }
      @keyframes shadowPulse { 0%,100% { transform: scaleX(1); opacity:.8; } 50% { transform: scaleX(.78); opacity:.5; } }
      .orbit { position: absolute; font-size: 21px; animation: orbit 9s linear infinite; z-index: 3; }
      @keyframes orbit {
        0% { transform: rotate(0deg) translateX(112px) rotate(0deg); }
        100% { transform: rotate(360deg) translateX(112px) rotate(-360deg); } }
      .bubble { margin-top: 14px; background: #fff; border: 1px solid #DCEBDC; color: #17351D;
                border-radius: 999px; padding: 9px 20px; font-weight: 700; font-size: 15px;
                box-shadow: 0 10px 24px rgba(27,94,32,.16); text-align: center; max-width: 92%; }
      .status { margin-top: 8px; color: #4C6B50; font-size: 13.5px; min-height: 19px; text-align: center; }
      .dots::after { content: ""; animation: dots 1.2s steps(4) infinite; }
      @keyframes dots { 0% { content: ""; } 25% { content: "."; } 50% { content: ".."; } 75% { content: "..."; } }
      @media (max-width: 520px) {
        .robot { transform-origin: center; scale: .82; }
        .ring { width: 158px; height: 158px; } .ring2 { width: 188px; height: 188px; }
        .bubble { font-size: 13.5px; padding: 8px 14px; }
        .bar { width: 180px; }
      }
      .bar { width: 220px; height: 8px; border-radius: 99px; background: #E0EEE0; margin-top: 10px; overflow: hidden; }
      .bar > div { height: 100%; width: 40%; border-radius: 99px;
                   background: linear-gradient(90deg,#2E7D32,#9CCC65); animation: slideBar 1.3s ease-in-out infinite; }
      @keyframes slideBar { 0% { transform: translateX(-110%);} 100% { transform: translateX(280%);} }

      .laptop { position: absolute; top: 118px; left: 50%; width: 104px; z-index: 5;
                transform: translateX(-50%) rotateX(14deg); transform-style: preserve-3d;
                filter: drop-shadow(0 16px 18px rgba(11,46,19,.35)); }
      .screen { height: 66px; border-radius: 10px 10px 3px 3px; padding: 7px 9px;
                background: linear-gradient(160deg, #10251A, #1B5E20);
                border: 3px solid #263238; box-shadow: inset 0 0 18px rgba(105,240,174,.25); }
      .searchbar { height: 13px; border-radius: 99px; background: rgba(255,255,255,.92);
                   color: #2E7D32; font-size: 8.5px; font-weight: 800; line-height: 13px;
                   padding: 0 7px; white-space: nowrap; overflow: hidden; }
      .searchbar::after { content: "▌"; animation: caret .8s steps(1) infinite; }
      @keyframes caret { 50% { opacity: 0; } }
      .code { margin-top: 6px; height: 5px; border-radius: 99px;
              background: linear-gradient(90deg, #69F0AE, rgba(105,240,174,.15));
              animation: codeSlide 1.6s ease-in-out infinite alternate; }
      .code.c2 { width: 78%; animation-delay: .25s; background: linear-gradient(90deg,#A5D6A7,rgba(165,214,167,.12)); }
      .code.c3 { width: 58%; animation-delay: .5s; background: linear-gradient(90deg,#FFECB3,rgba(255,236,179,.12)); }
      @keyframes codeSlide { from { transform: translateX(-3px); opacity:.65; } to { transform: translateX(4px); opacity:1; } }
      .base { height: 9px; margin: 0 -7px; border-radius: 3px 3px 12px 12px;
              background: linear-gradient(180deg, #546E7A, #263238);
              transform: rotateX(58deg); transform-origin: top; }
      .chip { position: absolute; z-index: 6; background: rgba(255,255,255,.94); color: #17351D;
              border: 1px solid #C8E6C9; border-radius: 999px; padding: 5px 11px;
              font-size: 12px; font-weight: 800; box-shadow: 0 12px 24px rgba(27,94,32,.22);
              animation: chipFloat 3.4s cubic-bezier(.45,0,.55,1) infinite; }
      .chip.c-weather { left: 4%; top: 16%; }
      .chip.c-soil { right: 3%; top: 30%; animation-delay: .7s; }
      .chip.c-spray { left: 7%; bottom: 24%; animation-delay: 1.3s; }
      @keyframes chipFloat { 0%,100% { transform: translateY(0) rotateY(-12deg); }
                             50% { transform: translateY(-11px) rotateY(12deg); } }
      .scanning .arm.l { animation: typeL .34s ease-in-out infinite alternate; }
      .scanning .arm.r { animation: typeR .34s ease-in-out infinite alternate-reverse; }
      @keyframes typeL { from { transform: rotate(38deg) translateY(0); } to { transform: rotate(52deg) translateY(5px); } }
      @keyframes typeR { from { transform: rotate(-38deg) translateY(0); } to { transform: rotate(-52deg) translateY(5px); } }
      @media (max-width: 520px) { .chip { font-size: 10.5px; padding: 4px 8px; } }
    </style>
    <div class="stage __STATE__">
      <div class="glow"></div><div class="ring"></div><div class="ring ring2"></div>
      <div class="orbit">🍃</div>
      <div class="chip c-weather">🌦️ Weather</div>
      <div class="chip c-soil">🧪 Soil</div>
      <div class="chip c-spray">💧 Spray</div>
      <div class="robot">
        <div class="antenna"></div>
        <div class="arm l"></div><div class="arm r"></div>
        <div class="head"><div class="face">
          <div class="eye l"></div><div class="eye r"></div>
          <div class="cheek l"></div><div class="cheek r"></div>
          <div class="mouth"></div><div class="scanline"></div>
        </div></div>
        <div class="body">__BADGE__</div>
        <div class="laptop">
          <div class="screen">
            <div class="searchbar">🔍 leaf disease…</div>
            <div class="code"></div><div class="code c2"></div><div class="code c3"></div>
          </div>
          <div class="base"></div>
        </div>
      </div>
      <div class="shadow"></div>
      <div class="bubble">__TITLE__</div>
      <div class="status"><span id="st"></span><span class="dots"></span></div>
      __BAR__
    </div>
    <script>
      const lines = __LINES__; let i = 0; const el = document.getElementById('st');
      function show(){ el.textContent = lines[i % lines.length]; i++; }
      show(); if (lines.length > 1) setInterval(show, 1400);
    </script>
    """
    html = (html.replace("__HEIGHT__", str(height - 6))
                .replace("__STATE__", state)
                .replace("__BADGE__", badge)
                .replace("__TITLE__", title)
                .replace("__LINES__", lines_js)
                .replace("__BAR__", '<div class="bar"><div></div></div>' if state == "scanning" else ""))
    components.html(html, height=height)
