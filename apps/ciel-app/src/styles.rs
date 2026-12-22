//! Inline stylesheet for the ciel chat UI — a 1:1 port of the approved v5
//! mockup (design/ciel-app-mockup.html), minus the page chrome.
//!
//! Flat base00-base0F warm-neutral palette, no gradients. Kept as a string
//! constant so the MVP builds with plain cargo (no build scripts, no css
//! toolchain).
pub const CSS: &str = r#"
  /* ciel palette — user-specified warm-neutral base ramp (base00–base0F).
     Roles: base00 bg · base01 surface · base02 hover/active · base05 text
     · base07 strong · base04 muted · base03 faint (meta only) · base0A gold
     primary · base0B olive success · base08 rose danger. */
  :root {
    --bg: #1B1B1C;
    --surface: #252527;
    --surface2: #343336;
    --accent: #343336;
    --border: #343336;
    --border-soft: #2E2D30;
    --text: #D0C3B7;
    --text-strong: #E9DCCB;
    --muted: #AA9B90;
    --faint: #776B65;
    --primary: #C5A477;
    --success: #929B7C;
    --danger: #B88991;
    --font-sans: "Inter Variable", Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    --font-heading: "Sora", "Inter Variable", Inter, system-ui, sans-serif;
    --mono: "JetBrains Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { height: 100%; }
  body {
    font-family: var(--font-sans);
    background: var(--bg); color: var(--text);
    overflow: hidden;
  }
  .app { display: flex; height: 100vh; overflow: hidden; }
  @media (min-width: 861px) {
    .app.nosidebar .sidebar { display: none; }
  }

  /* ---- left sidebar ---- */
  .sidebar {
    width: 250px; flex-shrink: 0; display: flex; flex-direction: column;
    background: var(--surface); border-right: 1px solid var(--border-soft);
  }
  .side-head { display: flex; align-items: center; gap: 8px; padding: 16px 14px 10px; }
  .logo {
    width: 30px; height: 30px; border-radius: 9px; background: var(--primary);
    display: flex; align-items: center; justify-content: center; color: #1B1B1C; flex-shrink: 0;
  }
  .side-head .wordmark { font-size: 17px; }
  .beta {
    font-family: var(--mono); font-size: 8.5px; letter-spacing: .1em; color: var(--faint);
    border: 1px solid var(--border); border-radius: 99px; padding: 2px 6px;
  }
  .side-head .icon-btn { margin-left: auto; }
  .nav { padding: 6px 8px; display: flex; flex-direction: column; gap: 1px; }
  .nav-item {
    display: flex; align-items: center; gap: 10px; padding: 7px 10px;
    font-size: 13px; color: var(--muted); border-radius: 7px; cursor: pointer;
    background: none; border: none; font-family: inherit; text-align: left; width: 100%;
  }
  .nav-item svg { flex-shrink: 0; }
  .nav-item:hover { background: var(--surface2); color: var(--text-strong); }
  .nav-item.active { background: var(--accent); color: var(--text-strong); }
  .side-label { padding: 14px 18px 6px; font-size: 11px; color: var(--faint); }
  .recents { flex: 1; overflow-y: auto; padding: 0 8px; display: flex; flex-direction: column; gap: 1px; }
  .recent {
    display: flex; align-items: center; border-radius: 7px; cursor: pointer;
  }
  .recent .open {
    flex: 1; min-width: 0; padding: 7px 10px; border-radius: 7px; cursor: pointer;
    font-size: 12.5px; color: var(--muted); font-family: inherit; background: none; border: none;
    text-align: left; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .recent .del {
    background: none; border: none; color: var(--faint); cursor: pointer;
    font-size: 12px; padding: 4px 7px; border-radius: 6px; visibility: hidden; font-family: inherit;
  }
  .recent:hover .del { visibility: visible; }
  .recent .del:hover { color: var(--danger); }
  .recent:hover { background: var(--surface2); }
  .recent:hover .open { color: var(--text); }
  .recent.active { background: var(--accent); }
  .recent.active .open { color: var(--text-strong); }
  .side-foot { display: flex; align-items: center; gap: 10px; padding: 12px 14px; border-top: 1px solid var(--border-soft); }
  .avatar {
    width: 30px; height: 30px; border-radius: 50%; background: var(--accent);
    display: flex; align-items: center; justify-content: center; font-size: 12px; font-weight: 600; color: var(--text-strong);
  }
  .side-foot .who { line-height: 1.25; flex: 1; min-width: 0; }
  .side-foot .who .n { font-size: 12.5px; color: var(--text-strong); }
  .side-foot .who .s { font-size: 10.5px; font-family: var(--mono); color: var(--faint); }
  input.s {
    width: 100%; font-size: 10.5px; font-family: var(--mono); color: var(--faint);
    background: none; border: none; border-bottom: 1px dashed transparent; padding: 0 0 1px; outline: none;
  }
  input.s:focus { color: var(--primary); border-bottom-color: var(--border); }
  input.s.off { color: var(--danger); }
  .side-foot .icon-btn { margin-left: auto; }

  /* ---- main column ---- */
  /* The main column owns the page scroll so the scrollbar always sits at
     the window edge; the top bar sticks while content scrolls underneath. */
  .main-col { flex: 1; display: flex; flex-direction: column; overflow-x: hidden; overflow-y: auto; position: relative; }

  /* top bar: token meter right, sidebar toggle left */
  .topbar2 {
    position: sticky; top: 0; z-index: 5; background: var(--bg);
    display: flex; align-items: center; padding: 10px 16px; gap: 10px;
  }
  .token-meter { display: flex; align-items: center; gap: 8px; font-family: var(--mono); font-size: 11.5px; color: var(--muted); white-space: nowrap; }
  .ring {
    width: 16px; height: 16px; border-radius: 50%;
    background: conic-gradient(var(--primary) 0 30%, var(--accent) 30% 100%);
    -webkit-mask: radial-gradient(circle, transparent 55%, #000 57%);
            mask: radial-gradient(circle, transparent 55%, #000 57%);
  }
  .topbar2 .right { margin-left: auto; display: flex; align-items: center; gap: 4px; }

  /* content area */
  .content { flex: 1 0 auto; display: flex; flex-direction: column; padding: 0 24px 18px; }
  .center-col { max-width: 720px; width: 100%; margin: 0 auto; }

  .greet {
    text-align: center; margin: 88px 0 30px; font-family: var(--font-heading);
    font-size: 26px; font-weight: 600; color: var(--text-strong); letter-spacing: .2px;
    display: flex; align-items: center; justify-content: center; gap: 12px;
  }
  .greet .spark { color: var(--primary); }

  /* suggestion cards */
  .suggests { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 18px; }
  .suggest {
    background: var(--surface); border: 1px solid var(--border-soft); border-radius: 12px;
    padding: 14px 16px; font-size: 13px; line-height: 1.5; color: var(--muted); cursor: pointer;
    display: flex; flex-direction: column; gap: 10px; min-height: 86px;
    font-family: inherit; text-align: left; width: 100%;
  }
  .suggest:hover { background: var(--surface2); color: var(--text); }
  .suggest .tags { margin-top: auto; display: flex; gap: 6px; color: var(--faint); }

  /* composer card */
  .composer-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 16px;
    padding: 14px 14px 10px; position: relative;
  }
  .composer-card textarea {
    width: 100%; resize: none; border: none; outline: none; background: transparent;
    color: var(--text); font-family: inherit; font-size: 14.5px; line-height: 1.5;
    height: 52px; padding: 2px 4px;
  }
  .composer-card textarea::placeholder { color: var(--faint); }
  .composer-row { display: flex; align-items: center; gap: 6px; padding-top: 8px; }
  .chip {
    display: flex; align-items: center; gap: 6px; background: none; border: none;
    color: var(--muted); font-family: inherit; font-size: 12px; padding: 6px 9px;
    border-radius: 8px; cursor: pointer;
  }
  .chip:hover { background: var(--surface2); color: var(--text); }
  .chip.on { color: var(--primary); }
  .model-chip {
    display: flex; align-items: center; gap: 7px; margin-left: auto;
    background: var(--surface2); border: 1px solid var(--border-soft); border-radius: 99px;
    padding: 5px 11px; font-size: 12px; color: var(--text); cursor: pointer; font-family: inherit;
    max-width: 300px;
  }
  .model-chip:hover { border-color: var(--border); }
  .model-chip .mname { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .model-chip .q { color: var(--faint); font-size: 11px; white-space: nowrap; }
  .model-chip .star { color: var(--primary); display: flex; }
  .model-chip .caret { color: var(--faint); display: flex; }
  .send-round {
    width: 34px; height: 34px; border-radius: 50%; border: none; flex-shrink: 0;
    background: var(--primary); color: #1B1B1C; cursor: pointer;
    display: flex; align-items: center; justify-content: center;
  }
  .send-round:hover { filter: brightness(1.1); }
  .send-round:disabled { background: var(--surface2); color: var(--faint); cursor: not-allowed; }

  /* model hub dropdown */
  .dropdown {
    position: absolute; right: 8px; bottom: calc(100% + 8px); width: 420px;
    background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
    box-shadow: 0 12px 40px rgba(0,0,0,.5); padding: 10px; z-index: 30;
  }
  .seg {
    display: flex; background: var(--bg); border-radius: 9px; padding: 3px; gap: 3px; margin-bottom: 10px;
  }
  .seg button {
    flex: 1; border: none; background: none; color: var(--faint); font-family: inherit;
    font-size: 12.5px; font-weight: 600; padding: 6px; border-radius: 7px; cursor: pointer;
  }
  .seg button.on { background: var(--surface2); color: var(--text-strong); }
  .hf-search {
    display: flex; align-items: center; gap: 8px; background: var(--bg);
    border: 1px solid var(--border-soft); border-radius: 9px; padding: 8px 11px; margin-bottom: 6px;
    color: var(--faint); font-size: 12.5px;
  }
  .hf-search input {
    background: none; border: none; outline: none; color: var(--text);
    font-family: inherit; font-size: 12.5px; flex: 1;
  }
  .hub-list { max-height: 300px; overflow-y: auto; }
  .hub-row {
    padding: 8px 10px; border-radius: 8px; cursor: pointer; position: relative;
    background: none; border: none; font-family: inherit; text-align: left; width: 100%; display: block;
  }
  .hub-row:hover { background: var(--surface2); }
  .hub-row-btn {
    background: none; border: none; font-family: inherit; text-align: left;
    width: 100%; cursor: pointer; display: block; padding: 0;
  }
  .hub-unload {
    position: absolute; right: 10px; bottom: 6px;
    background: none; border: none; padding: 0; cursor: pointer;
    font-family: var(--mono); font-size: 10.5px; color: var(--danger);
  }
  .hub-unload:hover { text-decoration: underline; }
  /* local-file rows use a flow layout so the loaded tag and Unload never
     collide with the file name on narrow screens */
  .hub-row-local { display: flex; align-items: center; gap: 8px; }
  .hub-row-local .hub-row-btn { flex: 1; min-width: 0; }
  .loaded-tag {
    flex: none; font-family: var(--mono); font-size: 10.5px; color: var(--primary);
  }
  .hub-unload-flow {
    flex: none; background: none; border: none; padding: 0; cursor: pointer;
    font-family: var(--mono); font-size: 10.5px; color: var(--danger);
  }
  .hub-unload-flow:hover { text-decoration: underline; }
  .hub-row .id {
    font-size: 12.5px; color: var(--text); font-family: var(--mono);
    display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; padding-right: 110px;
  }
  /* local rows reserve no right gutter: tag + Unload sit in the flow */
  .hub-row-local .id { padding-right: 0; }
  .hub-row .sz {
    position: absolute; right: 10px; top: 8px;
    font-size: 11px; color: var(--faint); font-family: var(--mono);
  }
  .hub-row.sel .id { color: var(--primary); }
  .quant-head {
    padding: 8px 10px 4px; font-family: var(--mono); font-size: 10px; letter-spacing: .08em;
    text-transform: uppercase; color: var(--faint);
  }
  .quant-head .tag { color: var(--primary); text-transform: none; letter-spacing: 0; margin-left: 6px; font-size: 10.5px; }
  .quant {
    display: flex; align-items: center; gap: 8px; padding: 5px 10px 5px 22px;
    border-radius: 7px; font-family: var(--mono); font-size: 12px; color: var(--muted);
  }
  .quant:hover { background: var(--surface2); }
  .quant .dl { color: var(--success); font-size: 10.5px; }
  .quant .sz { margin-left: auto; font-size: 11px; color: var(--faint); }

  /* right configuration panel */
  .config {
    width: 296px; flex-shrink: 0; border-left: 1px solid var(--border-soft);
    background: var(--bg); display: flex; flex-direction: column; overflow-y: auto;
  }
  .config-head { display: flex; align-items: center; gap: 8px; padding: 14px 16px 10px; }
  .config-head .t { font-family: var(--font-heading); font-weight: 600; font-size: 15px; color: var(--text-strong); }
  .config-actions { display: flex; gap: 6px; padding: 0 16px 12px; }
  .pill-btn {
    display: flex; align-items: center; gap: 5px; background: var(--surface); border: 1px solid var(--border-soft);
    color: var(--muted); font-family: inherit; font-size: 11.5px; padding: 5px 10px; border-radius: 8px; cursor: pointer;
  }
  .pill-btn:hover { color: var(--text-strong); border-color: var(--border); }
  .config label.sec-title { display: block; padding: 0 16px 8px; font-size: 11.5px; color: var(--muted); }
  .sys-prompt {
    margin: 0 16px 14px; background: var(--surface); border: 1px solid var(--border-soft);
    border-radius: 10px; padding: 10px 12px; color: var(--text); font-size: 12.5px; min-height: 64px;
    width: calc(100% - 32px); resize: none; outline: none; font-family: inherit; line-height: 1.5;
    display: block;
  }
  .sys-prompt::placeholder { color: var(--faint); }
  .cfg-section { border-top: 1px solid var(--border-soft); padding: 10px 16px 4px; }
  .cfg-sec-head { display: flex; align-items: center; gap: 8px; font-size: 13px; font-weight: 600; color: var(--text-strong); cursor: pointer; padding-bottom: 8px; background: none; border: none; font-family: inherit; width: 100%; text-align: left; }
  .cfg-sec-head .caret { margin-left: auto; color: var(--faint); transition: transform .15s; display: flex; }
  .param { margin-bottom: 14px; }
  .param .lbl { display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); margin-bottom: 7px; }
  .param .lbl .v { color: var(--text-strong); font-family: var(--mono); font-size: 11.5px; }
  /* custom range: dark track (native default is white — never ship that),
     amber fill left of thumb via inline gradient, flat round thumb */
  .param input[type=range] {
    -webkit-appearance: none; appearance: none;
    width: 100%; height: 4px; border-radius: 2px; cursor: pointer;
    background: var(--border); outline: none; display: block;
  }
  .param input[type=range]::-webkit-slider-thumb {
    -webkit-appearance: none; appearance: none;
    width: 13px; height: 13px; border-radius: 50%;
    background: var(--primary); border: none;
  }
  .param input[type=range]::-moz-range-thumb {
    width: 13px; height: 13px; border-radius: 50%;
    background: var(--primary); border: none;
  }
  .param input[type=range]::-moz-range-track {
    height: 4px; border-radius: 2px; background: var(--border);
  }
  .toggle-row { display: flex; align-items: flex-start; gap: 10px; padding-bottom: 12px; }
  .toggle-row .tt { font-size: 12.5px; color: var(--text); }
  .toggle-row .ts { font-size: 11px; color: var(--faint); margin-top: 2px; line-height: 1.45; }
  .cfg-section.closed .param, .cfg-section.closed .toggle-row { display: none; }
  .cfg-section.closed .caret { transform: rotate(180deg); }
  .switch {
    margin-left: auto; flex-shrink: 0; width: 34px; height: 20px; border-radius: 99px;
    background: var(--accent); position: relative; cursor: pointer; border: none; padding: 0;
  }
  .switch.on { background: var(--primary); }
  .switch::after {
    content: ""; position: absolute; top: 2px; left: 2px; width: 16px; height: 16px;
    border-radius: 50%; background: #fff; transition: left .15s;
  }
  .switch.on::after { left: 16px; }

  /* chat transcript */
  .chat { flex: 1; overflow-y: auto; padding: 28px 0; }
  .msg { max-width: 640px; margin: 0 auto 30px; padding: 0 22px; width: 100%; }
  .msg .role { font-family: var(--mono); font-size: 10.5px; letter-spacing: .08em; text-transform: uppercase; color: var(--faint); margin-bottom: 7px; }
  .msg .body { font-size: 14px; line-height: 1.65; }
  .msg .body p { white-space: pre-wrap; word-break: break-word; }
  .msg .body p + p { margin-top: 10px; }
  .code {
    font-family: var(--mono); font-size: 12.5px; line-height: 1.6; color: #D0C3B7;
    background: #161617; border: 1px solid var(--border-soft); border-radius: 8px;
    padding: 12px 14px; overflow-x: auto; margin-top: 10px; white-space: pre;
  }
  code { font-family: var(--mono); font-size: 12.5px; background: var(--surface); border: 1px solid var(--border-soft); border-radius: 5px; padding: 1px 5px; }
  .chat .composer-card { max-width: 720px; margin: 0 auto; width: calc(100% - 48px); }
  .chat .composer-card textarea { height: 44px; }

  /* app-only affordances (functional additions the mockup has no slot for) */
  .wordmark { font-family: var(--font-heading); font-weight: 600; font-size: 16px; color: var(--text-strong); letter-spacing: .2px; }
  .icon-btn {
    background: none; border: none; color: var(--muted); padding: 6px;
    border-radius: 6px; cursor: pointer; display: flex; align-items: center;
  }
  .icon-btn:hover { color: var(--text-strong); background: var(--surface2); }
  .errorbar {
    max-width: 720px; width: calc(100% - 48px); margin: 0 auto 10px;
    background: var(--surface); border: 1px solid var(--danger); color: var(--danger);
    border-radius: 10px; padding: 9px 13px; font-size: 13px;
  }
  .notice {
    max-width: 720px; width: calc(100% - 48px); margin: 24px auto 0;
    background: var(--surface); border: 1px solid var(--border-soft); border-radius: 12px;
    padding: 14px 16px; font-size: 13px; color: var(--muted); line-height: 1.5;
  }
  .notice b { color: var(--text-strong); font-weight: 600; }
  .notice.empty { margin-top: 0; }

  ::-webkit-scrollbar { width: 8px; }
  ::-webkit-scrollbar-thumb { background: var(--surface2); border-radius: 4px; }
  ::-webkit-scrollbar-track { background: none; }

  /* ---- mobile-only chrome (hidden on desktop) ---- */
  .drawer-backdrop { display: none; }
  .config-close { display: none; }

  /* ---- narrow screens: off-canvas sidebar drawer + overlay config panel ---- */
  @media (max-width: 860px) {
    .sidebar {
      position: fixed; left: 0; top: 0; bottom: 0; z-index: 50;
      width: min(280px, 82vw);
      transform: translateX(-105%); transition: transform .22s ease;
      box-shadow: 0 0 40px rgba(0, 0, 0, .5);
    }
    .app:not(.nosidebar) .sidebar { transform: translateX(0); }
    .drawer-backdrop {
      display: block; position: fixed; inset: 0; z-index: 40;
      background: rgba(0, 0, 0, .45);
    }
    .config {
      position: fixed; right: 0; top: 0; bottom: 0; z-index: 46;
      width: min(320px, 88vw); box-shadow: 0 0 40px rgba(0, 0, 0, .5);
    }
    .config-close { display: inline-flex; }
    .suggests { grid-template-columns: 1fr; }
    .token-meter .ctx { display: none; }
    .chip .txt { display: none; }
    .chip { padding: 7px; gap: 4px; }
    .model-chip { padding: 5px 8px; gap: 5px; }
    .model-chip .q { display: none; }
    .model-chip .mname { max-width: 64px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    /* the fixed 420px dropdown would hang off the left edge on phones */
    .dropdown { left: 8px; right: 8px; width: auto; }
    /* safety net: if the row still cannot fit, wrap instead of clipping */
    .composer-row { flex-wrap: wrap; row-gap: 6px; }
  }

  /* very narrow phones (iPhone-class widths): trim further so the row stays on one line */
  @media (max-width: 430px) {
    .chip { padding: 6px; }
    .model-chip { gap: 4px; }
    .model-chip .mname { max-width: 56px; }
  }

  /* ---- dedicated pages (hub / library / settings) ---- */
  .content.page-hidden { display: none; }
  .page { flex: 1 0 auto; padding: 26px 30px 40px; width: 100%; max-width: 1020px; margin: 0 auto; }
  .page-head { margin-bottom: 20px; }
  .page-title { font-family: var(--font-heading); font-size: 21px; font-weight: 600; color: var(--text-strong); overflow-wrap: anywhere; }
  .page-sub { color: var(--muted); font-size: 13px; margin-top: 5px; line-height: 1.5; }
  .page-note { color: var(--muted); font-size: 13px; padding: 10px 0; }
  .back-btn {
    background: none; border: 1px solid var(--border); color: var(--muted); border-radius: 99px;
    padding: 5px 14px; font-size: 12px; cursor: pointer; font-family: inherit; margin-bottom: 14px;
  }
  .back-btn:hover { color: var(--text-strong); }
  .errorbar.inline { margin: 10px 0; }

  .hub-search { display: flex; gap: 8px; margin-bottom: 18px; }
  .hub-search input {
    flex: 1; background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    color: var(--text); font-family: inherit; font-size: 13.5px; padding: 9px 13px; outline: none;
  }
  .hub-search input:focus { border-color: var(--primary); }
  .hub-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(270px, 1fr)); gap: 10px; }
  .pager { display: flex; align-items: center; gap: 12px; margin-bottom: 14px; }
  .pager .pg-note { font-family: var(--mono); font-size: 11.5px; color: var(--muted); }
  .pill-btn:disabled { opacity: .45; cursor: default; }
  .pill-btn:disabled:hover { color: var(--muted); border-color: var(--border-soft); }
  .hub-card {
    text-align: left; background: var(--surface); border: 1px solid var(--border-soft); border-radius: 12px;
    padding: 13px 15px; cursor: pointer; font-family: inherit; color: var(--text);
    display: flex; flex-direction: column; gap: 8px;
  }
  .hub-card:hover { background: var(--surface2); border-color: var(--border); }
  .hub-card .repo { font-size: 13px; font-weight: 600; color: var(--text-strong); overflow-wrap: anywhere; }
  .hub-card .meta { font-size: 11px; font-family: var(--mono); color: var(--faint); }
  .hub-card .tagrow { display: flex; gap: 5px; flex-wrap: wrap; }
  .hub-card .tag { font-size: 10px; color: var(--muted); border: 1px solid var(--border); border-radius: 99px; padding: 1px 8px; }

  .quant-row {
    display: flex; align-items: center; gap: 12px; background: var(--surface);
    border: 1px solid var(--border-soft); border-radius: 10px; padding: 10px 14px; margin-bottom: 8px;
  }
  .quant-name { flex: 1; font-family: var(--mono); font-size: 12.5px; color: var(--text-strong); overflow-wrap: anywhere; }
  .quant-size { font-family: var(--mono); font-size: 11.5px; color: var(--muted); }
  .pill-btn.sm { padding: 4px 12px; font-size: 11.5px; }
  .pill-btn.primary { border-color: var(--primary); color: var(--primary); }
  .dl-prog { position: relative; width: 150px; height: 22px; background: var(--surface2); border-radius: 99px; overflow: hidden; flex-shrink: 0; }
  .dl-bar { position: absolute; top: 0; bottom: 0; left: 0; background: var(--primary); opacity: .35; }
  .dl-pct { position: relative; z-index: 1; display: block; text-align: center; font-family: var(--mono); font-size: 10.5px; line-height: 22px; color: var(--text-strong); }
  .dl-ready { font-size: 11.5px; color: var(--success); }
  .dl-done { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .dl-loaded { font-size: 11.5px; color: var(--success); }
  .nomodel-bar { display: flex; align-items: center; gap: 10px; margin: 10px 0; padding: 9px 12px; border: 1px solid var(--line); border-radius: 10px; background: var(--surface); font-size: 12px; color: var(--muted); }
  .nomodel-bar .pill-btn { margin-left: auto; flex-shrink: 0; }
  .dl-err { display: flex; align-items: center; gap: 10px; }
  .dl-err-msg { font-size: 11px; color: var(--danger); max-width: 260px; overflow-wrap: anywhere; }

  .lib-stats { display: flex; gap: 8px; font-family: var(--mono); font-size: 12px; color: var(--muted); margin-bottom: 16px; }
  .lib-stats .sep { color: var(--faint); }
  .tabs { display: flex; gap: 6px; margin-bottom: 14px; }
  .tab {
    background: none; border: 1px solid var(--border); color: var(--muted); border-radius: 99px;
    padding: 5px 16px; font-size: 12.5px; cursor: pointer; font-family: inherit;
  }
  .tab.on { background: var(--accent); color: var(--text-strong); }
  .lib-filter {
    width: 100%; background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    color: var(--text); font-family: inherit; font-size: 13px; padding: 8px 13px; outline: none; margin-bottom: 12px;
  }
  .lib-filter:focus { border-color: var(--primary); }
  .lib-row {
    display: flex; align-items: center; gap: 12px; background: var(--surface);
    border: 1px solid var(--border-soft); border-radius: 10px; padding: 11px 14px; margin-bottom: 8px;
  }
  .lib-row-main { flex: 1; min-width: 0; }
  .lib-title { font-size: 13.5px; color: var(--text-strong); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .lib-meta { font-size: 11px; font-family: var(--mono); color: var(--faint); margin-top: 3px; }
  .icon-btn.del { color: var(--faint); font-size: 15px; }
  .icon-btn.del:hover { color: var(--danger); }
  .empty {
    background: var(--surface); border: 1px dashed var(--border); border-radius: 12px;
    padding: 26px; text-align: center; color: var(--muted); font-size: 13px; line-height: 1.6;
  }

  .settings-section {
    background: var(--surface); border: 1px solid var(--border-soft); border-radius: 12px;
    padding: 16px 18px; margin-bottom: 14px;
  }
  .settings-section .sec-name { font-size: 13.5px; font-weight: 600; color: var(--text-strong); margin-bottom: 12px; }
  .field-label { display: block; font-size: 11.5px; color: var(--muted); margin-bottom: 5px; }
  .field {
    width: 100%; background: var(--bg); border: 1px solid var(--border); border-radius: 9px;
    color: var(--text); font-family: var(--mono); font-size: 12.5px; padding: 8px 12px; outline: none;
  }
  .field:focus { border-color: var(--primary); }
  .btn-row { display: flex; gap: 8px; margin-top: 12px; }
  .badge { display: inline-block; margin-top: 12px; font-size: 12px; border-radius: 8px; padding: 6px 12px; max-width: 100%; overflow-wrap: anywhere; }
  .badge.ok { color: var(--success); border: 1px solid rgba(146, 155, 124, .35); }
  .badge.err { color: var(--danger); border: 1px solid rgba(184, 137, 145, .3); }
  .settings-note { font-size: 12px; color: var(--muted); line-height: 1.6; }

  /* sidebar footer: the server status is now a button opening settings */
  button.s {
    width: 100%; text-align: left; font-size: 10.5px; font-family: var(--mono); color: var(--faint);
    background: none; border: none; border-bottom: 1px dashed transparent; padding: 0 0 1px; cursor: pointer;
  }
  button.s:hover { color: var(--primary); border-bottom-color: var(--border); }
  button.s.off { color: var(--danger); }
"#;
