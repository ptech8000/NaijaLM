"""Interactive single-page web demo UI for NaijaLM text & voice chat."""

from __future__ import annotations

DEMO_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>NaijaLM MVP — Multilingual Nigerian Voice &amp; Text Assistant</title>
  <style>
    :root {
      --bg: #0b1411;
      --card: #12211c;
      --border: #1f3b31;
      --accent: #00a86b;
      --accent-hover: #00c47d;
      --text: #eef6f2;
      --muted: #98b5a8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: system-ui, -apple-system, sans-serif;
      background: var(--bg); color: var(--text);
      display: flex; justify-content: center; padding: 24px 16px;
    }
    .container { width: 100%; max-width: 760px; }
    header { margin-bottom: 18px; }
    header h1 { margin: 0 0 6px; font-size: 1.6rem; color: var(--accent); }
    header p { margin: 0; color: var(--muted); font-size: 0.95rem; }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 12px; padding: 16px; margin-bottom: 16px;
    }
    .controls { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-bottom: 12px; }
    select, input, button {
      border-radius: 8px; border: 1px solid var(--border);
      background: #0d1915; color: var(--text); padding: 10px 12px; font-size: 0.95rem;
    }
    button {
      background: var(--accent); color: #04130c; font-weight: 600;
      border: none; cursor: pointer;
    }
    button:hover { background: var(--accent-hover); }
    button.secondary { background: #1e352d; color: var(--text); }
    #messages {
      min-height: 240px; max-height: 420px; overflow-y: auto;
      display: flex; flex-direction: column; gap: 10px; margin-bottom: 12px;
    }
    .msg { padding: 10px 12px; border-radius: 10px; max-width: 88%; line-height: 1.45; }
    .msg.user { align-self: flex-end; background: #164434; }
    .msg.bot { align-self: flex-start; background: #182b24; border: 1px solid var(--border); }
    .meta { font-size: 0.78rem; color: var(--muted); margin-top: 4px; }
    .chat-row { display: flex; gap: 8px; }
    .chat-row input { flex: 1; }
    audio { margin-top: 8px; width: 100%; height: 34px; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>NaijaLM MVP</h1>
      <p>Yoruba · Hausa · Igbo · Nigerian Pidgin · Nigerian English — Text &amp; Voice Demo</p>
    </header>

    <div class="card">
      <div class="controls">
        <label for="lang">Language:</label>
        <select id="lang">
          <option value="">Auto-detect</option>
          <option value="yo">Yoruba (yo)</option>
          <option value="ha">Hausa (ha)</option>
          <option value="ig">Igbo (ig)</option>
          <option value="pcm">Nigerian Pidgin (pcm)</option>
          <option value="en">Nigerian English (en)</option>
        </select>
        <button id="recordBtn" class="secondary" type="button">Record Voice Note</button>
        <input id="audioUpload" type="file" accept="audio/*" />
      </div>

      <div id="messages">
        <div class="msg bot">
          Ẹ káàbọ̀! Sannu! Nnọọ! How far! Send a message or voice note below to test NaijaLM.
        </div>
      </div>

      <form id="chatForm" class="chat-row">
        <input id="chatInput" type="text" placeholder="Type in Yoruba, Hausa, Igbo, Pidgin, or English..." required />
        <button type="submit">Send</button>
      </form>
    </div>
  </div>

  <script>
    const messagesEl = document.getElementById("messages");
    const chatForm = document.getElementById("chatForm");
    const chatInput = document.getElementById("chatInput");
    const langSelect = document.getElementById("lang");
    const recordBtn = document.getElementById("recordBtn");
    const audioUpload = document.getElementById("audioUpload");

    function appendMsg(role, text, meta = "", audioDataUrl = null) {
      const div = document.createElement("div");
      div.className = "msg " + role;
      div.textContent = text;
      if (meta) {
        const m = document.createElement("div");
        m.className = "meta";
        m.textContent = meta;
        div.appendChild(m);
      }
      if (audioDataUrl) {
        const audio = document.createElement("audio");
        audio.controls = true;
        audio.src = audioDataUrl;
        div.appendChild(audio);
      }
      messagesEl.appendChild(div);
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }

    chatForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const text = chatInput.value.trim();
      if (!text) return;
      appendMsg("user", text);
      chatInput.value = "";

      const res = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, language: langSelect.value || null }),
      });
      const data = await res.json();
      const tag = data.is_code_switched ? `${data.language} · code-switched` : data.language;
      appendMsg("bot", data.reply, `Detected: ${tag}`);
    });

    async function sendAudioBlob(blob, filename) {
      appendMsg("user", `[Voice note: ${filename}]`);
      const fd = new FormData();
      fd.append("file", blob, filename);
      const hint = langSelect.value || "yo";
      const res = await fetch(`/voice?language_hint=${encodeURIComponent(hint)}`, {
        method: "POST",
        body: fd,
      });
      const data = await res.json();
      const audioUrl = `data:${data.audio_mime_type};base64,${data.audio_base64}`;
      appendMsg(
        "bot",
        data.response_text,
        `Transcript: "${data.transcript}" · Language: ${data.language}`,
        audioUrl
      );
    }

    audioUpload.addEventListener("change", async () => {
      const file = audioUpload.files[0];
      if (file) {
        await sendAudioBlob(file, file.name);
        audioUpload.value = "";
      }
    });

    let recorder = null;
    let chunks = [];
    recordBtn.addEventListener("click", async () => {
      if (recorder && recorder.state === "recording") {
        recorder.stop();
        recordBtn.textContent = "Record Voice Note";
        return;
      }
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      chunks = [];
      recorder = new MediaRecorder(stream);
      recorder.ondataavailable = (e) => chunks.push(e.data);
      recorder.onstop = async () => {
        const blob = new Blob(chunks, { type: "audio/webm" });
        stream.getTracks().forEach((t) => t.stop());
        await sendAudioBlob(blob, "voice_note.webm");
      };
      recorder.start();
      recordBtn.textContent = "Stop Recording";
    });
  </script>
</body>
</html>
"""
