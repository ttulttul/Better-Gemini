import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// Shows toasts that Better Gemini nodes send from the server, e.g. when some
// Better Grok list items were rejected by xAI content moderation.
const TOAST_EVENT = "better_gemini.toast";
const SEVERITIES = new Set(["success", "info", "warn", "error"]);

app.registerExtension({
  name: "BetterGemini.Toast",
  setup() {
    api.addEventListener(TOAST_EVENT, (event) => {
      const payload = event?.detail ?? {};
      const severity = SEVERITIES.has(payload.severity) ? payload.severity : "warn";
      const toast = app.extensionManager?.toast;
      if (!toast?.add) {
        console.warn(`[BetterGemini] ${payload.summary ?? ""}: ${payload.detail ?? ""}`);
        return;
      }
      toast.add({
        severity,
        summary: String(payload.summary ?? "Better Gemini"),
        detail: String(payload.detail ?? ""),
        life: 10000,
      });
    });
  },
});
